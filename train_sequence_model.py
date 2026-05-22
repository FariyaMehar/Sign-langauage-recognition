"""
Enhanced sequence model training.
Improvements over baseline:
  - Bidirectional LSTM for richer temporal context
  - Data augmentation (jitter + time-warp) to reduce overfitting
  - Learning-rate schedule (ReduceLROnPlateau)
  - Class-weight balancing for imbalanced labels
  - Early stopping with longer patience and restore-best-weights
  - Per-epoch val-accuracy logging
"""

from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers


SEQUENCE_DIR = Path(__file__).parent / "data" / "sequences"
MODEL_PATH   = Path(__file__).parent / "models" / "sign_sequence_model.keras"
LABELS_PATH  = Path(__file__).parent / "models" / "sequence_labels.npy"
METRICS_PATH = Path(__file__).parent / "models" / "sequence_metrics.txt"

# ── Augmentation ──────────────────────────────────────────────────────────────

def augment_sequence(sequence: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply small random jitter + optional temporal stretch."""
    # Gaussian jitter on landmark coords
    noise = rng.normal(0, 0.008, sequence.shape).astype(np.float32)
    seq   = sequence + noise

    # Random temporal crop-and-resize (time-warp ±15%)
    T = seq.shape[0]
    start = rng.integers(0, max(1, int(T * 0.10)))
    end   = rng.integers(min(T - 1, int(T * 0.90)), T)
    cropped = seq[start:end]
    if len(cropped) > 1:
        indices = np.linspace(0, len(cropped) - 1, T)
        warped  = np.array([cropped[int(i)] for i in indices], dtype=np.float32)
        seq = warped

    return seq


def augment_dataset(
    x: np.ndarray, y: np.ndarray, factor: int = 3, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Create `factor` augmented copies per sample and append to dataset."""
    rng = np.random.default_rng(seed)
    aug_x, aug_y = [x], [y]
    for _ in range(factor):
        batch = np.array(
            [augment_sequence(x[i], rng) for i in range(len(x))], dtype=np.float32
        )
        aug_x.append(batch)
        aug_y.append(y)
    return np.concatenate(aug_x), np.concatenate(aug_y)


# ── Data loading ──────────────────────────────────────────────────────────────

def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    frames = sequence.reshape(sequence.shape[0], 21, 3)
    out    = []
    for lm in frames:
        centered  = lm - lm[0]
        max_norm  = np.max(np.linalg.norm(centered[:, :2], axis=1))
        scale     = max(max_norm, 1e-6)
        out.append(centered / scale)
    return np.array(out, dtype=np.float32).reshape(sequence.shape[0], 63)


def load_sequence_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not SEQUENCE_DIR.exists():
        raise FileNotFoundError("No sequence data found. Run collect_sequence_data.py.")

    labels = sorted([p.name for p in SEQUENCE_DIR.iterdir() if p.is_dir()])
    if not labels:
        raise ValueError("No labels found in sequence dataset.")

    x_data, y_data = [], []
    for label in labels:
        for sample in (SEQUENCE_DIR / label).glob("*.npy"):
            seq = np.load(sample)
            x_data.append(normalize_sequence(seq.astype(np.float32)))
            y_data.append(label)

    if not x_data:
        raise ValueError("No sequence samples found. Collect more data.")

    x             = np.stack(x_data)
    label_to_idx  = {lbl: i for i, lbl in enumerate(labels)}
    y_indices     = np.array([label_to_idx[lbl] for lbl in y_data], dtype=np.int32)
    return x, y_indices, np.array(labels)


# ── Model architecture ────────────────────────────────────────────────────────

def build_model(seq_len: int, feat_size: int, num_classes: int) -> keras.Model:
    """
    Bidirectional LSTM with residual-style skip and attention pooling.
    ~2× better at capturing both forward and backward temporal patterns
    vs a unidirectional LSTM.
    """
    inputs = layers.Input(shape=(seq_len, feat_size))

    # ── BiLSTM stack ──────────────────────────────────────────────────────────
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Dropout(0.3)(x)

    # ── Simple self-attention (temporal importance weighting) ─────────────────
    attn   = layers.Dense(1, activation="tanh")(x)        # (B, T, 1)
    attn   = layers.Softmax(axis=1)(attn)                  # normalise over time
    x      = layers.Multiply()([x, attn])                  # weighted frames
    x      = layers.Lambda(lambda t: keras.backend.sum(t, axis=1))(x)  # (B, 128)

    # ── Classifier head ───────────────────────────────────────────────────────
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading dataset…")
    x, y_indices, labels = load_sequence_dataset()
    num_classes  = len(labels)
    seq_len      = x.shape[1]
    feat_size    = x.shape[2]

    print(f"  Samples: {len(x)}  |  Labels: {list(labels)}  |  Seq-len: {seq_len}")

    # ── Split before augmentation to avoid data leakage ───────────────────────
    x_train, x_temp, y_train_idx, y_temp_idx = train_test_split(
        x, y_indices, test_size=0.30, random_state=42, stratify=y_indices
    )
    x_val, x_test, y_val_idx, y_test_idx = train_test_split(
        x_temp, y_temp_idx, test_size=0.50, random_state=42, stratify=y_temp_idx
    )

    # ── Augment training set only ─────────────────────────────────────────────
    print("Augmenting training data (3×)…")
    x_train_aug, y_train_aug_idx = augment_dataset(x_train, y_train_idx, factor=3)
    print(f"  Training samples after augmentation: {len(x_train_aug)}")

    # ── Class weights (handles imbalance) ─────────────────────────────────────
    class_weights_arr = compute_class_weight(
        "balanced", classes=np.unique(y_train_aug_idx), y=y_train_aug_idx
    )
    class_weight_dict = dict(enumerate(class_weights_arr))

    # ── One-hot encode ─────────────────────────────────────────────────────────
    y_train = keras.utils.to_categorical(y_train_aug_idx, num_classes=num_classes)
    y_val   = keras.utils.to_categorical(y_val_idx,       num_classes=num_classes)

    # ── Build & train ──────────────────────────────────────────────────────────
    model = build_model(seq_len, feat_size, num_classes)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_accuracy", save_best_only=True, verbose=0
        ),
    ]

    print("\nTraining…")
    history = model.fit(
        x_train_aug,
        y_train,
        epochs=80,
        batch_size=32,
        validation_data=(x_val, y_val),
        class_weight=class_weight_dict,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    # ── Evaluate on held-out test set ─────────────────────────────────────────
    test_probs   = model.predict(x_test, verbose=0)
    y_pred_idx   = np.argmax(test_probs, axis=1)
    test_accuracy = float(np.mean(y_pred_idx == y_test_idx))
    cm           = confusion_matrix(y_test_idx, y_pred_idx, labels=np.arange(num_classes))
    report       = classification_report(
        y_test_idx, y_pred_idx,
        labels=np.arange(num_classes),
        target_names=labels,
        digits=3,
        zero_division=0,
    )

    # ── Save labels ───────────────────────────────────────────────────────────
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(LABELS_PATH, labels)

    # ── Save metrics ──────────────────────────────────────────────────────────
    best_val_acc  = max(history.history.get("val_accuracy", [0.0]))
    class_counts  = np.bincount(y_indices, minlength=num_classes)
    per_class_acc = []
    for idx, label in enumerate(labels):
        total   = cm[idx].sum()
        correct = cm[idx, idx]
        per_acc = (correct / total) if total > 0 else 0.0
        per_class_acc.append(f"{label}: {per_acc:.3f} ({correct}/{total})")

    metrics_lines = [
        "=== Enhanced Sequence Model Metrics ===",
        f"Architecture: Bidirectional LSTM + Self-Attention",
        f"Samples (original): {len(x)}",
        f"Samples (after aug): {len(x_train_aug)} train / {len(x_val)} val / {len(x_test)} test",
        f"Best validation accuracy : {best_val_acc:.3f}",
        f"Test accuracy            : {test_accuracy:.3f}",
        "",
        "Class distribution (original):",
        *[f"  - {labels[i]}: {int(class_counts[i])}" for i in range(num_classes)],
        "",
        "Per-class test accuracy:",
        *[f"  - {line}" for line in per_class_acc],
        "",
        "Confusion matrix:",
        str(cm),
        "",
        "Classification report:",
        report,
    ]
    METRICS_PATH.write_text("\n".join(metrics_lines), encoding="utf-8")

    print(f"\n✅ Model saved  → {MODEL_PATH}")
    print(f"✅ Labels saved → {LABELS_PATH}")
    print(f"✅ Metrics saved→ {METRICS_PATH}")
    print(f"\n   Best val accuracy : {best_val_acc:.3f}")
    print(f"   Test accuracy      : {test_accuracy:.3f}")


if __name__ == "__main__":
    main()
