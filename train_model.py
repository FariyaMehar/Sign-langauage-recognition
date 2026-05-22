from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


DATA_PATH = Path(__file__).parent / "data" / "landmarks.csv"
MODEL_PATH = Path(__file__).parent / "models" / "sign_classifier.joblib"


def load_csv_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError("No dataset found. Run collect_data.py first.")
    raw = np.genfromtxt(path, delimiter=",", dtype=str, skip_header=1)
    if raw.size == 0:
        raise ValueError("Dataset is empty. Collect more samples first.")
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    y = raw[:, 0]
    x = raw[:, 1:].astype(np.float32)
    return x, y


def main() -> None:
    x, y = load_csv_data(DATA_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Validation accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
