# Sign Language Detector

Real-time sign language detection using MediaPipe hand landmarks and a sequence model.

## Features

- Live hand tracking with 21 landmarks (x, y, z)
- Sequence-based prediction with single-frame fallback
- Prediction smoothing and confidence threshold (`Unknown` below threshold)
- Streamlit localhost UI for webcam inference
- Data collection scripts for sequence training

## Project Files

- `app.py` - Core webcam pipeline and prediction logic
- `web_app.py` - Streamlit localhost interface
- `collect_sequence_data.py` - Capture labeled 30-frame sign sequences
- `train_sequence_model.py` - Train and evaluate LSTM sequence model
- `run_web.ps1` - One-command localhost launch script

## Setup

```powershell
cd "C:\Users\S.A COMPUTER\Sign-Cursor"
& "C:/Users/S.A COMPUTER/anaconda3/python.exe" -m pip install -r requirements.txt
```

## 1) Collect sequence data

```powershell
& "C:/Users/S.A COMPUTER/anaconda3/python.exe" collect_sequence_data.py
```

Controls in collector:

- `n` / `p` - switch label
- `c` - save current sequence
- `q` - quit

Tip: keep label counts balanced for better results.

## 2) Train model

```powershell
& "C:/Users/S.A COMPUTER/anaconda3/python.exe" train_sequence_model.py
```

Outputs:

- `models/sign_sequence_model.keras`
- `models/sequence_labels.npy`
- `models/sequence_metrics.txt` (class distribution, test accuracy, confusion matrix)

## 3) Run localhost web app

Option A:

```powershell
& "C:/Users/S.A COMPUTER/anaconda3/python.exe" -m streamlit run web_app.py
```

Option B (one command):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_web.ps1
```

Open:

- `http://localhost:8501`

## Quality checklist

- Balance samples per label
- Record with varying light/angles/background
- Retrain after adding new data
- Use `models/sequence_metrics.txt` to monitor weak classes
