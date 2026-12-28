# Parkinsons Disease Detection using Facial Expression Analysis (CNN + BiLSTM)

A FastAPI-based preliminary screening prototype for whole-face video analysis using a **ResNet18 + Bidirectional LSTM** pipeline, paired with a single-file HTML/CSS/JS frontend and CLI evaluation tools.

> **Disclaimer:** This project is an academic/technical screening prototype and is **not** a medical device. It does not diagnose Parkinson's disease or replace evaluation by a qualified clinician.

## Features

- **Whole-face video preprocessing:** Uniform frame sampling (`load_sampled_frames`) with OpenCV Haar Cascade face cropping, padding, previous-box memory, and center-crop fallback (`crop_face_sequence`).
- **Spatio-temporal deep learning:** Per-frame `ResNet18` feature extraction paired with a `Bidirectional LSTM` and mean/max temporal pooling (`CNNLSTMClassifier`).
- **Web interface & REST API:** FastAPI backend (`app.py`) serving `templates/index.html` and exposing `/api/predict` for video uploads (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`).
- **Evaluation & sanity checks:** CLI training/prediction/smoke modes, optional test-time horizontal-flip averaging (`use_tta`), label-inversion checks, and confusion matrix generation (`eval_confusion_matrix.py`).

## Repository Structure

```text
.
├── app.py                      # FastAPI app serving templates/index.html and /api/predict
├── pd_cnn_lstm_pipeline.py     # Dataset, face cropping, ResNet18+BiLSTM model, train/predict/smoke CLI
├── eval_confusion_matrix.py    # Metrics, classification report, and confusion_matrix.png generator
├── con_mat.py                  # Additional confusion matrix helper script
├── pd_cnn_lstm_best.pt         # Trained PyTorch checkpoint (if tracked/released)
├── templates/
│   └── index.html              # Single-file frontend UI
└── dataset/
    ├── train/
    │   ├── healthy/
    │   └── parkinsons/
    └── val/
        ├── healthy/
        └── parkinsons/
