# posture-monitor-cnn-gru

A real-time posture classification system using a hybrid CNN-GRU deep learning model and Mediapipe pose estimation. Classifies posture into **Good**, **Bad**, and **Leaning** from live webcam input, with MLflow experiment tracking and a Streamlit dashboard.

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | **94%** |
| Macro F1 Score | **92%** |
| Weighted F1 Score | **94%** |

Per-class breakdown:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Good Posture | 0.84 | 0.94 | 0.89 |
| Bad Posture | 0.94 | 0.83 | 0.88 |
| Leaning | 1.00 | 1.00 | 1.00 |

---

## Architecture

```
Webcam Input
    ↓
Mediapipe Pose Estimation → 33 landmarks × (x, y, z) = 99 features per frame
    ↓
Sliding Window → 30-frame sequences
    ↓
CNN-GRU Model:
  Conv1D(64 filters, kernel=3) → MaxPooling1D
  → GRU(128 units)
  → Dropout(0.3)
  → Dense(64, ReLU)
  → Dense(3, Softmax)
    ↓
Posture Classification + Audio Alert
    ↓
Streamlit Dashboard (live video + prediction overlay)
```

---

## Features

- **Hybrid CNN-GRU** — 1D convolution extracts spatial patterns across landmarks, GRU captures temporal dynamics across the 30-frame window
- **Mediapipe integration** — extracts 33 pose landmarks (99 features) per frame without any custom dataset annotation
- **Real-time inference** — live webcam feed classified frame-by-frame with prediction overlay
- **Audio feedback** — plays an alert sound when bad posture is detected
- **MLflow experiment tracking** — logs accuracy, loss, hyperparameters, and model artifacts per training run
- **Dockerized** — full environment containerized with Docker Compose for reproducibility

---

## Project Structure

```
posture-monitor-cnn-gru/
├── app/
│   ├── streamlit_app.py        # Live webcam dashboard
│   └── Fix_posture.mp3         # Audio alert for bad posture
├── scripts/
│   ├── model_cnn_gru.py        # CNN-GRU architecture definition
│   ├── train_model.py          # Training loop with MLflow logging
│   ├── prepare_data.py         # Data preparation from Mediapipe landmarks
│   ├── evaluation.py           # Evaluation metrics and confusion matrix
│   ├── live_inference.py       # Real-time inference pipeline
│   ├── utils.py                # Shared utilities
│   └── classification_report.txt  # Test set results
├── Dockerfile
├── docker-compose.yaml
└── requirements.txt
```

---

## Quick Start

### Option 1: Docker (recommended)

```bash
git clone https://github.com/abdelqasim/posture-monitor-cnn-gru.git
cd posture-monitor-cnn-gru
docker compose up
```

### Option 2: Local

```bash
pip install -r requirements.txt
```

**Prepare data** (requires a webcam or video files):
```bash
python scripts/prepare_data.py
```

**Train the model:**
```bash
python scripts/train_model.py
```

**Launch the live dashboard:**
```bash
streamlit run app/streamlit_app.py
```

**View MLflow runs:**
```bash
mlflow ui
# Open http://localhost:5000
```

---

## Model Details

| Parameter | Value |
|---|---|
| Input shape | (30, 99) — 30 frames × 99 landmark features |
| Conv1D filters | 64 |
| GRU units | 128 |
| Dropout | 0.3 |
| Dense hidden | 64 (ReLU) |
| Output | 3 classes (Softmax) |
| Optimizer | Adam (lr=0.001) |
| Loss | Categorical Crossentropy |
| Epochs | 55 |
| Batch size | 32 |

---

## Tech Stack

Python · TensorFlow / Keras · Mediapipe · OpenCV · MLflow · Streamlit · Docker Compose

---

## License

MIT — see [LICENSE](LICENSE) for details.
