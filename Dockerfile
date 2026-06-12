FROM python:3.9-slim

RUN apt-get update && apt-get install -y libglib2.0-0 libsm6 libxext6 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy MLflow model artifacts
COPY mlruns/ /app/mlruns/

RUN pip install --upgrade pip && \
    pip install mlflow[extras] tensorflow opencv-python mediapipe

EXPOSE 5000

CMD ["mlflow", "models", "serve", "-m", "mlruns/0/<run_id>/artifacts/model", "-p", "5001", "--no-conda"]