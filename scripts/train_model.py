from datetime import datetime
import os
import numpy as np
from sklearn.model_selection import train_test_split
from keras.api.utils import to_categorical
import tensorflow as tf
import mlflow
import mlflow.keras
from mlflow.models.signature import infer_signature
from scripts.model_cnn_gru import build_cnn_gru_model
import pandas as pd

# === MLflow Setup ===
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Posture_CNN_GRU")

# === Hyperparameters ===
SEQUENCE_LENGTH = 30
NUM_FEATURES = 99
NUM_CLASSES = 4
GRU_UNITS = 128
DROPOUT_RATE = 0.24
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 55

# === Load Data ===
def load_data(data_dir='/Users/abood/PycharmProjects/DeepLearning-PostureMonitoring/data'):
    X = np.load(os.path.join(data_dir, 'X.npy'))
    y = np.load(os.path.join(data_dir, 'y.npy'))
    y = to_categorical(y, num_classes=NUM_CLASSES)
    return X, y

if __name__ == "__main__":
    X, y = load_data()
    X = X.reshape((X.shape[0], SEQUENCE_LENGTH, NUM_FEATURES))
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    with mlflow.start_run():
        mlflow.log_param("gru_units", GRU_UNITS)
        mlflow.log_param("dropout_rate", DROPOUT_RATE)
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("epochs", EPOCHS)

        model = build_cnn_gru_model(sequence_length=SEQUENCE_LENGTH,
                                    num_features=NUM_FEATURES,
                                    num_classes=NUM_CLASSES)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                      loss="categorical_crossentropy",
                      metrics=["accuracy"])

        history = model.fit(X_train, y_train,
                            validation_data=(X_val, y_val),
                            epochs=EPOCHS,
                            batch_size=BATCH_SIZE,
                            verbose=1)

        val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
        mlflow.log_metric("val_loss", val_loss)
        mlflow.log_metric("val_accuracy", val_acc)

        try:
            input_example = X_val[0:1]  # shape: (1, 30, 99)


            signature = infer_signature(X_val, model.predict(X_val[:5]))


            mlflow.keras.log_model(
                model,
                artifact_path="model",
                signature=signature
            )
            

            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            local_path = os.path.join(os.getcwd(), "models", f"cnn_gru_6.h5")
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            model.save(local_path)
            mlflow.log_artifact(local_path)

            run = mlflow.active_run()
            print(f"[INFO] Training complete. Model saved locally to: {local_path}")
            print(f"📊 View run at: http://127.0.0.1:5000/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")
        
        except Exception as e:
            print(f"[ERROR] Failed to log model: {str(e)}")