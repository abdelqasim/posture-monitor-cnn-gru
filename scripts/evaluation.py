import os
import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import mlflow
import mlflow.keras
from keras.api.utils import to_categorical
from keras.api.models import load_model
from mlflow.tracking import MlflowClient

# === Hyperparameters ===
NUM_CLASSES = 4
SEQUENCE_LENGTH = 30
NUM_FEATURES = 99

# === MLflow Setup ===
mlflow.set_tracking_uri("http://127.0.0.1:5000")
EXPERIMENT_NAME = "Posture_CNN_GRU"
mlflow.set_experiment(EXPERIMENT_NAME)


# === Load Data ===
def load_data(data_dir='/Users/abood/PycharmProjects/DeepLearning-PostureMonitoring/data'):
    X = np.load(os.path.join(data_dir, 'X.npy'))
    y = np.load(os.path.join(data_dir, 'y.npy'))
    y = to_categorical(y, num_classes=NUM_CLASSES)
    return X, y


# === Find Run ID and Name by Model Filename ===
def find_run_id_by_model_filename(filename, experiment_name=EXPERIMENT_NAME):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs([experiment.experiment_id])
    for run in runs:
        artifacts = client.list_artifacts(run.info.run_id)
        for artifact in artifacts:
            if filename in artifact.path:
                run_name = run.data.tags.get("mlflow.runName", "Unnamed Run")
                return run.info.run_id, run_name
    raise ValueError(f"No run found with model file '{filename}'.")


# === Evaluate Model and Log to MLflow ===
def evaluate_model(model_filename, data_dir='/Users/abood/PycharmProjects/DeepLearning-PostureMonitoring/data'):
    model_path = os.path.join("//scripts/models", model_filename)
    run_id, run_name = find_run_id_by_model_filename(model_filename)

    print(f"[INFO] Found run ID : {run_id}")
    print(f"[INFO] Run name     : {run_name}")
    print(f"[INFO] Model file   : {model_filename}")


    X, y = load_data(data_dir)
    X = X.reshape((X.shape[0], SEQUENCE_LENGTH, NUM_FEATURES))

    # Load and evaluate model
    model = load_model(model_path)
    val_loss, val_accuracy = model.evaluate(X, y, verbose=0)
    y_pred_probs = model.predict(X)
    y_preds = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y, axis=1)

    f1 = f1_score(y_true, y_preds, average='weighted')
    report = classification_report(y_true, y_preds, output_dict=False)
    cm = confusion_matrix(y_true, y_preds)

    # === Log metrics and artifacts to the same run ===
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("val_loss", val_loss)
        mlflow.log_metric("val_accuracy", val_accuracy)
        mlflow.log_metric("val_f1_score", f1)

        # Save classification report
        report_path = "classification_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path)

        # Save confusion matrix
        cm_path = "../data/confusion_matrix.npy"
        np.save(cm_path, cm)
        mlflow.log_artifact(cm_path)

        print(f"[INFO] Evaluation complete and logged to run ID: {run_id}")
        print(f"📊 View it at: http://127.0.0.1:5000/#/experiments/{EXPERIMENT_NAME}")


if __name__ == "__main__":

    evaluate_model("cnn_gru_6.h5")