"""
Workflow CI - Machine Learning Modelling
Nama    : Zayu Muhammad Ali Akbar
Dataset : Telco Customer Churn
"""

# ==========================================================
# Import Library
# ==========================================================

import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

# ==========================================================
# Membuat Folder Output
# ==========================================================

os.makedirs("outputs", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("MEMUAT DATASET")
print("=" * 60)

df = pd.read_csv("dataset_preprocessing.csv")

# ==========================================================
# Split Feature dan Target
# ==========================================================

X = df.drop("Churn", axis=1)
y = df["Churn"]

# ==========================================================
# Train Test Split
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Jumlah data train : {len(X_train)}")
print(f"Jumlah data test  : {len(X_test)}")

# ==========================================================
# MLflow
# ==========================================================

mlflow.set_experiment("Workflow CI")

mlflow.sklearn.autolog()

# ==========================================================
# Training
# ==========================================================

with mlflow.start_run():

    model = LogisticRegression(
        random_state=42,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy : {accuracy:.4f}")

    # ======================================================
    # Simpan Model
    # ======================================================

    mlflow.sklearn.save_model(
    sk_model=model,
    path="outputs/model"
)

    joblib.dump(model, "outputs/model.pkl")

    # ======================================================
    # Confusion Matrix
    # ======================================================

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    disp.plot()

    plt.tight_layout()

    plt.savefig("outputs/confusion_matrix.png")

    plt.close()

    # ======================================================
    # Log Artifact
    # ======================================================

    mlflow.log_artifact("outputs/model.pkl")

    mlflow.log_artifact("outputs/confusion_matrix.png")

print("\nTraining selesai.")
print("Model berhasil disimpan.")