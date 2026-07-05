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
    precision_score,
    recall_score,
    f1_score,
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

print(df.head())
print()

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
# MLflow Configuration
# ==========================================================

mlflow.set_experiment("Workflow-CI-Telco-Churn")

mlflow.sklearn.autolog()

# ==========================================================
# Training Model
# ==========================================================

with mlflow.start_run():

    print("\nMelatih model...\n")

    model = LogisticRegression(
        solver="liblinear",
        random_state=42,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # ======================================================
    # Evaluation
    # ======================================================

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("=" * 60)
    print("HASIL EVALUASI")
    print("=" * 60)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    # ======================================================
    # Simpan Metrics
    # ======================================================

    with open("outputs/metrics.txt", "w") as f:
        f.write("Evaluation Metrics\n")
        f.write("==================\n")
        f.write(f"Accuracy  : {accuracy:.4f}\n")
        f.write(f"Precision : {precision:.4f}\n")
        f.write(f"Recall    : {recall:.4f}\n")
        f.write(f"F1 Score  : {f1:.4f}\n")

    # ======================================================
    # Simpan Model MLflow
    # ======================================================

    mlflow.sklearn.save_model(
        sk_model=model,
        path="outputs/model"
    )

    # ======================================================
    # Simpan Model Joblib
    # ======================================================

    joblib.dump(
        model,
        "outputs/model.pkl"
    )

    # ======================================================
    # Confusion Matrix
    # ======================================================

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Churn", "Churn"]
    )

    disp.plot(cmap="Blues")

    plt.tight_layout()

    plt.savefig(
        "outputs/confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # ======================================================
    # Log Artifact
    # ======================================================

    mlflow.log_artifact("outputs/model.pkl")
    mlflow.log_artifact("outputs/confusion_matrix.png")
    mlflow.log_artifact("outputs/metrics.txt")

print("\n" + "=" * 60)
print("TRAINING SELESAI")
print("=" * 60)
print("Model berhasil disimpan.")
print("Folder output berhasil dibuat.")
print("=" * 60)