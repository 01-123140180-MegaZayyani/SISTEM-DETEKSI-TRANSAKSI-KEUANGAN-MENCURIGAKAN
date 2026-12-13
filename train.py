import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)


# =====================================================
# 1. KONFIGURASI
# =====================================================

DATA_PATH = "data/Fraud Detection Dataset.csv"

MODEL_DIR = "model"
RESULT_DIR = "results"

TARGET = "Fraudulent"

RANDOM_STATE = 42
TEST_SIZE = 0.20

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# =====================================================
# 2. MEMBACA DATASET
# =====================================================

print("=" * 55)
print("        SAFEPAY - FRAUD DETECTION TRAINING")
print("=" * 55)

print("\n[1] Membaca dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Jumlah data awal : {len(df)}")
print(f"Jumlah kolom     : {len(df.columns)}")


# =====================================================
# 3. VALIDASI DATASET
# =====================================================

print("\n[2] Memvalidasi dataset...")

required_columns = [
    "Transaction_ID",
    "User_ID",
    "Transaction_Amount",
    "Transaction_Type",
    "Time_of_Transaction",
    "Device_Used",
    "Location",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H",
    "Payment_Method",
    "Fraudulent"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom berikut tidak ditemukan: {missing_columns}"
    )

# Menghapus data tanpa label
df = df.dropna(subset=[TARGET]).copy()

# Memastikan target berbentuk angka
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET])

# Memastikan label hanya 0 dan 1
if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Label Fraudulent harus berisi 0 dan 1.")

df[TARGET] = df[TARGET].astype(int)

print("Validasi dataset berhasil.")
print(f"Jumlah data valid: {len(df)}")


# =====================================================
# 4. PEMISAHAN FITUR DAN TARGET
# =====================================================

print("\n[3] Memisahkan fitur dan target...")

# ID tidak digunakan sebagai fitur prediksi
drop_columns = [
    "Transaction_ID",
    "User_ID",
    TARGET
]

X = df.drop(columns=drop_columns)
y = df[TARGET]

# Fitur numerik
numeric_features = [
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H"
]

# Fitur kategorikal
categorical_features = [
    "Transaction_Type",
    "Device_Used",
    "Location",
    "Payment_Method"
]

print("Fitur numerik     :", numeric_features)
print("Fitur kategorikal :", categorical_features)

print("\nDistribusi kelas:")
print(y.value_counts())


# =====================================================
# 5. PEMBAGIAN DATA TRAINING DAN TESTING
# =====================================================

print("\n[4] Membagi dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Data training : {len(X_train)}")
print(f"Data testing  : {len(X_test)}")


# =====================================================
# 6. PREPROCESSING DATA
# =====================================================

print("\n[5] Menyiapkan preprocessing...")

# Preprocessing numerik:
# Missing values diisi menggunakan median
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Preprocessing kategorikal:
# Missing values diisi menggunakan modus
# Kategori diubah menjadi One-Hot Encoding
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Menggabungkan preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# =====================================================
# 7. MENANGANI CLASS IMBALANCE
# =====================================================

print("\n[6] Menghitung class imbalance...")

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print(f"Jumlah kelas normal : {negative_count}")
print(f"Jumlah kelas fraud  : {positive_count}")
print(f"Scale Pos Weight    : {scale_pos_weight:.4f}")


# =====================================================
# 8. MEMBANGUN MODEL XGBOOST
# =====================================================

print("\n[7] Membangun model XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    tree_method="hist"
)

# Menggabungkan preprocessing dan model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", xgb_model)
])


# =====================================================
# 9. TRAINING MODEL
# =====================================================

print("\n[8] Memulai training model...")

pipeline.fit(X_train, y_train)

print("Training selesai!")


# =====================================================
# 10. PREDIKSI DATA TESTING
# =====================================================

print("\n[9] Melakukan prediksi...")

y_pred = pipeline.predict(X_test)

y_proba = pipeline.predict_proba(X_test)[:, 1]


# =====================================================
# 11. EVALUASI MODEL
# =====================================================

print("\n[10] Evaluasi performa model...")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, zero_division=0
)
recall = recall_score(
    y_test, y_pred, zero_division=0
)
f1 = f1_score(
    y_test, y_pred, zero_division=0
)
roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print("\n========== HASIL EVALUASI ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")
print(f"PR-AUC    : {pr_auc:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Fraud"],
    zero_division=0
))


# =====================================================
# 12. CONFUSION MATRIX
# =====================================================

print("\n[11] Membuat confusion matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Fraud"],
    yticklabels=["Normal", "Fraud"]
)

plt.title("SafePay - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/confusion_matrix.png",
    dpi=300
)

plt.close()


# =====================================================
# 13. FEATURE IMPORTANCE
# =====================================================

print("\n[12] Menghitung feature importance...")

trained_preprocessor = pipeline.named_steps["preprocessor"]
trained_model = pipeline.named_steps["classifier"]

feature_names = trained_preprocessor.get_feature_names_out()

importance = trained_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    f"{RESULT_DIR}/feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df.head(15),
    x="Importance",
    y="Feature"
)

plt.title("SafePay - Top 15 Feature Importance")
plt.tight_layout()

plt.savefig(
    f"{RESULT_DIR}/feature_importance.png",
    dpi=300
)

plt.close()


# =====================================================
# 14. MENYIMPAN MODEL
# =====================================================

print("\n[13] Menyimpan model...")

joblib.dump(
    pipeline,
    f"{MODEL_DIR}/fraud_xgboost_pipeline.joblib"
)

# Menyimpan informasi fitur
feature_info = {
    "features": X.columns.tolist(),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": TARGET
}

with open(
    f"{MODEL_DIR}/feature_columns.json",
    "w"
) as file:
    json.dump(feature_info, file, indent=4)


# =====================================================
# 15. MENYIMPAN HASIL EVALUASI
# =====================================================

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "scale_pos_weight": float(scale_pos_weight),
    "training_samples": int(len(X_train)),
    "testing_samples": int(len(X_test))
}

with open(
    f"{RESULT_DIR}/evaluation_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)


# =====================================================
# 16. SELESAI
# =====================================================

print("\n" + "=" * 55)
print("             TRAINING BERHASIL!")
print("=" * 55)

print("\nFile yang dihasilkan:")

print("1. model/fraud_xgboost_pipeline.joblib")
print("2. model/feature_columns.json")
print("3. results/confusion_matrix.png")
print("4. results/feature_importance.png")
print("5. results/feature_importance.csv")
print("6. results/evaluation_metrics.json")

print("\nSafePay siap diintegrasikan dengan Flask.")
print("=" * 55)
