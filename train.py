import pandas as pd
import numpy as np
import joblib
import os
import json
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

print("=== MEMULAI PROSES TRAINING MODEL (MLOps & Academic Standard) ===\n")

# 1. PERSIAPAN DIREKTORI
if not os.path.exists('models'):
    os.makedirs('models')

data_path = 'data/Mental_Health_Synthetic_Complaints.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Berkas '{data_path}' tidak ditemukan!")

df = pd.read_csv(data_path)
df = df.dropna(subset=['Patient_Complaint', 'Urgency_Label'])

X = df['Patient_Complaint']
y = df['Urgency_Label']

print(f"Total Data Dimuat: {len(df)} sampel")
print("Catatan Akademik: Saat ini menggunakan data sintetis. Untuk iterasi riset selanjutnya, "
      "sangat disarankan menggabungkannya dengan dataset nyata dari Kaggle/HuggingFace.\n")

# 2. STRATIFIED TRAIN-TEST SPLIT (Hold-out untuk evaluasi akhir)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. MEMBANGUN PIPELINE DASAR
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(lowercase=True)),
    ('clf', LogisticRegression(class_weight='balanced', random_state=42))
])

# 4. HYPERPARAMETER TUNING & STRATIFIED K-FOLD CROSS VALIDATION
print("Memulai Hyperparameter Tuning dengan Grid Search dan 5-Fold Cross Validation...")
print("Mencari kombinasi parameter terbaik. Mohon tunggu...\n")

# Definisi ruang pencarian parameter (Grid)
param_grid = {
    'tfidf__max_features': [3000, 5000, None],
    'tfidf__ngram_range': [(1, 1), (1, 2)], # Mencoba kata tunggal vs kombinasi 2 kata
    'clf__C': [0.1, 1.0, 10.0],             # Kekuatan regularisasi Logistic Regression
    'clf__max_iter': [1000]
}

# Menggunakan StratifiedKFold untuk memastikan proporsi kelas seimbang di setiap lipatan (fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grid Search untuk mencari model dengan Macro F1-Score tertinggi
grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=cv, 
    scoring='f1_macro', 
    n_jobs=-1, # Gunakan semua core CPU agar cepat
    verbose=1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
best_params = grid_search.best_params_
cv_best_score = grid_search.best_score_

print(f"\n[HASIL TUNING] Cross-Validation F1-Macro Score Terbaik: {cv_best_score:.4f}")
print(f"[HASIL TUNING] Parameter Terbaik: {best_params}\n")

# 5. EVALUASI KOMPREHENSIF PADA DATA TESTING (Unseen Data)
print("Melakukan Evaluasi Akhir pada Data Testing...")
y_pred = best_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
report_dict = classification_report(y_test, y_pred, output_dict=True)

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred))

# 6. MENYIMPAN ARTEFAK MODEL & METADATA EVALUASI (JSON)
output_model_path = 'models/urgency_classifier_pipeline.pkl'
output_meta_path = 'models/model_metadata.json'

joblib.dump(best_model, output_model_path)

# Menyusun Metadata untuk dokumentasi dan integrasi ke Streamlit
metadata = {
    "training_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dataset_info": {
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "data_source": "Synthetic (LLM Augmented) - Butuh integrasi data nyata ke depannya."
    },
    "best_parameters": best_params,
    "evaluation_metrics": {
        "accuracy": round(acc, 4),
        "macro_precision": round(precision, 4),
        "macro_recall": round(recall, 4),
        "macro_f1_score": round(f1, 4),
        "cv_best_f1_score": round(cv_best_score, 4)
    },
    "classification_report": report_dict
}

# Simpan sebagai JSON
with open(output_meta_path, 'w') as f:
    json.dump(metadata, f, indent=4)

print(f"[SUKSES] Model tersimpan di: '{output_model_path}'")
print(f"[SUKSES] Metadata & Hasil Evaluasi tersimpan di: '{output_meta_path}'")