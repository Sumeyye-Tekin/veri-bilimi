"""Leakage-safe Naive Bayes tuning and held-out evaluation for project #25."""

import os
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
VERI_YOLU = os.path.join(PROJE_DIR, "01_veri_hazirlama", "veri_temiz.csv")
MODEL_KLASORU = os.path.join(PROJE_DIR, "03_modelleme", "egitilen_modeller")
os.makedirs(MODEL_KLASORU, exist_ok=True)

# Test verisi model seçimine ve TF-IDF sözlüğüne hiçbir şekilde katılmaz.
df = pd.read_csv(VERI_YOLU)
df = df.dropna(subset=["yorum_temiz", "duygu"]).copy()
df["yorum_temiz"] = df["yorum_temiz"].astype(str).str.strip()
df = df[df["yorum_temiz"].str.len() > 0].copy()
X = df["yorum_temiz"]
y = df["duygu"].astype(int)
X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Önceki eğitim akışıyla aynı şekilde yalnızca eğitim bölümünü dengele.
train_df = pd.DataFrame({"yorum": X_train_raw, "duygu": y_train_raw})
neg = train_df[train_df["duygu"] == 0]
poz = train_df[train_df["duygu"] == 1].sample(n=len(neg), random_state=42)
train_balanced = pd.concat([neg, poz]).sample(frac=1, random_state=42)
X_train = train_balanced["yorum"]
y_train = train_balanced["duygu"]

# Vektörleştirici her CV katında sadece o katın eğitim metinlerine fit edilir.
pipeline = Pipeline(
    [
        (
            "tfidf",
            TfidfVectorizer(max_features=10000, ngram_range=(1, 2), dtype=np.float32),
        ),
        ("model", MultinomialNB()),
    ]
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    estimator=pipeline,
    param_grid={"model__alpha": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]},
    scoring="f1_macro",
    cv=cv,
    n_jobs=1,
    refit=True,
    return_train_score=True,
)
grid.fit(X_train, y_train)

best_pipeline = grid.best_estimator_
y_pred = best_pipeline.predict(X_test_raw)
print("En iyi parametre:", grid.best_params_)
print(f"En iyi 5-katlı CV macro F1: {grid.best_score_:.4f}")
print("\nTest kümesi sınıflandırma raporu:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Negatif", "Pozitif"],
        zero_division=0,
    )
)
print(
    "Test metrikleri | "
    f"Accuracy={accuracy_score(y_test, y_pred):.4f}, "
    f"Macro Precision={precision_score(y_test, y_pred, average='macro', zero_division=0):.4f}, "
    f"Macro Recall={recall_score(y_test, y_pred, average='macro', zero_division=0):.4f}, "
    f"Macro F1={f1_score(y_test, y_pred, average='macro', zero_division=0):.4f}"
)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tahmin: Negatif", "Tahmin: Pozitif"],
    yticklabels=["Gerçek: Negatif", "Gerçek: Pozitif"],
)
plt.title("Naive Bayes — Confusion Matrix (Test Kümesi)")
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

test_metrikleri = {
    "test_yorum_sayisi": int(len(y_test)),
    "best_alpha": float(grid.best_params_["model__alpha"]),
    "cv_macro_f1": float(grid.best_score_),
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
    "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
    "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    "confusion_matrix": cm.tolist(),
    "confusion_labels": ["Negatif", "Pozitif"],
}
with open(os.path.join(BASE_DIR, "model_test_metrikleri.json"), "w", encoding="utf-8") as f:
    json.dump(test_metrikleri, f, ensure_ascii=False, indent=2)

# API'nin mevcut iki-artifact sözleşmesini koru: ayrı vectorizer ve classifier.
tfidf = best_pipeline.named_steps["tfidf"]
best_model = best_pipeline.named_steps["model"]
joblib.dump(tfidf, os.path.join(MODEL_KLASORU, "tfidf_vectorizer.joblib"))
joblib.dump(best_model, os.path.join(MODEL_KLASORU, "en_iyi_duygu_modeli.joblib"))

cv_sonuclari = pd.DataFrame(
    {
        "param_alpha": grid.cv_results_["param_model__alpha"],
        "mean_test_score": grid.cv_results_["mean_test_score"],
        "std_test_score": grid.cv_results_["std_test_score"],
        "mean_train_score": grid.cv_results_["mean_train_score"],
        "rank_test_score": grid.cv_results_["rank_test_score"],
    }
).sort_values("rank_test_score")
cv_sonuclari.to_csv(
    os.path.join(BASE_DIR, "gridsearch_cv_sonuclari.csv"),
    index=False,
    encoding="utf-8-sig",
)
