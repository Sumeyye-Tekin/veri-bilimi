import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
MODEL_KLASORU = os.path.join(PROJE_DIR, "03_modelleme", "egitilen_modeller")

# 1. Kaydedilen vektörleştirici ve veri setlerini yükle
tfidf = joblib.load(os.path.join(MODEL_KLASORU, "tfidf_vectorizer.joblib"))
X_train_vec, X_test_vec, y_train, y_test = joblib.load(
    os.path.join(MODEL_KLASORU, "vektor_veriler.joblib")
)
temel_nb = joblib.load(os.path.join(MODEL_KLASORU, "naive_bayes_temel.joblib"))

# 2. Temel Naive Bayes Confusion Matrix ve Detaylı Rapor
y_pred_temel = temel_nb.predict(X_test_vec)
print("=== TEMEL NAİVE BAYES SINIFLANDIRMA RAPORU ===")
print(
    classification_report(
        y_test, y_pred_temel, target_names=["Negatif (0)", "Pozitif (1)"]
    )
)

cm = confusion_matrix(y_test, y_pred_temel)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tahmin: Negatif", "Tahmin: Pozitif"],
    yticklabels=["Gerçek: Negatif", "Gerçek: Pozitif"],
)
plt.title("Temel Naive Bayes - Confusion Matrix")
plt.tight_layout()
cm_yol = os.path.join(BASE_DIR, "confusion_matrix.png")
plt.savefig(cm_yol, dpi=150)
plt.close()
print(f"Confusion Matrix kaydedildi -> {cm_yol}")

# 3. 5-Katlı Tabakalı Çapraz Doğrulama (StratifiedKFold CV)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {"alpha": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]}

grid = GridSearchCV(
    estimator=MultinomialNB(),
    param_grid=param_grid,
    scoring="f1_macro",
    cv=skf,
    n_jobs=-1,
)
grid.fit(X_train_vec, y_train)

print("\n=== HİPERPARAMETRE OPTİMİZASYONU (GRIDSEARCHCV - 5-KATLI CV) ===")
print(f"En İyi Parametreler : {grid.best_params_}")
print(f"En İyi CV Macro F1  : {grid.best_score_:.4f}")

# 4. Optimize edilmiş modeli test setinde değerlendir ve kaydet
en_iyi_model = grid.best_estimator_
y_pred_opt = en_iyi_model.predict(X_test_vec)
opt_macro_f1 = f1_score(y_test, y_pred_opt, average="macro")
opt_neg_f1 = f1_score(y_test, y_pred_opt, pos_label=0)

print("\n=== OPTİMİZE EDİLMİŞ MODEL TEST SONUÇLARI ===")
print(f"Test Macro F1         : {opt_macro_f1:.4f}")
print(f"Test Negatif Sınıf F1 : {opt_neg_f1:.4f}")

final_model_yol = os.path.join(MODEL_KLASORU, "en_iyi_duygu_modeli.joblib")
joblib.dump(en_iyi_model, final_model_yol)
print(f"\nFinal model kaydedildi -> {final_model_yol}")