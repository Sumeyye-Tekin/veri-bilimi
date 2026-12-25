import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# Klasör ve dosya yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
TEMIZ_VERI_YOLU = os.path.join(PROJE_DIR, "01_veri_hazirlama", "veri_temiz.csv")
CIKTI_KLASORU = os.path.join(BASE_DIR, "egitilen_modeller")
os.makedirs(CIKTI_KLASORU, exist_ok=True)

# 1. Temiz veriyi yükle ve boş/tip hatalarını ayıkla
df = pd.read_csv(TEMIZ_VERI_YOLU)
df = df.dropna(subset=["yorum_temiz", "duygu"]).copy()
df["yorum_temiz"] = df["yorum_temiz"].astype(str).str.strip()
df = df[df["yorum_temiz"].str.len() > 0].copy()

X = df["yorum_temiz"]
y = df["duygu"].astype(int)

# 2. Veri Sızıntısı Önlemi: Önce Stratified Train / Test Ayrımı
X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Ham Eğitim Seti: {len(X_train_raw):,} | Test Seti: {len(X_test_raw):,}")

# 3. Sınıf Dengesizliği Giderme (Eğitim setinde dengeli alt örnekleme)
# Not: Test setine dokunulmaz; gerçek dünya dağılımı korunur.
train_df = pd.DataFrame({"yorum": X_train_raw, "duygu": y_train_raw})
neg_train = train_df[train_df["duygu"] == 0]
poz_train = train_df[train_df["duygu"] == 1].sample(
    n=len(neg_train), random_state=42
)

train_dengeli = pd.concat([poz_train, neg_train]).sample(
    frac=1, random_state=42
)
X_train = train_dengeli["yorum"]
y_train = train_dengeli["duygu"]
print(
    f"Dengeli Eğitim Seti: {len(X_train):,} "
    f"(Pozitif: {(y_train == 1).sum():,}, Negatif: {(y_train == 0).sum():,})"
)

# 4. TF-IDF Vektörleştirme (Yalnızca eğitim setine fit uygulanır -> Sızıntı Yok)
tfidf = TfidfVectorizer(
    max_features=10000, ngram_range=(1, 2), dtype=np.float32
)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test_raw)
print(f"TF-IDF Özellik Boyutu: {X_train_vec.shape[1]:,}\n")

# Vektörleştiriciyi ve veri setlerini 4. aşamada kullanmak üzere kaydet
joblib.dump(tfidf, os.path.join(CIKTI_KLASORU, "tfidf_vectorizer.joblib"))

# 5. Üç Farklı Algoritmanın Tanımlanması ve Eğitimi
modeller = {
    "Naive Bayes": MultinomialNB(),
    # Tek is parcacigi Windows ortamlarinda joblib havuzu izin hatalarini onler.
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="cosine", n_jobs=1),
    "Karar Agaci": DecisionTreeClassifier(max_depth=25, random_state=42),
}

sonuclar = []

for isim, model in modeller.items():
  print(f"--- {isim} eğitiliyor/değerlendiriliyor... ---")
  basla = time.time()
  model.fit(X_train_vec, y_train)
  egitim_suresi = time.time() - basla

  tahmin_basla = time.time()
  y_pred = model.predict(X_test_vec)
  tahmin_suresi = time.time() - tahmin_basla

  acc = accuracy_score(y_test, y_pred)
  prec = precision_score(
      y_test, y_pred, average="macro", zero_division=0
  )
  rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
  f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
  f1_neg = f1_score(y_test, y_pred, pos_label=0, zero_division=0)

  sonuclar.append({
      "Model": isim,
      "Accuracy": round(acc, 4),
      "Macro Precision": round(prec, 4),
      "Macro Recall": round(rec, 4),
      "Macro F1": round(f1_macro, 4),
      "Negatif Sinif F1": round(f1_neg, 4),
      "Egitim Suresi (sn)": round(egitim_suresi, 2),
      "Tahmin Suresi (sn)": round(tahmin_suresi, 2),
  })

  dosya_adi = isim.lower().replace(" ", "_") + "_temel.joblib"
  joblib.dump(model, os.path.join(CIKTI_KLASORU, dosya_adi))

sonuc_df = pd.DataFrame(sonuclar)
print("\n" + "=" * 85)
print("ADIM 3 - TEMEL MODEL KARŞILAŞTIRMA TABLOSU (TEST SETİ)")
print("=" * 85)
print(sonuc_df.to_string(index=False))

sonuc_df.to_csv(
    os.path.join(BASE_DIR, "temel_model_sonuclari.csv"),
    index=False,
    encoding="utf-8-sig",
)
