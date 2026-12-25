import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Klasör ve dosya yolları
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
TEMIZ_VERI_YOLU = os.path.join(
    PROJE_DIR, "01_veri_hazirlama", "veri_temiz.csv"
)
GRAFIK_KLASORU = os.path.join(BASE_DIR, "grafikler")
os.makedirs(GRAFIK_KLASORU, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

# 1. Temiz veriyi yükle
df = pd.read_csv(TEMIZ_VERI_YOLU)
print(f"Temiz veri yüklendi. Satır sayısı: {len(df):,}")

sayisal_sutunlar = [
    "karakter_uzunlugu_ham",
    "kelime_sayisi_temiz",
    "unlem_sayisi",
    "soru_isareti_sayisi",
    "duygu",
]

print("\n=== GENEL SAYISAL İSTATİSTİKLER ===")
print(
    df[["karakter_uzunlugu_ham", "kelime_sayisi_temiz", "unlem_sayisi", "soru_isareti_sayisi"]]
    .describe()
    .round(2)
)

print("\n=== DUYGU SINIFLARINA GÖRE MEDYAN VE ORTALAMALAR ===")
print(
    df.groupby("duygu_etiket")[["karakter_uzunlugu_ham", "kelime_sayisi_temiz"]]
    .agg(["count", "mean", "median", "std"])
    .round(2)
)

# 2. Grafik 1: Duygu Sınıfı Dağılımı (Bar) & Kelime Sayısı Dağılımı (Histogram)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sinif_sayilari = df["duygu_etiket"].value_counts().reindex(["Pozitif", "Negatif"]).dropna()
axes[0].bar(
    sinif_sayilari.index,
    sinif_sayilari.values,
    color=["#2ecc71", "#e74c3c"][: len(sinif_sayilari)],
)
axes[0].set_title("Duygu Sınıfı Dağılımı (Adet)")
axes[0].set_xlabel("Duygu Sınıfı")
axes[0].set_ylabel("Yorum Sayısı")
for i, v in enumerate(sinif_sayilari.values):
    axes[0].text(i, int(v) + 2000, f"{int(v):,}", ha="center", fontweight="bold")

kelime_siniri = df["kelime_sayisi_temiz"].quantile(0.99)
filt_df = df[df["kelime_sayisi_temiz"] <= kelime_siniri]
axes[1].hist(
    filt_df[filt_df["duygu_etiket"] == "Pozitif"]["kelime_sayisi_temiz"],
    bins=30,
    alpha=0.65,
    label="Pozitif",
    color="#2ecc71",
)
axes[1].hist(
    filt_df[filt_df["duygu_etiket"] == "Negatif"]["kelime_sayisi_temiz"],
    bins=30,
    alpha=0.65,
    label="Negatif",
    color="#e74c3c",
)
axes[1].set_title("Temizlenmiş Kelime Sayısı Dağılımı (Histogram)")
axes[1].set_xlabel("Kelime Sayısı")
axes[1].set_ylabel("Frekans")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    os.path.join(GRAFIK_KLASORU, "01_sinif_ve_kelime_histogram.png"), dpi=150
)
plt.close()

# 3. Grafik 2: Duygu Sınıfına Göre Karakter Uzunluğu (Boxplot)
plt.figure(figsize=(8, 5))
kar_siniri = df["karakter_uzunlugu_ham"].quantile(0.98)
sns.boxplot(
    data=df[df["karakter_uzunlugu_ham"] <= kar_siniri],
    x="duygu_etiket",
    y="karakter_uzunlugu_ham",
    order=["Pozitif", "Negatif"],
    hue="duygu_etiket",
    legend=False,
    palette={"Pozitif": "#2ecc71", "Negatif": "#e74c3c"},
)
plt.title(
    "Duygu Sınıfına Göre Karakter Uzunluğu Dağılımı (Boxplot - 98. Persentil)"
)
plt.xlabel("Duygu Sınıfı")
plt.ylabel("Karakter Uzunluğu")
plt.tight_layout()
plt.savefig(
    os.path.join(GRAFIK_KLASORU, "02_duygu_karakter_boxplot.png"), dpi=150
)
plt.close()

# 4. Grafik 3: Korelasyon Isı Haritası (Heatmap)
plt.figure(figsize=(8, 6))
korelasyon_matrisi = df[sayisal_sutunlar].corr()
sns.heatmap(
    korelasyon_matrisi,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
)
plt.title("Sayısal Özellikler Korelasyon Matrisi (Heatmap)")
plt.tight_layout()
plt.savefig(
    os.path.join(GRAFIK_KLASORU, "03_korelasyon_heatmap.png"), dpi=150
)
plt.close()

# 5. Grafik 4: Kelime Sayısı vs Karakter Uzunluğu İlişkisi (Scatter)
poz_df = df[df["duygu_etiket"] == "Pozitif"]
neg_df = df[df["duygu_etiket"] == "Negatif"]
poz_ornek = poz_df.sample(min(len(poz_df), 2500), random_state=42)
neg_ornek = neg_df.sample(min(len(neg_df), 2500), random_state=42)
ornek_df = pd.concat([poz_ornek, neg_ornek], ignore_index=True)

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=ornek_df,
    x="kelime_sayisi_temiz",
    y="karakter_uzunlugu_ham",
    hue="duygu_etiket",
    alpha=0.5,
    palette={"Pozitif": "#2ecc71", "Negatif": "#e74c3c"},
)
plt.title("Kelime Sayısı ile Karakter Uzunluğu İlişkisi (Scatter)")
plt.xlabel("Kelime Sayısı")
plt.ylabel("Karakter Uzunluğu")
plt.legend(title="Duygu")
plt.tight_layout()
plt.savefig(
    os.path.join(GRAFIK_KLASORU, "04_kelime_karakter_scatter.png"), dpi=150
)
plt.close()

print(f"\n4 grafik başarıyla oluşturuldu ve kaydedildi -> {GRAFIK_KLASORU}")