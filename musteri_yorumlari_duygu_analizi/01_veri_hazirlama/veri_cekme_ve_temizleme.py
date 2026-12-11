import os
import re
import numpy as np
import pandas as pd

# Çalışma dizinine göre çıktı yollarını ayarla
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAM_VERI_YOLU = os.path.join(BASE_DIR, "veri_ham.csv")
TEMIZ_VERI_YOLU = os.path.join(BASE_DIR, "veri_temiz.csv")

# ==============================================================================
# 1. VERİ SETİNİ ÇEKME (Gerçek Türkçe E-Ticaret Ürün Yorumları)
# Gerekli kütüphane: pip install pandas numpy datasets
# ==============================================================================
print("1. Veri seti indiriliyor...")
try:
  from datasets import load_dataset

  # Yüz binlerce gerçek Türkçe ürün/e-ticaret yorumu içeren açık veri seti
  ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset", split="train")
  df_raw = ds.to_pandas()

  # Sadece ürün/e-ticaret yorumlarını filtrele (dataset sütunu varsa)
  if "dataset" in df_raw.columns:
    print("Mevcut alt veri kaynakları:", df_raw["dataset"].unique())
    # E-ticaret ürün yorumları alt kümesini seç (yeterince geniş tutmak için)
    urun_df = df_raw[
        df_raw["dataset"].str.contains("urun|product|shopping", case=False, na=False)
    ]
    if len(urun_df) >= 20000:
      df_raw = urun_df.copy()

  print(f"Ham veri başarıyla çekildi. Toplam kayıt sayısı: {len(df_raw):,}")
except Exception as e:
  print("Hugging Face bağlantısında hata oluştu:", e)
  print("Lütfen terminalde 'pip install datasets' komutunu çalıştırdığından emin ol.")
  raise

# Ham veriyi kaydet
df_raw.to_csv(HAM_VERI_YOLU, index=False, encoding="utf-8-sig")
print(f"Ham veri kaydedildi -> {HAM_VERI_YOLU}\n")

# ==============================================================================
# 2. SÜTUN STANDARDİZASYONU VE İLK İNCELEME
# ==============================================================================
print("Sütun isimleri:", df_raw.columns.tolist())
print(df_raw.head(3), "\n")

# Metin ve etiket sütunlarını otomatik eşleştir
metin_adaylari = ["text", "yorum", "review", "sentence", "comment"]
etiket_adaylari = ["label", "sentiment", "duygu", "rating", "puan"]

metin_sutunu = next(
    (c for c in df_raw.columns if c.lower() in metin_adaylari), df_raw.columns[0]
)
etiket_sutunu = next(
    (c for c in df_raw.columns if c.lower() in etiket_adaylari),
    df_raw.columns[1],
)

df = df_raw[[metin_sutunu, etiket_sutunu]].copy()
df.columns = ["yorum_ham", "etiket_ham"]

baslangic_sayisi = len(df)
print(f"Başlangıç satır sayısı: {baslangic_sayisi:,}")

# ==============================================================================
# 3. VERİ TEMİZLEME VE GEREKÇELENDİRME
# ==============================================================================
# Gerekçe A: Boş (NaN) veya yalnızca boşluktan oluşan yorumlar model eğitiminde
# bilgi taşımaz ve vektörleştirme sırasında hataya yol açar.
eksik_sayisi = df["yorum_ham"].isna().sum() + df["etiket_ham"].isna().sum()
df = df.dropna(subset=["yorum_ham", "etiket_ham"]).copy()
df["yorum_ham"] = df["yorum_ham"].astype(str).str.strip()
df = df[df["yorum_ham"].str.len() > 0].copy()
print(
    f"[Temizlik 1] Eksik/boş kayıtlar çıkarıldı. Kalan: {len(df):,} "
    f"(Silinen: {baslangic_sayisi - len(df):,})"
)

# Gerekçe B: Proje kapsamı ikili sınıflandırma (Pozitif / Negatif) olduğundan,
# nötr/kararsız etiketler çıkarılarak sınıf sınırları netleştirilir.
df["etiket_str"] = df["etiket_ham"].astype(str).str.strip().str.lower()
pozitif_degerler = {"positive", "pozitif", "pos", "1", "4", "5", "olumlu"}
negatif_degerler = {"negative", "negatif", "neg", "0", "1.0", "2", "olumsuz"}

def etiket_donustur(val):
  if val in pozitif_degerler:
    return 1  # Pozitif
  if val in negatif_degerler:
    return 0  # Negatif
  return np.nan

onceki_sayi = len(df)
df["duygu"] = df["etiket_str"].apply(etiket_donustur)
df = df.dropna(subset=["duygu"]).copy()
df["duygu"] = df["duygu"].astype(int)
df["duygu_etiket"] = df["duygu"].map({1: "Pozitif", 0: "Negatif"})
print(
    f"[Temizlik 2] Nötr/belirsiz etiketler çıkarıldı. Kalan: {len(df):,} "
    f"(Silinen: {onceki_sayi - len(df):,})"
)

# ==============================================================================
# 4. METİN NORMALİZASYONU VE TEKRAR EDEN KAYITLARIN TEMİZLENMESİ
# ==============================================================================
# Türkçe karakter duyarlı küçük harfe çevirme ve gürültü temizliği
TURKCE_STOPWORDS = {
    "ve", "veya", "ile", "de", "da", "ki", "bu", "şu", "o", "bir", "için",
    "gibi", "ama", "fakat", "lakin", "ancak", "çünkü", "daha", "en", "çok",
    "az", "her", "hiç", "mi", "mı", "mu", "mü", "ne", "ya", "hem", "ise"
}

def turkce_kucuk_harf(metin):
  metin = metin.replace("İ", "i").replace("I", "ı")
  return metin.lower()

def metin_temizle(metin):
  metin = turkce_kucuk_harf(metin)
  metin = re.sub(r"http\S+|www\.\S+", " ", metin)        # Linkleri kaldır
  metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)          # Sayı ve noktalamayı temizle
  metin = re.sub(r"\s+", " ", metin).strip()             # Fazla boşlukları teke indir
  kelimeler = [k for k in metin.split() if k not in TURKCE_STOPWORDS and len(k) > 1]
  return " ".join(kelimeler)

df["yorum_temiz"] = df["yorum_ham"].apply(metin_temizle)

# Normalizasyon sonrası boş kalan veya anlamsız kısalıktaki yorumları çıkar
onceki_sayi = len(df)
df = df[df["yorum_temiz"].str.len() >= 3].copy()
print(
    f"[Temizlik 3] Normalizasyon sonrası çok kısa/boş yorumlar çıkarıldı. "
    f"Kalan: {len(df):,} (Silinen: {onceki_sayi - len(df):,})"
)

# Gerekçe C: Birebir aynı temizlenmiş metne sahip tekrar eden (duplicate) kayıtlar,
# test setine veri sızıntısına (data leakage) ve model ezberine yol açar.
onceki_sayi = len(df)
df = df.drop_duplicates(subset=["yorum_temiz"]).copy()
print(
    f"[Temizlik 4] Tekrar eden (duplicate) yorumlar temizlendi. Kalan: {len(df):,} "
    f"(Silinen: {onceki_sayi - len(df):,})"
)

# ==============================================================================
# 5. ÖZELLİK ÜRETME (EDA ve Modelleme Destek Değişkenleri)
# ==============================================================================
df["karakter_uzunlugu"] = df["yorum_ham"].str.len()
df["kelime_sayisi"] = df["yorum_temiz"].apply(lambda x: len(x.split()))
df["unlem_sayisi"] = df["yorum_ham"].str.count("!")
df["soru_isareti_sayisi"] = df["yorum_ham"].str.count(r"\?")

# ==============================================================================
# 6. ÖZET RAPOR VE TEMİZ VERİYİ KAYDETME
# ==============================================================================
print("\n" + "=" * 60)
print("ADIM 1 ÖZET SONUÇLARI")
print("=" * 60)
print(f"Son temiz kayıt sayısı: {len(df):,}")
print("\nSınıf Dağılımı:")
print(df["duygu_etiket"].value_counts())
print("\nSınıf Oranları (%):")
print((df["duygu_etiket"].value_counts(normalize=True) * 100).round(2))
print("\nÖrnek Satırlar:")
print(df[["yorum_ham", "yorum_temiz", "duygu_etiket", "karakter_uzunlugu", "kelime_sayisi"]].head(5))

df.to_csv(TEMIZ_VERI_YOLU, index=False, encoding="utf-8-sig")
print(f"\nTemiz veri başarıyla kaydedildi -> {TEMIZ_VERI_YOLU}")