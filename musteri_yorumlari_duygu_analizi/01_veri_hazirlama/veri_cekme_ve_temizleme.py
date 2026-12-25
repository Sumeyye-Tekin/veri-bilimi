import argparse
import os
import re
import numpy as np
import pandas as pd

# Çalışma dizini (hem .py hem Jupyter/Colab ile uyumlu)
try:
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
  BASE_DIR = os.getcwd()

HAM_VERI_YOLU = os.path.join(BASE_DIR, "veri_ham.csv")
TEMIZ_VERI_YOLU = os.path.join(BASE_DIR, "veri_temiz.csv")

# İsteğe bağlı alt küme filtresi:
# İkili sınıflandırma için "Pozitif / Negatif" kapsamı korunur; isterseniz
# sadece ürün/mağaza yorumlarına odaklanmak için True yapabilirsiniz.
URUN_MAGAZA_FILTRESI = False

# ==============================================================================
# 1. VERİ SETİNİ ÇEKME (Gerçek Türkçe E-Ticaret Ürün Yorumları)
# ==============================================================================
parser = argparse.ArgumentParser(description="Ham yorum verisini temizle ve hazirla.")
parser.add_argument("--yenile-kaynak", action="store_true", help="Ham veriyi Hugging Face kaynagindan yeniden indir.")
args, _unknown_args = parser.parse_known_args()

if os.path.exists(HAM_VERI_YOLU) and not args.yenile_kaynak:
  print(f"Kayitli ham veri kullaniliyor: {HAM_VERI_YOLU}")
  df_raw = pd.read_csv(HAM_VERI_YOLU)
else:
  print("Ham veri kaynaktan indiriliyor...")
  try:
    from datasets import load_dataset
    ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset", split="train")
    df_raw = ds.to_pandas()
  except Exception as e:
    print("Veri kaynagina ulasilamadi:", e)
    print("Kayitli veri varsa normal calistirma komutunu kullanin.")
    raise
  df_raw.to_csv(HAM_VERI_YOLU, index=False, encoding="utf-8-sig")
  print(f"Ham veri kaydedildi -> {HAM_VERI_YOLU}")

if "dataset" in df_raw.columns:
  print("Mevcut alt veri kaynaklari:", df_raw["dataset"].unique())
  if URUN_MAGAZA_FILTRESI:
    alt_df = df_raw[df_raw["dataset"].isin(["urun_yorumlari", "magaza_yorumlari"])].copy()
    if len(alt_df) > 0:
      df_raw = alt_df
print(f"Ham veri hazir. Toplam kayit sayisi: {len(df_raw):,}\n")

# 2. SÜTUN STANDARDİZASYONU VE İLK İNCELEME
# ==============================================================================
print("Sütun isimleri:", df_raw.columns.tolist())
print(df_raw.head(3), "\n")

metin_adaylari = ["text", "yorum", "review", "sentence", "comment"]
etiket_adaylari = ["label", "sentiment", "duygu", "rating", "puan"]

metin_sutunu = next(
    (c for c in df_raw.columns if c.lower() in metin_adaylari), None
)
etiket_sutunu = next(
    (c for c in df_raw.columns if c.lower() in etiket_adaylari), None
)

if metin_sutunu is None or etiket_sutunu is None:
  raise ValueError(
      f"Metin veya etiket sütunu otomatik bulunamadı. Mevcut sütunlar: {df_raw.columns.tolist()}"
  )

df = df_raw[[metin_sutunu, etiket_sutunu]].copy()
df.columns = ["yorum_ham", "etiket_ham"]

baslangic_sayisi = len(df)
print(f"Başlangıç satır sayısı: {baslangic_sayisi:,}")

# ==============================================================================
# 3. VERİ TEMİZLEME VE GEREKÇELENDİRME
# ==============================================================================
# Gerekçe A: Eksik (NaN) veya yalnızca boşluktan oluşan yorumlar/etiketler
# eğitimde bilgi taşımaz ve vektörleştirme aşamasında hataya yol açar.
df = df.dropna(subset=["yorum_ham", "etiket_ham"]).copy()
df["yorum_ham"] = df["yorum_ham"].astype(str).str.strip()
df = df[df["yorum_ham"].str.len() > 0].copy()
print(
    f"[Temizlik 1] Eksik/boş kayıtlar çıkarıldı. Kalan: {len(df):,} "
    f"(Silinen: {baslangic_sayisi - len(df):,})"
)

# Gerekçe B: İkili sınıflandırma (Pozitif / Negatif) için net olmayan veya
# nötr/kararsız etiketler dışlanır. Sayısal ve metin etiketler ayrı işlenir.
pozitif_metin = {"positive", "pozitif", "pos", "olumlu"}
negatif_metin = {"negative", "negatif", "neg", "olumsuz"}

def etiket_donustur(val):
  if isinstance(val, (int, float, np.number)) and not pd.isna(val):
    if float(val) == 1.0:
      return 1
    if float(val) == 0.0:
      return 0
    return np.nan

  s = str(val).strip().lower()
  if s in pozitif_metin or s == "1":
    return 1
  if s in negatif_metin or s == "0":
    return 0
  return np.nan

onceki_sayi = len(df)
df["duygu"] = df["etiket_ham"].apply(etiket_donustur)
df = df.dropna(subset=["duygu"]).copy()
df["duygu"] = df["duygu"].astype(int)
df["duygu_etiket"] = df["duygu"].map({1: "Pozitif", 0: "Negatif"})
print(
    f"[Temizlik 2] Nötr/belirsiz etiketler çıkarıldı. Kalan: {len(df):,} "
    f"(Silinen: {onceki_sayi - len(df):,})"
)

# Ham metin üzerinden duygu sinyali taşıyabilecek noktalama özelliklerini çıkar
df["karakter_uzunlugu_ham"] = df["yorum_ham"].str.len()
df["unlem_sayisi"] = df["yorum_ham"].str.count("!")
df["soru_isareti_sayisi"] = df["yorum_ham"].str.count(r"\?")

# ==============================================================================
# 4. METİN NORMALİZASYONU VE TEKRAR EDEN KAYITLARIN TEMİZLENMESİ
# ==============================================================================
# Olumsuzluk ve yoğunluk bildiren sözcükler ("değil", "yok", "hiç", "az", "çok")
# duygu yönünü değiştirebileceği için stopword listesine DAHİL EDİLMEDİ.
TURKCE_STOPWORDS = {
    "ve", "veya", "ile", "de", "da", "ki", "bu", "şu", "o", "bir", "için",
    "gibi", "ama", "fakat", "lakin", "ancak", "çünkü", "daha", "en",
    "her", "mi", "mı", "mu", "mü", "ne", "ya", "hem", "ise"
}

def turkce_kucuk_harf(metin):
  return metin.replace("İ", "i").replace("I", "ı").lower()

def metin_temizle(metin):
  metin = turkce_kucuk_harf(metin)
  metin = re.sub(r"http\S+|www\.\S+", " ", metin)
  metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)
  metin = re.sub(r"\s+", " ", metin).strip()
  kelimeler = [
      k for k in metin.split() if k not in TURKCE_STOPWORDS and len(k) > 1
  ]
  return " ".join(kelimeler)

df["yorum_temiz"] = df["yorum_ham"].apply(metin_temizle)

onceki_sayi = len(df)
df = df[df["yorum_temiz"].str.len() >= 3].copy()
print(
    f"[Temizlik 3] Normalizasyon sonrası çok kısa/boş yorumlar çıkarıldı. "
    f"Kalan: {len(df):,} (Silinen: {onceki_sayi - len(df):,})"
)

# Gerekçe C: Aynı temizlenmiş metne sahip tekrar eden ve çelişkili etiketli
# kayıtlar (keep=False) veri sızıntısı ve etiket gürültüsü yaratır.
onceki_sayi = len(df)
df = df.drop_duplicates(subset=["yorum_temiz"], keep=False).copy()
print(
    f"[Temizlik 4] Tekrar eden / çelişkili yorumlar temizlendi. Kalan: {len(df):,} "
    f"(Silinen: {onceki_sayi - len(df):,})"
)

# ==============================================================================
# 5. EK ÖZELLİKLER VE DOĞRULAMA
# ==============================================================================
df["kelime_sayisi_temiz"] = df["yorum_temiz"].apply(lambda x: len(x.split()))

assert set(df["duygu"].unique()).issubset({0, 1}), "Etiketler 0/1 dışında değer içeriyor!"
assert df["yorum_temiz"].isna().sum() == 0, "Temiz metinde NaN kaldı!"
assert df["yorum_temiz"].duplicated().sum() == 0, "Tekrar eden temiz yorum kaldı!"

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
print(
    df[[
        "yorum_ham",
        "yorum_temiz",
        "duygu_etiket",
        "karakter_uzunlugu_ham",
        "kelime_sayisi_temiz",
    ]].head(5)
)

df.to_csv(TEMIZ_VERI_YOLU, index=False, encoding="utf-8-sig")
print(f"\nTemiz veri başarıyla kaydedildi -> {TEMIZ_VERI_YOLU}")
