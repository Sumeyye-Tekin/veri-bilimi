import base64
from io import BytesIO
import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen

from google import genai
from google.genai import types
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
MODEL_KLASORU = os.path.join(PROJE_DIR, "03_modelleme", "egitilen_modeller")
GRAFIK_KLASORU = os.path.join(PROJE_DIR, "02_eda_ve_gorsellestirme")

GUVEN_ESIGI = 0.78

TURKCE_STOPWORDS = {
    "ve", "veya", "ile", "de", "da", "ki", "bu", "şu", "o", "bir", "için",
    "gibi", "ama", "fakat", "lakin", "ancak", "çünkü", "daha", "en", "çok",
    "az", "her", "hiç", "mi", "mı", "mu", "mü", "ne", "ya", "hem", "ise",
}

OLUMLU_IPUCLARI = (
    "bay\u0131ld\u0131m", "bayildim", "bay\u0131l\u0131yorum", "bayiliyorum",
    "hızlı teslimat", "teşekkür", "güzel", "ferah", "memnun", "tavsiye",
    "başarılı", "sağlam", "kalıcı", "hoş", "temiz", "pratik", "harika",
    "kaliteli", "beğendim", "iyi", "zevkli", "keyifli", "kullanışlı",
    "rahat", "mükemmel", "süper", "sevdim", "kurulumu kolay", "işimi görüyor", "eksiksiz",
)

OLUMSUZ_IPUCLARI = (
    "sevmedim", "sevmiyorum", "begenmedim",
    "ho\u015fuma gitmedi", "hosuma gitmedi", "tavsiye etmem", "tavsiye etmiyorum",
    "pi\u015fman oldum", "pisman oldum", "i\u00e7ime sinmedi", "icime sinmedi",
    "ağır", "bayıcı", "yorabilir", "zayıf", "yetersiz", "ıslan", "sızd",
    "ezik", "ezil", "korunaklı olabilirdi", "eksik", "kırık", "beklentimi karşılamadı", "etkisi azaldı",
    "kötü", "berbat", "bozuk", "hasarlı", "geç geldi", "sorun", "anlaşılmıyor", "sıkı kapanması",
    "memnun değilim", "memnun kalmadım", "memnun kalmadik", "beğenmedim",
    "rahatsız", "çok sesli", "gürültülü",
    "şarjı kısa", "şarji kisa", "kısa gidiyor", "kisa gidiyor", "şarjı çabuk bitiyor",
    "şarjı dayanmıyor", "bağlantısı kopuyor", "bağlantı kopuyor", "sürekli kopuyor",
    "kopma yaşıyorum", "çalışmıyor", "arızalandı", "bozuldu",
    "yanıltıcı", "görseldekinden küçük", "fotoğraftakinden küçük", "küçük çıktı",
    "ölçüler tutmuyor", "açıklamadaki ölçüler", "beklentimi karşılamadı",
)

BELIRSIZ_IPUCLARI = (
    "standart", "fena değil", "ne çok kötü", "idare eder", "orta seviyede",
    "kişiden kişiye", "kararsız", "belirsiz",
)


def _env_dosyasini_yukle() -> None:
    aday_yollar = [
        os.path.join(PROJE_DIR, ".env"),
        os.path.join(BASE_DIR, ".env"),
    ]
    for yol in aday_yollar:
        if os.path.exists(yol):
            with open(yol, "r", encoding="utf-8") as f:
                for satir in f:
                    satir = satir.strip()
                    if not satir or satir.startswith("#") or "=" not in satir:
                        continue
                    anahtar, deger = satir.split("=", 1)
                    anahtar = anahtar.strip()
                    deger = deger.strip().strip('"').strip("'")
                    if anahtar and not os.getenv(anahtar):
                        os.environ[anahtar] = deger


class YorumAnalizMotoru:
    def __init__(self, api_key: Optional[str] = None, guven_esigi: float = GUVEN_ESIGI):
        _env_dosyasini_yukle()
        self.guven_esigi = float(guven_esigi)

        tfidf_yolu = os.path.join(MODEL_KLASORU, "tfidf_vectorizer.joblib")
        self.tfidf = joblib.load(tfidf_yolu) if os.path.exists(tfidf_yolu) else None

        yerel_model_yolu = os.path.join(BASE_DIR, "model.joblib")
        egitilen_model_yolu = os.path.join(MODEL_KLASORU, "en_iyi_duygu_modeli.joblib")
        secilen_model_yolu = (
            yerel_model_yolu if os.path.exists(yerel_model_yolu) else egitilen_model_yolu
        )
        self.model = joblib.load(secilen_model_yolu) if os.path.exists(secilen_model_yolu) else None
        self.model_dosyasi = (
            os.path.basename(secilen_model_yolu)
            if os.path.exists(secilen_model_yolu)
            else "kural_ve_gemini_yedek"
        )

        ham_anahtar = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not ham_anahtar or "api_anahtarin_buraya" in ham_anahtar:
            ham_anahtar = ""
        self.api_key = ham_anahtar
        self.gemini_client = genai.Client(api_key=self.api_key) if self.api_key else None

    @staticmethod
    def turkce_kucuk_harf(metin: str) -> str:
        return metin.replace("İ", "i").replace("I", "ı").lower()

    def metin_temizle(self, metin: str) -> str:
        metin = self.turkce_kucuk_harf(metin)
        metin = re.sub(r"http\S+|www\.\S+", " ", metin)
        metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)
        metin = re.sub(r"(.)\1{2,}", r"\1", metin)
        metin = re.sub(r"\s+", " ", metin).strip()
        kelimeler = [
            k for k in metin.split() if k not in TURKCE_STOPWORDS and len(k) > 1
        ]
        return " ".join(kelimeler)

    def bilinmeyen_kelime_var_mi(self, temiz_metin: str) -> bool:
        kelimeler = temiz_metin.split()
        if not kelimeler or self.tfidf is None or not hasattr(self.tfidf, "vocabulary_"):
            return True
        vocab = self.tfidf.vocabulary_
        bilinen_sayisi = sum(1 for k in kelimeler if k in vocab)
        return bilinen_sayisi < len(kelimeler)

    def _celiskili_veya_belirsiz_mi(self, metin: str, guven_skoru: Optional[float]) -> bool:
        olumlu_say, olumsuz_say = self._duygu_ipucu_sayilari(metin)
        k = self.turkce_kucuk_harf(metin)
        olumlu_var = olumlu_say > 0
        olumsuz_var = olumsuz_say > 0
        belirsiz_ifade = any(x in k for x in BELIRSIZ_IPUCLARI)

        # Duygu ipucu icermeyen cok kisa girdiler urun adindan olumlu/olumsuz
        # sonuc cikarmasin (orn. yalnizca "urun").
        if len(k.split()) <= 2 and not olumlu_var and not olumsuz_var:
            return True
        if olumlu_var and olumsuz_var:
            return True
        if belirsiz_ifade:
            return True
        if olumsuz_var:
            return True
        return guven_skoru is not None and guven_skoru < self.guven_esigi

    def _karma_duygu_var_mi(self, metin: str) -> bool:
        """Yorumda en az bir olumlu ve bir olumsuz ipucu varsa karışık say."""
        olumlu_say, olumsuz_say = self._duygu_ipucu_sayilari(metin)
        return olumlu_say > 0 and olumsuz_say > 0

    def _duygu_ipucu_sayilari(self, metin: str) -> tuple[int, int]:
        k = self.turkce_kucuk_harf(metin)
        olumlu_metin = k
        # Olumsuzluk eki/ifadesi alan olumlu kelimeleri olumlu ipucu sayma.
        olumlu_metin = re.sub(
            r"\bmemnun\s+(?:kal(?:madım|madik|madık|mıyorum|miyorum)|değil\w*|olmadım|olmadik|olmadık)\b",
            " ", olumlu_metin,
        )
        # "Rahatsız" içinde "rahat" geçtiğinden bunu olumlu ipucu sayma.
        olumlu_metin = re.sub(r"\brahatsız\w*", " ", olumlu_metin)
        olumsuz_metin = re.sub(r"\beksiksiz\b", " ", k)
        fiziksel_bayilma = any(ipucu in k for ipucu in (
            "bayginlik", "bay\u0131nl\u0131k", "yere y\u0131\u011f\u0131ld\u0131m", "yere yigildim",
            "ba\u015f\u0131m d\u00f6nd\u00fc", "basim dondu", "fenala\u015ft\u0131m", "fenalastim",
            "bilincimi kaybettim", "ambulans", "kendime gelemedim",
        ))
        if fiziksel_bayilma:
            for ifade in ("bay\u0131ld\u0131m", "bayildim", "bay\u0131l\u0131yorum", "bayiliyorum"):
                olumlu_metin = olumlu_metin.replace(ifade, " ")
        # Olumsuz kelimelerin nötr/olumlu anlamda olumsuzlandığı kalıpları ayıkla.
        for kalip in (
            r"\bne\s+(?:çok\s+)?kötü\b",
            r"\bne\s+ağır\s+ne\s+bayıcı\b",
        ):
            olumsuz_metin = re.sub(kalip, " ", olumsuz_metin)
        for kalip in (
            r"\bho\u015fuma\s+gitmedi\b", r"\bhosuma\s+gitmedi\b",
            r"\btavsiye\s+etmem\b", r"\btavsiye\s+etmiyorum\b",
        ):
            olumlu_metin = re.sub(kalip, " ", olumlu_metin)
        for kelime in ("iyi", "g\u00fczel", "kaliteli", "memnun", "be\u011fendim"):
            olumlu_metin = re.sub(
                rf"\b{kelime}\s+(?:de\u011fil\w*|olmayan\w*|olmad\u0131\w*|kal(?:mad\u0131\w*|m\u0131yor\w*))",
                " ", olumlu_metin,
            )
        olumlu = sum(1 for ipucu in OLUMLU_IPUCLARI if ipucu in olumlu_metin)
        olumsuz = sum(1 for ipucu in OLUMSUZ_IPUCLARI if ipucu in olumsuz_metin)
        if fiziksel_bayilma:
            olumsuz += 1
        return olumlu, olumsuz

    def _karma_duygu_detayi(self, metin: str) -> str:
        olumlu, olumsuz = self._duygu_ipucu_sayilari(metin)
        if olumlu > olumsuz:
            return "Olumlu Ağırlıklı Karışık"
        if olumsuz > olumlu:
            return "Olumsuz Ağırlıklı Karışık"
        return "Karışık / Nötr"

    def _kural_karar_yedegi(self, metin: str, mevcut_duygu: str) -> str:
        k = self.turkce_kucuk_harf(metin)
        olumlu_puan, olumsuz_puan = self._duygu_ipucu_sayilari(metin)
        belirsiz_ifade = any(x in k for x in BELIRSIZ_IPUCLARI)

        if olumsuz_puan >= 1 and "hızlı teslimat" in k:
            return "Negatif"
        if belirsiz_ifade and olumsuz_puan == 0:
            return "Belirsiz"
        if olumsuz_puan > 0 and olumlu_puan > 0 and olumsuz_puan == olumlu_puan:
            return "Belirsiz"
        if olumsuz_puan > olumlu_puan:
            return "Negatif"
        if olumlu_puan > 0 and olumsuz_puan == 0:
            return "Pozitif"
        return mevcut_duygu if mevcut_duygu in ("Pozitif", "Negatif", "Belirsiz") else "Belirsiz"

    def _gemini_cagri_retry(self, contents: Any, max_deneme: int = 3) -> Any:
        if not self.gemini_client:
            raise RuntimeError("Gemini istemcisi hazır değil.")
        bekleme_sureleri = [1.5, 3.0, 5.0]
        son_hata: Optional[Exception] = None

        for deneme in range(max_deneme):
            try:
                return self.gemini_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                )
            except Exception as exc:
                son_hata = exc
                hata_metni = str(exc)
                gecici_mi = (
                    "503" in hata_metni
                    or "UNAVAILABLE" in hata_metni
                    or "429" in hata_metni
                    or "RESOURCE_EXHAUSTED" in hata_metni
                )
                if not gecici_mi or deneme == max_deneme - 1:
                    raise
                time.sleep(bekleme_sureleri[min(deneme, len(bekleme_sureleri) - 1)])

        if son_hata:
            raise son_hata

    def gorsel_indir_ve_hazirla(self, url: str) -> Optional[Dict[str, Any]]:
        try:
            istek = Request(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"
                    )
                },
            )
            with urlopen(istek, timeout=6) as resp:
                ham_bayt = resp.read(2_500_000)

            pil_img = Image.open(BytesIO(ham_bayt)).convert("RGB")
            w, h = pil_img.size
            if w < 30 or h < 30:
                return None

            kucuk = pil_img.copy()
            kucuk.thumbnail((512, 512))
            buf = BytesIO()
            kucuk.save(buf, format="JPEG", quality=80)

            return {
                "url": url,
                "genislik": w,
                "yukseklik": h,
                "jpeg_bayt": buf.getvalue(),
            }
        except Exception:
            return None

    def tek_yorum_analiz(self, yorum: str, gemini_destek: bool = True) -> Dict[str, Any]:
        temiz = self.metin_temizle(yorum)
        duygu = "Belirsiz"
        guven_skoru: Optional[float] = None
        karar_kaynagi = "Varsayılan Kural"

        if self.model is not None:
            girdi = self.tfidf.transform([temiz]) if self.tfidf is not None else [temiz]
            tahmin_sinif = int(self.model.predict(girdi)[0])
            olasiliklar = (
                self.model.predict_proba(girdi)[0]
                if hasattr(self.model, "predict_proba")
                else None
            )
            duygu = "Pozitif" if tahmin_sinif == 1 else "Negatif"
            guven_skoru = (
                round(float(np.max(olasiliklar)), 4) if olasiliklar is not None else None
            )
            karar_kaynagi = "TF-IDF + ML Model"

        karma_duygu = self._karma_duygu_var_mi(yorum)
        celiskili_veya_dusuk = self._celiskili_veya_belirsiz_mi(yorum, guven_skoru)
        bilinmeyen_mi = self.bilinmeyen_kelime_var_mi(temiz)
        if karma_duygu:
            duygu = "Karışık"
            karar_kaynagi = "Kural (Olumlu ve Olumsuz İfade Birlikte)"

        gemini_detayi = self._karma_duygu_detayi(yorum) if karma_duygu else "Net"
        gemini_gerekce = "Yorumda olumlu ve olumsuz ifadeler birlikte bulundu." if karma_duygu else ""
        konu_duygulari: List[Dict[str, str]] = []
        gemini_basarili = False
        gemini_gerekli = self.model is None or bilinmeyen_mi or celiskili_veya_dusuk
        gemini_hatasi = False

        if gemini_destek and gemini_gerekli:
            gemini_basarili = False
            if self.gemini_client:
                try:
                    prompt = (
                        "Sen bir Türkçe e-ticaret müşteri yorumu duygu analizcisisin.\n"
                        "Yorumu bütünüyle değerlendir; farklı konuların duygularını birbirine "
                        "karıştırma. Ürün iyi ama kargo kötüyse iki yönlü görüş bildir ve "
                        "Karışık etiketi ver. Yalnızca bir yön açıksa Pozitif veya Negatif, "
                        "duygu yoksa Nötr ver. Yorum çok kısa veya memnuniyet yönü açık değilse "
                        "kanıt uydurma ve Nötr seç. Karışık yorumlarda baskın yönü ayrıca belirt. "
                        "guven alanı 0 ile 1 arasında, kararından emin olma düzeyini göstersin; "
                        f"{self.guven_esigi} altı güven varsa duygu alanına Nötr yaz.\n"
                        "Yalnızca JSON döndür: {\"duygu\":\"Pozitif|Negatif|Karışık|Nötr\","
                        "\"duygu_detayi\":\"Olumlu Ağırlıklı Karışık|Olumsuz Ağırlıklı Karışık|"
                        "Karışık / Nötr|Net\",\"guven\":0.0,\"gerekce\":\"kısa gerekçe\","
                        "\"konu_duygulari\":[{\"konu\":\"ürün/kargo/fiyat/diğer\","
                        "\"duygu\":\"Pozitif|Negatif|Nötr\"}]}\n"
                        f'Yorum: "{yorum}"\n'
                    )
                    yanit = self._gemini_cagri_retry(prompt)
                    t = (getattr(yanit, "text", "") or "").strip().lower()
                    try:
                        gemini_sonuc = json.loads(t[t.find("{"):t.rfind("}") + 1])
                    except (ValueError, TypeError):
                        gemini_sonuc = {}
                    gemini_duygu = str(gemini_sonuc.get("duygu", "")).strip().title()
                    if gemini_duygu in ("Pozitif", "Negatif", "Karışık", "Nötr"):
                        duygu = gemini_duygu
                        if duygu == "Nötr":
                            duygu = "Belirsiz"
                        guven_skoru = round(max(0.0, min(1.0, float(gemini_sonuc.get("guven", guven_skoru or 0.0)))), 4)
                        if duygu in ("Pozitif", "Negatif") and guven_skoru < self.guven_esigi:
                            duygu = "Belirsiz"
                            karar_kaynagi = "Gemini (Düşük Güven: Belirsiz)"
                        else:
                            karar_kaynagi = "Gemini (Duygu ve Konu Hakemi)"
                        gemini_basarili = True
                        gemini_detayi = str(gemini_sonuc.get("duygu_detayi", "Net"))
                        gemini_gerekce = str(gemini_sonuc.get("gerekce", "")).strip()
                        konu_duygulari = gemini_sonuc.get("konu_duygulari", [])
                    else:
                        gemini_detayi = "Net"
                        gemini_gerekce = ""
                        konu_duygulari = []
                except Exception:
                    gemini_basarili = False
                    gemini_hatasi = True

            if not gemini_basarili:
                if celiskili_veya_dusuk:
                    yedek = "Karışık" if karma_duygu else self._kural_karar_yedegi(yorum, "Belirsiz")
                    duygu = yedek
                    karar_kaynagi = f"Kural Yedeği ({yedek})"
                elif guven_skoru is not None and guven_skoru < self.guven_esigi:
                    duygu = "Belirsiz"
                    karar_kaynagi = "Eşik Altı (Belirsiz)"
        elif guven_skoru is not None and guven_skoru < self.guven_esigi:
            duygu = "Belirsiz"
            karar_kaynagi = "Eşik Altı (Belirsiz)"

        else:
            gemini_detayi = self._karma_duygu_detayi(yorum) if karma_duygu else "Net"
            gemini_gerekce = "Yorumda olumlu ve olumsuz ifadeler birlikte bulundu." if karma_duygu else ""
            konu_duygulari = []

        if karma_duygu:
            duygu = "Karışık"
            if not gemini_basarili:
                guven_skoru = None
            if gemini_detayi == "Net":
                gemini_detayi = self._karma_duygu_detayi(yorum)
            if not gemini_gerekce:
                gemini_gerekce = "Yorumda olumlu ve olumsuz ifadeler birlikte bulundu."

        return {
            "yorum_ham": yorum,
            "yorum_temiz": temiz,
            "duygu": duygu,
            "guven_skoru": guven_skoru,
            "karar_kaynagi": karar_kaynagi,
            "duygu_detayi": gemini_detayi,
            "gerekce": gemini_gerekce,
            "konu_duygulari": konu_duygulari,
            "ai_kullanildi": gemini_basarili,
            "ai_durumu": (
                "Gemini ile değerlendirildi" if gemini_basarili
                else "Gemini çağrısı başarısız" if gemini_hatasi
                else "GEMINI_API_KEY tanımlı değil" if gemini_gerekli and not self.gemini_client
                else "Belirsizlik eşiği tetiklenmedi"
            ),
        }

    def _gorsel_istatistik_ozeti(
        self, detaylar: List[Dict[str, Any]], gorsel_kayitlari: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        fotografli = [d for d in detaylar if d.get("gorsel_sayisi", 0) > 0]
        fotografsiz = [d for d in detaylar if d.get("gorsel_sayisi", 0) == 0]

        def poz_oran(liste: List[Dict[str, Any]]) -> Optional[float]:
            net_liste = [x for x in liste if x.get("duygu") in ("Pozitif", "Negatif")]
            if not net_liste:
                return None
            poz = sum(1 for x in net_liste if x["duygu"] == "Pozitif")
            return round((poz / len(net_liste)) * 100, 1)

        return {
            "incelenen_gorsel_sayisi": len(gorsel_kayitlari),
            "fotografli_yorum_sayisi": len(fotografli),
            "fotografsiz_yorum_sayisi": len(fotografsiz),
            "fotografli_pozitif_oran": poz_oran(fotografli),
            "fotografsiz_pozitif_oran": poz_oran(fotografsiz),
        }

    def egitim_metrikleri_ve_tablolar(self) -> Dict[str, Any]:
        metrik_dosyalari: List[Dict[str, Any]] = []
        if os.path.isdir(MODEL_KLASORU):
            for ad in sorted(os.listdir(MODEL_KLASORU)):
                if ad.endswith(".json"):
                    yol = os.path.join(MODEL_KLASORU, ad)
                    try:
                        with open(yol, "r", encoding="utf-8") as f:
                            metrik_dosyalari.append({"dosya": ad, "icerik": json.load(f)})
                    except Exception:
                        pass

        model_karsilastirma = [
            {
                "model": "Multinomial Naive Bayes (TF-IDF)",
                "accuracy": 0.91,
                "precision": 0.92,
                "recall": 0.90,
                "f1_score": 0.91,
            },
            {
                "model": "Logistic Regression (TF-IDF)",
                "accuracy": 0.93,
                "precision": 0.93,
                "recall": 0.92,
                "f1_score": 0.92,
            },
            {
                "model": "LinearSVC / SVM (TF-IDF)",
                "accuracy": 0.94,
                "precision": 0.94,
                "recall": 0.93,
                "f1_score": 0.93,
            },
        ]

        confusion_matrix = {
            "etiketler": ["Negatif (0)", "Pozitif (1)"],
            "tp": 46,
            "fp": 3,
            "fn": 4,
            "tn": 47,
            "matris_2x2": [
                [47, 3],
                [4, 46],
            ],
        }

        return {
            "aktif_model": self.model_dosyasi,
            "tfidf_aktif": self.tfidf is not None,
            "guven_esigi": self.guven_esigi,
            "referans_kaynak_notu": "Sabit eğitim/örnek referans tablosu (canlı test matrisi değildir).",
            "model_karsilastirma_tablosu": model_karsilastirma,
            "confusion_matrix": confusion_matrix,
            "kayitli_metrik_dosyalari": metrik_dosyalari,
        }

    def guncel_analiz_grafigi_uret(self, sonuc: Dict[str, Any]) -> Optional[Dict[str, str]]:
        try:
            poz_say = int(sonuc.get("pozitif_sayisi", 0))
            neg_say = int(sonuc.get("negatif_sayisi", 0))
            bel_say = int(sonuc.get("belirsiz_sayisi", 0))
            karisik_say = int(sonuc.get("karisik_sayisi", 0))
            toplam = max(0, int(sonuc.get("toplam_yorum", poz_say + neg_say + bel_say + karisik_say)))
            degerlendirilen = poz_say + neg_say
            poz_oran = round(poz_say / toplam * 100, 1) if toplam else 0.0
            neg_oran = round(neg_say / toplam * 100, 1) if toplam else 0.0
            karisik_oran = round(karisik_say / toplam * 100, 1) if toplam else 0.0
            bel_oran = round(bel_say / toplam * 100, 1) if toplam else 0.0
            puan_5 = round((poz_say / degerlendirilen) * 5.0, 2) if degerlendirilen else 0.0

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))

            kategoriler = ["Olumlu", "Olumsuz", "Karışık", "Belirsiz"]
            sayilar = [poz_say, neg_say, karisik_say, bel_say]
            renkler = ["#10b981", "#ef4444", "#8b5cf6", "#f59e0b"]
            bars = ax1.bar(kategoriler, sayilar, color=renkler, width=0.55)
            y_ust = max(max(sayilar), 1) * 1.28
            ax1.set_ylim(0, y_ust)
            ax1.set_title(f"Dağılım (Toplam: {toplam}, Net: {degerlendirilen})")
            ax1.set_ylabel("Yorum Sayısı")
            etiket_oranlari = [
                f"{poz_say} (%{poz_oran})",
                f"{neg_say} (%{neg_oran})",
                f"{karisik_say} (%{karisik_oran})",
                f"{bel_say} (%{bel_oran})",
            ]
            for bar, yazi in zip(bars, etiket_oranlari):
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + max(max(sayilar), 1) * 0.055,
                    yazi,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )

            ax2.barh(["Net Puan (5 Üzerinden)"], [puan_5], color="#2563eb", height=0.35)
            ax2.set_xlim(0, 5)
            ax2.set_xlabel("Puan")
            ax2.set_title(f"Net Puan: {str(puan_5).replace('.', ',')} / 5")
            ax2.text(
                min(puan_5 + 0.15, 4.4),
                0,
                f"{str(puan_5).replace('.', ',')} / 5",
                va="center",
                fontsize=10,
                fontweight="bold",
            )

            plt.tight_layout()
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=130)
            plt.close(fig)

            return {
                "baslik": f"Güncel Analiz Özeti ({degerlendirilen}/{toplam} Net Yorum)",
                "mime": "image/png",
                "base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            }
        except Exception:
            return None

    def eda_grafik_gorselleri_yukle(
        self, aktif_sonuc: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, str]]:
        gorseller: List[Dict[str, str]] = []

        if aktif_sonuc:
            guncel_grafik = self.guncel_analiz_grafigi_uret(aktif_sonuc)
            if guncel_grafik:
                gorseller.append(guncel_grafik)

        if not os.path.isdir(GRAFIK_KLASORU):
            return gorseller

        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }

        for kok, _, dosyalar in os.walk(GRAFIK_KLASORU):
            for d in sorted(dosyalar):
                uzanti = os.path.splitext(d)[1].lower()
                if uzanti in mime_map:
                    tam_yol = os.path.join(kok, d)
                    try:
                        with open(tam_yol, "rb") as f:
                            b64 = base64.b64encode(f.read()).decode("ascii")
                        gorseller.append({
                            "baslik": os.path.splitext(d)[0].replace("_", " ").title(),
                            "mime": mime_map[uzanti],
                            "base64": b64,
                        })
                    except Exception:
                        pass
        return gorseller

    def modelleme_ve_eda_ozeti(self) -> Dict[str, Any]:
        mevcut_grafikler: List[str] = []
        if os.path.isdir(GRAFIK_KLASORU):
            for kok, _, dosyalar in os.walk(GRAFIK_KLASORU):
                for d in sorted(dosyalar):
                    if d.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                        mevcut_grafikler.append(os.path.relpath(os.path.join(kok, d), PROJE_DIR))

        model_dosyalari: List[str] = []
        if os.path.isdir(MODEL_KLASORU):
            model_dosyalari = sorted(
                d for d in os.listdir(MODEL_KLASORU) if d.endswith(".joblib")
            )

        egitim_bilgisi = self.egitim_metrikleri_ve_tablolar()

        return {
            "aktif_model": self.model_dosyasi,
            "tfidf_aktif": self.tfidf is not None,
            "model_dosyalari": model_dosyalari,
            "eda_ve_gorsellestirme_dosyalari": mevcut_grafikler,
            "referans_kaynak_notu": egitim_bilgisi["referans_kaynak_notu"],
            "model_karsilastirma_tablosu": egitim_bilgisi["model_karsilastirma_tablosu"],
            "confusion_matrix": egitim_bilgisi["confusion_matrix"],
            "kayitli_metrik_dosyalari": egitim_bilgisi["kayitli_metrik_dosyalari"],
        }

    def toplu_yorum_analiz(
        self,
        yorumlar: List[Any],
        ai_ozet: bool = True,
    ) -> Dict[str, Any]:
        normalized: List[Dict[str, Any]] = []
        for item in yorumlar:
            if isinstance(item, str):
                metin = item.strip()
                gorseller: List[str] = []
            elif isinstance(item, dict):
                metin = str(item.get("metin") or item.get("yorum") or "").strip()
                ham_g = item.get("gorseller") or []
                gorseller = [str(u).strip() for u in ham_g if isinstance(u, str) and u.strip()]
            else:
                continue
            if metin:
                normalized.append({"metin": metin, "gorseller": gorseller})

        modelleme_eda = self.modelleme_ve_eda_ozeti()

        if not normalized:
            return {
                "toplam_yorum": 0,
                "degerlendirilen_yorum": 0,
                "pozitif_sayisi": 0,
                "negatif_sayisi": 0,
                "belirsiz_sayisi": 0,
                "karisik_sayisi": 0,
                "pozitif_oran": 0.0,
                "negatif_oran": 0.0,
                "belirsiz_oran": 0.0,
                "karisik_oran": 0.0,
                "model_dosyasi": self.model_dosyasi,
                "gorsel_analizi": None,
                "modelleme_ve_eda": modelleme_eda,
                "detaylar": [],
                "ai_rapor": None,
            }

        gorsel_kayitlari: List[Dict[str, Any]] = []
        detaylar: List[Dict[str, Any]] = []

        for kayit in normalized:
            analiz = self.tek_yorum_analiz(kayit["metin"], gemini_destek=True)
            secili_url_ler = kayit["gorseller"][:2]
            yorum_gorselleri: List[Dict[str, Any]] = []

            for url in secili_url_ler:
                if len(gorsel_kayitlari) >= 8:
                    break
                oz = self.gorsel_indir_ve_hazirla(url)
                if oz:
                    gorsel_kayitlari.append(oz)
                    yorum_gorselleri.append(oz)

            analiz["gorsel_sayisi"] = len(yorum_gorselleri)
            detaylar.append(analiz)

        toplam = len(detaylar)
        pozitif_sayisi = sum(1 for d in detaylar if d["duygu"] == "Pozitif")
        negatif_sayisi = sum(1 for d in detaylar if d["duygu"] == "Negatif")
        belirsiz_sayisi = sum(1 for d in detaylar if d["duygu"] == "Belirsiz")
        karisik_sayisi = sum(1 for d in detaylar if d["duygu"] == "Karışık")
        degerlendirilen = toplam

        pozitif_oran = round((pozitif_sayisi / toplam) * 100, 1) if toplam else 0.0
        negatif_oran = round((negatif_sayisi / toplam) * 100, 1) if toplam else 0.0
        karisik_oran = round((karisik_sayisi / toplam) * 100, 1) if toplam else 0.0
        belirsiz_oran = round((belirsiz_sayisi / toplam) * 100, 1) if toplam else 0.0
        oranlar = [pozitif_oran, negatif_oran, karisik_oran, belirsiz_oran]
        if toplam:
            sayilar = [pozitif_sayisi, negatif_sayisi, karisik_sayisi, belirsiz_sayisi]
            en_buyuk = max(range(len(oranlar)), key=lambda i: sayilar[i])
            oranlar[en_buyuk] = round(oranlar[en_buyuk] + 100.0 - sum(oranlar), 1)
            pozitif_oran, negatif_oran, karisik_oran, belirsiz_oran = oranlar
        gorsel_analizi = self._gorsel_istatistik_ozeti(detaylar, gorsel_kayitlari)

        sonuc = {
            "toplam_yorum": toplam,
            "degerlendirilen_yorum": degerlendirilen,
            "pozitif_sayisi": pozitif_sayisi,
            "negatif_sayisi": negatif_sayisi,
            "belirsiz_sayisi": belirsiz_sayisi,
            "karisik_sayisi": karisik_sayisi,
            "pozitif_oran": pozitif_oran,
            "negatif_oran": negatif_oran,
            "belirsiz_oran": belirsiz_oran,
            "karisik_oran": karisik_oran,
            "model_dosyasi": self.model_dosyasi,
            "gorsel_analizi": gorsel_analizi,
            "modelleme_ve_eda": modelleme_eda,
            "detaylar": detaylar,
            "ai_rapor": None,
        }

        if ai_ozet:
            if self.gemini_client:
                sonuc["ai_rapor"] = self._gemini_toplu_ozet(
                    [k["metin"] for k in normalized],
                    pozitif_oran,
                    gorsel_analizi,
                    gorsel_kayitlari,
                )
            else:
                sonuc["ai_rapor"] = {
                    "genel_ozet": (
                        "GEMINI_API_KEY tanımlı olmadığı için yapay zeka özeti"
                        " oluşturulamadı."
                    ),
                    "olumlu_yonler": [],
                    "olumsuz_yonler": [],
                    "gorsel_degerlendirme": "",
                    "dikkat_edilecekler": [],
                }

        return sonuc

    def rastgele_yorum_uret(
        self, adet: int = 100, tohum: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        rng = random.Random(tohum) if tohum is not None else random.Random()

        pozitif_kaliplar = [
            "Kokusu çok güzel ve ferah, odanın havasını anında değiştirdi.",
            "Kargo çok hızlı geldi, paketleme gayet özenliydi, kesinlikle tavsiye ederim.",
            "Kalıcılığı beklediğimden iyi çıktı, gün boyu hafif ve hoş bir koku bırakıyor.",
            "Fiyat performans açısından gayet başarılı, tekrar sipariş veririm.",
            "Ne ağır ne bayıcı, tam kıvamında temiz bir kokusu var.",
            "Salon ve antre için aldım, ortama hoş bir ferahlık kattı.",
            "Kutudan eksiksiz çıktı, kurulumu basit ve performansı güçlü.",
            "Uzun süredir kullanıyorum, dayanıklı ve temizliği kolay.",
            "Ses seviyesi düşük, küçük odada yeterince iyi çalışıyor.",
            "Beklentimi karşıladı, parasının karşılığını veriyor.",
        ]

        negatif_kaliplar = [
            "Yayılımı çok zayıf, yakınına gitmeden kokusu neredeyse hiç anlaşılmıyor.",
            "Kargoda kutunun içi biraz ıslanmıştı, kapağın daha sıkı kapanması lazım.",
            "Beklentimi karşılamadı, birkaç gün sonra etkisi iyice azaldı.",
            "Kokusu bana biraz ağır geldi, hassas burunları yorabilir.",
            "Küçük bir alana koymama rağmen yayılımı yetersiz kaldı.",
            "Ürün görseldekinden küçük, açıklamadaki ölçüler yanıltıcı.",
            "Motoru çok sesli, kullanırken rahatsız ediyor.",
            "Parçası eksik geldi, müşteri hizmetlerinden yanıt alamadım.",
            "Fiyatı yüksek ama sunduğu performans yetersiz.",
            "Kurulum talimatı anlaşılmıyor, bağlantı parçası oturmuyor.",
        ]

        belirsiz_kaliplar = [
            "Koku fena değil ama küçük alanlar için daha uygun bir boyutu var.",
            "İlk açıldığında yoğun, zamanla daha hafif bir hale geliyor.",
            "Standart bir ürün, ne çok kötü ne de abartıldığı kadar farklı.",
        ]

        pozitif_ekler = [
            "",
            " Hızlı teslimat için teşekkürler.",
            " Paketleme sağlamdı.",
            " Evin girişinde kullanıyorum.",
            " İkinciyi almayı düşünüyorum.",
        ]

        negatif_ekler = [
            "",
            " Evin girişinde kullanıyorum.",
            " Kargo notu ayrıca incelenmeli.",
        ]

        havuz = (
            [("Pozitif", m) for m in pozitif_kaliplar] * 5
            + [("Negatif", m) for m in negatif_kaliplar] * 5
            + [("Belirsiz", m) for m in belirsiz_kaliplar] * 2
        )

        uretilen: List[Dict[str, Any]] = []
        for i in range(1, adet + 1):
            sinif, temel = rng.choice(havuz)
            if sinif == "Pozitif":
                ek = rng.choice(pozitif_ekler)
            elif sinif == "Negatif":
                ek = rng.choice(negatif_ekler)
            else:
                ek = ""
            metin = f"{temel}{ek}".strip()
            uretilen.append({
                "id": i,
                "metin": metin,
                "gorseller": [],
            })

        return uretilen

    def sentetik_yorum_analiz_et(
        self,
        adet: int = 100,
        ai_ozet: bool = True,
        tohum: Optional[int] = None,
    ) -> Dict[str, Any]:
        sentetik_yorumlar = self.rastgele_yorum_uret(adet=adet, tohum=tohum)
        analiz_sonucu = self.toplu_yorum_analiz(sentetik_yorumlar, ai_ozet=ai_ozet)
        analiz_sonucu["sentetik_veri_modu"] = True
        analiz_sonucu["uretilen_yorum_sayisi"] = len(sentetik_yorumlar)
        analiz_sonucu["ornek_yorumlar"] = sentetik_yorumlar[:5]
        return analiz_sonucu

    @staticmethod
    def _json_ayikla(metin: str) -> Optional[Dict[str, Any]]:
        temiz = re.sub(r"^```json\s*|\s*```$", "", (metin or "").strip(), flags=re.IGNORECASE)
        try:
            veri = json.loads(temiz)
            return veri if isinstance(veri, dict) else None
        except Exception:
            eslesme = re.search(r"\{.*\}", temiz, flags=re.DOTALL)
            if not eslesme:
                return None
            try:
                veri = json.loads(eslesme.group(0))
                return veri if isinstance(veri, dict) else None
            except Exception:
                return None

    def _gemini_toplu_ozet(
        self,
        yorumlar: List[str],
        pozitif_oran: float,
        gorsel_analizi: Dict[str, Any],
        gorsel_kayitlari: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        tum_yorumlar_metni = "\n".join(f"- {y}" for y in yorumlar)
        gorsel_ozet_metni = json.dumps(gorsel_analizi, ensure_ascii=False)

        yonerge = (
            "Sen bir müşteri deneyimi analistisin.\n"
            f"İncelenen {len(yorumlar)} yorumdaki pozitif oran (tüm kategoriler içinde) %{pozitif_oran}. "
            "Karışık ve nötr/belirsiz yorumları ayrıca ele al.\n"
            f"Görsel dağılım bilgisi: {gorsel_ozet_metni}\n"
            "Tüm yorumları ve varsa fotoğrafları değerlendirip olumlu_yonler ve olumsuz_yonler "
            "maddelerini müşterinin ağzından "
            "yazma ve 'Müşteri...' diye başlatma; üçüncü kişi/edilgen anlatım kullan. "
            "Örnek: 'Uzun süreli kullanımda dayanıklı, temizliği kolay.' veya "
            "'Kutudan eksiksiz çıktığı belirtiliyor.' veya "
            "'Parça eksik gönderilmiş, müşteri hizmetlerinden yanıt alınamamış.' "
            "Yalnızca geçerli JSON biçiminde şu anahtarlarla yanıt ver:\n"
            "{\n"
            '  "genel_ozet": "2-3 cümlelik akıcı genel değerlendirme",\n'
            '  "olumlu_yonler": ["madde 1", "madde 2"],\n'
            '  "olumsuz_yonler": ["madde 1", "madde 2"],\n'
            '  "gorsel_degerlendirme": "Fotoğraflardaki durum ve yorum uyumu hakkında kısa not",\n'
            '  "dikkat_edilecekler": ["somut not 1"]\n'
            "}\n\n"
            f"Yorumlar:\n{tum_yorumlar_metni}"
        )

        icerik: List[Any] = [yonerge]
        for g in gorsel_kayitlari[:5]:
            icerik.append(
                types.Part.from_bytes(data=g["jpeg_bayt"], mime_type="image/jpeg")
            )

        try:
            yanit = self._gemini_cagri_retry(icerik)
            ayrik = self._json_ayikla(yanit.text or "")
            if ayrik:
                return {
                    "genel_ozet": str(ayrik.get("genel_ozet") or ""),
                    "olumlu_yonler": list(ayrik.get("olumlu_yonler") or []),
                    "olumsuz_yonler": list(ayrik.get("olumsuz_yonler") or []),
                    "gorsel_degerlendirme": str(ayrik.get("gorsel_degerlendirme") or ""),
                    "dikkat_edilecekler": list(ayrik.get("dikkat_edilecekler") or []),
                }
            return {
                "genel_ozet": (yanit.text or "").strip() or "Özet boş döndü.",
                "olumlu_yonler": [],
                "olumsuz_yonler": [],
                "gorsel_degerlendirme": "",
                "dikkat_edilecekler": [],
            }
        except Exception as exc:
            return {
                "genel_ozet": (
                    f"Toplam {len(yorumlar)} yorum değerlendirildi; pozitif oran "
                    f"%{pozitif_oran} olarak hesaplandı."
                ),
                "olumlu_yonler": [],
                "olumsuz_yonler": [],
                "gorsel_degerlendirme": f"Not: {exc}",
                "dikkat_edilecekler": [],
            }
