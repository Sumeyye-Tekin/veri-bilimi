import base64
import csv
from datetime import datetime
import html
import json
from io import BytesIO
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PROJE_DIR = BASE_DIR.parent


def _env_dosyalarini_yukle() -> None:
    adaylar = [
        BASE_DIR / ".env",
        PROJE_DIR / ".env",
        PROJE_DIR.parent / ".env",
    ]
    for yol in adaylar:
        if not yol.exists():
            continue
        try:
            for satir in yol.read_text(encoding="utf-8").splitlines():
                temiz = satir.strip()
                if not temiz or temiz.startswith("#") or "=" not in temiz:
                    continue
                anahtar, deger = temiz.split("=", 1)
                anahtar = anahtar.strip().removeprefix("export ").strip()
                deger = deger.strip().strip('"').strip("'")
                if anahtar and deger:
                    os.environ.setdefault(anahtar, deger)
        except Exception:
            pass


_env_dosyalarini_yukle()

from analiz_motoru import YorumAnalizMotoru  # noqa: E402

try:
    from canli_degerlendirme import canli_ornek_degerlendir, referans_veri_seti_ozeti
except Exception:
    canli_ornek_degerlendir = None
    referans_veri_seti_ozeti = None

motor = YorumAnalizMotoru()

app = FastAPI(title="Müşteri Yorumları Duygu Analizi API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class YorumIstegi(BaseModel):
    yorum: str
    ozet_iste: bool = False


class TopluYorumIstegi(BaseModel):
    yorumlar: List[Any]
    ai_ozet: bool = True


class SentetikIstegi(BaseModel):
    adet: int = 100
    tohum: Optional[int] = None


class RaporIstegi(BaseModel):
    kaynak_url: Optional[str] = ""
    analiz_sonucu: Dict[str, Any]


YEDEK_ORNEK_SETLER: List[List[str]] = [
    [
        "Kahve makinesi çok şık duruyor, 30 saniyede ısıtıyor.",
        "Su haznesini doldurmak biraz zahmetli, kapağı dar.",
        "Kargo iki günde ulaştı, paketleme gayet sağlamdı.",
        "Süt köpürtücüsü beklediğim kadar yoğun köpük yapmıyor.",
        "Günlük kullanımda oldukça pratik ve sessiz çalışıyor.",
        "Fiyat performans açısından rakiplerinden önde.",
        "Kablosu biraz kısa ama tezgah yanında sorun olmuyor.",
        "Temizliği kolay, parçaları rahatça çıkıyor.",
        "İlk hafta beklediğimden daha iyi performans verdi.",
        "Genel olarak memnunum, tekrar tercih ederim.",
    ],
    [
        "Kablosuz kulaklık şarjı uzun gidiyor, ses netliği başarılı.",
        "Kulağımdan koşarken hafif kayabiliyor, farklı silikon uç şart.",
        "Bağlantı kopması yaşamadım, fiyatına göre iyi.",
        "Kutu içeriği eksiksiz geldi ama kablosu çok kısa.",
        "Mikrofon kalitesi görüşmelerde gayet anlaşılır.",
        "Gürültü engelleme orta seviyede, ofis için yeterli.",
        "Kılıfı kompakt ve cebe rahat sığıyor.",
        "Uzun kullanımda kulakta hafif baskı yapabiliyor.",
        "Eşleşme hızı çok başarılı, kutuyu açınca bağlanıyor.",
        "Kargo hızlıydı, kutuda ezilme yoktu.",
    ],
]

ornek_sayac = 0


def _puan_tr_format(puan: float) -> str:
    yuvarlanmis = round(puan, 2)
    if yuvarlanmis.is_integer():
        return str(int(yuvarlanmis))
    return f"{yuvarlanmis:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def _temiz_sayi(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        if np.isnan(val) or np.isinf(val):
            return "-"
        return round(float(val), 4)
    if isinstance(val, np.integer):
        return int(val)
    return val if val is not None else "-"


def _kural_ozet_uret(yorum: str) -> Optional[str]:
    metin = " ".join(str(yorum or "").split())
    k = metin.casefold()
    olumlu = any(x in k for x in ("güzel", "beğen", "kaliteli", "memnun", "başarılı", "harika", "iyi", "dayanıklı", "temizliği kolay", "hoş", "ferahlık", "kalıcılığı", "beklentimi karşıladı", "parasının karşılığını", "tavsiye", "hızlı teslimat", "kargo çok hızlı"))
    yeniden_alim = any(x in k for x in ("tekrar al", "yeniden al", "ikinciyi al"))
    tavsiye = "tavsiye" in k

    olumlu_aciklamalar = []
    renk_var = olumlu and "ren" in k
    kalite_var = olumlu and any(x in k for x in ("malzeme", "kalite", "kaliteli"))
    if renk_var and kalite_var:
        olumlu_aciklamalar.append("rengi ve malzeme kalitesi beğenilmiş")
    elif renk_var:
        olumlu_aciklamalar.append("rengi beğenilmiş")
    elif kalite_var:
        olumlu_aciklamalar.append("malzeme kalitesi beğenilmiş")
    kurulum_kolay = "kurulumu kolay" in k
    kullanim_pratik = any(x in k for x in ("kullanışlı", "pratik", "kullanımı kolay"))
    if olumlu and kurulum_kolay and kullanim_pratik:
        olumlu_aciklamalar.append("kurulumunun kolay ve günlük kullanımının pratik olduğu belirtilmiş")
    elif olumlu and kurulum_kolay:
        olumlu_aciklamalar.append("kurulumunun kolay olduğu belirtilmiş")
    elif olumlu and kullanim_pratik:
        olumlu_aciklamalar.append("kullanımının pratik olduğu belirtilmiş")
    if olumlu and "işimi görüyor" in k and not kullanim_pratik:
        olumlu_aciklamalar.append("günlük kullanımda işlevini yerine getiriyor")
    if olumlu and "dayanıklı" in k:
        olumlu_aciklamalar.append("uzun süredir kullanılıyor ve dayanıklı olduğu belirtiliyor" if "uzun süredir" in k else "dayanıklı olduğu belirtiliyor")
    if olumlu and "temizliği kolay" in k:
        olumlu_aciklamalar.append("temizliğinin kolay olduğu belirtiliyor")
    if olumlu and any(x in k for x in ("kalıcılığı", "hoş bir koku", "ferahlık")):
        olumlu_aciklamalar.append("kalıcılığı ve kokusu beğenilmiş")
    if olumlu and any(x in k for x in ("parasının karşılığını", "fiyatına göre", "fiyat performans")):
        if "beklentimi karşıladı" in k:
            olumlu_aciklamalar.append("beklentiyi karşıladığı ve fiyatına karşılık verdiği belirtiliyor")
        else:
            olumlu_aciklamalar.append("fiyatına karşılık verdiği belirtiliyor")

    if any(x in k for x in ("kargo", "kargoda", "paketleme", "teslimat")):
        if any(x in k for x in ("ezil", "hasar", "kırık", "ıslan", "berbat", "geç geldi", "sorun")):
            if "ezil" in k:
                sorun = "kargoda kutu ezilmiş; paketlemenin daha korunaklı olması gerekirdi"
            elif "geç geldi" in k:
                sorun = "teslimat geç gelmiş; kargo süreci hızlandırılabilir"
            else:
                sorun = "kargo veya paketleme sorunu yaşanmış; gönderi daha dikkatli hazırlanabilir"
            if olumlu_aciklamalar:
                return f"{'; ayrıca '.join(olumlu_aciklamalar)}; ancak {sorun}."
            return f"{sorun.capitalize()}."
        if olumlu:
            teslimat_ve_paketleme = []
            if any(x in k for x in ("hızlı teslimat", "kargo hızlı", "kargo çok hızlı")):
                teslimat_ve_paketleme.append("teslimatın hızlı olduğu")
            if "paketleme sağlam" in k or ("paketleme" in k and "özenli" in k):
                teslimat_ve_paketleme.append("paketlemenin sağlam ve özenli olduğu")
            if any(x in k for x in ("ferahlık kattı", "ferah bir", "ortama hoş")):
                teslimat_ve_paketleme.append("ortama ferahlık kattığı")
            if teslimat_ve_paketleme:
                madde = " ve ".join(teslimat_ve_paketleme) + " belirtiliyor."
                return madde[0].upper() + madde[1:]

    if any(x in k for x in ("parçası eksik", "parça eksik", "eksik geldi")):
        if any(x in k for x in ("müşteri hizmet", "yanıt alamadım", "cevap alamadım")):
            return "Parça eksik gönderilmiş, müşteri hizmetlerinden yanıt alınamamış."
        return "Ürün eksik parçayla gönderilmiş."

    if "kutudan eksiksiz çıktı" in k:
        ekler = []
        if "kurulumu basit" in k or "kurulumu kolay" in k:
            ekler.append("kurulumunun basit olduğu")
        if "performansı güçlü" in k:
            ekler.append("performansının güçlü bulunduğu")
        if "hızlı teslimat" in k:
            ekler.append("teslimatın hızlı gerçekleştiği")
        konular = ["kutudan eksiksiz çıktığı", *ekler]
        if len(konular) > 1:
            metin = ", ".join(konular[:-1]) + " ve " + konular[-1]
        else:
            metin = konular[0]
        return f"{metin.capitalize()} belirtiliyor."

    if any(x in k for x in ("çok sesli", "gürültülü", "rahatsız ediyor")):
        return "Motor sesi kullanım sırasında rahatsız edici bulunmuş."

    if olumlu_aciklamalar:
        aciklama = ", ayrıca ".join(olumlu_aciklamalar)
        ek = "; yeniden satın alınması düşünülüyor" if yeniden_alim else "; başkalarına tavsiye ediliyor" if tavsiye else ""
        return f"{aciklama[0].upper() + aciklama[1:]}{ek}."

    if any(x in k for x in ("şarj", "batarya")) and any(x in k for x in ("kısa", "çabuk bit", "dayanmıyor")):
        return "Şarj kısa sürede bitiyor; batarya süresi iyileştirilebilir."
    if any(x in k for x in ("bağlantı", "kopuyor", "kopma")) and any(x in k for x in ("kopuyor", "kopma", "sorun")):
        return "Bağlantı sık sık kopuyor; bağlantı kararlılığı iyileştirilmeli."
    if yeniden_alim:
        return "Ürünün yeniden satın alınması düşünülüyor."
    if tavsiye:
        return "Ürün başkalarına tavsiye ediliyor."
    if not metin:
        return None

    return None


def _tekil_ozet_uret(yorum: str, duygu: str) -> Optional[str]:
    if getattr(motor, "gemini_client", None):
        try:
            prompt = (
                "Aşağıdaki Türkçe müşteri yorumuna özel, doğal ve kısa bir değerlendirme yaz. "
                "Tek cümlede tam olarak neyin beğenildiğini veya hangi sorunun yaşandığını "
                "somutlaştır: örneğin renk/malzeme kalitesi, kullanım, fiyat ya da kargo ve paketleme. "
                "Yalnızca 'olumlu/olumsuz deneyim' gibi genel sözler kullanma; yorumdaki ayrıntıyı "
                "yansıt. Şikâyet açıkça bir iyileştirme önerisini destekliyorsa öneriyi kısaca ekle, "
                "aksi halde tavsiye uydurma. Yorumda olmayan neden, ürün özelliği veya sonuç ekleme. "
                "Yorum hem beğeni hem şikâyet içeriyorsa ikisini de aynı cümlede kısaca belirt. "
                "Uzun yorumlarda ana beğeni ve ana şikâyeti seç, diğer ayrıntıları sıralama. "
                "Müşteri diye başlama ve müşteriden özne olarak söz etme; üçüncü kişi/edilgen anlatım kullan. "
                "Sadece değerlendirme cümlesini döndür; duygu etiketini tekrar etme.\n"
                f"Duygu analizi: {duygu}\n"
                f'Yorum: "{yorum}"'
            )
            yanit = motor._gemini_cagri_retry(prompt)
            metin = (getattr(yanit, "text", None) or "").strip()
            if metin:
                return metin
        except Exception:
            pass
    return _kural_ozet_uret(yorum)


def _tekil_analiz_calistir(yorum: str, ozet_iste: bool = False) -> Dict[str, Any]:
    sonuc = dict(motor.tek_yorum_analiz(yorum, gemini_destek=True))
    duygu = sonuc.get("duygu") or "Belirsiz"
    sonuc.setdefault("yorum_ham", yorum)
    sonuc.setdefault("yorum_temiz", motor.metin_temizle(yorum))
    sonuc.setdefault("guven_skoru", None)
    sonuc.setdefault("karar_kaynagi", "ML Model")
    sonuc["ai_ozet"] = _tekil_ozet_uret(yorum, duygu) if ozet_iste else None
    return sonuc


def _toplu_analiz_calistir(yorumlar: List[str], ai_ozet: bool = True) -> Dict[str, Any]:
    sonuc = dict(motor.toplu_yorum_analiz(yorumlar, ai_ozet=ai_ozet))
    detaylar = list(sonuc.get("detaylar") or [])
    toplam = len(detaylar)
    if toplam:
        poz = sum(1 for d in detaylar if d.get("duygu") == "Pozitif")
        neg = sum(1 for d in detaylar if d.get("duygu") == "Negatif")
        bel = sum(1 for d in detaylar if d.get("duygu") == "Belirsiz")
        karisik = sum(1 for d in detaylar if d.get("duygu") == "Karışık")
        poz_oran = round((poz / toplam) * 100, 1)
        neg_oran = round((neg / toplam) * 100, 1)
        karisik_oran = round((karisik / toplam) * 100, 1)
        bel_oran = round((bel / toplam) * 100, 1)
        oranlar = [poz_oran, neg_oran, karisik_oran, bel_oran]
        sayilar = [poz, neg, karisik, bel]
        en_buyuk = max(range(4), key=lambda i: sayilar[i])
        oranlar[en_buyuk] = round(oranlar[en_buyuk] + 100 - sum(oranlar), 1)
        poz_oran, neg_oran, karisik_oran, bel_oran = oranlar
        sonuc["toplam_yorum"] = toplam
        sonuc["degerlendirilen_yorum"] = toplam
        sonuc["pozitif_sayisi"] = poz
        sonuc["negatif_sayisi"] = neg
        sonuc["karisik_sayisi"] = karisik
        sonuc["belirsiz_sayisi"] = bel
        sonuc["pozitif_oran"] = poz_oran
        sonuc["negatif_oran"] = neg_oran
        sonuc["karisik_oran"] = karisik_oran
        sonuc["belirsiz_oran"] = bel_oran
    if ai_ozet:
        rapor = dict(sonuc.get("ai_rapor") or {})

        def yorum_maddeleri(etiket: str) -> List[str]:
            maddeler: List[str] = []
            for detay in detaylar:
                if detay.get("duygu") == etiket:
                    metin = " ".join(str(detay.get("yorum_ham") or "").split())
                    madde = _kural_ozet_uret(metin) if metin else None
                    if madde and madde not in maddeler:
                        maddeler.append(madde)
                for konu in detay.get("konu_duygulari") or []:
                    if isinstance(konu, dict) and konu.get("duygu") == etiket:
                        madde = f"{konu.get('konu', 'Konu')}: {etiket.lower()} değerlendirme"
                        if madde not in maddeler:
                            maddeler.append(madde)
                if len(maddeler) >= 5:
                    break
            return maddeler

        if not rapor.get("olumlu_yonler"):
            rapor["olumlu_yonler"] = yorum_maddeleri("Pozitif")
        if not rapor.get("olumsuz_yonler"):
            rapor["olumsuz_yonler"] = yorum_maddeleri("Negatif")
        if not rapor.get("dikkat_edilecekler"):
            tavsiyeler = []
            if rapor["olumsuz_yonler"]:
                tavsiyeler.append("Olumsuz yorumlarda tekrar eden sorunları inceleyip ürün veya teslimat sürecinde iyileştirme yapın.")
            if int(sonuc.get("karisik_sayisi", 0)):
                tavsiyeler.append("Karışık yorumlardaki olumlu ve olumsuz konuları ayrı ayrı takip edin.")
            if not tavsiyeler and rapor["olumlu_yonler"]:
                tavsiyeler.append("Olumlu yorumlarda öne çıkan özellikleri koruyup benzer müşteri deneyimini sürdürün.")
            rapor["dikkat_edilecekler"] = tavsiyeler
        if not rapor.get("genel_ozet"):
            rapor["genel_ozet"] = (
                f"İncelenen {toplam} yorumun %{sonuc.get('pozitif_oran', 0)} kadarı olumlu, "
                f"%{sonuc.get('negatif_oran', 0)} kadarı olumsuz; "
                f"%{sonuc.get('karisik_oran', 0)} kadarı karışık."
            )
        sonuc["ai_rapor"] = rapor
    return sonuc


def _canli_model_ozeti_hesapla(detaylar: List[Dict[str, Any]]) -> Dict[str, Any]:
    yorum_metinleri = [
        str(d.get("yorum_ham") or d.get("yorum") or "").strip()
        for d in detaylar
        if str(d.get("yorum_ham") or d.get("yorum") or "").strip()
    ]
    if canli_ornek_degerlendir is not None and yorum_metinleri:
        try:
            paket = canli_ornek_degerlendir(yorum_metinleri)
            if isinstance(paket, dict) and paket.get("model_karsilastirma"):
                return paket
        except Exception:
            pass

    poz_say = sum(1 for d in detaylar if d.get("duygu") == "Pozitif")
    neg_say = sum(1 for d in detaylar if d.get("duygu") == "Negatif")
    bel_say = sum(1 for d in detaylar if d.get("duygu") == "Belirsiz")
    karisik_say = sum(1 for d in detaylar if d.get("duygu") == "Karışık")
    net = poz_say + neg_say
    poz_oran = round((poz_say / len(detaylar)) * 100, 1) if detaylar else 0.0
    return {
        "toplam": len(detaylar),
        "pozitif_sayisi": poz_say,
        "negatif_sayisi": neg_say,
        "belirsiz_sayisi": bel_say,
        "karisik_sayisi": karisik_say,
        "pozitif_oran": round((poz_say / net) * 100, 1) if net else 0.0,
        "negatif_oran": round((neg_say / net) * 100, 1) if net else 0.0,
        "model_karsilastirma": [{
            "model": getattr(motor, "model_dosyasi", "en_iyi_duygu_modeli.joblib"),
            "mod": "Canlı Dağılım (Belirsiz Hariç)",
            "accuracy": "-",
            "precision": "-",
            "recall": "-",
            "f1_score": "-",
            "poz_oran": f"%{poz_oran}",
        }],
    }


def _istatistik_ve_korelasyon_hesapla(detaylar: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not detaylar:
        return {}
    net_detaylar = [d for d in detaylar if d.get("duygu") in ("Pozitif", "Negatif")]
    duygu_num = np.array([1.0 if d.get("duygu") == "Pozitif" else 0.0 for d in net_detaylar]) if net_detaylar else np.array([])
    karakter = np.array([float(len(str(d.get("yorum_ham") or d.get("yorum") or ""))) for d in detaylar])
    kelime = np.array([float(len(str(d.get("yorum_ham") or d.get("yorum") or "").split())) for d in detaylar])
    net_karakter = np.array([float(len(str(d.get("yorum_ham") or d.get("yorum") or ""))) for d in net_detaylar])
    net_kelime = np.array([float(len(str(d.get("yorum_ham") or d.get("yorum") or "").split())) for d in net_detaylar])
    guven = np.array([
        float(d["guven_skoru"]) if isinstance(d.get("guven_skoru"), (int, float)) else np.nan
        for d in detaylar
    ])
    net_guven = np.array([
        float(d["guven_skoru"]) if isinstance(d.get("guven_skoru"), (int, float)) else np.nan
        for d in net_detaylar
    ])

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> str:
        n = min(len(a), len(b))
        if n < 2:
            return "-"
        aa, bb = a[:n], b[:n]
        mask = np.isfinite(aa) & np.isfinite(bb)
        if mask.sum() < 2 or np.std(aa[mask]) == 0 or np.std(bb[mask]) == 0:
            return "-"
        return f"{float(np.corrcoef(aa[mask], bb[mask])[0, 1]):.4f}"

    def _safe_slope(x: np.ndarray, y: np.ndarray) -> str:
        n = min(len(x), len(y))
        if n < 2:
            return "-"
        xx, yy = x[:n], y[:n]
        mask = np.isfinite(xx) & np.isfinite(yy)
        if mask.sum() < 2 or np.var(xx[mask]) == 0:
            return "-"
        egim, _ = np.polyfit(xx[mask], yy[mask], 1)
        return f"{float(egim):.4f}"

    gecerli_guven = guven[np.isfinite(guven)]
    return {
        "karakter_ort": f"{float(np.mean(karakter)):.2f}",
        "karakter_var": f"{float(np.var(karakter)):.2f}",
        "karakter_std": f"{float(np.std(karakter)):.2f}",
        "kelime_ort": f"{float(np.mean(kelime)):.2f}",
        "kelime_var": f"{float(np.var(kelime)):.2f}",
        "kelime_std": f"{float(np.std(kelime)):.2f}",
        "guven_ort": f"{float(np.mean(gecerli_guven)) * 100:.1f}%" if gecerli_guven.size else "-",
        "guven_sayisi": int(gecerli_guven.size),
        "guven_var": f"{float(np.var(gecerli_guven)):.4f}" if gecerli_guven.size else "-",
        "corr_karakter_kelime": _safe_corr(karakter, kelime),
        "corr_karakter_duygu": _safe_corr(net_karakter, duygu_num),
        "corr_guven_duygu": _safe_corr(net_guven, duygu_num),
        "reg_karakter_duygu": _safe_slope(net_karakter, duygu_num),
        "reg_guven_duygu": _safe_slope(net_guven, duygu_num),
    }


def _mevcut_analiz_grafikleri_uret(sonuc: Dict[str, Any], detaylar: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    grafikler: List[Dict[str, str]] = []
    toplam = len(detaylar) if detaylar else int(sonuc.get("toplam_yorum", 0))
    poz_say = sum(1 for d in detaylar if d.get("duygu") == "Pozitif") if detaylar else int(sonuc.get("pozitif_sayisi", 0))
    neg_say = sum(1 for d in detaylar if d.get("duygu") == "Negatif") if detaylar else int(sonuc.get("negatif_sayisi", 0))
    bel_say = sum(1 for d in detaylar if d.get("duygu") == "Belirsiz") if detaylar else int(sonuc.get("belirsiz_sayisi", 0))
    karisik_say = sum(1 for d in detaylar if d.get("duygu") == "Karışık") if detaylar else int(sonuc.get("karisik_sayisi", 0))
    net = poz_say + neg_say
    poz_oran = round((poz_say / toplam) * 100, 1) if toplam else 0.0
    neg_oran = round((neg_say / toplam) * 100, 1) if toplam else 0.0
    karisik_oran = round((karisik_say / toplam) * 100, 1) if toplam else 0.0
    bel_oran = round((bel_say / toplam) * 100, 1) if toplam else 0.0
    if toplam:
        oranlar = [poz_oran, neg_oran, karisik_oran, bel_oran]
        sayilar = [poz_say, neg_say, karisik_say, bel_say]
        en_buyuk = max(range(4), key=lambda i: sayilar[i])
        oranlar[en_buyuk] = round(oranlar[en_buyuk] + 100 - sum(oranlar), 1)
        poz_oran, neg_oran, karisik_oran, bel_oran = oranlar
    puan_5 = round((poz_say / net) * 5.0, 2) if net else 0.0
    puan_str = _puan_tr_format(puan_5)

    guncel_ozet = motor.guncel_analiz_grafigi_uret({
        "toplam_yorum": toplam,
        "pozitif_sayisi": poz_say,
        "negatif_sayisi": neg_say,
        "belirsiz_sayisi": bel_say,
        "karisik_sayisi": karisik_say,
        "pozitif_oran": poz_oran,
        "negatif_oran": neg_oran,
        "karisik_oran": karisik_oran,
    })
    if guncel_ozet:
        grafikler.append(guncel_ozet)

    # Confidence imputation (0.5) is useful only for a display fallback and
    # must not be presented as an observed correlation in the report.
    return grafikler


def _rapor_html_uret(sonuc: Dict[str, Any], kaynak_url: str = "") -> str:
    detaylar = list(sonuc.get("detaylar") or [])
    toplam = len(detaylar) if detaylar else int(sonuc.get("toplam_yorum", 0))
    say = {
        "Olumlu": int(sonuc.get("pozitif_sayisi", 0)),
        "Olumsuz": int(sonuc.get("negatif_sayisi", 0)),
        "Karisik": int(sonuc.get("karisik_sayisi", 0)),
        "Belirsiz": int(sonuc.get("belirsiz_sayisi", 0)),
    }
    oran = {ad: (adet * 100 / toplam if toplam else 0.0) for ad, adet in say.items()}
    if toplam:
        oran[max(oran, key=oran.get)] += 100.0 - sum(oran.values())
    net = say["Olumlu"] + say["Olumsuz"]
    puan = _puan_tr_format(say["Olumlu"] * 5 / net if net else 0)

    metin_detaylari = [(d, str(d.get("yorum_ham") or d.get("yorum") or "").strip()) for d in detaylar]
    metin_detaylari = [(d, m) for d, m in metin_detaylari if m]
    karakter = [len(m) for _, m in metin_detaylari]
    kelime = [len(m.split()) for _, m in metin_detaylari]
    guven = [float(d["guven_skoru"]) for d in detaylar
             if isinstance(d.get("guven_skoru"), (int, float))
             and np.isfinite(float(d["guven_skoru"]))
             and 0 <= float(d["guven_skoru"]) <= 1]
    ort_karakter = f"{np.mean(karakter):.1f}" if karakter else "-"
    med_karakter = f"{np.median(karakter):.1f}" if karakter else "-"
    ort_kelime = f"{np.mean(kelime):.1f}" if kelime else "-"
    med_kelime = f"{np.median(kelime):.1f}" if kelime else "-"
    ort_guven = f"%{np.mean(guven) * 100:.1f}" if guven else "Hesaplanamadi"
    med_guven = f"%{np.median(guven) * 100:.1f}" if guven else "Hesaplanamadi"
    std_guven = f"{np.std(guven) * 100:.1f} puan" if guven else "Hesaplanamadi"

    gruplar: Dict[str, List[int]] = {ad: [] for ad in say}
    for d, metin in metin_detaylari:
        words = len(metin.split())
        raw = str(d.get("duygu", "Belirsiz"))
        if raw == "Pozitif":
            key = "Olumlu"
        elif raw == "Negatif":
            key = "Olumsuz"
        elif raw.startswith("Kar"):
            key = "Karisik"
        else:
            key = "Belirsiz"
        gruplar[key].append(words)

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    labels = list(say)
    bars = ax.bar(labels, [say[x] for x in labels], color=["#10b981", "#ef4444", "#8b5cf6", "#f59e0b"])
    ax.set_title(f"Girilen yorumlarin duygu dagilimi (n={toplam})")
    ax.set_ylabel("Yorum sayisi")
    ax.set_ylim(0, max(list(say.values()) + [1]) * 1.25)
    for bar, label in zip(bars, labels):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{say[label]} ({oran[label]:.1f}%)", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    dagilim_grafik = base64.b64encode(buf.getvalue()).decode("ascii")

    uzunluk_grafik = ""
    if kelime:
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        bins = min(15, max(5, int(np.ceil(np.sqrt(len(kelime))))) )
        ax.hist(kelime, bins=bins, color="#2563eb", edgecolor="white")
        ax.set_title(f"Girilen yorumlardaki kelime sayisi dagilimi (n={len(kelime)})")
        ax.set_xlabel("Yorum basina kelime")
        ax.set_ylabel("Yorum sayisi")
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        plt.close(fig)
        uzunluk_grafik = base64.b64encode(buf.getvalue()).decode("ascii")

    guven_grafik = ""
    if guven:
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        ax.hist([x * 100 for x in guven], bins=min(10, max(3, int(np.ceil(np.sqrt(len(guven)))))), color="#0f766e", edgecolor="white")
        ax.set_title(f"Guven skoru dagilimi (skorlu yorum n={len(guven)})")
        ax.set_xlabel("Guven skoru (%)")
        ax.set_ylabel("Yorum sayisi")
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        plt.close(fig)
        guven_grafik = base64.b64encode(buf.getvalue()).decode("ascii")

    class_rows = "".join(
        f"<tr><td>{ad}</td><td>{say[ad]}</td><td>%{oran[ad]:.1f}</td>"
        f"<td>{np.mean(gruplar[ad]):.1f}</td></tr>" if gruplar[ad]
        else f"<tr><td>{ad}</td><td>{say[ad]}</td><td>%{oran[ad]:.1f}</td><td>-</td></tr>"
        for ad in labels
    )
    tarih = datetime.now().strftime("%d.%m.%Y %H:%M")
    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1"><title>Toplu yorum raporu</title>
    <style>body{{font:15px Arial,sans-serif;background:#f1f5f9;color:#102039;margin:24px}}main{{max-width:980px;margin:auto;background:#fff;padding:24px;border-radius:12px}}section{{border:1px solid #ccd6e3;border-radius:10px;padding:16px;margin-top:16px}}.grid{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}}.kpi{{min-width:0;background:#f8fafc;border:1px solid #dbe3ee;border-radius:8px;padding:9px;font-size:13px}}.v{{font-size:18px;font-weight:bold;margin-top:5px;overflow-wrap:anywhere}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}figure{{margin:10px 0;background:#f8fafc;border:1px solid #dbe3ee;border-radius:8px;padding:8px}}img{{width:100%;height:auto}}small{{color:#526176}}table{{border-collapse:collapse;width:100%;margin-top:12px}}td,th{{border:1px solid #cbd5e1;padding:8px;text-align:left}}th{{background:#f1f5f9}}@media(max-width:700px){{.grid{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}</style></head><body><main>
    <h1>Toplu yorum analiz raporu</h1><small>{tarih} | Bu rapor yalnizca bu analize eklenen {toplam} yorumu kapsar.</small>
    <section><h2>Yorum dagilimi</h2><div class="grid">
    <div class="kpi">Toplam yorum<div class="v">{toplam}</div></div>
    <div class="kpi">Olumlu<div class="v">{say['Olumlu']} (%{oran['Olumlu']:.1f})</div></div>
    <div class="kpi">Olumsuz<div class="v">{say['Olumsuz']} (%{oran['Olumsuz']:.1f})</div></div>
    <div class="kpi">Karisik<div class="v">{say['Karisik']} (%{oran['Karisik']:.1f})</div></div>
    <div class="kpi">Belirsiz<div class="v">{say['Belirsiz']} (%{oran['Belirsiz']:.1f})</div></div></div>
    <p><b>Net puan: {puan}/5.</b> Yalnizca olumlu ve olumsuz yorumlar kullanildi ({net} yorum); karisik ve belirsiz yorumlar paydadan cikarildi.</p>
    <h3>Dagilim ve metin uzunlugu</h3><div class="plots"><figure><img src="data:image/png;base64,{dagilim_grafik}" alt="Girilen yorumlarin duygu dagilimi"></figure>{f'<figure><img src="data:image/png;base64,{uzunluk_grafik}" alt="Girilen yorumlarin kelime sayisi dagilimi"></figure>' if uzunluk_grafik else ''}{f'<figure><img src="data:image/png;base64,{guven_grafik}" alt="Skor hesaplanan yorumlarin guven dagilimi"></figure>' if guven_grafik else ''}</div>
    <h3>Yorum uzunlugu ve guven ozeti</h3><table><tr><th>Olcum</th><th>Sonuc</th><th>Olcum</th><th>Sonuc</th></tr>
    <tr><td>Ortalama karakter</td><td>{ort_karakter}</td><td>Medyan karakter</td><td>{med_karakter}</td></tr>
    <tr><td>Ortalama kelime</td><td>{ort_kelime}</td><td>Medyan kelime</td><td>{med_kelime}</td></tr>
    <tr><td>Ortalama guven</td><td>{ort_guven} ({len(guven)}/{toplam} skorlu yorum)</td><td>Medyan guven / std sapma</td><td>{med_guven} / {std_guven}</td></tr>
    <tr><td>Net yorum sayisi</td><td>{net}</td><td>Olumlu-negatif farki</td><td>{say['Olumlu'] - say['Olumsuz']}</td></tr></table>
    <h3>Duygu kategorisine gore ortalama kelime sayisi</h3><table><tr><th>Kategori</th><th>Adet</th><th>Oran</th><th>Ortalama kelime</th></tr>{class_rows}</table>
    <small>Oranlar yalnizca bu toplu analizdeki yorumlarin toplam sayisina bolunmustur. Uzunluk olculeri ham yorum metninden hesaplanmistir.</small></section></main></body></html>"""


HTML_ARAYUZ = r"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Müşteri Yorumu Duygu Analizi</title>
    <style>
        *, *::before, *::after { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: #f1f5f9; color: #0f172a; margin: 0; padding: 32px 16px; display: flex; justify-content: center; }
        .card { width: 100%; max-width: 780px; background: #fff; border-radius: 20px; padding: 32px; border: 1px solid #e2e8f0; box-shadow: 0 12px 32px rgba(15,23,42,.06); }
        .tabs { display: flex; gap: 8px; margin-bottom: 18px; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; }
        .tab-btn { background: #f8fafc; color: #475569; border: 1px solid #e2e8f0; padding: 8px 16px; border-radius: 10px; font-weight: 600; cursor: pointer; }
        .tab-btn.active { background: #2563eb; color: #fff; border-color: #2563eb; }
        .toolbar { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
        .chips { display: flex; gap: 8px; flex-wrap: wrap; }
        .chip { background: #f8fafc; border: 1px solid #e2e8f0; padding: 6px 12px; border-radius: 999px; font-size: 12.5px; cursor: pointer; }
        .chip:hover { background: #eff6ff; border-color: #bfdbfe; color: #2563eb; }
        textarea { width: 100%; min-height: 140px; padding: 14px; border: 1.5px solid #cbd5e1; border-radius: 12px; font-size: 14.5px; resize: vertical; }
        .actions { display: flex; justify-content: space-between; align-items: center; margin-top: 14px; gap: 12px; flex-wrap: wrap; }
        .submit-btn { background: #2563eb; color: #fff; border: none; padding: 11px 24px; border-radius: 10px; font-weight: 600; cursor: pointer; }
        .submit-btn:disabled { background: #94a3b8; cursor: not-allowed; }
        .download-btn { background: #0f172a; color: #fff; border: none; padding: 10px 18px; border-radius: 10px; font-weight: 600; cursor: pointer; margin-top: 14px; }
        .result { display: none; margin-top: 22px; padding: 20px; border-radius: 14px; border: 1px solid #cbd5e1; background: #f8fafc; }
        .stats-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px; }
        .stat-box { min-width: 0; background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 9px 6px; text-align: center; font-size: 12px; }
        .stat-val { font-size: 17px; font-weight: 700; overflow-wrap: anywhere; }
        .badge { display: inline-block; padding: 7px 14px; border-radius: 9px; font-weight: 700; }
        .pos { background: #dcfce7; color: #166534; }
        .neg { background: #fee2e2; color: #991b1b; }
        .mixed { background: #ede9fe; color: #5b21b6; }
        .uns { background: #fef3c7; color: #92400e; }
        .bar-bg { width: 100%; height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin-top: 6px; }
        .bar-fill { height: 100%; background: #2563eb; }
        .summary-box { margin-top: 12px; background: #fff; border: 1px solid #e2e8f0; border-left: 4px solid #2563eb; border-radius: 8px; padding: 12px 14px; }
        .note-box { margin-top: 10px; background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 8px; padding: 10px 12px; font-size: 13px; }
        pre { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px; white-space: pre-wrap; font-size: 12.5px; }
        .hata { color: #b91c1c; font-weight: 600; margin-top: 10px; font-size: 13px; }
        @media (max-width: 620px) { .stats-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    </style>
</head>
<body>
<main class="card">
    <h1 style="margin:0 0 6px 0;font-size:22px">Müşteri Yorumu Duygu Analizi</h1>
    <p style="margin:0 0 18px 0;color:#64748b;font-size:14px">Tekil veya toplu müşteri yorumlarını analiz edin; belirsiz yorumlar orandan düşülerek net puan hesaplanır.</p>
    <div class="tabs">
        <button type="button" class="tab-btn active" id="tabTekil" onclick="sekmeDegistir('tekil')">Tekil Yorum</button>
        <button type="button" class="tab-btn" id="tabToplu" onclick="sekmeDegistir('toplu')">Toplu Yorum &amp; AI Özet</button>
    </div>
    <div id="panelTekil">
        <div class="toolbar">
            <div class="chips">
                <button type="button" class="chip" onclick="ornekSec('olumlu')">+ Olumlu Örnek</button>
                <button type="button" class="chip" onclick="ornekSec('olumsuz')">- Olumsuz Örnek</button>
            </div>
            <button type="button" class="chip" onclick="temizleTekil()">Temizle</button>
        </div>
        <textarea id="yorumInput" placeholder="Yorum yazın..."></textarea>
        <div class="actions">
            <label><input type="checkbox" id="ozetCheckbox" checked> Kısa yorum değerlendirmesi oluştur</label>
            <button type="button" class="submit-btn" id="analizBtn" onclick="analizEt()">Analiz Et</button>
        </div>
        <section class="result" id="sonucKart">
            <span class="badge" id="duyguRozet"></span>
            <div style="margin-top:10px">Güven Oranı: <strong id="guvenYuzde">-</strong><div class="bar-bg"><div class="bar-fill" id="guvenBar" style="width:0%"></div></div></div>
            <div class="summary-box" id="yorumDegerlendirmeKutu" style="margin-top:10px;display:none"><b>Yorumun kısa değerlendirmesi:</b> <span id="yorumDegerlendirmeMetni"></span></div>
        </section>
        <div class="hata" id="tekilHata"></div>
    </div>
    <div id="panelToplu" style="display:none">
        <div class="toolbar">
            <div class="chips">
                <button type="button" class="chip" id="ornekCekBtn" onclick="aiOrnekCek()">Farklı Yorum Oluştur</button>
                <button type="button" class="chip" id="sentetikBtn" onclick="rastgeleYorumDoldur()">Rastgele Yorum Oluştur</button>
            </div>
            <button type="button" class="chip" onclick="temizleToplu()">Temizle</button>
        </div>
        <textarea id="topluInput" placeholder="Her satira bir yorum yazin. Tek bir yorumu birden fazla satirda yaziyorsaniz yorumlar arasina bos satir birakin."></textarea>
        <small style="display:block;color:#64748b;margin:5px 2px 10px">Bos satir, yeni bir yorumu baslatir. Bos satir yoksa her dolu satir ayri yorum sayilir.</small>
        <div class="actions">
            <label><input type="checkbox" id="topluAiCheckbox" checked> AI özet (olumlu / olumsuz / genel değerlendirme)</label>
            <button type="button" class="submit-btn" id="topluBtn" onclick="topluAnalizEt()">Toplu Analiz Et</button>
        </div>
        <section class="result" id="topluSonucKart">
            <div class="stats-grid">
                <div class="stat-box"><div class="stat-val" id="statToplam">0</div><div>Toplam Yorum</div></div>
                <div class="stat-box"><div class="stat-val" id="statPozitif" style="color:#166534">%0</div><div>Olumlu Oran</div></div>
                <div class="stat-box"><div class="stat-val" id="statNegatif" style="color:#991b1b">%0</div><div>Olumsuz Oran</div></div>
                <div class="stat-box"><div class="stat-val" id="statKarisik" style="color:#6d28d9">0</div><div>Karışık</div></div>
                <div class="stat-box"><div class="stat-val" id="statBelirsiz" style="color:#92400e">0</div><div>Belirsiz</div></div>
            </div>
            <div class="summary-box" id="aiRaporKutu" style="display:none">
                <div style="font-size:11.5px;font-weight:700;color:#2563eb;text-transform:uppercase;margin-bottom:4px">Genel Değerlendirme</div>
                <div id="aiGenelOzet"></div>
                <h4 style="margin:10px 0 4px 0;font-size:13.5px">Öne Çıkan Olumlu Yönler</h4>
                <ul id="aiOlumluListe" style="margin:0;padding-left:18px;font-size:13.5px"></ul>
                <h4 style="margin:10px 0 4px 0;font-size:13.5px">Öne Çıkan Olumsuz Yönler</h4>
                <ul id="aiOlumsuzListe" style="margin:0;padding-left:18px;font-size:13.5px"></ul>
                <div class="note-box" id="aiDikkatKutu" style="display:none">
                    <strong>Dikkat Edilecekler:</strong>
                    <ul id="aiDikkatListe" style="margin:4px 0 0 0;padding-left:18px"></ul>
                </div>
            </div>
            <div id="raporIndirRow" style="display:none">
                <button type="button" class="download-btn" onclick="raporIndir()">Değerlendirme Raporunu İndir (.html)</button>
            </div>
        </section>
        <div class="hata" id="topluHata"></div>
    </div>
</main>
<script>
let sonTopluSonuc = null;
let sonAnalizModu = 'manuel';
function sekmeDegistir(s){
    const t = s === 'tekil';
    document.getElementById('tabTekil').classList.toggle('active', t);
    document.getElementById('tabToplu').classList.toggle('active', !t);
    document.getElementById('panelTekil').style.display = t ? 'block' : 'none';
    document.getElementById('panelToplu').style.display = t ? 'none' : 'block';
}
const yorumOrnekleri = {
    olumlu: [
        'Kargo hızlıydı, paketleme özenliydi ve ürün sağlam ulaştı.',
        'Ürün beklediğimden kaliteli çıktı, günlük kullanımda çok pratik.',
        'Kurulumu kolay, sessiz çalışıyor ve fiyatına göre başarılı.',
        'Rengi ve malzeme kalitesi güzel; tekrar almayı düşünüyorum.',
        'Teslimat hızlı, ürün sorunsuz ve kullanışlı.'
    ],
    olumsuz: [
        'Ürün kutusu ezik geldi ve içinden eksik parça çıktı, hiç memnun kalmadım.',
        'İlk haftada bozuldu, servis de sorunu çözmeden geri gönderdi.',
        'Kargo geç geldi, kutu hasarlıydı ve ürün çizilmiş çıktı.',
        'Şarjı çok kısa gidiyor, bağlantısı da sürekli kopuyor.',
        'Malzeme kalitesi zayıf; birkaç kullanımda parçası kırıldı.'
    ]
};
const yorumOrnekSira = { olumlu: -1, olumsuz: -1 };
function ornekSec(tur){
    const liste = yorumOrnekleri[tur];
    yorumOrnekSira[tur] = (yorumOrnekSira[tur] + 1) % liste.length;
    document.getElementById('yorumInput').value = liste[yorumOrnekSira[tur]];
}
function temizleTekil(){ document.getElementById('yorumInput').value = ''; document.getElementById('sonucKart').style.display = 'none'; document.getElementById('yorumDegerlendirmeKutu').style.display = 'none'; document.getElementById('yorumDegerlendirmeMetni').textContent = ''; document.getElementById('tekilHata').textContent = ''; }
function temizleToplu(){ document.getElementById('topluInput').value = ''; document.getElementById('topluSonucKart').style.display = 'none'; document.getElementById('topluHata').textContent = ''; sonTopluSonuc = null; sonAnalizModu = 'manuel'; }
function listeDoldur(id, arr){ const el = document.getElementById(id); el.replaceChildren(); const list = Array.isArray(arr) && arr.length ? arr : ['Belirgin madde bulunamadı.']; list.forEach(x => { const li = document.createElement('li'); li.textContent = String(x); el.appendChild(li); }); }
async function guvenliJson(r){ const txt = await r.text(); try { return JSON.parse(txt); } catch { return { detail: txt || 'Geçersiz yanıt' }; } }
async function aiOrnekCek(){
    const hataEl = document.getElementById('topluHata'); hataEl.textContent = '';
    const r = await fetch('/sentetik-yorum', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({adet:10}) });
    const d = await guvenliJson(r);
    if(!r.ok){ hataEl.textContent = d.detail || 'Örnek yorum alınamadı.'; return; }
    sonAnalizModu = 'ornek10';
    document.getElementById('topluInput').value = (d.yorumlar || []).slice(0,10).join('\n');
}
async function rastgeleYorumDoldur(){
    const hataEl = document.getElementById('topluHata'); hataEl.textContent = '';
    const r = await fetch('/sentetik-yorum', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({adet:100}) });
    const d = await guvenliJson(r);
    if(!r.ok){ hataEl.textContent = d.detail || 'Çoklu yorum oluşturulamadı.'; return; }
    sonAnalizModu = 'coklu100';
    document.getElementById('topluInput').value = (d.yorumlar || []).slice(0,100).join('\n');
}
async function analizEt(){
    const hataEl = document.getElementById('tekilHata'); hataEl.textContent = '';
    const yorum = document.getElementById('yorumInput').value.trim(); if(!yorum) return;
    const btn = document.getElementById('analizBtn'); btn.disabled = true; btn.textContent = 'Analiz ediliyor...';
    try {
        const r = await fetch('/analiz', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({yorum, ozet_iste:document.getElementById('ozetCheckbox').checked}) });
        const d = await guvenliJson(r);
        if(!r.ok){ hataEl.textContent = d.detail || 'Analiz hatası.'; return; }
        const duygu = d.duygu || 'Belirsiz';
        const rozet = document.getElementById('duyguRozet');
        const bar = document.getElementById('guvenBar');
        if(duygu === 'Pozitif'){ rozet.className = 'badge pos'; rozet.textContent = 'Pozitif Yorum'; bar.style.background = '#10b981'; }
        else if(duygu === 'Negatif'){ rozet.className = 'badge neg'; rozet.textContent = 'Negatif Yorum'; bar.style.background = '#ef4444'; }
        else if(duygu === 'Karışık'){ rozet.className = 'badge mixed'; rozet.textContent = 'Karışık Yorum'; bar.style.background = '#8b5cf6'; }
        else { rozet.className = 'badge uns'; rozet.textContent = 'Belirsiz Yorum'; bar.style.background = '#f59e0b'; }
        const g = typeof d.guven_skoru === 'number' ? (d.guven_skoru * 100).toFixed(1) : null;
        document.getElementById('guvenYuzde').textContent = g !== null ? '%' + g : '-';
        bar.style.width = (g || 0) + '%';
        const ozetKutusu = document.getElementById('yorumDegerlendirmeKutu');
        const ozet = typeof d.ai_ozet === 'string' ? d.ai_ozet.trim() : '';
        document.getElementById('yorumDegerlendirmeMetni').textContent = ozet;
        ozetKutusu.style.display = ozet ? 'block' : 'none';
        document.getElementById('sonucKart').style.display = 'block';
    } catch (e) { hataEl.textContent = 'Bağlantı hatası: ' + e.message; }
    finally { btn.disabled = false; btn.textContent = 'Analiz Et'; }
}
async function topluAnalizEt(){
    const hataEl = document.getElementById('topluHata'); hataEl.textContent = '';
    const ham = document.getElementById('topluInput').value.replace(/\r\n/g, '\n').trim();
    const yorumlar = /\n[ \t]*\n/.test(ham)
        ? ham.split(/\n[ \t]*\n+/).map(blok => blok.split('\n').map(x=>x.trim()).filter(Boolean).join(' ')).filter(Boolean)
        : ham.split('\n').map(x=>x.trim()).filter(Boolean);
    if(!yorumlar.length) return;
    const btn = document.getElementById('topluBtn'); btn.disabled = true; btn.textContent = 'Analiz ediliyor...';
    try {
        const r = await fetch('/toplu-analiz', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({yorumlar, ai_ozet:document.getElementById('topluAiCheckbox').checked}) });
        const d = await guvenliJson(r);
        if(!r.ok){ hataEl.textContent = d.detail || 'Toplu analiz hatası.'; return; }
        sonTopluSonuc = d;
        const detay = d.detaylar || [];
        const toplam = d.toplam_yorum ?? yorumlar.length;
        const pozSay = d.pozitif_sayisi ?? detay.filter(x => x.duygu === 'Pozitif').length;
        const negSay = d.negatif_sayisi ?? detay.filter(x => x.duygu === 'Negatif').length;
        const belSay = d.belirsiz_sayisi ?? detay.filter(x => x.duygu === 'Belirsiz').length;
        const karisikSay = d.karisik_sayisi ?? detay.filter(x => x.duygu === 'Karışık').length;
        const pozOran = d.pozitif_oran ?? (toplam ? ((pozSay / toplam) * 100).toFixed(1) : 0);
        const negOran = d.negatif_oran ?? (toplam ? ((negSay / toplam) * 100).toFixed(1) : 0);
        document.getElementById('statToplam').textContent = toplam;
        document.getElementById('statPozitif').textContent = '%' + pozOran;
        document.getElementById('statNegatif').textContent = '%' + negOran;
        document.getElementById('statBelirsiz').textContent = belSay;
        document.getElementById('statKarisik').textContent = karisikSay;
        const raporKutu = document.getElementById('aiRaporKutu');
        if(d.ai_rapor){
            raporKutu.style.display = 'block';
            document.getElementById('aiGenelOzet').textContent = d.ai_rapor.genel_ozet || '';
            listeDoldur('aiOlumluListe', d.ai_rapor.olumlu_yonler);
            listeDoldur('aiOlumsuzListe', d.ai_rapor.olumsuz_yonler);
            const dikkat = d.ai_rapor.dikkat_edilecekler || [];
            const dikkatKutu = document.getElementById('aiDikkatKutu');
            if(dikkat.length){ dikkatKutu.style.display='block'; listeDoldur('aiDikkatListe', dikkat); } else { dikkatKutu.style.display='none'; }
        } else { raporKutu.style.display = 'none'; }
        document.getElementById('raporIndirRow').style.display = (sonAnalizModu === 'coklu100' || yorumlar.length > 10) ? 'block' : 'none';
        document.getElementById('topluSonucKart').style.display = 'block';
    } catch (e) { hataEl.textContent = 'Bağlantı hatası: ' + e.message; }
    finally { btn.disabled = false; btn.textContent = 'Toplu Analiz Et'; }
}
async function raporIndir(){
    if(!sonTopluSonuc) return;
    const hataEl = document.getElementById('topluHata'); hataEl.textContent = '';
    const r = await fetch('/rapor-html', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({kaynak_url:'arayuz', analiz_sonucu:sonTopluSonuc}) });
    if(!r.ok){ const err = await guvenliJson(r); hataEl.textContent = err.detail || 'Rapor indirilemedi.'; return; }
    const blob = await r.blob(); const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = 'degerlendirme_raporu.html';
    document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
}
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
async def ana_sayfa() -> HTMLResponse:
    return HTMLResponse(HTML_ARAYUZ)


@app.post("/analiz")
async def analiz_yap(istek: YorumIstegi):
    if not istek.yorum or not istek.yorum.strip():
        raise HTTPException(status_code=400, detail="Yorum boş olamaz.")
    try:
        return _tekil_analiz_calistir(istek.yorum, ozet_iste=istek.ozet_iste)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


@app.post("/toplu-analiz")
async def toplu_analiz_yap(istek: TopluYorumIstegi):
    temiz = []
    for item in (istek.yorumlar or []):
        if isinstance(item, dict):
            metin = str(item.get("metin") or item.get("yorum") or "").strip()
            if metin:
                temiz.append({**item, "metin": metin})
        else:
            metin = str(item).strip()
            if metin:
                temiz.append(metin)
    if not temiz:
        raise HTTPException(status_code=400, detail="En az bir yorum girilmelidir.")
    try:
        return _toplu_analiz_calistir(temiz, ai_ozet=istek.ai_ozet)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


@app.post("/sentetik-yorum")
async def sentetik_yorum_uret(istek: SentetikIstegi):
    global ornek_sayac
    try:
        adet = max(1, min(int(istek.adet or 100), 200))
        tohum = istek.tohum if istek.tohum is not None else ornek_sayac
        ornek_sayac += 1
        kayitlar = list(motor.rastgele_yorum_uret(adet=adet, tohum=tohum) or [])
        metinler = [
            str(k.get("metin") or k.get("yorum") or "").strip() if isinstance(k, dict) else str(k).strip()
            for k in kayitlar
        ]
        metinler = [m for m in metinler if m]
        if metinler:
            return {"adet": len(metinler[:adet]), "yorumlar": metinler[:adet]}
        secilen = YEDEK_ORNEK_SETLER[(ornek_sayac - 1) % len(YEDEK_ORNEK_SETLER)]
        return {"adet": min(adet, len(secilen)), "yorumlar": secilen[:adet]}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


@app.post("/rapor-html")
async def rapor_html_indir(istek: RaporIstegi):
    try:
        html_icerik = _rapor_html_uret(istek.analiz_sonucu, kaynak_url=istek.kaynak_url or "")
        return Response(
            content=html_icerik.encode("utf-8"),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="degerlendirme_raporu.html"'},
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
