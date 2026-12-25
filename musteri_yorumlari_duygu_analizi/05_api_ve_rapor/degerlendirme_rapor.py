from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent
PROJE_DIR = BASE_DIR.parent
MODEL_DIR = PROJE_DIR / "03_modelleme" / "egitilen_modeller"
TEMEL_SONUCLAR_CSV = PROJE_DIR / "03_modelleme" / "temel_model_sonuclari.csv"
CV_SONUCLAR_CSV = PROJE_DIR / "04_degerlendirme_ve_optimizasyon" / "gridsearch_cv_sonuclari.csv"


def _guvenli_joblib(yol: Path) -> Optional[Any]:
    if not yol.exists():
        return None
    try:
        return joblib.load(yol)
    except Exception:
        return None


def referans_veri_seti_ozeti() -> Dict[str, Any]:
    """Mevcut veri seti/model çıktısını bozmadan okur."""
    modeller: List[Dict[str, Any]] = []
    if TEMEL_SONUCLAR_CSV.exists():
        df = pd.read_csv(TEMEL_SONUCLAR_CSV)
        for _, row in df.iterrows():
            modeller.append({
                "model": str(row.get("Model", "")),
                "accuracy": row.get("Accuracy"),
                "precision": row.get("Macro Precision"),
                "recall": row.get("Macro Recall"),
                "f1_score": row.get("Macro F1"),
                "neg_f1": row.get("Negatif Sinif F1"),
            })

    cv_en_iyi: Optional[Dict[str, Any]] = None
    if CV_SONUCLAR_CSV.exists():
        cv_df = pd.read_csv(CV_SONUCLAR_CSV)
        if not cv_df.empty:
            top_row = cv_df.iloc[0].to_dict()
            cv_en_iyi = {k: (v.item() if hasattr(v, "item") else v) for k, v in top_row.items()}

    return {
        "kaynak": "veri_temiz.csv (referans test seti)",
        "model_karsilastirma_tablosu": modeller,
        "cv_en_iyi": cv_en_iyi,
    }


def canli_ornek_degerlendir(
    yorumlar: List[str],
    gercek_etiketler: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Canlı/AI yorumlar için pozitif/negatif, güven, KNN uyumu ve (varsa) metrik üretir."""
    temiz_yorumlar = [str(y).strip() for y in yorumlar if str(y).strip()]
    toplam = len(temiz_yorumlar)
    if toplam == 0:
        return {
            "toplam": 0,
            "pozitif_sayisi": 0,
            "negatif_sayisi": 0,
            "pozitif_oran": 0.0,
            "negatif_oran": 0.0,
            "puan_5": 0.0,
            "ort_guven": None,
            "model_karsilastirma": [],
            "confusion_matrix": None,
            "detaylar": [],
        }

    tfidf = _guvenli_joblib(MODEL_DIR / "tfidf_vectorizer.joblib")
    ana_model = _guvenli_joblib(MODEL_DIR / "en_iyi_duygu_modeli.joblib")
    nb_temel = _guvenli_joblib(MODEL_DIR / "naive_bayes_temel.joblib")
    knn_temel = _guvenli_joblib(MODEL_DIR / "knn_temel.joblib")

    ana_preds: List[int] = []
    ana_guven: List[Optional[float]] = []
    knn_preds: Optional[np.ndarray] = None
    nb_preds: Optional[np.ndarray] = None

    if tfidf is not None and ana_model is not None:
        X_vec = tfidf.transform(temiz_yorumlar)
        ana_preds = [int(x) for x in ana_model.predict(X_vec)]
        if hasattr(ana_model, "predict_proba"):
            proba = ana_model.predict_proba(X_vec)
            ana_guven = [float(np.max(p)) for p in proba]
        else:
            ana_guven = [None] * toplam

        if knn_temel is not None:
            knn_preds = knn_temel.predict(X_vec)
        if nb_temel is not None:
            nb_preds = nb_temel.predict(X_vec)

    poz_say = sum(1 for p in ana_preds if p == 1)
    neg_say = toplam - poz_say
    poz_oran = round((poz_say / toplam) * 100, 1)
    neg_oran = round((neg_say / toplam) * 100, 1)
    puan_5 = round((poz_oran / 100.0) * 5.0, 2)

    gecerli_guven = [g for g in ana_guven if isinstance(g, (int, float))]
    ort_guven = round((sum(gecerli_guven) / len(gecerli_guven)) * 100, 1) if gecerli_guven else None

    model_karsilastirma: List[Dict[str, Any]] = []
    if ana_preds:
        ana_arr = np.array(ana_preds)
        if gercek_etiketler is not None and len(gercek_etiketler) == toplam:
            y_true = np.array([int(x) for x in gercek_etiketler])
            model_karsilastirma.append({
                "model": "Final Naive Bayes (Optimize)",
                "mod": "Test Metriği",
                "accuracy": round(float(accuracy_score(y_true, ana_arr)), 4),
                "precision": round(float(precision_score(y_true, ana_arr, average="macro", zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, ana_arr, average="macro", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, ana_arr, average="macro", zero_division=0)), 4),
                "poz_oran": f"%{round(float((ana_arr == 1).mean() * 100), 1)}",
            })
            cm = confusion_matrix(y_true, ana_arr, labels=[0, 1])
            cm_dict = {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        else:
            cm_dict = None
            model_karsilastirma.append({
                "model": "Final Naive Bayes (Optimize)",
                "mod": "Canlı Dağılım",
                "accuracy": "-",
                "precision": "-",
                "recall": "-",
                "f1_score": "-",
                "poz_oran": f"%{poz_oran}",
            })

        if nb_preds is not None:
            uyum_nb = round(float((nb_preds == ana_arr).mean() * 100), 1)
            model_karsilastirma.append({
                "model": "Naive Bayes (Temel)",
                "mod": "Final ile Uyum",
                "accuracy": f"%{uyum_nb}",
                "precision": "-",
                "recall": "-",
                "f1_score": "-",
                "poz_oran": f"%{round(float((nb_preds == 1).mean() * 100), 1)}",
            })

        if knn_preds is not None:
            uyum_knn = round(float((knn_preds == ana_arr).mean() * 100), 1)
            model_karsilastirma.append({
                "model": "KNN (Temel, cosine)",
                "mod": "Final ile Uyum",
                "accuracy": f"%{uyum_knn}",
                "precision": "-",
                "recall": "-",
                "f1_score": "-",
                "poz_oran": f"%{round(float((knn_preds == 1).mean() * 100), 1)}",
            })

    detaylar = []
    for i, metin in enumerate(temiz_yorumlar):
        duygu = "Pozitif" if (i < len(ana_preds) and ana_preds[i] == 1) else "Negatif"
        detaylar.append({
            "yorum_ham": metin,
            "duygu": duygu,
            "guven_skoru": ana_guven[i] if i < len(ana_guven) else None,
            "knn_duygu": ("Pozitif" if int(knn_preds[i]) == 1 else "Negatif") if knn_preds is not None else None,
            "karar_kaynagi": "TF-IDF + ML Model",
        })

    return {
        "toplam": toplam,
        "pozitif_sayisi": poz_say,
        "negatif_sayisi": neg_say,
        "pozitif_oran": poz_oran,
        "negatif_oran": neg_oran,
        "puan_5": puan_5,
        "ort_guven": ort_guven,
        "model_karsilastirma": model_karsilastirma,
        "confusion_matrix": cm_dict,
        "detaylar": detaylar,
    }