import os
import re
import sys
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from google import genai
import joblib
import numpy as np
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJE_DIR = os.path.dirname(BASE_DIR)
MODEL_KLASORU = os.path.join(PROJE_DIR, "03_modelleme", "egitilen_modeller")

tfidf_yolu = os.path.join(MODEL_KLASORU, "tfidf_vectorizer.joblib")
tfidf = joblib.load(tfidf_yolu) if os.path.exists(tfidf_yolu) else None

yerel_model_yolu = os.path.join(BASE_DIR, "model.joblib")
egitilen_model_yolu = os.path.join(MODEL_KLASORU, "en_iyi_duygu_modeli.joblib")
secilen_model_yolu = (
    yerel_model_yolu if os.path.exists(yerel_model_yolu) else egitilen_model_yolu
)
model = joblib.load(secilen_model_yolu)


def zorunlu_api_anahtari_al() -> str:
  anahtar = (os.getenv("GEMINI_API_KEY") or "").strip()
  if not anahtar:
    try:
      anahtar = input("Zorunlu GEMINI_API_KEY girin: ").strip()
    except EOFError:
      anahtar = ""
  if not anahtar or "api_anahtarin_buraya" in anahtar:
    print(
        "HATA: GEMINI_API_KEY zorunlu alandır. Geçerli bir API anahtarı"
        " girmeden uygulama başlatılamaz.",
        file=sys.stderr,
    )
    sys.exit(1)
  return anahtar


GEMINI_API_KEY = zorunlu_api_anahtari_al()
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

TURKCE_STOPWORDS = {
    "ve",
    "veya",
    "ile",
    "de",
    "da",
    "ki",
    "bu",
    "şu",
    "o",
    "bir",
    "için",
    "gibi",
    "ama",
    "fakat",
    "lakin",
    "ancak",
    "çünkü",
    "daha",
    "en",
    "çok",
    "az",
    "her",
    "hiç",
    "mi",
    "mı",
    "mu",
    "mü",
    "ne",
    "ya",
    "hem",
    "ise",
}


def turkce_kucuk_harf(metin: str) -> str:
  return metin.replace("İ", "i").replace("I", "ı").lower()


def metin_temizle(metin: str) -> str:
  metin = turkce_kucuk_harf(metin)
  metin = re.sub(r"http\S+|www\.\S+", " ", metin)
  metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)
  metin = re.sub(r"(.)\1{2,}", r"\1", metin)
  metin = re.sub(r"\s+", " ", metin).strip()
  kelimeler = [
      k for k in metin.split() if k not in TURKCE_STOPWORDS and len(k) > 1
  ]
  return " ".join(kelimeler)


def bilinmeyen_kelime_var_mi(temiz_metin: str) -> bool:
  kelimeler = temiz_metin.split()
  if not kelimeler:
    return True
  if tfidf is None or not hasattr(tfidf, "vocabulary_"):
    return True
  vocab = tfidf.vocabulary_
  bilinen_sayisi = sum(1 for k in kelimeler if k in vocab)
  return bilinen_sayisi < len(kelimeler)


def gemini_duygu_degerlendir(yorum: str) -> Optional[str]:
  try:
    prompt = (
        "Sen bir Türkçe e-ticaret müşteri yorumu duygu analizcisisin.\n"
        f'Yorum: "{yorum}"\n'
        'Bu yorumun genel duygu durumunu yalnızca "Pozitif" veya "Negatif" '
        "olarak değerlendir. Başka açıklama yazma, yalnızca tek kelime yaz."
    )
    yanit = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    if not yanit.text:
      return None
    temiz_yanit = yanit.text.strip().lower()
    if "negatif" in temiz_yanit:
      return "Negatif"
    if "pozitif" in temiz_yanit:
      return "Pozitif"
    return None
  except Exception:
    return None


def gemini_yorumu_ozetle(yorum: str, duygu_etiket: str) -> Optional[str]:
  try:
    prompt = (
        f'Müşteri yorumu: "{yorum}"\n'
        f"ML model tahmini: {duygu_etiket}\n"
        "Bu yorumun ana konusunu ve memnuniyet/şikayet noktasını tek kısa"
        " cümlede özetle."
    )
    yanit = gemini_client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return yanit.text.strip() if yanit.text else None
  except Exception as exc:
    return f"Özet alınamadı: {exc}"


app = FastAPI(title="Müşteri Yorumları Duygu Analizi API")


class YorumIstegi(BaseModel):
  yorum: str
  ozet_iste: bool = False


HTML_ARAYUZ = """
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Müşteri Yorumu Duygu Analizi</title>
    <style>
        :root {
            --bg: #f1f5f9;
            --card: #ffffff;
            --text: #0f172a;
            --muted: #64748b;
            --border: #e2e8f0;
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --pos-bg: #ecfdf5;
            --pos-text: #065f46;
            --pos-bar: #10b981;
            --neg-bg: #fef2f2;
            --neg-text: #991b1b;
            --neg-bar: #ef4444;
        }
        * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body {
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 32px 16px;
            display: flex;
            justify-content: center;
            align-items: flex-start;
            min-height: 100vh;
        }
        .card {
            width: 100%;
            max-width: 640px;
            background: var(--card);
            border-radius: 20px;
            padding: 32px;
            box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
            border: 1px solid var(--border);
        }
        .header { margin-bottom: 24px; }
        .header h1 { margin: 0 0 6px 0; font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
        .header p { margin: 0; color: var(--muted); font-size: 14px; line-height: 1.5; }

        .toolbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 10px;
            flex-wrap: wrap;
        }
        .chips { display: flex; gap: 8px; flex-wrap: wrap; }
        .chip {
            background: #f8fafc;
            color: #334155;
            border: 1px solid var(--border);
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 12.5px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .chip:hover { background: #eff6ff; border-color: #bfdbfe; color: var(--primary); }
        .clear-btn {
            background: transparent;
            border: none;
            color: var(--muted);
            font-size: 12.5px;
            cursor: pointer;
            padding: 4px 8px;
        }
        .clear-btn:hover { color: #dc2626; }

        .input-wrap { position: relative; }
        textarea {
            width: 100%;
            min-height: 130px;
            padding: 16px;
            border: 1.5px solid var(--border);
            border-radius: 14px;
            font-size: 15px;
            line-height: 1.6;
            color: var(--text);
            resize: vertical;
            outline: none;
            transition: border-color 0.15s, box-shadow 0.15s;
        }
        textarea:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 4px rgba(37, 99, 235, 0.1);
        }
        .meta-row {
            display: flex;
            justify-content: space-between;
            font-size: 12px;
            color: var(--muted);
            margin-top: 6px;
            padding: 0 4px;
        }

        .actions {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 18px;
            gap: 16px;
            flex-wrap: wrap;
        }
        .toggle {
            display: inline-flex;
            align-items: center;
            gap: 10px;
            font-size: 14px;
            color: #334155;
            cursor: pointer;
            user-select: none;
        }
        .toggle input {
            width: 17px;
            height: 17px;
            accent-color: var(--primary);
            cursor: pointer;
        }
        .submit-btn {
            background: var(--primary);
            color: #ffffff;
            border: none;
            padding: 12px 28px;
            border-radius: 12px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.15s, transform 0.1s;
        }
        .submit-btn:hover { background: var(--primary-hover); }
        .submit-btn:active { transform: scale(0.99); }
        .submit-btn:disabled { background: #94a3b8; cursor: not-allowed; }

        .result {
            display: none;
            margin-top: 26px;
            padding: 22px;
            border-radius: 16px;
            border: 1px solid var(--border);
            background: #f8fafc;
            animation: fadeIn 0.2s ease;
        }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

        .result-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 14px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 15px;
        }
        .badge.pos { background: var(--pos-bg); color: var(--pos-text); }
        .badge.neg { background: var(--neg-bg); color: var(--neg-text); }

        .score-box { min-width: 180px; flex: 1; max-width: 240px; }
        .score-label {
            display: flex;
            justify-content: space-between;
            font-size: 12.5px;
            color: var(--muted);
            margin-bottom: 5px;
            font-weight: 500;
        }
        .bar-bg {
            width: 100%;
            height: 8px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }
        .bar-fill { height: 100%; border-radius: 999px; transition: width 0.35s ease; }

        .summary-box {
            margin-top: 16px;
            background: #ffffff;
            border: 1px solid var(--border);
            border-left: 4px solid var(--primary);
            border-radius: 10px;
            padding: 14px 16px;
            font-size: 14.5px;
            line-height: 1.55;
            color: #1e293b;
        }
        .summary-title {
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--primary);
            margin-bottom: 4px;
        }

        details.tech {
            margin-top: 14px;
            font-size: 12.5px;
            color: var(--muted);
        }
        details.tech summary { cursor: pointer; user-select: none; }
        details.tech p {
            margin: 8px 0 0 0;
            padding: 10px 12px;
            background: #ffffff;
            border-radius: 8px;
            border: 1px solid var(--border);
            word-break: break-word;
        }

        .footer {
            margin-top: 26px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 12px;
            color: var(--muted);
        }
        .footer a { color: var(--primary); text-decoration: none; font-weight: 500; }
        .footer a:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <main class="card">
        <div class="header">
            <h1>Müşteri Yorumu Duygu Analizi</h1>
            <p>Yorumu aşağıya yazın veya örneklerden birini seçin; model duygu yönünü belirlesin, Gemini tek cümlede özetlesin.</p>
        </div>

        <div class="toolbar">
            <div class="chips">
                <button type="button" class="chip" onclick="ornekSec('Kargo çok hızlıydı, ürün paketlemesi özenliydi ve kalitesi beklediğimden iyi çıktı.')">+ Olumlu Örnek</button>
                <button type="button" class="chip" onclick="ornekSec('Ürün kutusu ezik geldi ve içinden eksik parça çıktı, hiç memnun kalmadım.')">- Olumsuz Örnek</button>
            </div>
            <button type="button" class="clear-btn" onclick="temizle()">Temizle</button>
        </div>

        <div class="input-wrap">
            <textarea id="yorumInput" oninput="sayacGuncelle()" onkeydown="kisayolKontrol(event)" placeholder="Örn: Siparişim ertesi gün elime ulaştı, kumaş kalitesi gayet güzel..."></textarea>
            <div class="meta-row">
                <span>Hızlı analiz: Ctrl + Enter</span>
                <span id="charCount">0 karakter</span>
            </div>
        </div>

        <div class="actions">
            <label class="toggle">
                <input type="checkbox" id="ozetCheckbox" checked>
                <span>Gemini AI ile kısa özet oluştur</span>
            </label>
            <button type="button" class="submit-btn" id="analizBtn" onclick="analizEt()">Analiz Et</button>
        </div>

        <section class="result" id="sonucKart" aria-live="polite">
            <div class="result-top">
                <span class="badge" id="duyguRozet"></span>
                <div class="score-box" id="skorKutu">
                    <div class="score-label">
                        <span>Model Güven Oranı</span>
                        <strong id="guvenYuzde"></strong>
                    </div>
                    <div class="bar-bg">
                        <div class="bar-fill" id="guvenBar"></div>
                    </div>
                </div>
            </div>

            <div class="summary-box" id="ozetKutu" style="display: none;">
                <div class="summary-title">Gemini Özeti</div>
                <div id="ozetMetin"></div>
            </div>

            <details class="tech">
                <summary>Modelin işlediği temizlenmiş metni ve karar kaynağını göster</summary>
                <p id="temizMetin"></p>
            </details>
        </section>

        <footer class="footer">
            <span>Naive Bayes + TF-IDF</span>
            <a href="/docs" target="_blank">API Dokümantasyonu (/docs)</a>
        </footer>
    </main>

    <script>
        const inputEl = document.getElementById('yorumInput');

        function sayacGuncelle() {
            document.getElementById('charCount').innerText = `${inputEl.value.length} karakter`;
        }

        function ornekSec(metin) {
            inputEl.value = metin;
            sayacGuncelle();
            inputEl.focus();
        }

        function temizle() {
            inputEl.value = '';
            sayacGuncelle();
            document.getElementById('sonucKart').style.display = 'none';
            inputEl.focus();
        }

        function kisayolKontrol(e) {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                analizEt();
            }
        }

        async function analizEt() {
            const yorum = inputEl.value.trim();
            const ozetIste = document.getElementById('ozetCheckbox').checked;
            const btn = document.getElementById('analizBtn');

            if (!yorum) {
                inputEl.focus();
                return;
            }

            btn.disabled = true;
            btn.innerText = 'Analiz ediliyor...';

            try {
                const yanit = await fetch('/tahmin', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ yorum: yorum, ozet_iste: ozetIste })
                });

                const veri = await yanit.json();
                const pozitifMi = veri.duygu === 'Pozitif';

                const rozet = document.getElementById('duyguRozet');
                rozet.innerText = pozitifMi ? '✓ Pozitif Yorum' : '✕ Negatif Yorum';
                rozet.className = 'badge ' + (pozitifMi ? 'pos' : 'neg');

                const skorKutu = document.getElementById('skorKutu');
                if (veri.guven_skoru !== null) {
                    const yuzde = (veri.guven_skoru * 100).toFixed(1);
                    document.getElementById('guvenYuzde').innerText = `%${yuzde}`;
                    const bar = document.getElementById('guvenBar');
                    bar.style.width = `${yuzde}%`;
                    bar.style.background = pozitifMi ? 'var(--pos-bar)' : 'var(--neg-bar)';
                    skorKutu.style.display = 'block';
                } else {
                    skorKutu.style.display = 'none';
                }

                const ozetKutu = document.getElementById('ozetKutu');
                if (veri.gemini_ozet) {
                    document.getElementById('ozetMetin').innerText = veri.gemini_ozet.replace(/\*\*/g, '');
                    ozetKutu.style.display = 'block';
                } else {
                    ozetKutu.style.display = 'none';
                }

                const kaynakBilgi = veri.karar_kaynagi ? ` · Karar kaynağı: ${veri.karar_kaynagi}` : '';
                document.getElementById('temizMetin').innerText = `${veri.yorum_temiz || '(Boş)'}${kaynakBilgi}`;
                document.getElementById('sonucKart').style.display = 'block';
            } catch (err) {
                alert('Sunucuya bağlanılamadı: ' + err);
            } finally {
                btn.disabled = false;
                btn.innerText = 'Analiz Et';
            }
        }
    </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def ana_sayfa():
  return HTML_ARAYUZ


@app.get("/durum")
def sistem_durumu():
  return {
      "mesaj": "Duygu Analizi API çalışıyor.",
      "model_dosyasi": os.path.basename(secilen_model_yolu),
      "gemini_aktif": True,
  }


@app.post("/tahmin")
def duygu_tahmin_et(istek: YorumIstegi):
  temiz = metin_temizle(istek.yorum)
  girdi = tfidf.transform([temiz]) if tfidf is not None else [temiz]
  tahmin_sinif = int(model.predict(girdi)[0])
  olasiliklar = (
      model.predict_proba(girdi)[0] if hasattr(model, "predict_proba") else None
  )

  model_duygu = "Pozitif" if tahmin_sinif == 1 else "Negatif"
  guven_skoru = (
      round(float(np.max(olasiliklar)), 4) if olasiliklar is not None else None
  )

  bilinmeyen_var = bilinmeyen_kelime_var_mi(temiz)
  gemini_duygu = (
      gemini_duygu_degerlendir(istek.yorum) if bilinmeyen_var else None
  )

  if gemini_duygu in ("Pozitif", "Negatif"):
    duygu_etiket = gemini_duygu
    karar_kaynagi = "Gemini (Bilinmeyen Sözcük Desteği)"
  else:
    duygu_etiket = model_duygu
    karar_kaynagi = "Naive Bayes + TF-IDF"

  gemini_ozet = (
      gemini_yorumu_ozetle(istek.yorum, duygu_etiket)
      if istek.ozet_iste
      else None
  )

  return {
      "yorum_ham": istek.yorum,
      "yorum_temiz": temiz,
      "duygu": duygu_etiket,
      "karar_kaynagi": karar_kaynagi,
      "guven_skoru": guven_skoru,
      "gemini_ozet": gemini_ozet,
  }