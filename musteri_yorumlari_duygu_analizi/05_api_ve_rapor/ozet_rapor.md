# Müşteri Yorumlarının Duygu Analizi — Proje Özeti

Bu çalışma PDF’deki 25. proje planını izler. Eğitim hedefi ikili duygu sınıflandırmasıdır: Negatif (0) ve Pozitif (1). API, ikili model kararına ek olarak karma ve belirsiz yorumları ayrı sonuç olarak gösterebilir.

## Veri ve yöntem

- Boş yorumlar, nötr/belirsiz eğitim etiketleri ve tekrarlanan temiz yorumlar veri hazırlama aşamasında ayıklandı.
- Türkçe metin normalizasyonu ve TF-IDF (unigram + bigram, en çok 10.000 özellik) kullanıldı.
- Eğitim/test ayrımı stratified olarak %80/%20 yapıldı. Sınıf dengeleme yalnızca eğitim kümesine uygulandı.
- Naive Bayes, KNN ve Karar Ağacı aynı test kümesinde karşılaştırıldı.
- Naive Bayes için 5 katlı StratifiedKFold ile `alpha` arandı. TF-IDF artık Pipeline içinde olduğundan her fold'un sözlüğü ve IDF değerleri yalnızca fold eğitim bölümünden öğreniliyor.

## Sonuçlar

Leakage-safe GridSearchCV ile en iyi parametre `alpha=0.05` bulundu. En iyi 5 katlı CV macro F1 skoru **0.8461** oldu.

Bağımsız test kümesinde **56.015** yorum için final sonuçlar:

| Metrik | Değer |
|---|---:|
| Accuracy | 0.8501 |
| Macro Precision | 0.7568 |
| Macro Recall | 0.8461 |
| Macro F1 | 0.7850 |

| Gerçek / Tahmin | Negatif | Pozitif |
|---|---:|---:|
| Negatif | 8 401 | 1 603 |
| Pozitif | 6 794 | 39 217 |

Negatif sınıf recall değeri **0.84**, precision değeri **0.55**'tir. Bu nedenle model negatif yorumların çoğunu yakalasa da pozitif tahminler içinde yanlış pozitifler bulunabilir.

## Teslim dosyaları

- Açıklamalı notebook: `proje_ana_notebook.ipynb`
- Son kontrol edilmiş HTML raporu: `degerlendirme_raporu_final.html`
- Veri hazırlama: `01_veri_hazirlama/veri_cekme_ve_temizleme.py`
- EDA grafikleri: `02_eda_ve_gorsellestirme/grafikler/`
- Eğitim ve model karşılaştırması: `03_modelleme/modeller_egitim.py`
- Sızıntısız CV, hiperparametre araması ve test confusion matrix: `04_degerlendirme_ve_optimizasyon/degerlendirme_ve_cv.py`
- Kaydedilmiş final TF-IDF ve Naive Bayes modeli: `03_modelleme/egitilen_modeller/`
- FastAPI tahmin servisi: `05_api_ve_rapor/app.py`
