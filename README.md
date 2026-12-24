# UrbanEV Şarj Doluluğu Tahmini

Shenzhen bölgeleri için sonraki saatin dolu şarj noktası sayısını tahmin eden
zaman serisi çalışması. Modeller PyTorch ile kurulmuştur.

## Modeller

- CNN
- LSTM
- CNN-BiLSTM
- CNN-BiLSTM-Attention

CNN, LSTM ve Attention'lı hibrit model için Optuna ile hiperparametre araması
yapılmıştır. Eğitim/doğrulama/test ayrımı kronolojiktir; test verisi Optuna
seçiminde kullanılmamıştır.

## Veri

UrbanEV veri seti Dryad'da yayımlanmıştır:
https://doi.org/10.5061/dryad.np5hqc04z

Ham veri dosyaları depoya eklenmemiştir. Çalıştırmak için `data/` klasörüne
UrbanEV dosyalarını koyun: `occupancy.csv`, `e_price.csv`, `s_price.csv`,
`weather_central.csv` ve `zone-information.csv`.

## Çalıştırma

1. `notebooks/urbanev_project.ipynb` dosyasını Colab'da açın.
2. Veri dosyalarını beklenen Drive klasörüne koyun.
3. Notebook hücrelerini sırayla çalıştırın.

## Klasörler

- `models/`: dört PyTorch model mimarisi
- `notebooks/`: Colab çalışma defteri
- `results/`: metrik tabloları ve grafikler

## Ek kıyaslar ve tekrarlı eğitim

Notebook içinde basit kalıcılık referansı (sonraki saat = mevcut saat), isteğe bağlı LightGBM kıyası ve Optuna ile bulunan ayarları üç seed ile yeniden eğitip ortalama/standart sapma hesaplayan hücreler bulunur. Seed tekrarları ve LightGBM hücresi çalıştırılmadan bu sonuçlar raporlanmamalıdır.

## Metrik notu

Hedefte sıfıra çok yakın pozitif değerler olduğu için ham MAPE yanıltıcı
olabilir. Sonuçlarda hedefi en az 1 olan kayıtlar için MAPE ve ayrıca WAPE
raporlanmıştır.

## Ek görseller

`results/` klasöründe veri kümesine giriş, kalite kontrolü (sıfır doluluk günleri)
ve dört temel modelin karşılaştırması için ek grafikler bulunur. Bu görsellerin
üretim betiği `scripts/create_urbanev_visuals.py` dosyasındadır. Ham veri depoya
eklenmemiştir. Betiği çalıştırmak için gerekli CSV dosyalarını `data/` içine
koyup `python scripts/create_urbanev_visuals.py` komutunu çalıştırın; başka bir
konum kullanıyorsanız `--data-dir /dosya/yolu` seçeneğini verin.
