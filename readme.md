# Sahimi: AI Image Detection

Bu proje, yapay zeka (YZ) tarafından üretilen görselleri insan yapımı görsellerden ayırt etmek amacıyla geliştirilmiştir. Görsel içeriklerin güvenilirliği, özellikle gazetecilik, hukuk ve sosyal medya alanlarında büyük önem taşımaktadır. Bu nedenle, YZ tarafından oluşturulan görsellerin tespiti giderek daha kritik hâle gelmektedir.

## 🔍 Projenin Amacı

Gelişen yapay zeka teknolojileri sayesinde, insan gözüyle ayırt edilmesi güç derecede gerçekçi görseller üretilebilmektedir. Bu proje, bu tür yapay görselleri güvenilir bir şekilde tespit edebilecek bir sınıflandırma sistemi oluşturmayı hedeflemektedir.

## 🧠 Kullanılan Model: AIDE (Geliştirilmiş Sürüm)

Projede temel olarak [AIDE (AI-generated Image DEtector with Hybrid Features)](https://github.com/shilinyan99/AIDE) modeli kullanılmıştır. Ancak, proje geliştirilirken orijinal AIDE mimarisi üzerinde bazı önemli değişiklikler yapılmıştır:

- **Yapılan Değişiklik:** Orijinal AIDE modelinde kullanılan **yüksek frekans (high-frequency)** bileşeni çıkarılarak yerine **korelasyon farkı yöntemi (correlation difference method)** entegre edilmiştir. Bu değişiklik, modelin görsel yapaylık sinyallerini daha hassas şekilde analiz etmesini sağlamıştır.

- **Modelin Avantajı:** AIDE, hem doğal hem de yapay içerikler üzerinde yüzeysel ve yapısal farklılıkları analiz edebilen hibrit özellikleriyle dikkat çeker. Korelasyon farkı yöntemi ile görsellerdeki yapaylık izleri daha belirgin şekilde ortaya konulabilmiştir.

## 👨‍💻 Geliştiriciler

- **Ali Berkay Taşbölen**
- **İhsan Kayacı**


## 🗂️ Proje Yapısı

```
AI-image-detection/
├── data/                  # Ham veri dosyaları
├── dataset/               # İşlenmiş veri setleri
├── docs/                  # Dokümantasyon dosyaları
├── models/                # Eğitilmiş model ağırlıkları
├── scripts/               # Eğitim ve test betikleri
├── engine_finetune.py     # Model ince ayar motoru
├── main_finetune.py       # Ana eğitim betiği
├── optim_factory.py       # Optimizasyon ayarları
├── utils.py               # Yardımcı fonksiyonlar
├── requirements.txt       # Gerekli Python paketleri
└── LICENSE                # MIT Lisansı
```

## ⚙️ Kurulum

1. **Depoyu Klonlayın:**

   ```bash
   git clone https://github.com/berkaytasbolen/AI-image-detection.git
   cd AI-image-detection
   ```

2. **Gerekli Paketleri Yükleyin:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Modeli Eğitin veya Test Edin:**

   Eğitim:

   ```bash
   python main_finetune.py
   ```

   Test:

   ```bash
   python engine_finetune.py
   ```

## 📊 Sonuçlar

Eğitimde kullanılmayan görsellerde ([OpenFakeTiny](https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny)):

| Test | Görsel | Yakalanan yapay | Yanlış alarm | Kararsız | AUC |
|---|---|---|---|---|---|
| Güncel üreticiler | 1.250 | %87 | %1,4 | %5 | 0,993 |
| WhatsApp benzeri sıkıştırma | 1.250 | %78 | %1,7 | %7 | 0,984 |
| Yüksek kaliteyle küçültülmüş | 1.250 | %84 | %1,7 | %6 | 0,990 |
| Reddit | 625 (115 gerçek) | %91 | %1,7 | %7 | 0,991 |
| Reddit, WhatsApp benzeri | 625 (115 gerçek) | %86 | %2,6 | %9 | 0,978 |
| Reddit, küçültülmüş | 625 (115 gerçek) | %90 | %3,5 | %8 | 0,985 |

Ek setlerin eğitimde kullanılmayan beşte biri (`fetch_extra.py`):

| Test | Görsel | Doğru karar | Yanlış karar |
|---|---|---|---|
| Flickr gerçek fotoğraflar | 373 | %98 "gerçek" | %0,8 "yapay" |
| Nano Banana | 165 | %100 "yapay" | %0 "gerçek" |
| GPT Image | 120 | %100 "yapay" | %0 "gerçek" |
| Midjourney, Imagen, Ideogram, DALL-E, Firefly | 240 | %95 "yapay" | %1,7 "gerçek" |

Sıkıştırılmış ve küçültülmüş kopyalarda oranlar birkaç puan düşer.

Yanlış alarm, gerçek fotoğrafa "yapay" denmesidir. Reddit setinin diğer yarısı eğitimde kullanıldığından Reddit sonuçları iyimser olabilir. Test setleri geliştirme sırasında birkaç kez ölçüldü.

Karar, ConvNeXt sınıflandırıcısı ile [Community Forensics](https://huggingface.co/OwensLab/commfor-model-384) tabanlı MIT lisanslı dedektörlerin birleşimidir. Skor bir tahmindir, kanıt değildir; aynı fotoğrafın skoru boyutuna göre değişebilir. Eğitim verisi OpenFake'in ana seti CC BY-NC 4.0 lisanslı olduğundan bu ağırlıklar ticari kullanım için uygun değildir. Ek setler ticari kullanıma izin veren lisanslarla gelir (CommonCatalog CC BY, Nano Banana ve GPT Image MIT, Community Forensics CC BY 4.0); Flickr fotoğraflarının künyeleri `external_data/extra/catalog.credits.jsonl` dosyasındadır.

Önceki sürümde ConvNeXt gövdesi önceden eğitilmiş ağırlıklar yüklenmeden (`convnext_path=None`) kullanılmıştı; yeni sürüm resmî LAION ağırlıklarını kullanır.

### Web arayüzü

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-app.txt
python -m app.server   # http://127.0.0.1:8000
```

İlk açılışta ConvNeXt ağırlıkları (4,8 GB) iner. Yeniden eğitim için `extract_features.py` ve `train_head.py` dosyalarına bakın.

## 📄 Lisans

Bu proje [MIT Lisansı](./LICENSE) ile lisanslanmıştır.

## 🙏 Katkılar

Projeye katkıda bulunan tüm geliştiricilere ve orijinal AIDE modelinin yaratıcılarına teşekkür ederiz.
