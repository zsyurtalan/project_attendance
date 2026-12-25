# Otomatik Yoklama Projesi — Rehber

Sınıftaki tek bir fotoğraftan yüzleri bulup (**SCRFD**) kayıtlı öğrencilerle eşleştiren (**ArcFace**) bir yoklama sistemi. Gerçek sınıf fotoğrafı yerine ICFD yüzleri yapay bir sınıf şablonuna yerleştirilerek **kompozit** görüntüler üretilir. Böylece kimin hangi koltukta oturduğu kesin olarak bilinir. Dedektör ayrıca **WIDER FACE** üzerinde resmî protokolle ölçülür.

## Durum

| Aşama | Konu | Durum |
|---|---|---|
| Faz 1 | ICFD'yi referans / doğrulama / test olarak ayırma | Tamam |
| Faz 2 | Şablondaki 8 hedef yüzün geometrisi | Tamam |
| Faz 3 | Kaynak yüzlerde nokta, maske, poz (MediaPipe) | Tamam |
| Faz 4 | Yüzü şablona yerleştirme | Tamam (`class_001–003`) |
| Yoklama | SCRFD + ArcFace ile uçtan uca yoklama ve değerlendirme | Prototip tamam; bağımsız çoklu kompozit değerlendirmesi eksik |
| WIDER FACE | Temel SCRFD + 6 kontrollü deney + nihai araştırma raporu | Tamam |
| Faz 5 | Koşullu kompozitler (çözünürlük, JPEG, kapanma, farklı sınıf boyutu) | Başlanmadı |
| Faz 6 | Haar tespit karşılaştırması tamam; LBPH tanıma karşılaştırması | Kısmen tamam |

## Öne çıkan sonuçlar

- **Yoklama (`class_003`: 7 kayıtlı öğrenci + kayıt dışı 09, öğrenci 08 yok):** 8/8 yüz bulundu, 7/7 öğrenci doğru tanındı, 09 doğru biçimde `Unknown` dendi, yanlış "var" ya da "yok" yazılan öğrenci olmadı. Eşik 0.33, doğrulama setinde seçildi (dengeli doğruluk %98.9). Bu güçlü bir demo sonucudur; anotasyondaki 8 yüzden yalnızca 2'si bağımsız değerlendirmeye uygundur, 4 öğrencide de oturum çakışması vardır. Ayrıntılar: [report.md](outputs/attendance/class_003/report.md).
- **WIDER FACE val (SCRFD-10GF, 640 girdi):** AP Easy / Medium / Hard = 94.97 / 93.55 / 82.34. Yayımlanan değerlerle (95.40 / 94.01 / 82.80) uyumlu.
- **Deney 1 (çözünürlük):** Ayrıntılar: [yorum.md](outputs/widerface/exp1_resolution/comparison/yorum.md).
  - 640 girdide kaynağı %50'ye küçültmek Hard AP'yi yalnızca 1.6 puan düşürür, %25'e küçültmek ise 14.3 puan. Yani girdi 640 kaldıkça yüksek çözünürlüklü kamera tek başına az kazandırır.
  - Belirleyici etken, yüzün ağda kapladığı piksel sayısı. Yeniden boyutlandırmadan verilen görüntüde Hard AP 88.48'e çıkar, ama ağda yaklaşık 450 px'i aşan yüzler kaçırılır.
  - Precision her koşulda %96–98. Asıl risk kaçırılan yüzlerdir, yanlış alarm değil.
- **Deney 2–6:** Yüz boyutu, JPEG, yoğunluk, Haar ve ön işleme deneyleri tamamlandı. Küçük yüz recall'u %48; yoğunluk etkisinin çoğu yüz boyutundan geliyor; Q70 ve üzeri yeniden JPEG sıkıştırmada pratik kayıp yok; SCRFD Hard AP 82.34 iken Haar 22.48; %25 kaynakta en iyi sabit-640 ön işleme 4× bicubic (+1.95 Hard AP). Birleşik sonuçlar: [nihai_rapor.md](outputs/widerface/nihai_rapor.md).

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- **`opencv-python` ya da `insightface` paketini kurmayın.** İkisi de `opencv-contrib-python` ile çakışır. Modeller doğrudan onnxruntime ile çalıştırılır.
- **Modeller (`models/`):**
  - `face_landmarker.task`: [MediaPipe'tan indirin](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
  - `buffalo_l/det_10g.onnx` ve `buffalo_l/w600k_r50.onnx`: [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) içinden çıkarın. Bu modeller yalnızca ticari olmayan araştırmada kullanılabilir.
- **Veri:**
  - `data/raw/ICFD_Samples.zip` aynı klasöre açılmalı.
  - WIDER FACE için `python scripts/widerface_data.py download`, ardından `extract` çalıştırın.
- Windows konsolunda Türkçe karakterler bozuk görünürse önce `set PYTHONIOENCODING=utf-8` yazın.

## Klasörler

```
data/
  raw/ICFD_Samples/        orijinal ICFD fotoğrafları (Gallery, Probe; kişi 01–10)
  raw/WIDER_FACE/          WIDER FACE train/val görüntüleri ve resmî annotation'lar
  splits/                  reference / validation / test CSV'leri (Faz 1)
  prepared_faces/          kaynak yüzlerin noktaları ve pozları (Faz 3)
  reference_db/            öğrenci embedding'leri ve seçilen eşik (<ad>.npz, <ad>.json)
  selected_faces/          elle seçilmiş önden fotoğraflar (çoğu referans setinde!)
templates/                 classroom_01.png (güncel şablon), seeds ve faces JSON'ları
models/                    MediaPipe ve buffalo_l (SCRFD, ArcFace) modelleri
scripts/                   bütün kod
outputs/
  composites/, annotations/   sınıf görüntüleri ve gerçek kimlik bilgileri
  attendance/<görüntü>/       yoklama görselleri ve raporu
  widerface/                  WIDER çalıştırmaları; experiments.md = bütün deneylerin tablosu
  debug/                      ara aşama görselleri
```

`classroom_02*`, `templates/archive/` ve `outputs/debug/placement/` eski denemelerden kaldı, artık kullanılmıyor.

## Script'ler

| Script | Görev |
|---|---|
| `prepare_dataset.py` | ICFD'yi üç CSV'ye ayırır. 01–08 kayıtlı, 09–10 kayıt dışı. Referans ile test farklı çekim oturumlarından alınır. |
| `prepare_faces.py` | Kompozit fotoğraflarında 478 nokta ve poz çıkarır (MediaPipe). Referans fotoğraflarını reddeder. |
| `define_face_targets.py` | Şablondaki boş yüzlerin elipsini ve tahmini göz, burun, ağız noktalarını bulur. |
| `define_seats.py` | Eski manken şablonu için. Ortak geometri fonksiyonları burada, `define_face_targets.py` bunları kullanır. |
| `generate_composites.py` | Yüzü hizalar, ten ve ışığını uyarlar, şablona alfa karıştırmayla yerleştirir. Sınıf görüntüsü ve anotasyon üretir. |
| `face_models.py` | SCRFD (tespit) ve ArcFace (embedding) için onnxruntime sarmalayıcısı. |
| `build_reference_db.py` | Kayıtlı öğrencilerin referans embedding'lerini çıkarır. Test kompozitinde kullanılan fotoğrafları dışlar. |
| `tune_threshold.py` | `Unknown` eşiğini doğrulama setinde dengeli doğruluğa göre seçer. |
| `run_attendance.py` | Tespit → tanıma → eşleştirme → anotasyonla karşılaştırma. Rapor ve metrikler üretir. |
| `widerface_data.py` | WIDER FACE'i indirir, açar ve doğrular. |
| `widerface_detect.py` | SCRFD'yi WIDER val'de çalıştırır ve sonuçları resmî formatta yazar. Yarıda kalırsa kaldığı yerden devam eder. |
| `widerface_eval.py` | Resmî MATLAB değerlendirmesinin Python karşılığı, artı boyut ve yoğunluk kırılımları. |
| `widerface_visualize.py` | GT ile tespitleri renk kodlu görsellere ve bir HTML galeriye döker. |
| `widerface_experiment.py` | Kontrollü deneyler. Deney 1: 4 çözünürlük × 2 girdi modu (640 / yeniden boyutlandırmasız). |
| `widerface_compare.py` | Deney koşullarını eşleştirilmiş bootstrap güven aralıklarıyla karşılaştırır ve rapor yazar. |
| `widerface_size_groups.py` | Deney 2: yüz boyutu grupları ve küçük yüz kaçırma analizi. |
| `widerface_jpeg.py` | Deney 3: Q100–Q30 JPEG yeniden sıkıştırma koşulları. |
| `widerface_density.py` | Deney 4: görüntüdeki yüz sayısı ve boyuta göre standartlaştırılmış yoğunluk analizi. |
| `widerface_haar.py` | Deney 5: train doğrulamasıyla seçilen Haar Cascade ve SCRFD karşılaştırması. |
| `widerface_preprocess.py` | Deney 6: büyütme, CLAHE, keskinleştirme ve gürültü azaltma. |
| `widerface_annotation_report.py` | WIDER anotasyon sorunlarını değiştirmeden raporlar. |
| `widerface_audit_native.py` | Deney 1 native hattını ve çok büyük yüz davranışını teknik olarak denetler. |
| `icfd_face_size_analysis.py` | Kompozitlerdeki yüz boyutlarını WIDER ağ-boyutu bulgularıyla karşılaştırır. |

Her script'in kullanım ve çıktı ayrıntıları kendi dosyasının başındaki açıklamada.

## Çalıştırma

```
# Hazırlık (bir kez; çıktıları projede var)
python scripts/prepare_dataset.py
python scripts/prepare_faces.py --all
python scripts/define_face_targets.py

# Kompozit
python scripts/generate_composites.py --all-seats --name class_001
python scripts/generate_composites.py --assign <koltuk>=<öğrenci|fotoğraf> [--assign ...] --name <ad>

# Yoklama testi
python scripts/build_reference_db.py --exclude-annotation outputs/annotations/class_003.json
python scripts/tune_threshold.py --db class_003 --exclude-annotation outputs/annotations/class_003.json
python scripts/run_attendance.py --image outputs/composites/class_003.png --annotation outputs/annotations/class_003.json --db class_003

# WIDER FACE
python scripts/widerface_detect.py run --name scrfd10g_640_val
python scripts/widerface_eval.py --run scrfd10g_640_val
python scripts/widerface_experiment.py exp1
python scripts/widerface_compare.py exp1
python scripts/widerface_size_groups.py run
python scripts/widerface_jpeg.py run
python scripts/widerface_jpeg.py compare
python scripts/widerface_density.py run
python scripts/widerface_haar.py validate
python scripts/widerface_haar.py run
python scripts/widerface_haar.py compare
python scripts/widerface_preprocess.py run
python scripts/widerface_preprocess.py compare
```

## Dikkat edilecekler ve açık konular

- **Veri sızıntısı ve değerlendirme uygunluğu.** Referans fotoğrafı kompozitte kullanılırsa anotasyonda `usable_for_evaluation: false` olur. `build_reference_db.py` aynı dosyayı referanstan çıkarır ve `run_attendance.py` aynı dosya hâlâ DB'deyse çalışmayı durdurur. Ancak `run_attendance.py`, anotasyondaki `usable_for_evaluation` alanını otomatik filtrelemez; raporlanacak kompozitlerin yalnızca test/composite kaynaklarından oluşturulması gerekir.
  - `class_003`'te 8 yüzün 6'sı referans veya doğrulama kaynaklı olduğu için bağımsız değerlendirmeye uygun değildir. Dört öğrencide aynı çekim oturumundan referans da kalmıştır. %100 sonuç demo olarak kullanılmalı, genellenebilir test sonucu olarak kullanılmamalıdır.
- **Poz sorunu (karar bekliyor).** Öğrenci 01, 02, 03 ve 05'in kompozit setinde önden fotoğrafı yok; en iyileri bile 16–28° yukarı ya da aşağı bakıyor. Seçenekler:
  - pozu bir deney faktörü olarak raporlamak;
  - Faz 1 bölümünü bu dört öğrenci için değiştirmek;
  - demolarda referans fotoğrafı kullanmak ve sonucu "değerlendirmede kullanılamaz" olarak işaretlemek.
- **WIDER sonuçlarının sınırı.** Yalnızca tespit ölçüldü, val seti üzerinde, ve sınıf ortamını temsil etmiyor. Daha büyük girdi boyutu ya da iki geçişli tespit öneri olarak duruyor; yoklama sisteminde henüz test edilmedi.
- **Kompozit sınırı.** Yalnızca yüz değişiyor. Saç, kulak ve kafa şekli şablondan geliyor.
- **CSV okurken** `dtype={"student_id": str}` verin, yoksa "01" sayıya dönüşüp "1" olur.
- **Sırada:**
  - kayıt dışı kişilerle ve koşullarla daha fazla kompozit (Faz 5);
  - yalnızca `usable_for_evaluation: true` yüzlerden oluşan birden çok kompozitte yoklamanın ölçülmesi;
  - WIDER'da yararlı görülen girdi/ön işleme adaylarının sınıf görüntülerinde ve ArcFace tanımada doğrulanması;
  - LBPH tanıma karşılaştırması (Haar tespit karşılaştırması tamamlandı).
