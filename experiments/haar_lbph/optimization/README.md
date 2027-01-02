# Haar + LBPH optimizasyon deneyleri

[Karşılaştırmalı rapor](results/report.md) · [Doğrulama tablosu](results/validation/summary.csv) · [Test tablosu](results/test/summary.csv) · [Model listesi](results/models/index.json)

Üç değişikliğin etkisi ayrı ayrı ölçüldü. Birleşik bir ayar aranmadı. Ana ölçüt doğru kimlik sayısının tüm gerçek yüzlere oranı. Her aday aynı Haar kutularını kullandığı için doğrulamada en çok doğru kimliği veren ayar aynı zamanda en yüksek uçtan uca doğruluğu verir.

## Çalıştırma

Proje kökündeki PowerShell oturumunda ilk komut sonuçları okur. İkinci komut tüm akışı yeni bir alt dizine yazar. Var olan bir çalışma dizini seçilirse durur.

```powershell
.\.venv\Scripts\python.exe -B experiments\haar_lbph\optimization\checks.py
.\.venv\Scripts\python.exe -B experiments\haar_lbph\optimization\runs.py --out tekrar_01
```

[İlk deneyin](../README.md) ortamı, kodu, elle onaylanmış sınıf maskeleri, ham MTF verisi ve orijinal kompozitler gerekir. İlk deneyin `results` dizininden eğitim kırpımları, etiketleri, eğitim kayıtları, Haar kutuları ve bütünlük bilgileri okunur. Eski dosyalara yazılmaz. Bu çalışma, zaman damgaları ve sıkıştırma farkları dışında aynı deney kararlarını üretecek şekilde sabit sıralama ve 20270102 tohumu kullanır.

## Doğrulama ve test ayrımı

1. `validation.py` ham val dosyalarını eğitim ve test dosyalarının SHA-256 özetleriyle kontrol eder. 332 fotoğrafın 5'i eğitimde de bulundu. Kalan 327 benzersiz fotoğraf 238 kimlik içerir. [Ayrım kaydı](results/validation/split.csv) her fotoğrafın durumunu gösterir. Bu kontrol yeniden kodlanmış benzer görüntüleri tespit etmez.
2. Her fotoğraf bir defa kullanılır. Aynı kompozitte aynı kimlik iki kez yer almaz. Daha çok görüntüsü kalan kimliklere öncelik verilir. Sınıf 09, 12, 08, 05, 06, 02, 03, 04, 09, 12, 05 ve 06 şablonları sırayla kullanılır. Kırpılmış val portresi, yüz çokgeninin uzun kenarına göre ölçeklenir, merkezden alınır ve kenarı yumuşatılmış elle çizilmiş maskeye yerleştirilir. Derin model çalıştırılmaz. Bu basit yerleştirme test kompozitlerindeki hizalama, poz veya ışığı tam olarak taklit etmez. Şablonlar ortak olduğundan sonuçlar yeni sınıf ortamlarına genellenemez.
3. Doğrulama GT kutusu maskeyi çevreleyen dikdörtgendir. Aynı hazır frontal Haar dedektörü 12 tam görüntüde 330 kutu üretir. Tahmin girişi yalnızca görüntü ve Haar kutularıdır. `distances.py` tüm referansların OpenCV LBPH mesafelerini `predict_collect` ile kaydeder. Satırlar görüntü ve tespit sırasını, sütunlar `train_crops.npz` içindeki kırpım sırasını izler. Kontrol amacıyla seçilen satırlarda sonuçlar OpenCV top-1 ile de karşılaştırılır.
4. Her aşamada tüm tahminler yazılıp özetleri `sealed.json` dosyasına kaydedildikten sonra değerlendirme başlar. [Seçim kaydı](results/selection.json) testten önce üretilir. Her ailede en çok doğru tanıma, eşitlikte tanımlı aday sırası kullanılır. Deney 0 yalnızca karşılaştırma içindir.
5. Test için ilk deneyin 22 özgün PNG dosyasından aynı 640 Haar kutusu kırpılır. Önceki kimlik tahminleri girdi olarak kullanılmaz. Başlangıç modeli baştan eğitilir ve önceki tahminler ile sayısal tutarlılığı ayrıca kontrol edilir. Kutular GT ile azalan IoU sırasında birebir eşleştirilir. Alt sınır 0,40. Kimlik kararları bağımsızdır. Eşleşen görüntülerdeki tanıma oranının paydası 606, uçtan uca oranın paydası 630'dur. Unknown eşiği kullanılmaz. Daha önce incelenmiş test kümesinde yapılan bu karşılaştırma yeni, kör bir test değildir.

## Adaylar

| Deney | Tek başına değiştirilen ayar |
|---|---|
| 0 | 3.552 eğitim kırpımı, 240 kişi, 112 × 112 gri giriş, radius 1, 8 komşu, 8 × 8 ızgara. En yakın tek referans. |
| 1 | Sadece eğitim kırpımları 112'den 40, 60 veya 80 piksele INTER_AREA ile indirilip 112'ye INTER_LINEAR ile çıkarılır. Dördüncü aday bunları ve özgün referansları birleştirir. Bu adayda 14.208 mesafenin en küçüğü alınır. |
| 3 | Sekiz komşu sabit. A, B, C sırasıyla 112 px üzerinde yarıçap ve ızgara olarak (2, 8×8), (2, 6×6), (3, 6×6). D ve E her iki tarafta 112'den 80 px'e küçültülür, (1, 6×6) ve (2, 4×4) kullanılır. |
| 4 | Başlangıç mesafeleriyle en yakın üç referansın çoğunluk oyu, beş referansın ters mesafe ağırlıklı oyu, kişi başına en yakın üç mesafenin ortalaması ve her kimlikten sabit tohumla iki örnek seçilen dengeli galeri karşılaştırılır. Oylamada eşitliği en yakın referans çözer. |

Deney 4'ün seçilen `mean3` kuralı her kimliğin en yakın üç mesafesinin ortalamasını hesaplar. Yalnızca iki referansı olan beş kimlikte ikisini de kullanır. En düşük ortalama kazanır. Yeni bir LBPH özellik modeli gerekmez. [İlk model](../results/lbph.yml.gz) ile birlikte `runs.py` içindeki `choose_ref` gerekir. Tek başına OpenCV predict çağrısı bu oylamayı yapmaz. [Karar tablosunda](results/test/exp4_mean3/decisions.csv) `decision_score` seçilen ortalama, `lbph_distance` ise kazanan kimliğin en yakın tek referansına uzaklıktır. Görsel ve faces.csv ikinci değeri gösterir.

## Sonuçları inceleme

- [Deney 1 modeli](results/models/low80.yml.gz) ve [Deney 3 modeli](results/models/C.yml.gz) bağımsız eğitildi. [Etiketler](results/models/labels.json) aynı kimlik sırasını kullanır. Model ayar dizisi eğitim ara çözünürlüğü, LBPH giriş boyutu, yarıçap ve kare ızgara kenarı sırasındadır.
- [Görüntü karşılaştırması](results/images.csv) doğru sayısını, [yüz karşılaştırması](results/paired_faces.csv) başlangıç modeline göre değişimi gösterir. Aynı kişinin farklı sınıflardaki her görünümü ayrı sayılır.
- Her test klasöründe `predictions.json`, `faces.csv`, `images.csv`, `groups.csv` ve genel özetler bulunur. D1, D3 ve D4 için ayrıca `decisions.csv` ve 22'şer işaretli kompozit vardır. [Raporun](results/report.md) alt kısmında görüntüler bağlantılıdır.
- Her sınıfta iyileşme beklenmemelidir. Örneğin 29 kişilik 016 kompozitinde D3 doğru sayısını 3'ten 8'e yükseltti, sınıf 11'de ise 5'ten 3'e düşürdü. Yüzler tekrarlandığından oranlar bağımsız öğrenciler üzerinden ölçülen başarı değildir.
