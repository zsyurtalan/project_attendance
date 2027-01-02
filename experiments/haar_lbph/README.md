# MTF sınıf yoklaması · Haar Cascade + LBPH

[Deney raporu](results/report.md) · [Genel sonuçlar](results/summary.csv) · [Görüntüler](results/images.csv) · [Karşılaştırma](results/comparison.csv)

Bu deney OpenCV'nin hazır frontal Haar sınıflandırıcısı ile yüz buluyor ve ham MTF eğitim fotoğraflarından sıfırdan eğitilen LBPH ile kimlik tahmin ediyor. Girdi olarak mevcut kompozit PNG dosyalarını kullanıyor. Kompozitlerin daha önce nasıl üretildiği bu deneyin kapsamı dışında. Tahmin hattı hiçbir sinir ağı, eski LBPH modeli, yüz noktası, referans veritabanı veya embedding kullanmıyor.

## Yeniden çalıştırma

Proje kökünde PowerShell ile çalıştırın. İlk komut mevcut çıktıları yalnızca okur ve doğrular. İkinci komut eğitimi, tahmini, değerlendirmeyi ve görselleştirmeyi yeni bir klasörde tekrarlar. Üçüncü komut yeni sonuçları doğrular.

```powershell
.\.venv\Scripts\python.exe -B experiments\haar_lbph\verify.py
.\.venv\Scripts\python.exe -B experiments\haar_lbph\pipeline.py --out tekrar_01
.\.venv\Scripts\python.exe -B experiments\haar_lbph\verify.py --out tekrar_01
```

Çıktı adı bu klasör altında oluşturulur. Mevcut adlar kabul edilmez. Korunan ilk çalışma `results` içindedir. Uzantılar ve dosya adları değişmemelidir. Deney Python 3.14.4, opencv-contrib-python 5.0.0.93 (cv2 5.0.0), NumPy 2.5.4 ve Pillow 13.0.0 ile çalıştırıldı. OpenCV başına bir iş parçacığı, portrelerde en fazla altı paralel işçi ve deterministik sıralama kullanılır. OpenCL kapalıdır. Sürelerin, dosya sıkıştırmasının ve farklı kütüphane sürümlerinde küçük sayısal farkların değişmesi mümkündür.

## Girdiler ve ön deneme

- `data/raw/MTF_face_recognition` altında train 3.662, val 332 ve test 1.252 JPG içeriyor. Üç bölümde de 240 kimlik var. Eğitim yalnızca train ile yapılır. Test fotoğrafları yalnızca değerlendirme aşamasında kaynak doğrulaması için okunur.
- `models/haarcascades/haarcascade_frontalface_default.xml` tek dedektördür. Haar parametreleri her iki tarafta da ölçek çarpanı 1,1, minNeighbors 5 ve en küçük pencere 24 × 24 pikseldir. Dedektör gri ton ve histogram eşitleme kullanır. Komşu sayısı bir güven olasılığı değildir.
- Ön denemede her eğitim klasöründen sıralı ilk fotoğraf alındı. 240 görüntüde kenar payı olmadan 203, dört yanda kısa kenarın %25'i kadar kenar tekrarıyla 233 görüntüde en az bir kutu bulundu. Kaçırılan görüntü sayısı 37'den 7'ye indi. Kenar payıyla, tespit bulunan örneklerde en büyük kutunun medyan genişliği fotoğrafın %98,8'iydi. Yüzün kadrajı doldurması Haar penceresinin yerleşimini sınırlayabilir. Bu deney kenar payının katkısını gösterir, her kaçırmanın nedenini belirlemez.
- Bu sonuca göre yalnızca tek kişilik eğitim portreleri, tarama maliyetini azaltmak için uzun kenarı en fazla 320 piksele indirilerek ve kenar payı eklenerek taranır. Bulunan kutular özgün koordinatlara geri taşınır, görüntüyle kesiştirilir. Eklenen pikseller eğitim kırpımına girmez. Tek kişilik yakın portrelerde küçük ayrıntıların kimlik etiketi almasını sınırlamak için en ve boyun ikisi de özgün boyutların en az yarısı olmalıdır. Uygun kutular arasında alan, komşu sayısı ve koordinat önceliğiyle bir kutu seçilir. Tüm adaylar kayıtlıdır. Yüz bulunamazsa tüm kareyi eğitim örneği olarak kullanma yoluna gidilmez.

## Eğitim ve tahmin akışı

1. `pipeline.py` klasör adlarını sıralayıp sıfırdan başlayan etiketler üretir. Orijinal gri görüntüden kırpılan kutu 112 × 112 yapılır. Küçültmede INTER_AREA, büyütmede INTER_LINEAR kullanılır. Histogram eşitleme yalnızca Haar taraması içindir. LBPH'ye geçen görüntüye ek hizalama veya histogram eşitleme uygulanmaz.
2. LBPH yarıçapı 1, komşu sayısı 8, yatay ve dikey hücre sayısı 8 × 8. Model OpenCV'nin sıkıştırılmış YAML biçimiyle kaydedilir, tahminden önce diskten geri yüklenir. 3.552 örnek ve 240 kimlik içerir.
3. `outputs/mtf_composite` dizinindeki tüm 22 PNG özgün çözünürlükte, kenar payı ve portre boyut filtresi olmaksızın taranır. Her Haar kutusu aynı kırpma, gri ton ve boyut işlemlerinden geçer. Her tespit bağımsızdır, aynı isim birden fazla kez seçilebilir. Küçük LBPH uzaklığı daha yakın eşleşmedir.
4. Önceki iki LBPH raporunda `unknown_threshold` boş. Val bölümündeki 240 kimliğin tamamı yeni galeride de bulundu. Bu bölünmeyle galeri dışı kişileri yanlış kabul oranı doğrudan ölçülemediği için Unknown eşiği kalibre edilmedi. Önceki deneylerle karşılaştırılabilir kapalı küme top-1 kullanıldı. Geçerli tahmin her zaman bir isim alır. Olası teknik hatalar ayrı hata alanında belirtilir. Gerçek kullanımda yabancı kişileri reddetme başarısı bu ölçümlerden çıkarılamaz.
5. Tüm tahminler yazıldıktan sonra `sealed.json` dosyasına model, betik ve tahmin özetleri kaydedilir. Ancak bu aşamadan sonra `evaluate.py` aynı adlı `_ground_truth.json` dosyalarını okur. Eski `data/MTF_Samples/test` yolları yalnızca kaynak kontrolünde yerel test dizinine eşlenir. SHA-256 denetimi birebir dosya örtüşmesini sınar. Aynı kişinin farklı fotoğrafları veya yeniden kodlanmış kopyalar bu denetimle ayırt edilemez.

## Değerlendirme

Kutu biçimi xyxy, sağ ve alt sınır hariçtir. IoU kesişim alanının birleşim alanına oranıdır. Önceki deneyle aynı biçimde her görüntüde tüm çiftler azalan IoU, eşitlikte azalan tespit ve GT indeksiyle sıralanır. IoU ≥ 0,40 ve her iki kutu boşta ise çift kabul edilir. Kimlikler yalnızca eşleştirme bittikten sonra karşılaştırılır.

- TP eşleşen tespit, FP eşleşmeyen tespit, FN kaçan gerçek yüz sayısıdır. Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2TP / (2TP + FP + FN).
- Tanıma doğruluğu doğru / TP, uçtan uca doğruluk doğru / (TP + FN). Tanıma hataları ve Unknown yalnızca eşleşmiş yüzlerde sayılır. Eşleşmeyen tespitlerin tahmini ve mesafesi saklanır. Kaçan yüzlerin tahmin alanları, eşleşmeyen kutuların IoU alanları boş kalır. Sıfır paydalı oranlar tanımsızdır.
- Her GT görünümü ayrı sayılır. Grup sonuçları yüz sayıları üzerinden toplanır. Bazı kaynak fotoğraflar birden çok kompozitte yer alır. Sonuçlar bağımsız kişiler üzerinden ölçülen başarı olarak yorumlanmamalıdır.
- Karşılaştırma kayıtları `outputs/experiment`, `experiment_1`, `experiment_2` ve `lbph_experiment_classroom_10_`, `lbph_experiment_classroom_11` içinden okunur. Kayıtlı kutular yeniden eşleştirilir ve eski sayılarla tutarlılık denetlenir. Örtüşen deneyler iki kez sayılmaz. 10 görüntülük ana karşılaştırmada SCRFD girişi 1024, önceki 12 görüntüde 640 pikseldir. Üç sistemin ortak alt kümesi sınıf 10 ve 11'dir. Ek derin öğrenme çıkarımı yapılmaz.

## Çıktı rehberi

| Dosya | İçerik |
|---|---|
| [pilot.csv](results/pilot.csv) | Her kimliğin ilk fotoğrafında kenar paylı ve paysız deneme |
| [train_detections.csv](results/train_detections.csv) | Kaynak, SHA-256, kutular, karar ve kırpım indeksi |
| [train_failures.csv](results/train_failures.csv) | Kaçan, küçük kutu nedeniyle elenen ve okunamayan görüntüler |
| [train_identities.csv](results/train_identities.csv) | Her kişi için toplam, tespit, kullanılan ve başarısız sayıları |
| [labels.json](results/labels.json) · [training.json](results/training.json) | Kimlik eşleştirmesi, ayarlar, sürümler ve eğitim özeti |
| [train_crops.npz](results/train_crops.npz) · [lbph.yml.gz](results/lbph.yml.gz) | Gri kırpımlar ve sayısal etiketler, eğitilmiş model |
| [predictions.json](results/predictions.json) · [sealed.json](results/sealed.json) | Ham tahminler, zamanlar ve bütünlük kayıtları |
| [faces.csv](results/faces.csv) · [identities.csv](results/identities.csv) | Her gerçek yüz ve fazladan tespit, kişi bazında sonuçlar |
| [summary.csv](results/summary.csv) · [summary.json](results/summary.json) | Genel ölçümler ve ayrıntılar |
| [images.csv](results/images.csv) · [groups.csv](results/groups.csv) | Görüntü, gerçek mevcut ve yaklaşık grup sonuçları |
| [source_audit.csv](results/source_audit.csv) | GT kaynak dosyaları ve eğitimle çakışma denetimi |
| [baseline_images.csv](results/baseline_images.csv) · [comparison.csv](results/comparison.csv) | Eski sonuçların doğrulanması ve ortak kümeler |
| [report.md](results/report.md) · [visuals](results/visuals) | Türkçe rapor, kutu numaraları ve kimlik tablosu içeren 22 kompozit |

CSV oranları 0–1 aralığındadır. Görsellerde doğru kimlik yeşil, yanlış kimlik sarı, kaçırılan GT pembe, fazladan tespit mavi, Unknown mor ile gösterilir. Numaralar her görüntünün altındaki tabloya karşılık gelir.
