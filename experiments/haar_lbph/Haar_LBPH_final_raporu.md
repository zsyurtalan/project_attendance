# Haar Cascade ve LBPH ile sınıf yoklaması

## 1. Amaç ve temel bulgular

Bu çalışmada sınıf görüntülerinden otomatik yoklama almak için Haar Cascade ile yüz tespiti ve Yerel İkili Örüntü Histogramları (Local Binary Patterns Histograms, LBPH) ile kimlik tanıma birlikte değerlendirildi. Amaç, geleneksel bir sistemin yüzleri bulma ve doğru kişilere atama başarısını ayrı ayrı ölçmek, ardından eğitim çözünürlüğü, LBPH parametreleri ve kimlik karar kuralının sonuçlara etkisini incelemekti.

**En yüksek uçtan uca doğruluk, üç değişikliğin birlikte uygulandığı Deney 7’de elde edildi.** 22 kompozitteki 630 gerçek yüzün 117’si doğru tanındı. Başlangıç modelinde bu sayı 58’di. Böylece doğruluk %9,21’den %18,57’ye yükseldi. Haar Cascade’in tespit F1 skoru %95,43 olmasına rağmen eşleşen 606 yüzün 489’una yanlış kimlik atandı. Sistemin yoklama başarısını en fazla sınırlayan aşama kimlik tanıma oldu.

## 2. Veri kümesi ve deney tasarımı

MTF veri kümesinin eğitim, doğrulama ve test bölümleri farklı amaçlarla kullanıldı. Sistem, 240 kişilik referans galerisi üzerinden çalıştı. Her kompozitteki her yüz bağımsız değerlendirildi. Aynı kişinin farklı görüntülerde yer almasına ve bir kimliğin birden fazla kez tahmin edilmesine izin verildi.

**Tablo 1. Veri bölümlerinin deneydeki rolü**

| Bölüm | Ham fotoğraf | Deneyde kullanılan veri | Amaç |
|---|---:|---|---|
| Eğitim | 3.662 | 240 kimlik, 3.552 yüz kırpımı | LBPH referans galerisinin oluşturulması |
| Doğrulama | 332 | 238 kimlik, 327 fotoğraf, 12 kompozit | Her deney ailesinde parametre seçimi |
| Test | 1.252 | 219 kimlik, 496 farklı kaynak fotoğraf, 22 kompozitte 630 yüz | Uçtan uca değerlendirme |

Doğrulama kümesinde eğitim dosyalarıyla birebir aynı olan beş fotoğraf SHA-256 özetleriyle belirlenip çıkarıldı. Kalan her fotoğraf, elle tanımlanmış sınıf maskelerinden yararlanılarak bir kez yerleştirildi. Doğrulama kompozitlerinin üretiminde derin öğrenme modeli kullanılmadı. Doğrulama ve test görüntülerinde bazı sınıf şablonları ortaktır.

Testte projenin mevcut 22 kompoziti kullanıldı. Bu görüntülerde bazı kaynak fotoğraflar birden fazla kez yer aldığı için 630 yüz, 630 bağımsız kişiyi temsil etmez. Test kaynaklarıyla eğitim dosyaları arasında birebir dosya çakışması bulunmadı. Gerçek etiket kayıtlarında kaynak özeti bulunan 582 yüzün tamamı doğrulandı. Kalan 48 yüzün yerel kaynaklarına erişildi, ancak özgün özetleri kayıtlarda bulunmuyordu. Dosya özeti denetimi yeniden kodlanmış kopyaları dışlamaz.

### 2.1. Eğitim yüzlerinin hazırlanması

MTF eğitim portreleri 1024 × 1024 piksel boyutundadır. Yüzler kadrajın büyük bölümünü doldurduğundan önce her kimliğin alfabetik sıradaki ilk fotoğrafıyla 240 görüntülük bir ön çalışma yapıldı. Kenar payı olmadan 203 görüntüde (%84,58), dört kenara kısa kenarın %25’i kadar kenar pikseli tekrarı eklendiğinde 233 görüntüde (%97,08) en az bir yüz adayı bulundu. Bu nedenle eğitim portrelerinin taranmasında kenar payı kullanıldı.

Tespit sırasında eğitim görüntülerinin uzun kenarı 320 piksele indirildi. Haar kutuları özgün çözünürlüğe geri taşındı ve görüntü sınırlarında kesildi. Her tek kişilik portrede, genişliği ve yüksekliği görüntünün ilgili boyutunun en az yarısı olan en büyük kutu seçildi. Böylece küçük ayrıntıların kişi etiketiyle galeriye alınması sınırlandı. Eklenen kenar pikselleri LBPH kırpımına dahil edilmedi.

**Tablo 2. Eğitim görüntülerinde Haar Cascade sonuçları**

| İşlem sonucu | Görüntü sayısı | Tüm eğitim görüntülerine oranı |
|---|---:|---:|
| En az bir aday kutu bulundu | 3.564 | %97,32 |
| Hiç kutu bulunamadı | 98 | %2,68 |
| Yalnızca boyut koşulunu karşılamayan kutular bulundu | 12 | %0,33 |
| LBPH eğitimine kabul edildi | 3.552 | %97,00 |
| Okuma veya işleme hatası oluştu | 0 | %0,00 |

İlk satır, kabul edilen 3.552 görüntü ile küçük kutular nedeniyle elenen 12 görüntüyü birlikte kapsar. Toplam 110 fotoğraf eğitim dışında kaldı. **240 kimliğin tamamı galeride korundu.** Kullanılabilir kırpım oranı, eğitim portreleri için elle doğrulanmış tespit doğruluğu olarak yorumlanmamalıdır.

### 2.2. Tespit ve tanıma akışı

OpenCV’nin hazır `haarcascade_frontalface_default.xml` sınıflandırıcısı kullanıldı. Kompozitler özgün çözünürlüklerinde, eğitim portrelerine özgü kenar payı ve minimum yüz oranı uygulanmadan tarandı. Görüntüler gri tona çevrildi ve Haar taraması için histogram eşitleme yapıldı. Ölçek çarpanı 1,1, minimum komşu sayısı 5 ve en küçük tarama penceresi 24 × 24 piksel olarak sabit tutuldu.

Tespit edilen bölgeler, histogram eşitlemesi uygulanmamış gri görüntüden kırpılarak 112 × 112 piksele dönüştürüldü. LBPH, merkez piksel çevresindeki parlaklık farklarını ikili örüntülerle temsil eder. Yüz bölgelere ayrılır ve her bölgenin örüntü histogramları birleştirilir. Referans ile sorgu arasındaki düşük histogram mesafesi daha yakın eşleşmeyi ifade eder.

Önceki SCRFD ile hizalanmış referanslar, ArcFace vektörleri ve eski LBPH modeli geleneksel sistemin eğitiminde kullanılmadı. Deneyler arasında yalnızca tanıma aşamasını karşılaştırabilmek için ilk Haar taramasından kaydedilen kutular sabit tutuldu. Her yöntemde kimlik tahminleri yeniden hesaplandı. Tüm tahminler kaydedildikten sonra gerçek etiketler (Ground Truth, GT) ile eşleştirme yapıldı.

Doğrulama kimliklerinin tamamı galeride bulunduğu için galeri dışından gelen kişilerin yanlış kabul oranına dayalı bir ret eşiği belirlenemedi. Kapalı küme karar kuralıyla her tespit için bir kimlik seçildi. Bu nedenle bütün deneylerde **Unknown sayısı sıfırdır**. Bu sonuç, sistemin kayıtlı olmayan kişileri ayırt edebildiği anlamına gelmez.

## 3. Değerlendirme ölçütleri

Her kompozitte Haar kutuları ile GT kutularının kesişim alanının birleşim alanına oranı (IoU) hesaplandı. Kutu çiftleri azalan IoU sırasına kondu. IoU ≥ 0,40 koşulunu sağlayan ve daha önce kullanılmamış kutular birebir eşleştirildi. Kimlik bilgileri bu eşleştirmeye katılmadı.

- **TP** bir GT yüzüyle eşleşen tespit, **FP** eşleşmeyen tespit, **FN** ise kaçırılan GT yüzüdür.
- **Kesinlik (precision)** = TP / (TP + FP). **Duyarlılık (recall)** = TP / (TP + FN). **F1** = 2TP / (2TP + FP + FN).
- **Eşleşen yüzlerde tanıma doğruluğu** = doğru kimlik sayısı / TP.
- **Uçtan uca doğruluk** = doğru kimlik sayısı / toplam GT yüz sayısı.

Uçtan uca doğruluk kaçırılan yüzleri de hesaba katar. Fazladan tespitler bu oranın paydasına ayrıca eklenmez. Bu nedenle yanlış yoklama kaydı oluşturabilecek FP sayısı ayrıca raporlandı. Oranlar, tüm görüntülerdeki sayılar toplanarak hesaplandı.

## 4. Deneyler ve parametre seçimi

Başlangıç modeli D0 olarak adlandırıldı. D1, D3 ve D4’te birer yöntem değişikliği bağımsız olarak incelendi. Her aileden doğrulama kümesinde en çok doğru kimlik üreten seçenek alındı. D7’de bu üç seçenek ek parametre araması yapılmadan birleştirildi.

**Tablo 3. Doğrulama kümesindeki adaylar ve seçilen ayarlar**

| Deney | İncelenen seçenekler | Testte kullanılan ayar | Doğru / 327 | Uçtan uca |
|---|---|---|---:|---:|
| D0 – Başlangıç | Standart LBPH | 112 px, yarıçap 1, 8×8 ızgara, en yakın tek örnek | 42 | %12,84 |
| D1 – Çözünürlük | 40, 60, 80 px ve çoklu çözünürlük galerisi | Eğitimde 112 → 80 → 112 px | 58 | %17,74 |
| D3 – LBPH parametreleri | Giriş boyutu, yarıçap ve ızgara için beş farklı ayar | 112 px, yarıçap 3, 6×6 ızgara | 60 | %18,35 |
| D4 – Kimlik kararı | Üçlü oy, ağırlıklı beşli oy, en yakın üç örneğin ortalaması, dengeli galeri | Kişi başına en yakın üç mesafenin ortalaması | 46 | %14,07 |
| **D7 – Birleşik yöntem** | **D1, D3 ve D4’ün seçilen ayarları** | **80 → 112 px, yarıçap 3, 6×6 ızgara, üçlü ortalama** | **70** | **%21,41** |

**D1’de** eğitim kutularının medyan genişliğinin 1.011 piksel, eşleşen test kutularının ise 61 piksel olması nedeniyle çözünürlük farkı incelendi. Eğitim kırpımları önce 80 piksele küçültüldü, ardından tekrar 112 piksele çıkarıldı. Test yüzlerine ek küçültme uygulanmadı. Doğrulamada 40 ve 60 piksel seçenekleri sırasıyla 53 ve 55, dört çözünürlüğü birleştiren galeri ise 54 doğru kimlik üretti.

**D3’te** komşu sayısı 8 olarak sabit tutuldu. 112 piksel girişte yarıçap ve ızgara çiftleri (2, 8×8), (2, 6×6) ve (3, 6×6) sırasıyla 50, 36 ve 60 doğru sonuç verdi. 80 piksel girişte (1, 6×6) ve (2, 4×4) ayarlarıyla 34 ve 38 doğru sonuç alındı. Bu karşılaştırma, yarıçap ve ızgara değişikliklerinin ortak etkisini gösterir.

**D4’te** en yakın üç referansın çoğunluk oyu ve beş referansın ters mesafe ağırlıklı oyu 42’şer doğru kimlik üretti. Kişi başına iki örnekle sınırlandırılan dengeli galeride bu sayı 19’a düştü. En yüksek sonuç, her kimlik için en yakın üç referansın ortalama uzaklığı hesaplandığında elde edildi.

### 4.1. Deney 7’nin karar kuralı

D7’de 3.552 eğitim kırpımına D1’in çözünürlük dönüşümü uygulandı ve D3’ün parametreleriyle yeni bir LBPH modeli eğitildi. Her sorgu yüzü için 240 kimliğin her birine ait referans mesafeleri küçükten büyüğe sıralandı. Bir kimliğin referans sayısı *n* ise ilk *k* = min(3, *n*) mesafenin aritmetik ortalaması alındı. En küçük ortalamayı veren kimlik seçildi. Yalnızca iki referansı bulunan beş kişide iki mesafe de kullanıldı.

Bu karar kuralında tek bir referansa çok yakın olmak kimliğin seçilmesi için her zaman yeterli değildir. Sonuç dosyalarında `decision_score` kazanan kimliğin karar ortalamasını, `lbph_distance` ise aynı kimliğin en yakın tek referansına ait uzaklığı gösterir.

## 5. Test sonuçları

### 5.1. Yüz tespiti

Haar Cascade 22 kompozitteki 630 gerçek yüz için 640 kutu üretti. Bunların 606’sı gerçek yüzlerle eşleşti. 34 kutu eşleşme dışında kaldı ve 24 gerçek yüz kaçırıldı.

| GT | Tespit | TP | FP | FN | Kesinlik | Duyarlılık | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 630 | 640 | 606 | 34 | 24 | %94,69 | %96,19 | %95,43 |

### 5.2. Kimlik tanıma ve uçtan uca başarı

**Tablo 4. Aynı 22 kompozit ve sabit Haar kutuları üzerinde test sonuçları**

| Deney | Doğru | Yanlış | Unknown | Tanıma (n = 606) | Uçtan uca (n = 630) | D0’a göre fark |
|---|---:|---:|---:|---:|---:|---:|
| D0 – Başlangıç | 58 | 548 | 0 | %9,57 | %9,21 | — |
| D1 – Çözünürlük | 83 | 523 | 0 | %13,70 | %13,17 | +3,97 puan |
| D3 – LBPH parametreleri | 86 | 520 | 0 | %14,19 | %13,65 | +4,44 puan |
| D4 – Kimlik kararı | 68 | 538 | 0 | %11,22 | %10,79 | +1,59 puan |
| **D7 – Birleşik yöntem** | **117** | **489** | **0** | **%19,31** | **%18,57** | **+9,37 puan** |

Farklar yuvarlanmamış oranlardan hesaplandı. D7, D0’a göre 59 ve en başarılı tekil değişiklik olan D3’e göre 31 ek yüzü doğru tanıdı. D3’e göre uçtan uca artış 4,92 yüzde puandır.

Yüz bazında eşleştirilmiş karşılaştırmada D0’ın yanlış tanıdığı 77 yüz D7’de doğru tanındı. Buna karşılık D0’ın doğru tanıdığı 18 yüz D7’de yanlış bir kimlikle eşleşti. Her iki yöntem de 40 yüzü doğru tanıdı. D7, 22 görüntünün 14’ünde doğru sayısını artırdı, altısında aynı sonucu verdi ve ikisinde geride kaldı. Örneğin 59 kişilik 014 numaralı kompozitte doğru sayısı 3’ten 17’ye, 48 kişilik 018 numaralı kompozitte 8’den 17’ye çıktı. Sınıf 10 ve 11’de ise birer doğru kimlik kaybedildi.

### 5.3. Sınıf mevcuduna göre sonuçlar

**Tablo 5. Gerçek sınıf mevcuduna göre Haar tespiti ve D7 kimlik sonuçları**

| Kişi | Kompozit | GT | TP | FP | FN | F1 | D0 doğru | D7 doğru | D7 uçtan uca |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 7 | 56 | 54 | 6 | 2 | %93,10 | 4 | 14 | %25,00 |
| 15 | 5 | 75 | 75 | 14 | 0 | %91,46 | 10 | 16 | %21,33 |
| 29 | 2 | 58 | 58 | 5 | 0 | %95,87 | 7 | 13 | %22,41 |
| 48 | 3 | 144 | 135 | 6 | 9 | %94,74 | 16 | 29 | %20,14 |
| 59 | 4 | 236 | 226 | 3 | 10 | %97,20 | 16 | 41 | %17,37 |
| 61 | 1 | 61 | 58 | 0 | 3 | %97,48 | 5 | 4 | %6,56 |
| **Toplam** | **22** | **630** | **606** | **34** | **24** | **%95,43** | **58** | **117** | **%18,57** |

Yaklaşık 30 kişilik grupta 29, yaklaşık 50 kişilik grupta 48 kişilik görüntüler yer aldı. Yaklaşık 60 kişilik grupta 59 ve 61 kişilik kompozitler birlikte değerlendirildiğinde D7, 297 yüzün 45’ini doğru tanıdı (%15,15). 35–44 kişilik kompozit bulunmadığından yaklaşık 40 kişilik grup için ölçüm yapılamadı.

61 kişilik tek görüntüde tespit F1 skoru %97,48 iken uçtan uca doğruluk %6,56’da kaldı. Bu örnek, yüzleri bulmadaki yüksek başarının kimlik tanımayı garanti etmediğini gösterir. Şablon, yüz boyutu, poz ve kişi dağılımı da değiştiği için gözlenen farklar yalnızca sınıf mevcuduna bağlanamaz.

## 6. Diğer sistemlerle karşılaştırma

Önceki SCRFD + ArcFace ve SCRFD + LBPH deneylerinin kayıtlı sonuçları kullanıldı. Sistemler aynı görüntüler ve aynı IoU eşiği üzerinden karşılaştırıldı. Aşağıdaki alt kümeler birbiriyle örtüştüğünden satırlar toplanmamalıdır.

**Tablo 6. Ortak görüntülerde uçtan uca doğruluk**

| Görüntü kümesi | GT | Haar + LBPH D0 | Haar + LBPH D7 | SCRFD + LBPH | SCRFD + ArcFace |
|---|---:|---:|---:|---:|---:|
| Tüm 22 kompozit | 630 | 58 (%9,21) | 117 (%18,57) | — | 601 (%95,40) |
| Ana deneydeki 10 kompozit | 499 | 44 (%8,82) | 87 (%17,43) | — | 471 (%94,39) |
| Sınıf 10 ve 11 | 109 | 12 (%11,01) | 10 (%9,17) | 4 (%3,67) | 97 (%88,99) |

Tüm kompozitler için verilen SCRFD + ArcFace sonucu, 12 görüntüde 640 ve 10 görüntüde 1024 piksel giriş kullanan iki çalışma grubunu birleştirir. SCRFD girişinin 1024 pikselde sabit tutulduğu ana deneyde Haar 499 yüzün 477’sini, SCRFD ise 497’sini tespit etti. Eşleşen yüzlerde tanıma doğruluğu D7 için 87/477 (%18,24), SCRFD + ArcFace için 471/497 (%94,77) oldu. Tespit sayıları arasındaki 20 yüzlük fark, doğru tanınan kimlik sayısındaki 384 yüzlük farkın yalnızca küçük bir bölümünü açıklayabilir.

SCRFD + LBPH sonuçları yalnızca sınıf 10 ve 11 için mevcuttur. Bu iki görüntüde D7, SCRFD + LBPH’den altı fazla doğru kimlik üretti ancak D0’ın iki doğru kimlik gerisinde kaldı. Referans hazırlama, yüz hizalama, tespit ve karar kuralları da değiştiği için bu fark yalnızca dedektöre atfedilemez.

## 7. Sonuç ve sınırlılıklar

Geleneksel sistemde en yüksek doğruluk, eğitim çözünürlüğünün uyarlanması, daha geniş LBPH komşuluğu ve kişi başına birden fazla referans kullanılmasıyla elde edildi. D7’nin başlangıca göre net kazanımı 59 yüz oldu. İkili yöntem birleşimleri sınanmadığı için bu kazanımın ne kadarının yöntemler arasındaki etkileşimden kaynaklandığı belirlenemedi.

D7’de doğru tanınamayan 513 gerçek yüzün 24’ü tespit edilemedi, 489’u ise yanlış kişiyle eşleştirildi. Böylece gerçek yüzler üzerindeki başarısızlıkların **%95,32’si kimlik atama aşamasında** gerçekleşti. Ayrıca 34 fazladan tespit de kapalı küme kararı nedeniyle birer kimlik aldı. Bu sonuçlar, mevcut ayarlarla sistemin doğrudan otomatik yoklama kaydı üretmek için yeterli doğruluğa ulaşmadığını gösterir.

Sonuçlar, elle hazırlanmış sınıf kompozitleri ve kayıtlı kimliklerle sınırlıdır. Önceki deneylerde aynı test görüntüleri incelendiği için D7 karşılaştırması bağımsız bir kör test değildir. D7 için yeni bir eşik veya parametre taraması yapılmadı. Gerçek sınıflardaki performansın ve galeri dışındaki kişileri reddetme başarısının ayrıca ölçülmesi gerekir.

## Ek. Deney kayıtları ve tekrarlanabilirlik

- [Haar eğitim kayıtları](results/train_detections.csv), [kimlik bazında eğitim sayıları](results/train_identities.csv), [elenen görüntüler](results/train_failures.csv) ve [kaynak denetimi](results/source_audit.csv)
- [Tüm doğrulama adayları](optimization/results/validation/summary.csv), [önceden seçilen parametreler](optimization/results/selection.json) ve [D0, D1, D3, D4 test sonuçları](optimization/results/test/summary.csv)
- [D7 uygulaması](optimization/experiment7.py), [model dosyası](optimization/experiment_7/lbph7.yml.gz), [etiketler](optimization/experiment_7/labels.json) ve [parametreler](optimization/experiment_7/config.json)
- [D7 doğrulama sonuçları](optimization/experiment_7/validation/summary.csv), [test özeti](optimization/experiment_7/test/summary.csv), [görüntü sonuçları](optimization/experiment_7/test/images.csv) ve [mevcut grupları](optimization/experiment_7/test/groups.csv)
- [D7 yüz kayıtları](optimization/experiment_7/test/faces.csv), [karar mesafeleri](optimization/experiment_7/test/decisions.csv), [işaretlenmiş kompozitler](optimization/experiment_7/test/visuals) ve [önceki sistemlerin sonuçları](results/comparison.csv)

D7, Python 3.14.4, OpenCV 5.0.0 ve NumPy 2.5.4 ortamında çalıştırıldı. Proje kökünden aşağıdaki komut yalnızca D7’yi yeni bir dizinde tekrarlar. Başlangıç deneyinin eğitim kırpımları, kayıtlı Haar kutuları ve önceki doğrulama kompozitleri gereklidir.

```powershell
.\.venv\Scripts\python.exe -B experiments\haar_lbph\optimization\experiment7.py --out deney7_tekrar
```
