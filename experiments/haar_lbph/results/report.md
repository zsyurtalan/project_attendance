# Haar Cascade ve LBPH ile sınıf yoklaması

**22 kompozitte 630 gerçek yüzün 58’i doğru tanındı. Uçtan uca doğruluk %9,21.** Gerçek yüzlerden 24 tanesi kaçırıldı, 548 tanesine yanlış isim verildi. Eşleşmeyen 34 tespit ayrıca sayıldı.

## Eğitim ve veri kontrolü

Haar 3662 fotoğrafın 3564 tanesinde en az bir aday buldu. Toplam 3602 aday kutusu vardı. 98 fotoğrafta kutu çıkmadı, 12 fotoğrafta yalnızca küçük kutu çıktı. İşleme hatası 0. LBPH eğitiminde 3552 fotoğraf ve 240 kimlik kullanıldı. Kaybedilen kimlik sayısı 0. Eğitimde geçerli kutu bulunması, elle doğrulanmış bir yüz tespiti ölçümü değildir.

Kompozitler 496 benzersiz test fotoğrafından oluşturulmuş. Kaynaktaki SHA-256 değeriyle doğrulanan yüz sayısı 582, uyuşmazlık 0. Kaynak özeti bulunmayan yüz sayısı 48. Bulunamayan kaynak dosya 0, eğitimle birebir dosya çakışması 0, galeri dışı yüz 0. Tahmin aşamasında kaydedilen işleme hatası 0. Tekrarlanan yüzlerin her görünümü ayrı değerlendirildi.

## Tespit ve tanıma

| Tespit | TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 640 | 606 | 34 | 24 | %94,69 | %96,19 | %95,43 |

Eşleşen 606 yüz içinde 58 doğru, 548 yanlış, 0 Unknown sonucu var. Tanıma doğruluğu %9,57. Kapalı küme protokolünde her geçerli tahmin en yakın kimliği alır. Unknown sayısı, yabancı kişileri reddetme becerisini ölçmez.

## Sınıf mevcuduna göre

Tam 30, 40, 50 ve 60 kişilik kompozit yok. İlk tabloda en yakın onluğa yuvarlanan gruplar yer alıyor. 35–44 kişilik kompozit bulunmadığı için 40 grubunda oran hesaplanmadı. İkinci tablo her gerçek mevcudu ayrı gösteriyor. Şablonlar ve yüz boyutları da değiştiğinden farklar yalnızca kalabalığa bağlanamaz.

| Grup ve örnek sayısı | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ≈30 (29) · 2 görüntü | 58 | 58 | 5 | 0 | %92,06 | %100,00 | %95,87 | 7 | %12,07 | %12,07 |
| ≈40 (veri yok) · 0 görüntü | 0 | 0 | 0 | 0 | — | — | — | 0 | — | — |
| ≈50 (48) · 3 görüntü | 144 | 135 | 6 | 9 | %95,74 | %93,75 | %94,74 | 16 | %11,85 | %11,11 |
| ≈60 (59 / 61) · 5 görüntü | 297 | 284 | 3 | 13 | %98,95 | %95,62 | %97,26 | 21 | %7,39 | %7,07 |

| Gerçek mevcut ve örnek sayısı | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 · 7 görüntü | 56 | 54 | 6 | 2 | %90,00 | %96,43 | %93,10 | 4 | %7,41 | %7,14 |
| 15 · 5 görüntü | 75 | 75 | 14 | 0 | %84,27 | %100,00 | %91,46 | 10 | %13,33 | %13,33 |
| 29 · 2 görüntü | 58 | 58 | 5 | 0 | %92,06 | %100,00 | %95,87 | 7 | %12,07 | %12,07 |
| 48 · 3 görüntü | 144 | 135 | 6 | 9 | %95,74 | %93,75 | %94,74 | 16 | %11,85 | %11,11 |
| 59 · 4 görüntü | 236 | 226 | 3 | 10 | %98,69 | %95,76 | %97,20 | 16 | %7,08 | %6,78 |
| 61 · 1 görüntü | 61 | 58 | 0 | 3 | %100,00 | %95,08 | %97,48 | 5 | %8,62 | %8,20 |

## Ortak kompozitlerde karşılaştırma

Önceki deneylerin kayıtlı tahminleri aynı IoU kuralıyla yeniden değerlendirildi. Her bölüm aynı görüntüleri kullanan sistemleri karşılaştırır. Bölümler örtüştüğü için toplanmamalıdır.

### 10 kompozit · SCRFD girişi 1024

| Sistem | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar + LBPH | 499 | 477 | 14 | 22 | %97,15 | %95,59 | %96,36 | 44 | %9,22 | %8,82 |
| SCRFD + ArcFace | 499 | 497 | 1 | 2 | %99,80 | %99,60 | %99,70 | 471 | %94,77 | %94,39 |

### Sınıf 10 ve 11 · üç sistemin ortak görüntüleri

| Sistem | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar + LBPH | 109 | 104 | 2 | 5 | %98,11 | %95,41 | %96,74 | 12 | %11,54 | %11,01 |
| SCRFD + ArcFace | 109 | 108 | 1 | 1 | %99,08 | %99,08 | %99,08 | 97 | %89,81 | %88,99 |
| SCRFD + LBPH | 109 | 108 | 1 | 1 | %99,08 | %99,08 | %99,08 | 4 | %3,70 | %3,67 |

### 12 kompozit · SCRFD girişi 640

| Sistem | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar + LBPH | 131 | 129 | 20 | 2 | %86,58 | %98,47 | %92,14 | 14 | %10,85 | %10,69 |
| SCRFD + ArcFace | 131 | 131 | 0 | 0 | %100,00 | %100,00 | %100,00 | 130 | %99,24 | %99,24 |

### 22 kompozit · SCRFD girişleri 640 ve 1024 birlikte

| Sistem | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Haar + LBPH | 630 | 606 | 34 | 24 | %94,69 | %96,19 | %95,43 | 58 | %9,57 | %9,21 |
| SCRFD + ArcFace | 630 | 628 | 1 | 2 | %99,84 | %99,68 | %99,76 | 601 | %95,70 | %95,40 |

Ortak 10 kompozitte en büyük kayıp kimlik tahmininde görülüyor. İki sınıflık alt kümede Haar ile hazırlanan LBPH galerisi, önceki LBPH deneyinden daha çok doğru kimlik üretti. Tespit yöntemi, hizalama ve eğitim örnekleri birlikte değişti. Bu sonuç tek başına dedektör etkisini ölçmez.

## Görüntü bazında sonuçlar

Görüntü adı, numaralı kutular ve kimlik tablosunu içeren kompoziti açar.

| Kompozit | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [classroom_09_composite_02](visuals/classroom_09_composite_02.jpg) | 59 | 53 | 0 | 6 | %100,00 | %89,83 | %94,64 | 6 | %11,32 | %10,17 |
| [classroom_10_composite_01](visuals/classroom_10_composite_01.jpg) | 48 | 46 | 2 | 2 | %95,83 | %95,83 | %95,83 | 7 | %15,22 | %14,58 |
| [classroom_11_composite_01](visuals/classroom_11_composite_01.jpg) | 61 | 58 | 0 | 3 | %100,00 | %95,08 | %97,48 | 5 | %8,62 | %8,20 |
| [composite_001_near_08p_template_01](visuals/composite_001_near_08p_template_01.jpg) | 8 | 8 | 1 | 0 | %88,89 | %100,00 | %94,12 | 0 | %0,00 | %0,00 |
| [composite_002_near_08p_template_01](visuals/composite_002_near_08p_template_01.jpg) | 8 | 8 | 1 | 0 | %88,89 | %100,00 | %94,12 | 0 | %0,00 | %0,00 |
| [composite_003_near_08p_template_02](visuals/composite_003_near_08p_template_02.jpg) | 8 | 7 | 2 | 1 | %77,78 | %87,50 | %82,35 | 3 | %42,86 | %37,50 |
| [composite_004_near_08p_template_02](visuals/composite_004_near_08p_template_02.jpg) | 8 | 7 | 2 | 1 | %77,78 | %87,50 | %82,35 | 0 | %0,00 | %0,00 |
| [composite_005_near_08p_template_03](visuals/composite_005_near_08p_template_03.jpg) | 8 | 8 | 0 | 0 | %100,00 | %100,00 | %100,00 | 0 | %0,00 | %0,00 |
| [composite_006_near_08p_template_04](visuals/composite_006_near_08p_template_04.jpg) | 8 | 8 | 0 | 0 | %100,00 | %100,00 | %100,00 | 1 | %12,50 | %12,50 |
| [composite_007_near_08p_template_04_test](visuals/composite_007_near_08p_template_04_test.jpg) | 8 | 8 | 0 | 0 | %100,00 | %100,00 | %100,00 | 0 | %0,00 | %0,00 |
| [composite_008_near_15p_template_05](visuals/composite_008_near_15p_template_05.jpg) | 15 | 15 | 1 | 0 | %93,75 | %100,00 | %96,77 | 1 | %6,67 | %6,67 |
| [composite_009_near_15p_template_05](visuals/composite_009_near_15p_template_05.jpg) | 15 | 15 | 2 | 0 | %88,24 | %100,00 | %93,75 | 4 | %26,67 | %26,67 |
| [composite_010_near_15p_template_06](visuals/composite_010_near_15p_template_06.jpg) | 15 | 15 | 4 | 0 | %78,95 | %100,00 | %88,24 | 1 | %6,67 | %6,67 |
| [composite_011_near_15p_template_06](visuals/composite_011_near_15p_template_06.jpg) | 15 | 15 | 3 | 0 | %83,33 | %100,00 | %90,91 | 2 | %13,33 | %13,33 |
| [composite_012_near_15p_template_06](visuals/composite_012_near_15p_template_06.jpg) | 15 | 15 | 4 | 0 | %78,95 | %100,00 | %88,24 | 2 | %13,33 | %13,33 |
| [composite_013_far_59p_template_09](visuals/composite_013_far_59p_template_09.jpg) | 59 | 58 | 2 | 1 | %96,67 | %98,31 | %97,48 | 4 | %6,90 | %6,78 |
| [composite_014_far_59p_template_09](visuals/composite_014_far_59p_template_09.jpg) | 59 | 59 | 1 | 0 | %98,33 | %100,00 | %99,16 | 3 | %5,08 | %5,08 |
| [composite_015_far_59p_template_09](visuals/composite_015_far_59p_template_09.jpg) | 59 | 56 | 0 | 3 | %100,00 | %94,92 | %97,39 | 3 | %5,36 | %5,08 |
| [composite_016_near_29p_template_08](visuals/composite_016_near_29p_template_08.jpg) | 29 | 29 | 3 | 0 | %90,62 | %100,00 | %95,08 | 3 | %10,34 | %10,34 |
| [composite_017_near_29p_template_08](visuals/composite_017_near_29p_template_08.jpg) | 29 | 29 | 2 | 0 | %93,55 | %100,00 | %96,67 | 4 | %13,79 | %13,79 |
| [composite_018_far_48p_template_12](visuals/composite_018_far_48p_template_12.jpg) | 48 | 44 | 2 | 4 | %95,65 | %91,67 | %93,62 | 8 | %18,18 | %16,67 |
| [composite_019_far_48p_template_12](visuals/composite_019_far_48p_template_12.jpg) | 48 | 45 | 2 | 3 | %95,74 | %93,75 | %94,74 | 1 | %2,22 | %2,08 |

[Yüz kayıtları](faces.csv) · [Eğitim hataları](train_failures.csv) · [Deney yöntemi](../README.md)
