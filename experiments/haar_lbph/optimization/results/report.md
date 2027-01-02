# Haar + LBPH deneyleri 1, 3 ve 4

En yüksek test sonucu **Deney 3** ile alındı. 630 yüzün 86 tanesi doğru tanındı. Uçtan uca doğruluk %13,65.

## Aynı 22 test görüntüsündeki sonuçlar

Her satırda 640 tespit, 606 eşleşme, 34 fazladan kutu ve 24 kaçırılan yüz var. Tespit F1 skoru %95,43. Tanıma sütununun paydası 606, uçtan uca başarının paydası 630. Her satır başlangıç ayarından bağımsız olarak türetildi. Her geçerli tespit bir kimlik aldı.

| Deney | Ayar | Doğru | Yanlış | Tanıma | Uçtan uca | Fark (puan) | Kazanım | Kayıp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [0](test/exp0_base/faces.csv) | İlk LBPH | 58 | 548 | %9,57 | %9,21 | +0,00 | 0 | 0 |
| [1](test/exp1_low80/faces.csv) | 80 → 112 | 83 | 523 | %13,70 | %13,17 | +3,97 | 44 | 19 |
| [3](test/exp3_C/faces.csv) | 112 px, r3, 6×6 | 86 | 520 | %14,19 | %13,65 | +4,44 | 46 | 18 |
| [4](test/exp4_mean3/faces.csv) | Kişi başına en yakın 3 referansın ortalaması | 68 | 538 | %11,22 | %10,79 | +1,59 | 33 | 23 |

Kazanım, daha önce yanlışken doğruya dönen yüzleri gösterir. Kayıp, önceki doğru tahminlerin kaçının hatalıya döndüğünü gösterir. Aynı kişi veya fotoğraf birden çok kompozitte bulunabilir. Üç yüzlük fark bağımsız örneklerde üstünlük kanıtı sayılmaz.

[Yüz düzeyinde değişimler](paired_faces.csv) · [Test özeti](test/summary.csv) · [Seçim kaydı](selection.json)

## Doğrulama ile seçim

Ayarlar test değerlendirmesinden önce 12 ayrı doğrulama görüntüsünde seçildi. 327 yüzden 308'i Haar ile eşleşti. Her deney ailesinde en çok doğru kimliği veren aday seçildi. Eşitlikte listedeki ilk ayar kullanıldı.

| Deney | Aday | Doğru / 327 | Uçtan uca | Teste seçildi |
|---|---|---:|---:|---|
| 0 | [İlk LBPH](validation/exp0_base/images.csv) | 42 | %12,84 | Evet |
| 1 | [40 → 112](validation/exp1_low40/images.csv) | 53 | %16,21 |  |
| 1 | [60 → 112](validation/exp1_low60/images.csv) | 55 | %16,82 |  |
| 1 | [80 → 112](validation/exp1_low80/images.csv) | 58 | %17,74 | Evet |
| 1 | [40 + 60 + 80 + özgün](validation/exp1_multi/images.csv) | 54 | %16,51 |  |
| 3 | [112 px, r2, 8×8](validation/exp3_A/images.csv) | 50 | %15,29 |  |
| 3 | [112 px, r2, 6×6](validation/exp3_B/images.csv) | 36 | %11,01 |  |
| 3 | [112 px, r3, 6×6](validation/exp3_C/images.csv) | 60 | %18,35 | Evet |
| 3 | [80 px, r1, 6×6](validation/exp3_D/images.csv) | 34 | %10,40 |  |
| 3 | [80 px, r2, 4×4](validation/exp3_E/images.csv) | 38 | %11,62 |  |
| 4 | [3 komşuyla oylama](validation/exp4_vote3/images.csv) | 42 | %12,84 |  |
| 4 | [5 komşuyla ağırlıklı oylama](validation/exp4_weighted5/images.csv) | 42 | %12,84 |  |
| 4 | [Kişi başına en yakın 3 referansın ortalaması](validation/exp4_mean3/images.csv) | 46 | %14,07 | Evet |
| 4 | [Kişi başına 2 örnek](validation/exp4_balanced/images.csv) | 19 | %5,81 |  |

## Görüntü başına doğru kimlik sayıları

Deney sütunlarındaki sayılar işaretlenmiş görüntüyü açar. Renkli numaralar alt tablodaki gerçek kimliğe ve tahmine karşılık gelir.

| Görüntü | GT | İlk | D1 | D3 | D4 |
|---|---:|---:|---:|---:|---:|
| classroom_09_composite_02.png | 59 | 6 | [8](test/exp1_low80/visuals/classroom_09_composite_02.jpg) | [8](test/exp3_C/visuals/classroom_09_composite_02.jpg) | [4](test/exp4_mean3/visuals/classroom_09_composite_02.jpg) |
| classroom_10_composite_01.png | 48 | 7 | [7](test/exp1_low80/visuals/classroom_10_composite_01.jpg) | [9](test/exp3_C/visuals/classroom_10_composite_01.jpg) | [3](test/exp4_mean3/visuals/classroom_10_composite_01.jpg) |
| classroom_11_composite_01.png | 61 | 5 | [5](test/exp1_low80/visuals/classroom_11_composite_01.jpg) | [3](test/exp3_C/visuals/classroom_11_composite_01.jpg) | [1](test/exp4_mean3/visuals/classroom_11_composite_01.jpg) |
| composite_001_near_08p_template_01.png | 8 | 0 | [1](test/exp1_low80/visuals/composite_001_near_08p_template_01.jpg) | [1](test/exp3_C/visuals/composite_001_near_08p_template_01.jpg) | [0](test/exp4_mean3/visuals/composite_001_near_08p_template_01.jpg) |
| composite_002_near_08p_template_01.png | 8 | 0 | [2](test/exp1_low80/visuals/composite_002_near_08p_template_01.jpg) | [2](test/exp3_C/visuals/composite_002_near_08p_template_01.jpg) | [1](test/exp4_mean3/visuals/composite_002_near_08p_template_01.jpg) |
| composite_003_near_08p_template_02.png | 8 | 3 | [2](test/exp1_low80/visuals/composite_003_near_08p_template_02.jpg) | [3](test/exp3_C/visuals/composite_003_near_08p_template_02.jpg) | [1](test/exp4_mean3/visuals/composite_003_near_08p_template_02.jpg) |
| composite_004_near_08p_template_02.png | 8 | 0 | [0](test/exp1_low80/visuals/composite_004_near_08p_template_02.jpg) | [0](test/exp3_C/visuals/composite_004_near_08p_template_02.jpg) | [1](test/exp4_mean3/visuals/composite_004_near_08p_template_02.jpg) |
| composite_005_near_08p_template_03.png | 8 | 0 | [0](test/exp1_low80/visuals/composite_005_near_08p_template_03.jpg) | [1](test/exp3_C/visuals/composite_005_near_08p_template_03.jpg) | [1](test/exp4_mean3/visuals/composite_005_near_08p_template_03.jpg) |
| composite_006_near_08p_template_04.png | 8 | 1 | [1](test/exp1_low80/visuals/composite_006_near_08p_template_04.jpg) | [2](test/exp3_C/visuals/composite_006_near_08p_template_04.jpg) | [1](test/exp4_mean3/visuals/composite_006_near_08p_template_04.jpg) |
| composite_007_near_08p_template_04_test.png | 8 | 0 | [1](test/exp1_low80/visuals/composite_007_near_08p_template_04_test.jpg) | [1](test/exp3_C/visuals/composite_007_near_08p_template_04_test.jpg) | [1](test/exp4_mean3/visuals/composite_007_near_08p_template_04_test.jpg) |
| composite_008_near_15p_template_05.png | 15 | 1 | [3](test/exp1_low80/visuals/composite_008_near_15p_template_05.jpg) | [4](test/exp3_C/visuals/composite_008_near_15p_template_05.jpg) | [2](test/exp4_mean3/visuals/composite_008_near_15p_template_05.jpg) |
| composite_009_near_15p_template_05.png | 15 | 4 | [3](test/exp1_low80/visuals/composite_009_near_15p_template_05.jpg) | [3](test/exp3_C/visuals/composite_009_near_15p_template_05.jpg) | [5](test/exp4_mean3/visuals/composite_009_near_15p_template_05.jpg) |
| composite_010_near_15p_template_06.png | 15 | 1 | [1](test/exp1_low80/visuals/composite_010_near_15p_template_06.jpg) | [1](test/exp3_C/visuals/composite_010_near_15p_template_06.jpg) | [4](test/exp4_mean3/visuals/composite_010_near_15p_template_06.jpg) |
| composite_011_near_15p_template_06.png | 15 | 2 | [2](test/exp1_low80/visuals/composite_011_near_15p_template_06.jpg) | [3](test/exp3_C/visuals/composite_011_near_15p_template_06.jpg) | [3](test/exp4_mean3/visuals/composite_011_near_15p_template_06.jpg) |
| composite_012_near_15p_template_06.png | 15 | 2 | [2](test/exp1_low80/visuals/composite_012_near_15p_template_06.jpg) | [2](test/exp3_C/visuals/composite_012_near_15p_template_06.jpg) | [1](test/exp4_mean3/visuals/composite_012_near_15p_template_06.jpg) |
| composite_013_far_59p_template_09.png | 59 | 4 | [3](test/exp1_low80/visuals/composite_013_far_59p_template_09.jpg) | [4](test/exp3_C/visuals/composite_013_far_59p_template_09.jpg) | [2](test/exp4_mean3/visuals/composite_013_far_59p_template_09.jpg) |
| composite_014_far_59p_template_09.png | 59 | 3 | [11](test/exp1_low80/visuals/composite_014_far_59p_template_09.jpg) | [8](test/exp3_C/visuals/composite_014_far_59p_template_09.jpg) | [5](test/exp4_mean3/visuals/composite_014_far_59p_template_09.jpg) |
| composite_015_far_59p_template_09.png | 59 | 3 | [7](test/exp1_low80/visuals/composite_015_far_59p_template_09.jpg) | [6](test/exp3_C/visuals/composite_015_far_59p_template_09.jpg) | [7](test/exp4_mean3/visuals/composite_015_far_59p_template_09.jpg) |
| composite_016_near_29p_template_08.png | 29 | 3 | [5](test/exp1_low80/visuals/composite_016_near_29p_template_08.jpg) | [8](test/exp3_C/visuals/composite_016_near_29p_template_08.jpg) | [4](test/exp4_mean3/visuals/composite_016_near_29p_template_08.jpg) |
| composite_017_near_29p_template_08.png | 29 | 4 | [2](test/exp1_low80/visuals/composite_017_near_29p_template_08.jpg) | [4](test/exp3_C/visuals/composite_017_near_29p_template_08.jpg) | [3](test/exp4_mean3/visuals/composite_017_near_29p_template_08.jpg) |
| composite_018_far_48p_template_12.png | 48 | 8 | [12](test/exp1_low80/visuals/composite_018_far_48p_template_12.jpg) | [7](test/exp3_C/visuals/composite_018_far_48p_template_12.jpg) | [13](test/exp4_mean3/visuals/composite_018_far_48p_template_12.jpg) |
| composite_019_far_48p_template_12.png | 48 | 1 | [5](test/exp1_low80/visuals/composite_019_far_48p_template_12.jpg) | [6](test/exp3_C/visuals/composite_019_far_48p_template_12.jpg) | [5](test/exp4_mean3/visuals/composite_019_far_48p_template_12.jpg) |

[Görüntü tablosu](images.csv) · [Yöntem ve sınırlar](../README.md)
