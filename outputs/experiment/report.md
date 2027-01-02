# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %94.39 (471/499).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 498 tespit üretti. 497 tespit Ground Truth ile eşleşti ve 1 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 2. Doğru kimlik 471, yanlış kimlik 26, Unknown 0.

SCRFD ayarları 1024×1024 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları 10 görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classroom_09_composite_02.png         | 59 | 58 | 1 | 54 | 4 | 0 | 0 | %91.53 |
| classroom_10_composite_01.png         | 48 | 48 | 1 | 43 | 4 | 0 | 1 | %89.58 |
| classroom_11_composite_01.png         | 61 | 61 | 0 | 54 | 7 | 0 | 0 | %88.52 |
| composite_013_far_59p_template_09.png | 59 | 59 | 0 | 56 | 3 | 0 | 0 | %94.92 |
| composite_014_far_59p_template_09.png | 59 | 59 | 0 | 57 | 2 | 0 | 0 | %96.61 |
| composite_015_far_59p_template_09.png | 59 | 59 | 0 | 57 | 2 | 0 | 0 | %96.61 |
| composite_016_near_29p_template_08.png| 29 | 29 | 0 | 29 | 0 | 0 | 0 | %100.00 |
| composite_017_near_29p_template_08.png| 29 | 29 | 0 | 29 | 0 | 0 | 0 | %100.00 |
| composite_018_far_48p_template_12.png | 48 | 48 | 0 | 46 | 2 | 0 | 0 | %95.83 |
| composite_019_far_48p_template_12.png | 48 | 48 | 0 | 46 | 2 | 0 | 0 | %95.83 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
