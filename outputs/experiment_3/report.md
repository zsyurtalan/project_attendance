# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %86.05 (253/294).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 265 tespit üretti. 265 tespit Ground Truth ile eşleşti ve 0 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 29. Doğru kimlik 253, yanlış kimlik 12, Unknown 0.

SCRFD ayarları 640×640 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları 6 görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classroom_09_composite_02.png | 59 | 51 | 8 | 48 | 3 | 0 | 0 | %81.36 |
| composite_013_far_59p_template_09.png | 59 | 53 | 6 | 50 | 3 | 0 | 0 | %84.75 |
| composite_014_far_59p_template_09.png | 59 | 53 | 6 | 51 | 2 | 0 | 0 | %86.44 |
| composite_015_far_59p_template_09.png | 59 | 50 | 9 | 46 | 4 | 0 | 0 | %77.97 |
| composite_016_near_29p_template_08.png | 29 | 29 | 0 | 29 | 0 | 0 | 0 | %100.00 |
| composite_017_near_29p_template_08.png | 29 | 29 | 0 | 29 | 0 | 0 | 0 | %100.00 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
