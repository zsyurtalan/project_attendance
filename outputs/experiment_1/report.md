# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %98.21 (55/56).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 56 tespit üretti. 56 tespit Ground Truth ile eşleşti ve 0 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 0. Doğru kimlik 55, yanlış kimlik 1, Unknown 0.

SCRFD ayarları 640×640 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları yedi görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| composite_001_near_08p_template_01.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |
| composite_002_near_08p_template_01.png | 8 | 8 | 0 | 7 | 1 | 0 | 0 | %87.50 |
| composite_003_near_08p_template_02.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |
| composite_004_near_08p_template_02.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |
| composite_005_near_08p_template_03.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |
| composite_006_near_08p_template_04.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |
| composite_007_near_08p_template_04_test.png | 8 | 8 | 0 | 8 | 0 | 0 | 0 | %100.00 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
