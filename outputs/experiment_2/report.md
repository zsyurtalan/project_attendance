# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %100.00 (75/75).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 75 tespit üretti. 75 tespit Ground Truth ile eşleşti ve 0 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 0. Doğru kimlik 75, yanlış kimlik 0, Unknown 0.

SCRFD ayarları 640×640 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları 5 görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| composite_008_near_15p_template_05.png | 15 | 15 | 0 | 15 | 0 | 0 | 0 | %100.00 |
| composite_009_near_15p_template_05.png | 15 | 15 | 0 | 15 | 0 | 0 | 0 | %100.00 |
| composite_010_near_15p_template_06.png | 15 | 15 | 0 | 15 | 0 | 0 | 0 | %100.00 |
| composite_011_near_15p_template_06.png | 15 | 15 | 0 | 15 | 0 | 0 | 0 | %100.00 |
| composite_012_near_15p_template_06.png | 15 | 15 | 0 | 15 | 0 | 0 | 0 | %100.00 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
