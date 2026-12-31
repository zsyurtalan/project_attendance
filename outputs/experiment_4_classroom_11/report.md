# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %88.52 (54/61).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 61 tespit üretti. 61 tespit Ground Truth ile eşleşti ve 0 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 0. Doğru kimlik 54, yanlış kimlik 7, Unknown 0.

SCRFD ayarları 1024×1024 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları 1 görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classroom_11_composite_01.png | 61 | 61 | 0 | 54 | 7 | 0 | 0 | %88.52 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
