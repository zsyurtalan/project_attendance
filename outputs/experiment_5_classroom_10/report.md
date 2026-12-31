# Test B — SCRFD + ArcFace uçtan uca yoklama

**Uçtan uca doğruluk %89.58 (43/48).** Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.

SCRFD 48 tespit üretti. 47 tespit Ground Truth ile eşleşti ve 1 tespit eşleşme dışı kaldı. Kaçırılan yüz sayısı 1. Doğru kimlik 43, yanlış kimlik 4, Unknown 0.

SCRFD ayarları 1024×1024 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği bulunmadığı için eşiksiz top-1 kullanıldı.

Ground Truth dosyaları 1 görüntünün tahminleri kaydedildikten sonra okundu. Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.

| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| classroom_10_composite_01.png | 48 | 48 | 1 | 43 | 4 | 0 | 1 | %89.58 |

Kimlik bazında sonuçlar [identities.csv](identities.csv), yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.
