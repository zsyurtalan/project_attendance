"""Draw evaluation overlays and a Turkish report after scoring."""
from functools import lru_cache
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pipeline import IMAGES, read

INK = "#122238"
MUTED = "#526884"
PALETTE = {"correct":"#42E3AD","wrong":"#FFBB49","missed":"#FF627A",
           "false_detection":"#64C5FF","unknown":"#CF9BFF"}
TR = {"correct":"Doğru","wrong":"Yanlış","missed":"Kaçan","false_detection":"Fazladan","unknown":"Unknown"}


@lru_cache(None)
def font(size, bold=False):
    for f in (("arialbd.ttf","DejaVuSans-Bold.ttf") if bold else ("arial.ttf","DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(f,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def pct(x):
    return "—" if x is None else ("%"+format(100*x,".2f")).replace(".",",")


def draw_image(out, item, rows):
    name = item["image"]
    if item["error"]:
        return
    with Image.open(IMAGES/name) as source:
        source = source.convert("RGB")
        w,h = source.size
        columns = max(1,w//620)
        lines = math.ceil(len(rows)/columns)
        top = 122
        canvas = Image.new("RGB",(w,top+h+112+lines*34),"#F3F6FB")
        canvas.paste(source,(0,top))
    d = ImageDraw.Draw(canvas)
    def label(x,y,txt,size=20,color=INK,bold=False,limit=None):
        while limit and size>11 and d.textlength(txt,font=font(size,bold))>limit:
            size -= 1
        d.text((x,y),txt,font=font(size,bold),fill=color,anchor="lm")
    d.rectangle((0,0,w,top-1),fill=INK)
    label(30,35,"HAAR  +  LBPH     /     "+Path(name).stem,29,"white",True,w-650)
    label(w-580,35,f"GT  {item['gt_faces']}     TP  {item['tp']}     FP  {item['fp']}     FN  {item['fn']}     Doğru  {item['correct_identity']}",23,"white",True)
    for j,(k,c) in enumerate(PALETTE.items()):
        x = 30+min(210,(w-400)//5)*j
        d.rounded_rectangle((x,76,x+20,96),radius=4,fill=c)
        label(x+31,86,TR[k]+"  "+str(sum(r["result"]==k for r in rows)),20,"white")
    label(w-351,86,"Uçtan uca doğruluk   "+pct(item["end_to_end_accuracy"]),22,"white",False,321)
    tags = []
    for idx,r in enumerate(rows,1):
        l,t,a,b = r["det_box"] or r["gt_box"]
        color = PALETTE[r["result"]]
        box = (l,t+top,a-1,b-1+top)
        d.rectangle(box,outline=INK,width=5)
        d.rectangle(box,outline=color,width=3)
        def free(x,y):
            return all(abs(x-u)>34 or abs(y-v)>24 for u,v in tags)
        candidates = [(max(0,min(xx,w-34)),max(top,min(yy+top,top+h-25)))
                      for yy in (t-23,b,t,b-24,t-49,b+26) for xx in (l,a-34,l-34,a)]
        x,y = next(((u,v) for u,v in candidates if free(u,v)),candidates[0])
        tags.append((x,y))
    for idx,(r,(x,y)) in enumerate(zip(rows,tags),1):
        color = PALETTE[r["result"]]
        d.rectangle((x,y,x+33,y+23),fill=color,outline=INK,width=1)
        label(x+6,y+12,f"{idx:02}",18,INK,True)
    y0 = h+top
    label(26,y0+29,"Yüz numarası kutuyla tabloyu eşleştirir. Kaçan yüzlerde gerçek kutu gösterilir. Küçük LBPH mesafesi daha yakın eşleşmedir.",19,MUTED,False,w-50)
    cw = w//columns
    for i in range(columns):
        for off,text in [(22,"No"),(82,"Gerçek kimlik"),(cw//2-4,"Tahmin"),(cw-92,"Mesafe")]:
            label(i*cw+off,y0+70,text,18,MUTED,True)
    for j,r in enumerate(rows):
        x = (j//lines)*cw
        y = y0+104+(j%lines)*34
        if j%lines%2==0:
            d.rectangle((x+10,y-16,x+cw-10,y+16),fill="white")
        d.rounded_rectangle((x+19,y-13,x+59,y+13),radius=5,fill=PALETTE[r["result"]])
        label(x+28,y,f"{j+1:02}",18,INK,True)
        label(x+82,y,r["true_identity"] or "—",19,INK,False,cw//2-96)
        label(x+cw//2-4,y,r["predicted_identity"] or "—",19,INK,True,cw//2-98)
        v = r["lbph_distance"]
        label(x+cw-92,y,"—" if v is None else f"{v:.2f}",18,MUTED)
    canvas.save(out/"visuals"/(Path(name).stem+".jpg"),quality=93,subsampling=0)


def publish(out, summary, by_image):
    (out/"visuals").mkdir(exist_ok=True)
    m,t,a = summary["overall"],summary["training"],summary["audit"]
    for item in summary["images"]:
        draw_image(out,item,by_image[item["image"]])
    lines = [
        "# Haar Cascade ve LBPH ile sınıf yoklaması", "",
        f"**{len(summary['images'])} kompozitte {m['gt_faces']} gerçek yüzün {m['correct_identity']}’i doğru tanındı. "
        f"Uçtan uca doğruluk {pct(m['end_to_end_accuracy'])}.** "
        f"Gerçek yüzlerden {m['fn']} tanesi kaçırıldı, {m['wrong_identity']} tanesine yanlış isim verildi. "
        f"Eşleşmeyen {m['fp']} tespit ayrıca sayıldı.", "",
        "## Eğitim ve veri kontrolü", "",
        f"Haar {t['train_images']} fotoğrafın {t['train_with_detections']} tanesinde en az bir aday buldu. "
        f"Toplam {t['raw_candidates']} aday kutusu vardı. "
        f"{t['status'].get('missed',0)} fotoğrafta kutu çıkmadı, {t['status'].get('rejected_small',0)} fotoğrafta yalnızca küçük kutu çıktı. "
        f"İşleme hatası {t['status'].get('error',0)}. LBPH eğitiminde {t['train_used']} fotoğraf ve "
        f"{t['included']} kimlik kullanıldı. Kaybedilen kimlik sayısı {len(t['excluded'])}. "
        "Eğitimde geçerli kutu bulunması, elle doğrulanmış bir yüz tespiti ölçümü değildir.", "",
        f"Kompozitler {a['unique_sources']} benzersiz test fotoğrafından oluşturulmuş. "
        f"Kaynaktaki SHA-256 değeriyle doğrulanan yüz sayısı {a['verified']}, uyuşmazlık {a['mismatches']}. "
        f"Kaynak özeti bulunmayan yüz sayısı {m['gt_faces']-a['verified']-a['mismatches']}. "
        f"Bulunamayan kaynak dosya {a['missing']}, eğitimle birebir dosya çakışması {a['train_overlaps']}, "
        f"galeri dışı yüz {a['gt_outside_gallery']}. "
        f"Tahmin aşamasında kaydedilen işleme hatası {summary['prediction_errors']}. "
        "Tekrarlanan yüzlerin her görünümü ayrı değerlendirildi.", "",
        "## Tespit ve tanıma", "",
        "| Tespit | TP | FP | FN | Precision | Recall | F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        f"| {m['detections']} | {m['tp']} | {m['fp']} | {m['fn']} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} |",
        "",f"Eşleşen {m['tp']} yüz içinde {m['correct_identity']} doğru, {m['wrong_identity']} yanlış, "
        f"{m['unknown']} Unknown sonucu var. Tanıma doğruluğu {pct(m['recognition_accuracy_matched'])}. "
        "Kapalı küme protokolünde her geçerli tahmin en yakın kimliği alır. Unknown sayısı, yabancı kişileri reddetme becerisini ölçmez.", "",
        "## Sınıf mevcuduna göre", "",
        "Tam 30, 40, 50 ve 60 kişilik kompozit yok. İlk tabloda en yakın onluğa yuvarlanan gruplar yer alıyor. "
        "35–44 kişilik kompozit bulunmadığı için 40 grubunda oran hesaplanmadı. "
        "İkinci tablo her gerçek mevcudu ayrı gösteriyor. Şablonlar ve yüz boyutları da değiştiğinden farklar yalnızca kalabalığa bağlanamaz.", ""]
    def row(title,r):
        vals = [title, r["gt_faces"], r["tp"], r["fp"], r["fn"], pct(r["precision"]), pct(r["recall"]),
                pct(r["f1"]), r["correct_identity"], pct(r["recognition_accuracy_matched"]),pct(r["end_to_end_accuracy"])]
        lines.append("| "+" | ".join(map(str,vals))+" |")

    def header(title):
        lines.extend([f"| {title} | GT | TP | FP | FN | P | R | F1 | Doğru | Doğru / TP | Doğru / GT |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for group in ["nearest_10","exact"]:
        header("Grup ve örnek sayısı" if group=="nearest_10" else "Gerçek mevcut ve örnek sayısı")
        for r in summary["groups"]:
            if r["grouping"]==group:
                label = r["people"] if group=="exact" else f"≈{r['people']} ({r['actual_counts'] or 'veri yok'})"
                row(f"{label} · {r['images']} görüntü",r)
        lines.append("")
    lines.extend(["## Ortak kompozitlerde karşılaştırma", "",
                  "Önceki deneylerin kayıtlı tahminleri aynı IoU kuralıyla yeniden değerlendirildi. "
                  "Her bölüm aynı görüntüleri kullanan sistemleri karşılaştırır. Bölümler örtüştüğü için toplanmamalıdır.", ""])
    for key, title in [("experiment","10 kompozit · SCRFD girişi 1024"),
                       ("lbph_common","Sınıf 10 ve 11 · üç sistemin ortak görüntüleri"),
                       ("experiment_1_2","12 kompozit · SCRFD girişi 640"),
                       ("arc_all_mixed","22 kompozit · SCRFD girişleri 640 ve 1024 birlikte")]:
        lines.extend(["### "+title,""])
        header("Sistem")
        for r in summary["comparison"]:
            if r["scope"]==key:
                row(r["system"],r)
        lines.append("")
    lines.extend(["Ortak 10 kompozitte en büyük kayıp kimlik tahmininde görülüyor. "
                  "İki sınıflık alt kümede Haar ile hazırlanan LBPH galerisi, önceki LBPH deneyinden daha çok doğru kimlik üretti. "
                  "Tespit yöntemi, hizalama ve eğitim örnekleri birlikte değişti. Bu sonuç tek başına dedektör etkisini ölçmez.", "",
                  "## Görüntü bazında sonuçlar", "", "Görüntü adı, numaralı kutular ve kimlik tablosunu içeren kompoziti açar.", ""])
    header("Kompozit")
    for r in summary["images"]:
        stem = Path(r["image"]).stem
        row(stem+" (hata)" if r["error"] else f"[{stem}](visuals/{stem}.jpg)",r)
    lines.extend(["","[Yüz kayıtları](faces.csv) · [Eğitim hataları](train_failures.csv) · [Deney yöntemi](../README.md)",""])
    (out/"report.md").write_text("\n".join(lines),encoding="utf8")

