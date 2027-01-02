"""Generate paired comparisons and contact sheets from locked predictions."""
from pathlib import Path
from collections import defaultdict
import json
from checks import verify,paired
from runs import BASE,HERE,table,read,write_csv,sha
from presentation import draw_image,pct

TITLE={"base":"İlk LBPH","low40":"40 → 112","low60":"60 → 112","low80":"80 → 112",
       "multi":"40 + 60 + 80 + özgün","A":"112 px, r2, 8×8","B":"112 px, r2, 6×6",
       "C":"112 px, r3, 6×6","D":"80 px, r1, 6×6","E":"80 px, r2, 4×4",
       "vote3":"3 komşuyla oylama","weighted5":"5 komşuyla ağırlıklı oylama",
       "mean3":"Kişi başına en yakın 3 referansın ortalaması","balanced":"Kişi başına 2 örnek"}


def render(dest):
    (dest/"visuals").mkdir()
    groups=defaultdict(list)
    for r in table(dest/"faces.csv"):
        for k in ("gt_box","det_box","lbph_distance"):
            r[k]=json.loads(r[k]) if r[k] else None
        groups[r["image"]].append(r)
    for item in table(dest/"images.csv"):
        item["error"]=""
        item["end_to_end_accuracy"]=float(item["end_to_end_accuracy"])
        draw_image(dest,item,groups[item["image"]])
    records=[dict(image=p["image"],**d) for p in read(dest/"predictions.json") for d in p["detections"]]
    write_csv(dest/"decisions.csv",records)


def publish(out):
    verify(out)
    paired_counts=paired(out)
    lock=read(out/"selection.json")
    test=table(out/"test/summary.csv")
    val=table(out/"validation/summary.csv")
    base=test[0]
    best=max(test,key=lambda r:int(r["correct_identity"]))
    lines=["# Haar + LBPH deneyleri 1, 3 ve 4","",
           f"En yüksek test sonucu **Deney {best['experiment']}** ile alındı. {best['gt_faces']} yüzün "
           f"{best['correct_identity']} tanesi doğru tanındı. Uçtan uca doğruluk {pct(float(best['end_to_end_accuracy']))}.","",
           "## Aynı 22 test görüntüsündeki sonuçlar","",
           "Her satırda 640 tespit, 606 eşleşme, 34 fazladan kutu ve 24 kaçırılan yüz var. "
           "Tespit F1 skoru %95,43. Tanıma sütununun paydası 606, uçtan uca başarının paydası 630. "
           "Her satır başlangıç ayarından bağımsız olarak türetildi. Her geçerli tespit bir kimlik aldı.","",
           "| Deney | Ayar | Doğru | Yanlış | Tanıma | Uçtan uca | Fark (puan) | Kazanım | Kayıp |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    per_image={}
    for r in test:
        e,k=r["experiment"],r["method"]
        folder=f"test/exp{e}_{k}"
        p=out/folder
        per_image[e]={s["image"]:s for s in table(p/"images.csv")}
        a=float(r["end_to_end_accuracy"])
        delta=format(100*(a-float(base["end_to_end_accuracy"])),"+.2f").replace(".",",")
        c=paired_counts[e]
        lines.append(f"| [{e}]({folder}/faces.csv) | {TITLE[k]} | {r['correct_identity']} | {r['wrong_identity']} | "
                     f"{pct(float(r['recognition_accuracy_matched']))} | {pct(a)} | {delta} | {c['gain']} | {c['loss']} |")
        if e!="0":
            render(p)
    lines+=["","Kazanım, daha önce yanlışken doğruya dönen yüzleri gösterir. Kayıp, önceki doğru tahminlerin kaçının hatalıya döndüğünü gösterir. "
            "Aynı kişi veya fotoğraf birden çok kompozitte bulunabilir. Üç yüzlük fark bağımsız örneklerde üstünlük kanıtı sayılmaz.",
            "","[Yüz düzeyinde değişimler](paired_faces.csv) · [Test özeti](test/summary.csv) · [Seçim kaydı](selection.json)","",
            "## Doğrulama ile seçim","",
            "Ayarlar test değerlendirmesinden önce 12 ayrı doğrulama görüntüsünde seçildi. 327 yüzden 308'i Haar ile eşleşti. "
            "Her deney ailesinde en çok doğru kimliği veren aday seçildi. Eşitlikte listedeki ilk ayar kullanıldı.","",
            "| Deney | Aday | Doğru / 327 | Uçtan uca | Teste seçildi |","|---|---|---:|---:|---|"]
    for r in val:
        e,k=r["experiment"],r["method"]
        pick="Evet" if k in lock["selected"][e] else ""
        lines.append(f"| {e} | [{TITLE[k]}](validation/exp{e}_{k}/images.csv) | {r['correct_identity']} | {pct(float(r['end_to_end_accuracy']))} | {pick} |")
    lines+=["","## Görüntü başına doğru kimlik sayıları","",
            "Deney sütunlarındaki sayılar işaretlenmiş görüntüyü açar. Renkli numaralar alt tablodaki gerçek kimliğe ve tahmine karşılık gelir.","",
            "| Görüntü | GT | İlk | D1 | D3 | D4 |","|---|---:|---:|---:|---:|---:|"]
    records=[]
    for name,b in per_image["0"].items():
        vals=[name,b["gt_faces"],b["correct_identity"]]
        row=dict(image=name,gt=b["gt_faces"],baseline=b["correct_identity"])
        for e in ("1","3","4"):
            n=per_image[e][name]["correct_identity"]
            k=lock["selected"][e][0]
            vals.append(f"[{n}](test/exp{e}_{k}/visuals/{Path(name).stem}.jpg)")
            row["exp"+e]=n
        lines.append("| "+" | ".join(vals)+" |")
        records.append(row)
    write_csv(out/"images.csv",records)
    lines+=["","[Görüntü tablosu](images.csv) · [Yöntem ve sınırlar](../README.md)",""]
    (out/"report.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    publish(HERE/"results")
