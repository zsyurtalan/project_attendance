"""
WIDER FACE anotasyon sorunları raporu (salt okunur).

    python scripts/widerface_annotation_report.py

widerface_data.py verify'ın kaydettiği sorunları (outputs/widerface/dataset/problems_<split>.json) ve ek
kontrolleri tek raporda toplar; her sorunun deneylere etkisini belirtir. Çıktılar:
outputs/widerface/dataset/annotation_issues.md ve annotation_issues.csv. Hiçbir anotasyon değiştirilmez;
değerlendirmede resmî protokol aynen uygulanır (sorunlu kutular olduğu gibi kalır).
"""

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import widerface_data as wd
from widerface_eval import load_ground_truth

OUT = wd.REPORT_DIR


def image_size(split, file):
    with Image.open(wd.image_dir(split) / file) as im:
        return im.size


def main():
    rows = []
    summary = {}
    gt = {im["file"]: im for im in load_ground_truth()}
    for split in wd.SPLITS:
        records = wd.load_annotations(split)
        counts = Counter()
        for r in records:
            W, H = image_size(split, r["file"])
            boxes = np.array(r["boxes"], float).reshape(-1, 4)
            hard = set(gt[r["file"]]["valid"]["hard"].tolist()) if split == "val" else None
            keyed = Counter(tuple(b) for b in boxes.tolist())
            for g, (x, y, w, h) in enumerate(boxes):
                issues = []
                if w <= 0 or h <= 0:
                    issues.append("sifir_veya_negatif_boyut")
                elif x < 0 or y < 0 or x + w > W or y + h > H:
                    issues.append("goruntu_disina_tasiyor")
                if keyed[(x, y, w, h)] > 1 and w > 0 and h > 0:
                    issues.append("tekrarli_kutu")
                if r["attrs"][g]["invalid"] == 1:
                    counts["invalid_isaretli"] += 1
                for issue in issues:
                    counts[issue] += 1
                    rows.append({"split": split, "image": r["file"], "face_index": g, "x": x, "y": y, "w": w, "h": h,
                                 "image_w": W, "image_h": H, "issue": issue,
                                 "invalid_flag": r["attrs"][g]["invalid"],
                                 "in_official_eval_set": None if hard is None else g in hard})
            if split == "val":
                im = gt[r["file"]]
                if len(im["valid"]["hard"]) == 0:
                    counts["degerlendirilebilir_yuzu_olmayan_goruntu"] += 1
                    rows.append({"split": split, "image": r["file"], "face_index": None, "x": None, "y": None,
                                 "w": None, "h": None, "image_w": W, "image_h": H,
                                 "issue": "degerlendirilebilir_yuzu_olmayan_goruntu", "invalid_flag": None,
                                 "in_official_eval_set": False})
                same = len(im["boxes"]) == len(boxes) and np.allclose(im["boxes"], boxes)
                if not same:
                    counts["mat_txt_uyusmazligi"] += 1
                    rows.append({"split": split, "image": r["file"], "issue": "mat_txt_uyusmazligi"})
        counts["goruntu"] = len(records)
        counts["yuz"] = sum(len(r["boxes"]) for r in records)
        summary[split] = dict(counts)
    with open(OUT / "annotation_issues.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)

    verify = {s: json.loads((OUT / f"problems_{s}.json").read_text(encoding="utf-8")) for s in wd.SPLITS}
    bad_val = [r for r in rows if r["split"] == "val" and r["issue"] == "sifir_veya_negatif_boyut"]
    in_eval = [r for r in bad_val if r["in_official_eval_set"]]
    L = ["# WIDER FACE anotasyon sorunları", "",
         "`python scripts/widerface_annotation_report.py` ile üretildi. Anotasyonlar değiştirilmedi; bütün deneylerde "
         "resmî dosyalar olduğu gibi kullanıldı. Ayrıntılı liste: `annotation_issues.csv`.", "",
         "| Kontrol | val | train | Deneylere etkisi |", "|---|---|---|---|"]
    effects = {
        "goruntu": ("Görüntü", "–"), "yuz": ("GT yüz", "–"),
        "sifir_veya_negatif_boyut": ("Sıfır veya negatif boyutlu kutu",
                                     f"val'de {len(in_eval)} tanesi resmî değerlendirme kümesinde (Hard); hiçbir tespit bunlarla "
                                     "eşleşemez, her biri kaçırılmış sayılır (etki ≤ "
                                     f"{len(in_eval)}/31958 recall). Diğerleri değerlendirme dışında."),
        "goruntu_disina_tasiyor": ("Görüntü sınırını aşan kutu", "Kutu olduğu gibi değerlendirilir; IoU kırpılmaz (resmî protokol)."),
        "tekrarli_kutu": ("Aynı görüntüde birebir tekrarlanan kutu", "Tekrarlardan yalnızca biri eşleşebilir; diğeri kaçırılmış sayılır."),
        "invalid_isaretli": ("Geçersiz (invalid) işaretli yüz", "Resmî Easy/Medium/Hard listelerinde yok; yok sayılır."),
        "degerlendirilebilir_yuzu_olmayan_goruntu": ("Değerlendirilebilir yüzü olmayan görüntü (yalnızca val)",
                                                     "Yüzleri ≤ 10 px; bu görüntülerdeki eşleşmeyen tespitler yanlış pozitif sayılır."),
        "mat_txt_uyusmazligi": ("`.mat` ile `.txt` anotasyon uyuşmazlığı (yalnızca val)", "Değerlendirme `.mat` dosyasını kullanır."),
    }
    for key, (label, effect) in effects.items():
        v, t = summary["val"].get(key, 0), summary["train"].get(key, 0) if key not in (
            "degerlendirilebilir_yuzu_olmayan_goruntu", "mat_txt_uyusmazligi") else "–"
        L.append(f"| {label} | {v} | {t} | {effect} |")
    L += ["", "`widerface_data.py verify` kayıtları (veri kurulumu): " +
          "; ".join(f"{s}: " + ", ".join(f"{k} {len(v)}" for k, v in verify[s].items()) for s in wd.SPLITS), "",
          "## val: sıfır veya negatif boyutlu kutular", "",
          "| Görüntü | Yüz | Kutu [x, y, w, h] | Resmî değerlendirmede |", "|---|---|---|---|"]
    for r in bad_val:
        L.append(f"| {r['image']} | {r['face_index']} | [{r['x']:.0f}, {r['y']:.0f}, {r['w']:.0f}, {r['h']:.0f}] | "
                 f"{'evet (Hard)' if r['in_official_eval_set'] else 'hayır'} |")
    L += ["", "## val: değerlendirilebilir yüzü olmayan görüntüler", ""]
    L += [f"- {r['image']}" for r in rows if r["split"] == "val" and r["issue"] == "degerlendirilebilir_yuzu_olmayan_goruntu"]
    L += ["", "## Gözlemsel notlar (sistematik olarak sayılmadı)", "",
          "- Bazı görüntülerde yüzler basılı malzeme, afiş veya ekran içindedir (ör. 12--Group/..._12_101: gazete "
          "sayfası, 14 etiketli yüz; Deney 4 örnekleri). Bunlar anotasyon hatası değildir, ancak gerçek kişi "
          "yüzlerinden farklı bir dağılımdır.",
          "- Çok kalabalık sahnelerde bazı küçük yüzlerin etiketlenmediği temel deney görsellerinde gözlendi; bu "
          "durum precision'ı kötümser yapar. Etiketlenmemiş yüz sayısı ölçülmedi."]
    (OUT / "annotation_issues.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"-> {OUT / 'annotation_issues.md'}")


if __name__ == "__main__":
    main()
