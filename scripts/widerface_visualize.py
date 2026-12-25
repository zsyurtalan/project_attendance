"""
SCRFD tespitlerini WIDER FACE ground truth'u ile karşılaştırmalı görselleştirir.

Eşleştirme widerface_eval.py'deki resmî kurallarla yapılır (IoU >= 0.5, Hard
alt kümesi); görseldeki doğru/yanlış kararları metriklerle birebir tutarlıdır.

Her seçilen görüntü için üç görsel üretilir:
    <ad>.jpg            GT ve tespitler üst üste (tam görüntü)
    <ad>_yan_yana.jpg   solda yalnızca GT, sağda yalnızca SCRFD tespitleri
    <ad>_zoom.jpg       küçük kutuların en yoğun olduğu bölge, ham görüntüden 3x
                        büyütülüp yeniden çizilmiş; her tespitin skoru yazılı
                        (yalnızca küçük kutu içeren görüntülerde)
Tam görüntüde 18 px'ten dar kutuların skoru okunamayacağı için yazılmaz;
bu kutuların skorları zoom görselindedir.

Renkler:
    yeşil      doğru tespit (Hard'daki bir yüzü ilk kez buldu) + skor
    kırmızı    yanlış tespit (hiçbir yüzle IoU >= 0.5 değil ya da tekrar) + skor
    gri        değerlendirme dışı (yok sayılan) bir yüze düşen tespit
    mor kesik  eşik altı tespit (--low-threshold <= skor < --score-threshold) + skor
    mavi       GT: bulunan yüz
    turuncu    GT: KAÇIRILAN yüz (kalın)
    açık gri   GT: Hard alt kümesi dışında, yok sayılan yüz

Kategoriler: rastgele, kalabalık, küçük yüzlü, en çok kaçırılan, en çok yanlış tespit.

Kullanım:
    python scripts/widerface_visualize.py --run scrfd10g_640_val
    python scripts/widerface_visualize.py --run scrfd10g_640_val --random 12 --each 6
    python scripts/widerface_visualize.py --run scrfd10g_640_val --images 0--Parade/0_Parade_marchingband_1_465.jpg

Çıktılar (outputs/widerface/<run>/viz/):
    <kategori>/...      görseller
    index.csv           seçilen görüntüler ve sayıları
    index.html          bütün görselleri tarayıcıda kategorilere göre gösteren galeri
"""

import argparse
import csv
import html
import random
import shutil

import cv2
import numpy as np

import widerface_data as wd
from widerface_detect import RESULTS_DIR, read_prediction
from widerface_eval import load_ground_truth, match_image

# BGR
GREEN, RED, GREY, PURPLE = (60, 180, 0), (40, 40, 230), (150, 150, 150), (200, 60, 170)
BLUE, ORANGE, LIGHT = (214, 120, 42), (0, 140, 255), (200, 200, 200)
SUBSET = "hard"
LABEL_MIN_WIDTH = 18     # görüntüde bundan dar kutulara skor yazılmaz
ZOOM_SIZE, ZOOM = 256, 3
FONT = cv2.FONT_HERSHEY_SIMPLEX
CATEGORY_TITLES = {"rastgele": "Rastgele seçilen görüntüler", "kalabalik": "Kalabalık sahneler",
                   "kucuk_yuzlu": "Çok sayıda küçük yüz", "en_cok_kacirilan": "En çok yüz kaçırılan",
                   "en_cok_yanlis_tespit": "En çok yanlış tespit", "secilen": "Seçilen görüntüler"}


# --------------------------------------------------------------------------
# Eşleştirme
# --------------------------------------------------------------------------

def analyse(image_info, pred, threshold, low_threshold):
    """Eşik üstü tespitleri resmî kurallarla eşleştirir; eşik altını ayrı döndürür."""
    pred = pred[np.argsort(-pred[:, 4], kind="stable")]
    above = pred[pred[:, 4] >= threshold]
    below = pred[(pred[:, 4] >= low_threshold) & (pred[:, 4] < threshold)]
    _, _, status, found_by = match_image(above, image_info["boxes"], image_info["valid"][SUBSET])
    valid = np.zeros(len(image_info["boxes"]), bool)
    valid[image_info["valid"][SUBSET]] = True
    return {"above": above, "below": below, "status": status, "found_by": found_by, "valid": valid}


def summarize(a):
    status, found_by, valid = a["status"], a["found_by"], a["valid"]
    return {"gt_valid": int(valid.sum()), "gt_ignored": int((~valid).sum()),
            "found": int(((found_by >= 0) & valid).sum()), "missed": int(((found_by < 0) & valid).sum()),
            "tp": int((status == "tp").sum()), "fp": int(np.isin(status, ["fp", "dup"]).sum()),
            "ignored": int((status == "ignored").sum()), "below_threshold": len(a["below"])}


# --------------------------------------------------------------------------
# Çizim
# --------------------------------------------------------------------------

def dashed_rectangle(img, p1, p2, color, thickness, dash=4):
    (x1, y1), (x2, y2) = p1, p2
    for xa, ya, xb, yb in ((x1, y1, x2, y1), (x2, y1, x2, y2), (x2, y2, x1, y2), (x1, y2, x1, y1)):
        length = max(abs(xb - xa), abs(yb - ya))
        for s in range(0, length, 2 * dash):
            e = min(s + dash, length)
            t0, t1 = s / max(length, 1), e / max(length, 1)
            cv2.line(img, (int(xa + (xb - xa) * t0), int(ya + (yb - ya) * t0)),
                     (int(xa + (xb - xa) * t1), int(ya + (yb - ya) * t1)), color, thickness)


def score_label(img, p1, text, color, font_scale):
    (tw, th), _ = cv2.getTextSize(text, FONT, font_scale, 1)
    y = p1[1] if p1[1] - th - 4 >= 0 else p1[1] + th + 4  # üst kenarda taşmasın
    cv2.rectangle(img, (p1[0], y - th - 4), (p1[0] + tw + 2, y), color, -1)
    cv2.putText(img, text, (p1[0] + 1, y - 3), FONT, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def render(image, im, a, layers=("gt", "pred"), crop=None, scale=1.0):
    """
    Görüntüyü (isteğe bağlı kırpıp büyüterek) yeniden çizer. Kutular büyütülmüş
    koordinatlarda çizildiği için zoom görselleri net ve skorları okunur olur.
    Döndürür: (görsel, skoru yazılamayan kutu sayısı)
    """
    x0, y0, cw, ch = crop if crop else (0, 0, image.shape[1], image.shape[0])
    view = image[y0:y0 + ch, x0:x0 + cw]
    if scale != 1.0:
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        view = view.copy()
    thick = 2 if scale > 1 else max(1, round(image.shape[1] / 700))
    font_scale = 0.45 if scale > 1 else 0.4

    def to_view(x, y, w, h):
        return ((int(round((x - x0) * scale)), int(round((y - y0) * scale))),
                (int(round((x + w - x0) * scale)), int(round((y + h - y0) * scale))))

    unlabeled = 0
    if "gt" in layers:
        for g, box in enumerate(im["boxes"]):
            if not a["valid"][g]:
                color, t = LIGHT, 1
            elif a["found_by"][g] >= 0:
                color, t = BLUE, 1 if scale == 1 else 2
            else:
                color, t = ORANGE, thick + 1
            cv2.rectangle(view, *to_view(*box), color, t)
    if "pred" in layers:
        for x, y, w, h, s in a["below"][::-1]:  # eşik altı önce: eşik üstü üstte kalsın
            p1, p2 = to_view(x, y, w, h)
            dashed_rectangle(view, p1, p2, PURPLE, 1 if scale == 1 else 2)
            if p2[0] - p1[0] >= LABEL_MIN_WIDTH:
                score_label(view, p1, f"{s:.2f}", PURPLE, font_scale)
            else:
                unlabeled += 1
        for (x, y, w, h, s), st in zip(a["above"], a["status"]):
            color = GREEN if st == "tp" else GREY if st == "ignored" else RED
            p1, p2 = to_view(x, y, w, h)
            cv2.rectangle(view, p1, p2, color, thick)
            if p2[0] - p1[0] >= LABEL_MIN_WIDTH:
                score_label(view, p1, f"{s:.2f}", color, font_scale)
            else:
                unlabeled += 1
    return view, unlabeled


def legend_rows(entries, width):
    """Lejantı verilen genişliğe sığacak şekilde satırlara böler."""
    rows, row, x = [], [], 8
    for label, color in entries:
        w = 30 + cv2.getTextSize(label, FONT, 0.45, 1)[0][0]
        if row and x + w > width:
            rows.append(row)
            row, x = [], 8
        row.append((x, label, color))
        x += w
    rows.append(row)
    strip = np.full((26 * len(rows) + 4, width, 3), 255, np.uint8)
    for r, row in enumerate(rows):
        for x, label, color in row:
            cv2.rectangle(strip, (x, 8 + 26 * r), (x + 14, 22 + 26 * r), color, -1)
            cv2.putText(strip, label, (x + 19, 20 + 26 * r), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def frame(view, lines, legend):
    header = np.full((10 + 24 * len(lines), view.shape[1], 3), 255, np.uint8)
    for n, line in enumerate(lines):
        cv2.putText(header, line, (8, 22 + 24 * n), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([header, view, legend_rows(legend, view.shape[1])])


GT_LEGEND = [("GT bulundu", BLUE), ("GT kacirildi", ORANGE), ("GT degerlendirme disi", LIGHT)]


def pred_legend(threshold, low_threshold):
    return [("dogru tespit", GREEN), ("yanlis tespit", RED), ("yok sayilan tespit", GREY),
            (f"esik alti ({low_threshold}-{threshold})", PURPLE)]


def zoom_region(im, a):
    """Küçük (skoru yazılamayan) kutuların en yoğun olduğu ZOOM_SIZE x ZOOM_SIZE bölge; yoksa None."""
    boxes = [b for b, v in zip(im["boxes"], a["valid"]) if v]
    boxes += [p[:4] for p in a["above"]] + [p[:4] for p in a["below"]]
    small = np.array([b for b in boxes if b[2] < LABEL_MIN_WIDTH], float).reshape(-1, 4)
    if not len(small):
        return None
    centers = small[:, :2] + small[:, 2:] / 2
    counts = [(np.abs(centers - c) < ZOOM_SIZE / 2).all(axis=1).sum() for c in centers]
    return centers[int(np.argmax(counts))]


def save_views(image, im, a, threshold, low_threshold, out_dir):
    counts = summarize(a)
    name = im["name"]
    info = (f"GT {counts['gt_valid']} (bulunan {counts['found']}, kacirilan {counts['missed']}, "
            f"degerlendirme disi {counts['gt_ignored']}) | tespit {len(a['above'])}: dogru {counts['tp']}, "
            f"yanlis {counts['fp']}, yok sayilan {counts['ignored']} | esik alti {counts['below_threshold']}")
    files = {}

    # 1) Üst üste
    view, unlabeled = render(image, im, a)
    title = f"{im['file']}   skor >= {threshold}   alt kume: {SUBSET}"
    note = [f"{unlabeled} kucuk kutunun skoru icin: {name}_zoom.jpg"] if unlabeled else []
    cv2.imwrite(str(out_dir / f"{name}.jpg"),
                frame(view, [title, info] + note, pred_legend(threshold, low_threshold) + GT_LEGEND),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    files["overlay"] = f"{name}.jpg"

    # 2) Yan yana: GT | SCRFD
    gt_view, _ = render(image, im, a, layers=("gt",))
    pred_view, _ = render(image, im, a, layers=("pred",))
    sep = np.full((gt_view.shape[0], 8, 3), 255, np.uint8)
    panel = np.hstack([gt_view, sep, pred_view])
    half = gt_view.shape[1]
    header_titles = np.full((30, panel.shape[1], 3), 255, np.uint8)
    cv2.putText(header_titles, f"GROUND TRUTH ({counts['gt_valid']} yuz, {counts['missed']} kacirildi)",
                (8, 21), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(header_titles, f"SCRFD (skor >= {threshold}: {len(a['above'])}, esik alti: {counts['below_threshold']})",
                (half + 16, 21), FONT, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    side = frame(np.vstack([header_titles, panel]), [im["file"]], GT_LEGEND + pred_legend(threshold, low_threshold))
    cv2.imwrite(str(out_dir / f"{name}_yan_yana.jpg"), side, [cv2.IMWRITE_JPEG_QUALITY, 90])
    files["side"] = f"{name}_yan_yana.jpg"

    # 3) Zoom: küçük kutuların en yoğun bölgesi, ham görüntüden büyütülüp yeniden çizilir
    center = zoom_region(im, a)
    if center is not None:
        h, w = image.shape[:2]
        size_w, size_h = min(ZOOM_SIZE, w), min(ZOOM_SIZE, h)
        x0 = int(np.clip(center[0] - size_w / 2, 0, w - size_w))
        y0 = int(np.clip(center[1] - size_h / 2, 0, h - size_h))
        zoom, _ = render(image, im, a, crop=(x0, y0, size_w, size_h), scale=ZOOM)
        cv2.imwrite(str(out_dir / f"{name}_zoom.jpg"),
                    frame(zoom, [f"{name}", f"{ZOOM}x buyutme, bolge x={x0} y={y0} {size_w}x{size_h} px"],
                          pred_legend(threshold, low_threshold) + GT_LEGEND),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        files["zoom"] = f"{name}_zoom.jpg"
    return counts, files


# --------------------------------------------------------------------------
# Seçim ve galeri
# --------------------------------------------------------------------------

def select(images, analyses, n_random, n_each, seed):
    stats = []
    for i, (im, a) in enumerate(zip(images, analyses)):
        # Boyutlar yalnızca değerlendirilen (Hard) yüzlerden: yok sayılan minik yüzler seçimi saptırmasın
        boxes = im["boxes"][a["valid"]]
        sizes = np.maximum(boxes[:, 2], boxes[:, 3]) if len(boxes) else np.zeros(0)
        stats.append({"i": i, "small": int((sizes < 20).sum()),
                      "small_ratio": float((sizes < 20).mean()) if len(sizes) else 0.0, **summarize(a)})
    used = set()

    def take(pool, key):
        picked = []
        for s in sorted(pool, key=key):
            if s["i"] not in used and len(picked) < n_each:
                picked.append(s["i"])
                used.add(s["i"])
        return picked

    chosen = {"rastgele": random.Random(seed).sample(range(len(images)), n_random)}
    used.update(chosen["rastgele"])
    chosen["kalabalik"] = take(stats, lambda s: -s["gt_valid"])
    # Küçük yüzlü: değerlendirilen yüzlerin çoğu 20 px altında, ama aşırı kalabalık olmayan sahneler
    moderate = [s for s in stats if 10 <= s["gt_valid"] <= 80]
    chosen["kucuk_yuzlu"] = take(moderate, lambda s: (-s["small_ratio"], -s["small"]))
    chosen["en_cok_kacirilan"] = take(stats, lambda s: -s["missed"])
    chosen["en_cok_yanlis_tespit"] = take(stats, lambda s: -s["fp"])
    return chosen


def write_gallery(rows, run, threshold, low_threshold, path):
    """Yerel bir HTML galeri: kategoriler, her görüntü için üç görünüm arasında geçiş."""
    sections = []
    for category in dict.fromkeys(r["category"] for r in rows):
        cards = []
        for r in (r for r in rows if r["category"] == category):
            views = [("Üst üste", r["overlay"]), ("Yan yana", r["side"])] + ([("Zoom 3x", r["zoom"])] if r["zoom"] else [])
            buttons = "".join(f'<button data-src="{html.escape(src)}"{" class=on" if k == 0 else ""}>{label}</button>'
                              for k, (label, src) in enumerate(views))
            cards.append(f"""
      <figure>
        <div class="bar">{buttons}</div>
        <a href="{html.escape(r['overlay'])}" target="_blank"><img loading="lazy" src="{html.escape(r['overlay'])}" alt="{html.escape(r['image'])}"></a>
        <figcaption><b>{html.escape(r['image'])}</b><br>
          GT {r['gt_valid']} · bulunan {r['found']} · <span class="miss">kaçırılan {r['missed']}</span> ·
          <span class="fp">yanlış {r['fp']}</span> · eşik altı {r['below_threshold']}</figcaption>
      </figure>""")
        sections.append(f"<h2>{CATEGORY_TITLES.get(category, category)}</h2><div class=grid>{''.join(cards)}</div>")
    page = f"""<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SCRFD WIDER FACE görselleri</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; padding: 16px; background: #fcfcfb; color: #0b0b0b; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }} h2 {{ font-size: 16px; margin: 28px 0 10px; }}
  p.meta {{ color: #52514e; margin: 0 0 8px; font-size: 14px; }}
  .legend span {{ display: inline-block; margin: 0 14px 6px 0; font-size: 13px; }}
  .legend i {{ display: inline-block; width: 12px; height: 12px; margin-right: 5px; vertical-align: -1px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 460px), 1fr)); gap: 16px; }}
  figure {{ margin: 0; background: #fff; border: 1px solid #e4e3df; border-radius: 6px; padding: 8px; }}
  figure img {{ width: 100%; display: block; }}
  figcaption {{ font-size: 13px; color: #52514e; margin-top: 6px; word-break: break-all; }}
  .bar {{ margin-bottom: 6px; }}
  .bar button {{ font: inherit; font-size: 12px; padding: 3px 9px; margin-right: 4px; border: 1px solid #c3c2b7;
                 background: #fff; border-radius: 4px; cursor: pointer; }}
  .bar button.on {{ background: #2a78d6; border-color: #2a78d6; color: #fff; }}
  .miss {{ color: #b35900; }} .fp {{ color: #c62828; }}
</style></head><body>
<h1>SCRFD — WIDER FACE val görselleri</h1>
<p class="meta">Deney: {html.escape(run)} · skor eşiği {threshold} · eşik altı gösterim ≥ {low_threshold} ·
eşleştirme: resmî kurallar, IoU ≥ 0.5, Hard alt kümesi. Görsele tıklayınca tam boyutu açılır.</p>
<div class="legend">
  <span><i style="background:#00b43c"></i>doğru tespit</span><span><i style="background:#e62828"></i>yanlış tespit</span>
  <span><i style="background:#969696"></i>yok sayılan tespit</span><span><i style="background:#aa3cc8"></i>eşik altı tespit (kesik)</span>
  <span><i style="background:#2a78d6"></i>GT bulundu</span><span><i style="background:#ff8c00"></i>GT kaçırıldı</span>
  <span><i style="background:#c8c8c8"></i>GT değerlendirme dışı</span>
</div>
{''.join(sections)}
<script>
  document.querySelectorAll('figure').forEach(fig => {{
    const img = fig.querySelector('img'), link = fig.querySelector('a');
    fig.querySelectorAll('button').forEach(btn => btn.addEventListener('click', () => {{
      img.src = link.href = btn.dataset.src;
      fig.querySelectorAll('button').forEach(b => b.classList.toggle('on', b === btn));
    }}));
  }});
</script>
</body></html>
"""
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5, help="tespit sayılacak en düşük skor")
    parser.add_argument("--low-threshold", type=float, default=0.2,
                        help="bu skor ile eşik arasındaki tespitler mor kesik çizgiyle gösterilir (0 = gösterme)")
    parser.add_argument("--random", type=int, default=8, help="rastgele görüntü sayısı")
    parser.add_argument("--each", type=int, default=4, help="diğer kategorilerin her birinden görüntü sayısı")
    parser.add_argument("--images", nargs="+", help="yalnızca bu görüntüler (<olay>/<ad>.jpg)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    low = args.low_threshold if args.low_threshold > 0 else args.score_threshold

    images = load_ground_truth()
    pred_dir = RESULTS_DIR / args.run / "predictions"
    analyses = [analyse(im, read_prediction(pred_dir / f"{im['event']}/{im['name']}.txt"), args.score_threshold, low)
                for im in images]
    out_dir = RESULTS_DIR / args.run / "viz"
    if out_dir.exists():
        shutil.rmtree(out_dir)  # bu klasörü yalnızca bu script üretir; eski seçimler karışmasın

    if args.images:
        wanted = set(args.images)
        chosen = {"secilen": [i for i, im in enumerate(images) if im["file"] in wanted]}
    else:
        chosen = select(images, analyses, args.random, args.each, args.seed)

    rows = []
    for category, indices in chosen.items():
        (out_dir / category).mkdir(parents=True, exist_ok=True)
        for i in indices:
            im = images[i]
            image = cv2.imread(str(wd.image_dir("val") / im["file"]))
            counts, files = save_views(image, im, analyses[i], args.score_threshold, low, out_dir / category)
            rows.append({"category": category, "image": im["file"], "faces_total": len(im["boxes"]), **counts,
                         "overlay": f"{category}/{files['overlay']}", "side": f"{category}/{files['side']}",
                         "zoom": f"{category}/{files['zoom']}" if "zoom" in files else ""})
            print(f"  {category:<22} {im['file']}  GT {counts['gt_valid']}, bulunan {counts['found']}, "
                  f"yanlış {counts['fp']}, eşik altı {counts['below_threshold']}")

    with open(out_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_gallery(rows, args.run, args.score_threshold, low, out_dir / "index.html")
    print(f"\n{len(rows)} görüntü, {sum(3 if r['zoom'] else 2 for r in rows)} görsel -> {out_dir}")
    print(f"Galeri: {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
