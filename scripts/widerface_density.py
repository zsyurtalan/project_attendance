"""
Deney 4 — Görüntüdeki yüz sayısının (yoğunluk) SCRFD tespit başarısına etkisi (WIDER FACE val).

    python scripts/widerface_density.py run        # gruplar, boyut kırılımı, standartlaştırma, grafikler, rapor
    python scripts/widerface_density.py examples   # GT + tahmin örnek görselleri

Tahminler: temel deney (scrfd10g_640_val); yeni tespit yok. Yüz başına eşleşme ve küçük yüz kaçırma nedenleri
Deney 2'nin çıktılarından okunur (outputs/widerface/exp2_face_size/face_sizes.csv, small_misses.csv) ve burada
yeniden hesaplanan resmî eşleşmeyle tutarlılığı kontrol edilir. Mevcut dosyalar değişmez; çıktılar
outputs/widerface/exp4_density/ altına yazılır.

Yoğunluk = görüntüdeki GT anotasyonu sayısı (bütün yüzler; sahnenin kalabalığı). Başarı, resmî değerlendirmenin
saydığı yüzlerle (Hard listesi; ≈10 px ve üzeri, geçersiz olmayan) ve resmî kurallarla ölçülür: bir grubun
değerlendirmesi yalnızca o gruptaki görüntülerle yapılır. Duyarlılık: yoğunluk = değerlendirilebilir yüz sayısı.

Yoğunluk ile yüz boyutu birbirine karışır (kalabalık görüntülerde yüzler küçüktür). Bunu ayırmak için:
  (1) her yoğunluk grubunda COCO küçük/orta/büyük yüzler ayrı değerlendirilir;
  (2) boyuta göre doğrudan standartlaştırılmış recall: her grubun √alan aralıklarındaki recall'u, bütün
      değerlendirme kümesinin boyut dağılımıyla ağırlıklandırılır.
"""

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import widerface_data as wd
from widerface_compare import ci, contributions, prf, voc_ap_batch
from widerface_detect import RESULTS_DIR
from widerface_eval import (GRID, TEXT, TEXT_2, evaluate_subset, load_ground_truth, load_predictions, style_axes,
                            voc_ap)
from widerface_size_groups import SCHEMES, measure_of

RUN = "scrfd10g_640_val"
EXP2 = RESULTS_DIR / "exp2_face_size"
OUT = RESULTS_DIR / "exp4_density"
OP = 0.5
SEED = 2026
INF = math.inf
DENSITY = [("1–5", 1, 5), ("6–10", 6, 10), ("11–20", 11, 20), ("21–50", 21, 50), (">50", 51, INF)]
DENSITY_FINE = [("1", 1, 1), ("2–5", 2, 5), ("6–10", 6, 10), ("11–20", 11, 20), ("21–50", 21, 50),
                ("51–100", 51, 100), ("101–200", 101, 200), (">200", 201, INF)]
MIN_IMAGES, MIN_FACES = 100, 1000          # birincil grupların yeterlilik ölçütü
SIZE_BINS = (0, 12, 16, 20, 24, 32, 48, 64, 96, INF)   # √alan; standartlaştırma ve kırılım
MIN_CELL = 30                              # standartlaştırmada bir hücrenin en az yüz sayısı
COCO = SCHEMES["coco_area"]["groups"]
SIZE_COLORS = {"küçük": "#2a78d6", "orta": "#eb6834", "büyük": "#1baf7a"}
DENS_COLORS = ["#1baf7a", "#2a78d6", "#eda100", "#eb6834", "#9b59b6"]


# --------------------------------------------------------------------------
# Hesaplar
# --------------------------------------------------------------------------

def density_masks(counts, bins):
    return {name: (counts >= lo) & (counts <= hi) for name, lo, hi in bins}


def evaluate(images, preds, smin, smax, W, mask, valid_fn=None, outside_fn=None):
    """Görüntü maskesiyle resmî değerlendirme + bootstrap. valid_fn/outside_fn verilirse boyut grubu kuralı (COCO)."""
    res = evaluate_subset(images, preds, "hard", smin, smax, valid_fn, outside_fn, image_mask=mask)
    C, tp, prop = contributions(res, smin, smax, OP)
    faces = np.array([len(valid_fn(im)) if valid_fn else len(im["valid"]["hard"]) for im in images], np.float32) * mask
    total = C.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap_check = voc_ap(total[:, 1] / faces.sum(), total[:, 1] / total[:, 0])
    if abs(ap_check - res["ap"]) > 1e-7:
        raise SystemExit("Görüntü katkıları AP'yi vermiyor")
    p, r, f = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([faces.sum()]))
    point = {"faces": int(faces.sum()), "ap": res["ap"], "precision": float(p[0]), "recall": float(r[0]),
             "f1": float(f[0]), "tp": int(tp.sum()), "fp": int(prop.sum() - tp.sum()), "fn": int(faces.sum() - tp.sum())}
    num, den, fb = W @ C[:, :, 1], W @ C[:, :, 0], W @ faces
    with np.errstate(divide="ignore", invalid="ignore"):
        ap_b = voc_ap_batch(num / fb[:, None], num / den)
    pb, rb, f1b = prf(W @ tp, W @ prop, fb)
    return point, {"ap": ap_b, "precision": pb, "recall": rb, "f1": f1b}


def size_valid(lo, hi):
    lo = -INF if lo == 0 else lo
    cache = {}

    def valid_fn(im):
        k = id(im)
        if k not in cache:
            hard = im["valid"]["hard"]
            m = measure_of(im["boxes"], "area")[hard] if len(hard) else np.zeros(0)
            cache[k] = hard[(m >= lo) & (m < hi)] if len(hard) else hard
        return cache[k]

    outside = lambda pred: (measure_of(pred[:, :4], "area") < lo) | (measure_of(pred[:, :4], "area") >= hi)
    return valid_fn, outside


def face_table(images):
    """Deney 2'nin yüz tablosu (resmî eşleşme, temel deney tahminleri) — yalnızca değerlendirilebilir yüzler."""
    rows = list(csv.DictReader(open(EXP2 / "face_sizes.csv", encoding="utf-8")))
    index = {im["file"]: i for i, im in enumerate(images)}
    faces = [r for r in rows if r["in_eval_set"] == "True"]
    for r in faces:
        r["img"] = index[r["image"]]
        r["sqrt_area"] = float(r["sqrt_area"])
        r["found_op"] = r["found_op"] == "True"
        r["found_any"] = r["found_any"] == "True"
    return faces


def standardized(faces, masks, n_images, W):
    """√alan aralıklarına göre doğrudan standartlaştırılmış recall (ağırlık: bütün değerlendirme kümesi)."""
    nb = len(SIZE_BINS) - 1
    b_of = lambda s: next(i for i in range(nb) if SIZE_BINS[i] <= s < SIZE_BINS[i + 1])
    found = np.zeros((n_images, nb), np.float32)
    total = np.zeros((n_images, nb), np.float32)
    for r in faces:
        b = b_of(r["sqrt_area"])
        total[r["img"], b] += 1
        found[r["img"], b] += r["found_op"]
    weights = total.sum(axis=0) / total.sum()
    # Ortak destek: bütün gruplarda en az MIN_CELL yüz olan aralıklar (gruplar aynı aralıklar üzerinden karşılaştırılır)
    common = np.all([total[m].sum(axis=0) >= MIN_CELL for m in masks.values()], axis=0)
    out = {}
    for name, m in masks.items():
        t = total[m].sum(axis=0)
        f = found[m].sum(axis=0)
        ok = common
        w = weights * ok
        w = w / w.sum()
        rec = np.where(t > 0, f / np.maximum(t, 1), np.nan)
        point = float(np.nansum(w * np.nan_to_num(rec)))
        crude = float(f.sum() / t.sum())
        Wm = W * m[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            rb = (Wm @ found) / (Wm @ total)
            crude_b = (Wm @ found).sum(axis=1) / (Wm @ total).sum(axis=1)
        std_b = np.nansum(np.where(ok, rb, 0) * w, axis=1) / np.nansum(np.where(ok & ~np.isnan(rb), 1, 0) * w, axis=1)
        out[name] = {"crude": crude, "standardized": point, "crude_boot": crude_b, "std_boot": std_b,
                     "cells": {f"{SIZE_BINS[i]}–{SIZE_BINS[i + 1] if SIZE_BINS[i + 1] < INF else '∞'}":
                               {"faces": int(t[i]), "recall": None if t[i] == 0 else float(rec[i]), "used": bool(ok[i])}
                               for i in range(nb)},
                     "weight_covered": float((weights * ok).sum())}
    return out, weights


def cmd_run(args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    preds = load_predictions(RUN, images)
    scores = np.concatenate([p[:, 4] for p in preds if len(p)])
    smin, smax = float(scores.min()), float(scores.max())
    n = len(images)
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    count_all = np.array([len(im["boxes"]) for im in images])
    count_eval = np.array([len(im["valid"]["hard"]) for im in images])
    det_op = np.array([int((p[:, 4] >= OP).sum()) for p in preds])
    faces = face_table(images)
    print(f"{n} görüntü; bootstrap B={args.bootstrap}, tohum {args.seed}")

    # Yeterlilik
    masks = density_masks(count_all, DENSITY)
    adequacy = [{"group": g, "images": int(m.sum()), "eval_faces": int(count_eval[m].sum()),
                 "ok": bool(m.sum() >= MIN_IMAGES and count_eval[m].sum() >= MIN_FACES)} for g, m in masks.items()]
    for a in adequacy:
        print(f"  {a['group']:>6}: {a['images']} görüntü, {a['eval_faces']} yüz -> {'yeterli' if a['ok'] else 'YETERSİZ'}")
    if not all(a["ok"] for a in adequacy):
        raise SystemExit("Bir birincil grup yeterlilik ölçütünü karşılamıyor; gruplar yeniden düzenlenmeli.")

    def group_rows(bins, counts, tag):
        rows, boots = [], {}
        for name, m in density_masks(counts, bins).items():
            point, boot = evaluate(images, preds, smin, smax, W, m)
            sel = [r for r in faces if m[r["img"]]]
            row = {"definition": tag, "group": name, "images": int(m.sum()), "gt_faces_all": int(count_all[m].sum()),
                   **{k: v for k, v in point.items()}, "detections_op": int(det_op[m].sum()),
                   "recall_any": float(np.mean([r["found_any"] for r in sel])) if sel else float("nan"),
                   "small_share": float(np.mean([r["group_coco"] == "küçük" for r in sel])) if sel else float("nan"),
                   "median_sqrt_area": float(np.median([r["sqrt_area"] for r in sel])) if sel else float("nan"),
                   "median_net_sqrt_area": float(np.median([float(r["net_sqrt_area"]) for r in sel])) if sel else float("nan"),
                   "heavy_occlusion_share": float(np.mean([r["occlusion"] == "heavy" for r in sel])) if sel else float("nan"),
                   "heavy_blur_share": float(np.mean([r["blur"] == "heavy" for r in sel])) if sel else float("nan"),
                   "count_ratio_median": float(np.median(det_op[m] / np.maximum(count_eval[m], 1)))}
            for k in ("ap", "precision", "recall", "f1"):
                row[f"{k}_lo"], row[f"{k}_hi"] = ci(boot[k])
            rows.append(row)
            boots[name] = boot
            print(f"  [{tag}] {name:>8}: görüntü {row['images']:4d} yüz {row['faces']:6d} | AP {100 * row['ap']:.2f} "
                  f"P {100 * row['precision']:.1f} R {100 * row['recall']:.1f} F1 {100 * row['f1']:.1f}")
        return rows, boots

    main_rows, main_boot = group_rows(DENSITY, count_all, "gt_tumu")
    fine_rows, _ = group_rows(DENSITY_FINE, count_all, "gt_tumu_ince")
    sens_rows, _ = group_rows(DENSITY, count_eval, "degerlendirilebilir")

    # Tutarlılık: Deney 2 yüz tablosundaki bulunanlar = bu değerlendirmenin TP'si
    tp_total = sum(r["tp"] for r in main_rows)
    if tp_total != sum(r["found_op"] for r in faces) or len(faces) != sum(r["faces"] for r in main_rows):
        raise SystemExit("Deney 2 yüz tablosu bu değerlendirmeyle uyuşmuyor")

    # Yoğunluk × boyut (COCO) — AP ve P/R/F1, grup kuralıyla
    cells = []
    for gname, m in masks.items():
        for sname, lo, hi, _ in COCO:
            vf, of = size_valid(lo, hi)
            if sum(len(vf(im)) for im, keep in zip(images, m) if keep) < MIN_CELL:
                cells.append({"density": gname, "size": sname, "faces": 0})
                continue
            point, boot = evaluate(images, preds, smin, smax, W, m, vf, of)
            cell = {"density": gname, "size": sname, **point}
            for k in ("ap", "recall"):
                cell[f"{k}_lo"], cell[f"{k}_hi"] = ci(boot[k])
            cells.append(cell)

    # Boyuta göre standartlaştırılmış recall ve farklar
    std, weights = standardized(faces, masks, n, W)
    ref = DENSITY[0][0]
    std_rows = []
    for g in masks:
        s = std[g]
        row = {"group": g, "crude_recall": s["crude"], "standardized_recall": s["standardized"],
               "weight_covered": s["weight_covered"]}
        row["crude_lo"], row["crude_hi"] = ci(s["crude_boot"])
        row["std_lo"], row["std_hi"] = np.nanpercentile(s["std_boot"], [2.5, 97.5]).tolist()
        if g != ref:
            for k, b in (("crude", "crude_boot"), ("std", "std_boot")):
                d = s[b] - std[ref][b]
                row[f"{k}_diff_vs_{ref}"] = s["crude" if k == "crude" else "standardized"] - std[ref]["crude" if k == "crude" else "standardized"]
                row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = np.nanpercentile(d, [2.5, 97.5]).tolist()
        std_rows.append(row)

    # Kalabalıkta küçük yüz kaçırma nedenleri (Deney 2, COCO küçük, skor ≥ 0.5)
    miss = list(csv.DictReader(open(EXP2 / "small_misses.csv", encoding="utf-8")))
    index = {im["file"]: i for i, im in enumerate(images)}
    cats = ["esik_alti", "komsu_yuze_atandi", "nms", "konum", "tespit_yok"]
    miss_rows = []
    for gname, m in masks.items():
        sel = [r for r in miss if m[index[r["image"]]]]
        small = [r for r in faces if m[r["img"]] and r["group_coco"] == "küçük"]
        miss_rows.append({"group": gname, "small_faces": len(small), "small_missed": len(sel),
                          "small_recall_op": 1 - len(sel) / len(small) if small else float("nan"),
                          **{c: sum(r["miss_category"] == c for r in sel) for c in cats}})

    # Yüz başına √alan aralığı × yoğunluk recall (grafik için)
    fine_curve = []
    for gname, m in masks.items():
        for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
            sel = [r for r in faces if m[r["img"]] and lo <= r["sqrt_area"] < hi]
            if len(sel) >= MIN_CELL:
                fine_curve.append({"density": gname, "lo": lo, "hi": hi if hi < INF else None, "faces": len(sel),
                                   "recall_op": float(np.mean([r["found_op"] for r in sel])),
                                   "recall_any": float(np.mean([r["found_any"] for r in sel]))})

    image_rows = [{"image": im["file"], "gt_faces_all": int(count_all[i]), "eval_faces": int(count_eval[i]),
                   "detections_op": int(det_op[i]),
                   "tp_op": int(sum(1 for r in faces if r["img"] == i and r["found_op"])),
                   "density_group": next(g for g, mm in masks.items() if mm[i])} for i, im in enumerate(images)]

    diffs = []
    for g in list(masks)[1:]:
        d = {"comparison": f"{g} − {ref}"}
        for k in ("ap", "precision", "recall", "f1"):
            b = main_boot[g][k] - main_boot[ref][k]
            p0 = next(r for r in main_rows if r["group"] == g)[k] - next(r for r in main_rows if r["group"] == ref)[k]
            lo, hi = ci(b)
            d.update({k: p0, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_sig": bool(lo > 0 or hi < 0)})
        diffs.append(d)

    for name, rows in (("results.csv", main_rows), ("results_fine.csv", fine_rows), ("results_sensitivity.csv", sens_rows),
                       ("differences.csv", diffs), ("density_x_size.csv", cells), ("size_standardized.csv", std_rows),
                       ("small_miss_causes_by_density.csv", miss_rows), ("recall_by_size_and_density.csv", fine_curve),
                       ("per_image.csv", image_rows), ("adequacy.csv", adequacy)):
        write_csv(OUT / name, rows)
    params = {"created": datetime.now().isoformat(timespec="seconds"), "predictions": RUN,
              "command": "python scripts/widerface_density.py run",
              "density_definition": "görüntüdeki GT anotasyonu sayısı (bütün yüzler)",
              "sensitivity_definition": "görüntüdeki değerlendirilebilir (Hard listesi) yüz sayısı",
              "groups": [{"name": g, "lo": lo, "hi": None if hi == INF else hi} for g, lo, hi in DENSITY],
              "fine_groups": [{"name": g, "lo": lo, "hi": None if hi == INF else hi} for g, lo, hi in DENSITY_FINE],
              "adequacy": {"min_images": MIN_IMAGES, "min_eval_faces": MIN_FACES},
              "evaluation": "yalnızca gruptaki görüntüler; resmî WIDER kuralları (IoU ≥ 0.5, 1000 eşik, VOC AP); "
                            "P/R/F1 ham skor ≥ 0.5", "size_groups": "COCO alanı (Deney 2)",
              "standardization": {"sqrt_area_bins": [b if b < INF else None for b in SIZE_BINS],
                                  "weights": weights.tolist(), "min_cell_faces": MIN_CELL},
              "bootstrap": {"B": args.bootstrap, "seed": args.seed, "unit": "görüntü"}}
    (OUT / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_metrics(main_rows)
    plot_size(main_rows, cells, std_rows, fine_curve)
    plot_counts(image_rows, masks)
    plot_misses(miss_rows)
    report(main_rows, fine_rows, sens_rows, diffs, cells, std_rows, miss_rows, adequacy, params)
    print(f"Bitti ({time.time() - t0:.0f} s): {OUT}")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# Grafikler
# --------------------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return matplotlib, plt


def plot_metrics(rows):
    _, plt = _plt()
    metrics = (("ap", "AP"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
    fig, ax = plt.subplots(figsize=(13, 4.8))
    width = 0.16
    for j, r in enumerate(rows):
        x = np.arange(len(metrics)) + (j - 2) * width
        y = [100 * r[k] for k, _ in metrics]
        lo = [100 * r[f"{k}_lo"] for k, _ in metrics]
        hi = [100 * r[f"{k}_hi"] for k, _ in metrics]
        ax.bar(x, y, width - 0.02, color=DENS_COLORS[j], label=f"{r['group']} yüz ({r['images']} görüntü, {r['faces']} yüz)")
        ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for xi, yi, h in zip(x, y, hi):
            ax.text(xi, h + 1, f"{yi:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(range(len(metrics)), [m for _, m in metrics])
    ax.set_ylim(0, 108)
    ax.set_ylabel("% (P/R/F1: skor ≥ 0.5; hata çubukları %95 bootstrap)", color=TEXT)
    ax.set_title("Görüntüdeki GT yüz sayısına göre performans (yalnızca o gruptaki görüntüler, resmî kurallar)",
                 color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "density_metrics.png", dpi=130)
    plt.close(fig)


def plot_size(rows, cells, std_rows, curve):
    matplotlib, plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    groups = [r["group"] for r in rows]
    # 1) Boyut bileşimi
    ax = axes[0]
    bottom = np.zeros(len(groups))
    for sname, _, _, _ in COCO:
        share = np.array([next((c["faces"] for c in cells if c["density"] == g and c["size"] == sname), 0) for g in groups],
                         float)
        tot = np.array([r["faces"] for r in rows], float)
        v = 100 * share / tot
        ax.bar(groups, v, bottom=bottom, color=SIZE_COLORS[sname], edgecolor="white", linewidth=1, label=sname)
        for i, (b, vi) in enumerate(zip(bottom, v)):
            if vi >= 6:
                ax.text(i, b + vi / 2, f"{vi:.0f}", ha="center", va="center", fontsize=7.5, color="white")
        bottom += v
    ax.set_ylabel("Yüzlerin payı (%)", color=TEXT)
    ax.set_xlabel("Görüntüdeki GT yüz sayısı", color=TEXT)
    ax.set_title("Yüz boyutu bileşimi (COCO)", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    style_axes(ax)
    # 2) √alan aralığında recall, yoğunluk grubu başına
    ax = axes[1]
    for j, g in enumerate(groups):
        pts = [c for c in curve if c["density"] == g]
        x = [math.sqrt(max(c["lo"], 9) * (c["hi"] or 160)) for c in pts]
        ax.plot(x, [100 * c["recall_op"] for c in pts], marker="o", color=DENS_COLORS[j], linewidth=2, markersize=4,
                label=g)
    ax.set_xscale("log")
    ticks = [10, 16, 24, 32, 48, 64, 96]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 102)
    ax.set_xlabel("√(kutu alanı), px (log)", color=TEXT)
    ax.set_ylabel("Recall @ skor ≥ 0.5 (%)", color=TEXT)
    ax.set_title(f"Aynı boyutta, yoğunluğa göre recall (hücre ≥ {MIN_CELL} yüz)", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, title=None)
    style_axes(ax)
    # 3) Ham ve boyuta göre standartlaştırılmış recall
    ax = axes[2]
    x = np.arange(len(groups))
    for off, key, lo, hi, color, label in ((-0.18, "crude_recall", "crude_lo", "crude_hi", "#6b6b6b", "ham recall"),
                                           (0.18, "standardized_recall", "std_lo", "std_hi", "#2a78d6",
                                            "boyuta göre standartlaştırılmış")):
        y = np.array([100 * r[key] for r in std_rows])
        l = np.array([100 * r[lo] for r in std_rows])
        h = np.array([100 * r[hi] for r in std_rows])
        ax.bar(x + off, y, 0.34, color=color, label=label)
        ax.errorbar(x + off, y, yerr=[y - l, h - y], fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for xi, yi, hh in zip(x + off, y, h):
            ax.text(xi, hh + 1, f"{yi:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Görüntüdeki GT yüz sayısı", color=TEXT)
    ax.set_ylabel("Recall @ skor ≥ 0.5 (%)", color=TEXT)
    ax.set_title("Boyut etkisi çıkarıldığında", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "density_vs_size.png", dpi=130)
    plt.close(fig)


def plot_counts(image_rows, masks):
    """Yardımcı: görüntü başına GT yüz sayısı ile skor ≥ 0.5 tespit sayısı ve doğru tespit (TP) sayısı."""
    _, plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharex=True, sharey=True)
    g = np.array([r["eval_faces"] for r in image_rows], float)
    d = np.array([r["detections_op"] for r in image_rows], float)
    t = np.array([r["tp_op"] for r in image_rows], float)
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(g))
    lim = [1, max(g.max(), d.max()) + 2]
    for ax, y, color, title in ((axes[0], d, "#eda100", "Tespit sayısı (skor ≥ 0.5; yanlış tespitler dahil)"),
                                (axes[1], t, "#2a78d6", "Doğru tespit sayısı (TP, GT'ye göre)")):
        ax.scatter(g + 1 + jitter, y + 1, s=9, color=color, alpha=0.45, linewidth=0)
        ax.plot(lim, lim, color=TEXT_2, linewidth=1, linestyle="--")
        ax.text(lim[1] * 0.45, lim[1] * 0.75, "y = x", color=TEXT_2, fontsize=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Görüntüdeki değerlendirilebilir GT yüz sayısı + 1 (log)", color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel("Sayı + 1 (log)", color=TEXT)
    fig.suptitle("Yardımcı grafik: sayılar tek başına başarı ölçüsü değildir; başarı TP/FN/FP ile ölçüldü",
                 color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "counts_vs_gt.png", dpi=130)
    plt.close(fig)


def plot_misses(miss_rows):
    _, plt = _plt()
    labels = {"esik_alti": "doğru kutu, skor < 0.5", "komsu_yuze_atandi": "komşu yüze atandı", "nms": "NMS eledi",
              "konum": "konum/ölçek (IoU 0.1–0.5)", "tespit_yok": "aday yok"}
    colors = {"esik_alti": "#2a78d6", "komsu_yuze_atandi": "#eda100", "nms": "#9b59b6", "konum": "#eb6834",
              "tespit_yok": "#6b6b6b"}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    groups = [r["group"] for r in miss_rows]
    bottom = np.zeros(len(groups))
    for k in labels:
        v = np.array([100 * r[k] / max(r["small_missed"], 1) for r in miss_rows])
        ax.bar(groups, v, bottom=bottom, color=colors[k], edgecolor="white", linewidth=1, label=labels[k])
        bottom += v
    for i, r in enumerate(miss_rows):
        ax.text(i, 101.5, f"küçük yüz {r['small_faces']}\nrecall {100 * r['small_recall_op']:.1f}", ha="center",
                va="bottom", fontsize=7.5, color=TEXT_2)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Kaçırılan küçük yüzlerin dağılımı (%)", color=TEXT)
    ax.set_xlabel("Görüntüdeki GT yüz sayısı", color=TEXT)
    ax.set_title("Küçük yüzlerin kaçırılma nedenleri, yoğunluğa göre (Deney 2 analizi)", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "small_misses_by_density.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def pc(v, d=1):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.{d}f}"


def report(rows, fine, sens, diffs, cells, std_rows, miss_rows, adequacy, params):
    L = []
    w = L.append
    w("# Deney 4 — Yüz yoğunluğunun SCRFD tespit başarısına etkisi")
    w("")
    w(f"Otomatik üretildi: {params['created']} · `{params['command']}` · yorum: [yorum.md](yorum.md)")
    w("")
    w("## Tasarım")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| Tahminler | `{RUN}` (SCRFD-10GF, 640 girdi) — yeni tespit yok |")
    w("| Yoğunluk | Görüntüdeki **GT anotasyonu sayısı** (bütün yüzler; sahnenin kalabalığı). Duyarlılık: yalnızca değerlendirilebilir yüzler sayılarak |")
    w("| Başarı ölçümü | Her grup yalnızca kendi görüntüleriyle, resmî WIDER kurallarıyla: değerlendirilebilir yüzler (Hard listesi; ≈10 px ve üzeri), IoU ≥ 0.5, VOC AP; P/R/F1 ham skor ≥ 0.5. Tespit sayısı yalnızca yardımcı bilgidir; başarı GT'ye göre TP/FN/FP ile ölçülür |")
    w(f"| Yeterlilik | Birincil gruplarda en az {MIN_IMAGES} görüntü ve {MIN_FACES} değerlendirilebilir yüz |")
    w("| Boyut ayrıştırması | Her yoğunluk grubunda COCO küçük/orta/büyük (Deney 2 kuralı) ve √alan aralıklarına göre doğrudan standartlaştırılmış recall |")
    w(f"| Belirsizlik | Görüntüler üzerinde bootstrap, B = {params['bootstrap']['B']}, tohum {params['bootstrap']['seed']}; [ ] = %95 aralık; * = farkın aralığı 0'ı içermiyor |")
    w("")
    w("**Yeterlilik kontrolü:** " + "; ".join(f"{a['group']}: {a['images']} görüntü / {a['eval_faces']} yüz"
                                               for a in adequacy) + " — bütün gruplar yeterli; önerilen gruplar korundu. "
      "\">50\" grubu çok geniş olduğu için (51–709 yüz) ince bölme ek olarak verildi.")
    w("")
    w("## Yoğunluk gruplarına göre performans")
    w("")
    w("| GT yüz/görüntü | Görüntü | GT yüz (tümü) | Değerlendirilebilir yüz | Tespit (skor ≥ 0.5) | TP / FP / FN | AP | Precision | Recall | F1 | Recall (bütün tespitler) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['group']} | {r['images']} | {r['gt_faces_all']} | {r['faces']} | {r['detections_op']} | "
          f"{r['tp']} / {r['fp']} / {r['fn']} | **{pc(r['ap'], 2)}** [{pc(r['ap_lo'], 2)}, {pc(r['ap_hi'], 2)}] | "
          f"{pc(r['precision'])} [{pc(r['precision_lo'])}, {pc(r['precision_hi'])}] | "
          f"{pc(r['recall'])} [{pc(r['recall_lo'])}, {pc(r['recall_hi'])}] | {pc(r['f1'])} [{pc(r['f1_lo'])}, {pc(r['f1_hi'])}] | "
          f"{pc(r['recall_any'])} |")
    w("")
    w("![Yoğunluğa göre metrikler](density_metrics.png)")
    w("")
    w("**1–5 yüzlü görüntülere göre farklar (puan):**")
    w("")
    w("| Karşılaştırma | Δ AP | Δ Precision | Δ Recall | Δ F1 |")
    w("|---|---|---|---|---|")
    f = lambda d, k: f"{100 * d[k]:+.2f} [{100 * d[k + '_lo']:+.2f}, {100 * d[k + '_hi']:+.2f}]{' *' if d[k + '_sig'] else ''}"
    for d in diffs:
        w(f"| {d['comparison']} | {f(d, 'ap')} | {f(d, 'precision')} | {f(d, 'recall')} | {f(d, 'f1')} |")
    w("")
    w("**Grupların içeriği** (değerlendirilebilir yüzler): yoğunluk arttıkça yüzler küçülür, bulanıklaşır ve örtülür.")
    w("")
    w("| GT yüz/görüntü | Küçük yüz payı | √alan medyanı (px) | 640 girdide √alan medyanı (px) | Ağır bulanık | Ağır örtülü | Tespit / GT (görüntü medyanı, yardımcı) |")
    w("|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['group']} | %{100 * r['small_share']:.0f} | {r['median_sqrt_area']:.1f} | {r['median_net_sqrt_area']:.1f} | "
          f"%{100 * r['heavy_blur_share']:.0f} | %{100 * r['heavy_occlusion_share']:.0f} | {r['count_ratio_median']:.2f} |")
    w("")
    w("## Yoğunluk mu, yüz boyutu mu?")
    w("")
    w("### Aynı boyut grubunda, yoğunluğa göre (COCO; grup kuralı + yalnızca o yoğunluktaki görüntüler)")
    w("")
    w("| GT yüz/görüntü | Küçük: yüz | Küçük AP | Küçük R | Orta: yüz | Orta AP | Orta R | Büyük: yüz | Büyük AP | Büyük R |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        cs = {c["size"]: c for c in cells if c["density"] == r["group"]}
        parts = []
        for s in ("küçük", "orta", "büyük"):
            c = cs[s]
            parts += ([str(c["faces"]), "–", "–"] if not c.get("ap") and c["faces"] == 0 else
                      [str(c["faces"]), f"{pc(c['ap'], 1)} [{pc(c['ap_lo'], 1)}, {pc(c['ap_hi'], 1)}]",
                       f"{pc(c['recall'], 1)}"])
        w(f"| {r['group']} | " + " | ".join(parts) + " |")
    w("")
    w("### Boyuta göre doğrudan standartlaştırılmış recall (skor ≥ 0.5)")
    w("")
    w("Her grubun √alan aralıklarındaki recall'u, bütün değerlendirme kümesinin boyut dağılımıyla ağırlıklandırılır: "
      "\"bütün grupların yüz boyutu dağılımı aynı olsaydı recall ne olurdu?\". Aralıklar: "
      + ", ".join(f"{a}–{b if b else '∞'}" for a, b in zip(params['standardization']['sqrt_area_bins'][:-1],
                                                          params['standardization']['sqrt_area_bins'][1:]))
      + f" px. Karşılaştırma ortak destek üzerinden yapılır: yalnızca **bütün** gruplarda en az {MIN_CELL} yüz bulunan "
      "aralıklar kullanılır (\">50\" grubunda büyük yüz olmadığı için 96 px üstü bütün gruplarda dışarıda kalır); "
      "son sütun bu aralıkların toplam ağırlıktaki payıdır.")
    w("")
    w("| GT yüz/görüntü | Ham recall | Standartlaştırılmış recall | Ham fark (1–5'e göre) | Standartlaştırılmış fark | Kapsanan ağırlık |")
    w("|---|---|---|---|---|---|")
    for r in std_rows:
        dc = ("–" if "crude_diff_lo" not in r else
              f"{100 * r[[k for k in r if k.startswith('crude_diff_vs')][0]]:+.1f} [{100 * r['crude_diff_lo']:+.1f}, {100 * r['crude_diff_hi']:+.1f}]")
        ds = ("–" if "std_diff_lo" not in r else
              f"{100 * r[[k for k in r if k.startswith('std_diff_vs')][0]]:+.1f} [{100 * r['std_diff_lo']:+.1f}, {100 * r['std_diff_hi']:+.1f}]")
        w(f"| {r['group']} | {pc(r['crude_recall'])} [{pc(r['crude_lo'])}, {pc(r['crude_hi'])}] | "
          f"{pc(r['standardized_recall'])} [{pc(r['std_lo'])}, {pc(r['std_hi'])}] | {dc} | {ds} | %{100 * r['weight_covered']:.0f} |")
    w("")
    w("![Yoğunluk ve boyut](density_vs_size.png)")
    w("")
    w("## Kalabalık görüntülerde küçük yüzler")
    w("")
    w("COCO küçük yüzler (√alan < 32), skor ≥ 0.5; kaçırma nedenleri Deney 2'deki ham çapa analizinden.")
    w("")
    w("| GT yüz/görüntü | Küçük yüz | Recall @0.5 | Kaçırılan | Doğru kutu, skor < 0.5 | Konum/ölçek | NMS | Komşuya atandı | Aday yok |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in miss_rows:
        m = max(r["small_missed"], 1)
        w(f"| {r['group']} | {r['small_faces']} | {pc(r['small_recall_op'])} | {r['small_missed']} | "
          f"%{100 * r['esik_alti'] / m:.0f} | %{100 * r['konum'] / m:.0f} | %{100 * r['nms'] / m:.0f} | "
          f"%{100 * r['komsu_yuze_atandi'] / m:.1f} | %{100 * r['tespit_yok'] / m:.0f} |")
    w("")
    w("![Küçük yüz kaçırmaları](small_misses_by_density.png)")
    w("")
    w("## Ek: ince yoğunluk grupları")
    w("")
    w("| GT yüz/görüntü | Görüntü | Değerlendirilebilir yüz | AP | Precision | Recall | F1 |")
    w("|---|---|---|---|---|---|---|")
    for r in fine:
        w(f"| {r['group']} | {r['images']} | {r['faces']} | {pc(r['ap'], 2)} [{pc(r['ap_lo'], 2)}, {pc(r['ap_hi'], 2)}] | "
          f"{pc(r['precision'])} | {pc(r['recall'])} [{pc(r['recall_lo'])}, {pc(r['recall_hi'])}] | {pc(r['f1'])} |")
    w("")
    w("## Ek: duyarlılık — yoğunluk = değerlendirilebilir yüz sayısı")
    w("")
    w("| Yüz/görüntü | Görüntü | Yüz | AP | Precision | Recall | F1 |")
    w("|---|---|---|---|---|---|---|")
    for r in sens:
        w(f"| {r['group']} | {r['images']} | {r['faces']} | {pc(r['ap'], 2)} | {pc(r['precision'])} | {pc(r['recall'])} | {pc(r['f1'])} |")
    w("")
    w("## Ek: görüntü başına sayılar (yardımcı)")
    w("")
    w("Tespit sayısı yanlış tespitleri de içerdiğinden başarı ölçüsü olarak kullanılmadı; grafik yalnızca kalabalık "
      "görüntülerde eksik sayımın büyüklüğünü göstermek içindir.")
    w("")
    w("![Sayılar](counts_vs_gt.png)")
    w("")
    w("## Örnekler")
    w("")
    w("`examples/`: her yoğunluk grubundan görüntüler. Yeşil: bulunan GT yüz (skor ≥ 0.5), kırmızı: kaçırılan GT yüz, "
      "gri: değerlendirme dışı küçük GT (≤ 10 px), turuncu: eşleşmeyen tespit (skor ≥ 0.5). Kalabalık görüntülerde "
      "yakınlaştırılmış bölge de verilir.")
    w("")
    w("## Dosyalar")
    w("")
    w("`results.csv`, `results_fine.csv`, `results_sensitivity.csv`, `differences.csv`, `density_x_size.csv`, "
      "`size_standardized.csv`, `small_miss_causes_by_density.csv`, `recall_by_size_and_density.csv`, `per_image.csv`, "
      "`adequacy.csv`, `params.json`.")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# examples
# --------------------------------------------------------------------------

def cmd_examples(args):
    images = load_ground_truth()
    preds = load_predictions(RUN, images)
    faces = face_table(images)
    counts = np.array([len(im["boxes"]) for im in images])
    masks = density_masks(counts, DENSITY)
    by_img = {}
    for r in faces:
        by_img.setdefault(r["img"], []).append(r)
    rnd = random.Random(args.seed)
    out = OUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for gname, m in masks.items():
        cand = [i for i in np.flatnonzero(m) if by_img.get(i)]
        picks = rnd.sample(cand, 2)
        if gname == ">50":   # en çok küçük yüz kaçıran görüntü de eklenir
            worst = max(cand, key=lambda i: sum(1 for r in by_img[i] if r["group_coco"] == "küçük" and not r["found_op"]))
            picks = [worst] + [p for p in picks if p != worst][:1]
        for k, i in enumerate(picks):
            name = f"{gname.replace('>', 'gt').replace('–', '-')}_{k + 1}.jpg"
            meta = render(images[i], preds[i], by_img[i], out / name, gname, zoom=gname in (">50", "21–50"))
            index.append({"file": name, "image": images[i]["file"], "density_group": gname, **meta})
    write_csv(out / "index.csv", index)
    print(f"{len(index)} örnek: {out}")


def render(im, pred, frows, path, gname, zoom):
    img = cv2.imread(str(wd.image_dir("val") / im["file"]))
    found = {int(r["gt_index"]): r["found_op"] for r in frows}
    G, R, Y, O = (122, 175, 27), (60, 60, 220), (160, 160, 160), (0, 140, 255)
    from widerface_eval import overlap_matrix
    d = pred[pred[:, 4] >= OP]
    matched = np.zeros(len(d), bool)
    if len(d) and len(im["boxes"]):
        o = overlap_matrix(d[:, :4], im["boxes"])
        matched = o.max(axis=1) >= 0.5
    t = max(1, round(max(img.shape[:2]) / 700))
    for g, (x, y, w, h) in enumerate(im["boxes"]):
        color = Y if g not in found else (G if found[g] else R)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), color, t)
    for k in np.flatnonzero(~matched):
        x, y, w, h = d[k, :4]
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), O, t)
    n_eval = len(frows)
    tp = sum(r["found_op"] for r in frows)
    meta = {"gt_all": len(im["boxes"]), "eval_faces": n_eval, "tp": tp, "fn": n_eval - tp,
            "unmatched_detections": int((~matched).sum()), "recall": round(tp / n_eval, 3) if n_eval else None}
    header = (f"{gname} yuz grubu | GT {len(im['boxes'])} (degerlendirilen {n_eval}) | bulunan {tp}, kacirilan "
              f"{n_eval - tp}, eslesmeyen tespit {meta['unmatched_detections']} | recall {100 * tp / max(n_eval, 1):.0f}%")
    scale = min(1.0, 1400 / img.shape[1])
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if zoom:
        missed = [(float(r["x"]) + float(r["w"]) / 2, float(r["y"]) + float(r["h"]) / 2) for r in frows if not r["found_op"]]
        if missed:
            cx, cy = np.median(np.array(missed), axis=0)
            s = 320
            x0 = int(np.clip(cx - s / 2, 0, max(img.shape[1] - s, 0)))
            y0 = int(np.clip(cy - s / 2, 0, max(img.shape[0] - s, 0)))
            crop = img[y0:y0 + s, x0:x0 + s]
            crop = cv2.resize(crop, None, fx=view.shape[0] / crop.shape[0], fy=view.shape[0] / crop.shape[0],
                              interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(view, (int(x0 * scale), int(y0 * scale)), (int((x0 + s) * scale), int((y0 + s) * scale)),
                          (255, 255, 255), 2)
            view = np.hstack([view, np.full((view.shape[0], 8, 3), 255, np.uint8), crop])
            header += " | sagda: beyaz cerceveli bolge buyutulmus"
    view = cv2.copyMakeBorder(view, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(view, header, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return meta


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument("--seed", type=int, default=SEED)
    r.set_defaults(fn=cmd_run)
    e = sub.add_parser("examples")
    e.add_argument("--seed", type=int, default=SEED)
    e.set_defaults(fn=cmd_examples)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
