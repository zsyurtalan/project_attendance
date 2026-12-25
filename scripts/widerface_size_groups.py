"""
Deney 2 — Yüz boyutunun SCRFD tespit başarısına etkisi (WIDER FACE val).

    python scripts/widerface_size_groups.py run        # gruplar: P/R/F1/AP + bootstrap %95 aralıkları, grafikler, rapor
    python scripts/widerface_size_groups.py misses     # küçük yüzlerde kaçırma nedenleri (modeli ham çapalarla yeniden çalıştırır)
    python scripts/widerface_size_groups.py examples   # GT + tahmin örnek görselleri

Tahminler: temel deney (scrfd10g_640_val; SCRFD-10GF, 640 girdi, skor ≥ 0.02 kaydedildi). Mevcut dosyalar değişmez;
çıktılar outputs/widerface/exp2_face_size/ altına yazılır.

Boyut grupları WIDER FACE'in Easy/Medium/Hard alt kümelerinden bağımsızdır. Değerlendirme kümesi, resmî
değerlendirmenin saydığı yüzlerdir (Hard listesi = yüksekliği ≈10 px ve üzeri, geçersiz işaretli olmayan bütün yüzler;
Easy ⊂ Medium ⊂ Hard). Zorluk etiketi gruplamada kullanılmaz.

  Birincil şema (COCO, kutu alanı w·h):  küçük < 32², orta 32²–96², büyük ≥ 96²
  Duyarlılık şeması (WIDER FACE makalesi, kutu yüksekliği):  küçük < 50, orta 50–300, büyük ≥ 300 px

Bir grubun değerlendirmesi (COCO cocoeval.evaluateImg ile aynı kural): grup dışındaki GT yüzler yok sayılır (onlara
eşleşen tespitler hesaba katılmaz); hiçbir yüze eşleşmeyen bir tespit, kendi kutusunun ölçüsü grup dışındaysa yok
sayılır. Eşleştirme, IoU ≥ 0.5 ve AP hesabı resmî WIDER FACE protokolüyle aynıdır (widerface_eval.evaluate_subset).
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import widerface_data as wd
from widerface_compare import ci, contributions, prf, voc_ap_batch
from widerface_detect import EVAL_SCORE_THRESHOLD, RESULTS_DIR, read_prediction
from widerface_eval import (GRID, TEXT, TEXT_2, evaluate_subset, load_ground_truth, load_predictions, overlap_matrix,
                            style_axes, voc_ap)

RUN = "scrfd10g_640_val"
IMAGE_INFO = RESULTS_DIR / "exp1_resolution" / "A_640_s100" / "image_info.csv"   # baseline ile bayt bayt aynı koşul
OUT = RESULTS_DIR / "exp2_face_size"
OP = 0.5
SEED = 2026
INF = math.inf
GROUPS = ("küçük", "orta", "büyük")
SCHEMES = {
    "coco_area": {
        "title": "COCO — kutu alanı (w·h)", "measure": "area",
        "source": "COCO değerlendirme kodu (cocoapi, PythonAPI/pycocotools/cocoeval.py, Params.setDetParams): "
                  "areaRng = [[0², 32²], [32², 96²], [96², 1e5²]], areaRngLbl = ['all', 'small', 'medium', 'large']",
        "groups": [("küçük", 0, 32 ** 2, "alan < 32² = 1024 px² (√alan < 32)"),
                   ("orta", 32 ** 2, 96 ** 2, "32² ≤ alan < 96² (32 ≤ √alan < 96)"),
                   ("büyük", 96 ** 2, INF, "alan ≥ 96² = 9216 px² (√alan ≥ 96)")]},
    "wider_height": {
        "title": "WIDER FACE makalesi — kutu yüksekliği", "measure": "height",
        "source": "Yang ve ark., WIDER FACE: A Face Detection Benchmark (CVPR 2016), Bölüm 3.3: \"small (between "
                  "10-50 pixels), medium (between 50-300 pixels), large (over 300 pixels)\", görüntüdeki yüksekliğe göre",
        "groups": [("küçük", 0, 50, "yükseklik < 50 px (makalede 10–50; değerlendirme kümesi zaten ≈10 px'ten başlar)"),
                   ("orta", 50, 300, "50 ≤ yükseklik < 300 px"),
                   ("büyük", 300, INF, "yükseklik ≥ 300 px")]},
}
PRIMARY = "coco_area"
GROUP_COLORS = {"küçük": "#2a78d6", "orta": "#eb6834", "büyük": "#1baf7a"}
FINE_BINS = (0, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, INF)     # √alan
MIN_BIN = 50
ATTRS = ("blur", "occlusion", "pose", "illumination")   # widerface_eval.load_ground_truth'un okuduğu öznitelikler
MISS_CATEGORIES = {
    "esik_alti": "doğru kutu (IoU ≥ 0.5) var, skor < 0.5",
    "komsu_yuze_atandi": "IoU ≥ 0.5 kutu var ama resmî eşleştirmede komşu bir yüze atandı",
    "nms": "NMS öncesinde IoU ≥ 0.5 aday vardı, NMS eledi",
    "konum": "en iyi aday 0.1 ≤ IoU < 0.5 (konum/ölçek hatası)",
    "tespit_yok": "skoru ≥ 0.02 ve IoU ≥ 0.1 hiçbir aday yok",
}
SMALL_BINS = (0, 12, 16, 20, 24, 32)          # küçük grubun içinde √alan


# --------------------------------------------------------------------------
# Ölçüler
# --------------------------------------------------------------------------

def measure_of(xywh, measure):
    xywh = np.asarray(xywh, float).reshape(-1, 4)
    return xywh[:, 2] * xywh[:, 3] if measure == "area" else xywh[:, 3]


def group_eval(images, preds, smin, smax, measure, lo, hi):
    """Bir boyut grubunun resmî kurallarla değerlendirmesi + bootstrap için görüntü katkıları."""
    lo = -INF if lo == 0 else lo     # en küçük grup negatif ölçülü hatalı kutuyu da kapsar (resmî listede sayılır)
    selected = []
    for im in images:
        hard = im["valid"]["hard"]
        m = measure_of(im["boxes"], measure)[hard] if len(hard) else np.zeros(0)
        selected.append(hard[(m >= lo) & (m < hi)] if len(hard) else hard)
    by_id = {id(im): s for im, s in zip(images, selected)}
    valid_fn = lambda im: by_id[id(im)]
    outside = lambda pred: (measure_of(pred[:, :4], measure) < lo) | (measure_of(pred[:, :4], measure) >= hi)
    result = evaluate_subset(images, preds, "hard", smin, smax, valid_fn, outside)
    C, tp, prop = contributions(result, smin, smax, OP)
    faces = np.array([len(valid_fn(im)) for im in images], np.float32)
    total = C.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ap_check = voc_ap(total[:, 1] / faces.sum(), total[:, 1] / total[:, 0])
    if abs(ap_check - result["ap"]) > 1e-7:
        raise SystemExit(f"Katkılar AP'yi vermiyor ({ap_check} / {result['ap']})")
    valid_idx = [valid_fn(im) for im in images]
    return result, C, tp, prop, faces, valid_idx


def point_metrics(result, tp, prop, faces, valid_idx):
    p, r, f = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([faces.sum()]))
    found_any = sum(int((info["found_by"][v] >= 0).sum()) for info, v in zip(result["per_image"], valid_idx)
                    if info is not None and len(v))
    return {"faces": int(faces.sum()), "ap": result["ap"], "precision": float(p[0]), "recall": float(r[0]),
            "f1": float(f[0]), "tp": int(tp.sum()), "fp": int(prop.sum() - tp.sum()), "fn": int(faces.sum() - tp.sum()),
            "recall_any": found_any / faces.sum() if faces.sum() else float("nan")}


def bootstrap(C, tp, prop, faces, W):
    num = W @ C[:, :, 1]
    den = W @ C[:, :, 0]
    fb = W @ faces
    with np.errstate(divide="ignore", invalid="ignore"):
        ap = voc_ap_batch(num / fb[:, None], num / den)
    p, r, f = prf(W @ tp, W @ prop, fb)
    return {"ap": ap, "precision": p, "recall": r, "f1": f}


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def cmd_run(args):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    preds = load_predictions(RUN, images)
    scores = np.concatenate([p[:, 4] for p in preds if len(p)])
    smin, smax = float(scores.min()), float(scores.max())
    rng = np.random.default_rng(args.seed)
    n = len(images)
    W = rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    print(f"{n} görüntü, {len(scores)} tespit; bootstrap B={args.bootstrap}, tohum={args.seed}")

    # Resmî Hard değerlendirmesi: yüz başına eşleşme (eşleşme grup tanımından bağımsızdır)
    official = evaluate_subset(images, preds, "hard", smin, smax)
    results, boots, curves = {}, {}, {}
    for scheme, spec in SCHEMES.items():
        for name, lo, hi, _ in spec["groups"]:
            res, C, tp, prop, faces, vidx = group_eval(images, preds, smin, smax, spec["measure"], lo, hi)
            results[(scheme, name)] = point_metrics(res, tp, prop, faces, vidx)
            boots[(scheme, name)] = bootstrap(C, tp, prop, faces, W)
            curves[(scheme, name)] = (res["recall"], res["precision"])   # 0/0 (tespit yok) NaN kalır, çizilmez
            m = results[(scheme, name)]
            print(f"  {scheme:12s} {name:6s} yüz {m['faces']:6d}  AP {100 * m['ap']:6.2f}  P {100 * m['precision']:5.1f}  "
                  f"R {100 * m['recall']:5.1f}  F1 {100 * m['f1']:5.1f}  R(tüm) {100 * m['recall_any']:5.1f}")

    # İnce √alan aralıkları (nokta tahmini)
    fine = []
    for lo, hi in zip(FINE_BINS[:-1], FINE_BINS[1:]):
        res, C, tp, prop, faces, vidx = group_eval(images, preds, smin, smax, "area", lo ** 2, hi ** 2)
        if faces.sum() >= MIN_BIN:
            m = point_metrics(res, tp, prop, faces, vidx)
            fine.append({"sqrt_area_lo": lo, "sqrt_area_hi": hi if hi < INF else None, **m})

    # Yüz başına tablo
    info = read_image_info()
    face_rows = face_table(images, official, info)
    write_csv(OUT / "face_sizes.csv", face_rows)
    crosstab = emh_crosstab(face_rows)

    rows = results_rows(results, boots)
    diffs = difference_rows(boots, results)
    write_csv(OUT / "results.csv", rows)
    write_csv(OUT / "differences.csv", diffs)
    write_csv(OUT / "fine_bins.csv", fine)
    write_csv(OUT / "emh_crosstab.csv", crosstab)
    np.savez_compressed(OUT / "bootstrap_samples.npz",
                        **{f"{s}__{g}__{k}": v for (s, g), b in boots.items() for k, v in b.items()})
    params = {"created": datetime.now().isoformat(timespec="seconds"), "predictions": RUN,
              "command": "python scripts/widerface_size_groups.py run", "images": n, "detections": int(len(scores)),
              "score_minmax_for_pr": [smin, smax], "operating_threshold": OP, "iou_threshold": 0.5,
              "evaluation_set": "resmî Hard listesi (değerlendirilebilir yüzler; zorluk etiketi gruplamada kullanılmadı)",
              "schemes": {k: {"title": v["title"], "measure": v["measure"], "source": v["source"],
                              "groups": [{"name": g, "lo": lo, "hi": None if hi == INF else hi, "definition": d}
                                         for g, lo, hi, d in v["groups"]]} for k, v in SCHEMES.items()},
              "group_rule": "grup dışı GT yok sayılır; eşleşmeyen tespit kendi ölçüsü grup dışındaysa yok sayılır (COCO)",
              "intervals": "half-open [alt, üst)", "bootstrap": {"B": args.bootstrap, "seed": args.seed,
                                                               "unit": "görüntü", "paired": True},
              "fine_bins_sqrt_area": [b if b < INF else None for b in FINE_BINS], "min_bin_faces": MIN_BIN}
    (OUT / "params.json").write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_groups(rows)
    plot_pr(curves, results)
    plot_fine(fine)
    report(rows, diffs, fine, crosstab, face_rows, params)
    print(f"Bitti ({time.time() - t0:.0f} s): {OUT}")


def read_image_info():
    with open(IMAGE_INFO, newline="", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def face_table(images, official, info):
    rows = []
    for im, res in zip(images, official["per_image"]):
        meta = info.get(im["file"])
        if meta is None:
            raise SystemExit(f"image_info.csv'de yok: {im['file']}")
        W, H = int(meta["orig_w"]), int(meta["orig_h"])
        net_scale = 640 / max(W, H)
        hard = set(im["valid"]["hard"].tolist())
        easy, medium = set(im["valid"]["easy"].tolist()), set(im["valid"]["medium"].tolist())
        for g, (x, y, w, h) in enumerate(im["boxes"]):
            area = w * h
            found_by = res["found_by"][g] if res is not None else -1
            score = float(res["scores"][found_by]) if found_by >= 0 else None
            row = {"image": im["file"], "gt_index": g, "img_w": W, "img_h": H, "x": x, "y": y, "w": w, "h": h,
                   "area": area, "sqrt_area": math.sqrt(area) if area > 0 else 0.0, "max_side": max(w, h),
                   "in_eval_set": g in hard, "easy": g in easy, "medium": g in medium, "hard": g in hard,
                   "group_coco": group_name("coco_area", area), "group_wider_height": group_name("wider_height", h),
                   "found_any": found_by >= 0, "found_op": score is not None and score >= OP,
                   "matched_score": score, "faces_in_image": len(im["boxes"]), "net_scale": net_scale,
                   "net_sqrt_area": (math.sqrt(area) if area > 0 else 0.0) * net_scale}
            for a in ATTRS:
                row[a] = wd.ATTRIBUTE_VALUES[a].get(int(im["attrs"][a][g]), str(im["attrs"][a][g]))
            rows.append(row)
    return rows


def group_name(scheme, value):
    for name, lo, hi, _ in SCHEMES[scheme]["groups"]:
        if lo <= value < hi:
            return name
    return "küçük" if value < 0 else None    # negatif alanlı hatalı kutular (resmî listede 1 tane) küçük sayılır


def emh_crosstab(face_rows):
    out = []
    for scheme, key in (("coco_area", "group_coco"), ("wider_height", "group_wider_height")):
        for g in GROUPS:
            sel = [r for r in face_rows if r["in_eval_set"] and r[key] == g]
            out.append({"scheme": scheme, "group": g, "faces": len(sel),
                        "in_easy": sum(r["easy"] for r in sel), "in_medium": sum(r["medium"] for r in sel),
                        "in_hard": sum(r["hard"] for r in sel),
                        "only_hard": sum(r["hard"] and not r["medium"] for r in sel)})
    return out


def results_rows(results, boots):
    rows = []
    for (scheme, g), m in results.items():
        b = boots[(scheme, g)]
        row = {"scheme": scheme, "group": g,
               "definition": next(d for n, _, _, d in SCHEMES[scheme]["groups"] if n == g), **m}
        for k in ("ap", "precision", "recall", "f1"):
            row[f"{k}_lo"], row[f"{k}_hi"] = ci(b[k])
        rows.append(row)
    return rows


def difference_rows(boots, results):
    rows = []
    for scheme in SCHEMES:
        for a, b in (("küçük", "orta"), ("küçük", "büyük"), ("orta", "büyük")):
            row = {"scheme": scheme, "comparison": f"{a} − {b}"}
            for k in ("ap", "precision", "recall", "f1"):
                d = boots[(scheme, a)][k] - boots[(scheme, b)][k]
                lo, hi = ci(d)
                row[k] = results[(scheme, a)][k] - results[(scheme, b)][k]     # nokta tahmini
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                row[f"{k}_significant"] = bool(lo > 0 or hi < 0)
            rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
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


def plot_groups(rows):
    _, plt = _plt()
    metrics = (("ap", "AP"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, scheme in zip(axes, SCHEMES):
        width = 0.26
        for j, g in enumerate(GROUPS):
            r = next(x for x in rows if x["scheme"] == scheme and x["group"] == g)
            x = np.arange(len(metrics)) + (j - 1) * width
            y = [100 * r[k] for k, _ in metrics]
            lo = [100 * r[f"{k}_lo"] for k, _ in metrics]
            hi = [100 * r[f"{k}_hi"] for k, _ in metrics]
            ax.bar(x, y, width - 0.03, color=GROUP_COLORS[g],
                   label=f"{g} (n={r['faces']:,})".replace(",", ".") if scheme == PRIMARY else None,
                   edgecolor="white", linewidth=0)
            ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="none", ecolor=TEXT, elinewidth=1,
                        capsize=2.5)
            for xi, yi, hii in zip(x, y, hi):
                ax.text(xi, hii + 1.2, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(range(len(metrics)), [m for _, m in metrics])
        ax.set_ylim(0, 108)
        counts = " · ".join(f"{g} n={next(x['faces'] for x in rows if x['scheme'] == scheme and x['group'] == g):,}"
                            .replace(",", ".") for g in GROUPS)
        ax.set_title(SCHEMES[scheme]["title"] + (" (birincil)" if scheme == PRIMARY else " (duyarlılık)") +
                     f"\n{counts}", color=TEXT, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel("% (P/R/F1: skor ≥ 0.5; hata çubukları: %95 bootstrap)", color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLORS[g]) for g in GROUPS]
    fig.legend(handles, GROUPS, loc="upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "size_groups_metrics.png", dpi=130)
    plt.close(fig)


def plot_pr(curves, results):
    _, plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, scheme in zip(axes, SCHEMES):
        for g in GROUPS:
            rec, prec = curves[(scheme, g)]
            m = results[(scheme, g)]
            ax.plot(rec, prec, color=GROUP_COLORS[g], linewidth=2, label=f"{g}: AP {100 * m['ap']:.1f}")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall", color=TEXT)
        ax.set_title(SCHEMES[scheme]["title"], color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        style_axes(ax)
    axes[0].set_ylabel("Precision", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "pr_curves_by_size.png", dpi=130)
    plt.close(fig)


def plot_fine(fine):
    matplotlib, plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = [math.sqrt(r["sqrt_area_lo"] * (r["sqrt_area_hi"] or 512)) if r["sqrt_area_lo"] else (r["sqrt_area_hi"] * 0.8)
         for r in fine]
    for key, label, color, style in (("recall", "Recall @ skor ≥ 0.5", "#2a78d6", "-"),
                                      ("ap", "AP (grup kuralıyla)", "#eb6834", "-"),
                                      ("recall_any", "Recall, bütün tespitler (skor ≥ 0.02)", "#2a78d6", "--")):
        ax.plot(x, [100 * r[key] for r in fine], marker="o", color=color, linestyle=style, linewidth=2,
                markersize=5, label=label)
    for t, name in ((32, "32 (küçük | orta)"), (96, "96 (orta | büyük)")):
        ax.axvline(t, color=TEXT_2, linewidth=1, linestyle=":")
        ax.text(t * 1.03, 48, name, fontsize=8, color=TEXT_2)
    ax.set_xscale("log")
    ticks = [10, 16, 24, 32, 48, 64, 96, 128, 256]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0, 103)
    ax.set_xlabel("√(kutu alanı), orijinal piksel (log)", color=TEXT)
    ax.set_ylabel("%", color=TEXT)
    ax.set_title("İnce boyut aralıklarında performans (COCO sınırları noktalı)", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "metrics_vs_sqrt_area.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def pct(v, d=1):
    return f"{100 * v:.{d}f}"


def report(rows, diffs, fine, crosstab, face_rows, params):
    L = []
    w = L.append
    w("# Deney 2 — Yüz boyutunun SCRFD tespit başarısına etkisi")
    w("")
    w(f"Otomatik üretildi: {params['created']} · `{params['command']}` · yorum: [yorum.md](yorum.md)")
    w("")
    w("## Tasarım")
    w("")
    w("| | |")
    w("|---|---|")
    w(f"| Veri | WIDER FACE val, {params['images']} görüntü |")
    w(f"| Tahminler | `{RUN}` (SCRFD-10GF, 640 girdi, NMS 0.4, skor ≥ 0.02 kaydedildi; {params['detections']} tespit) — yeni çalıştırma yok |")
    w("| Değerlendirme kümesi | Resmî değerlendirmenin saydığı yüzler: Hard listesi (31 958 yüz). Liste, yüksekliği ≈10 px ve üzeri olan, geçersiz işaretli olmayan bütün yüzleri içerir (Easy ⊂ Medium ⊂ Hard). Dışarıda kalan 7 750 yüzün hepsi ≤ 10 px'tir; bunlar resmî protokoldeki gibi yok sayılır. **Zorluk etiketi gruplamada kullanılmadı.** |")
    w("| Ölçüler | GT kutusu `[x, y, w, h]` (orijinal piksel): genişlik w, yükseklik h, alan w·h, √alan |")
    w("| Grup kuralı | COCO `cocoeval.evaluateImg`: grup dışındaki GT yüzler yok sayılır; eşleşmeyen bir tespit kendi kutusunun ölçüsü grup dışındaysa yok sayılır. Aralıklar yarı açık [alt, üst). |")
    w("| Eşleştirme ve AP | Resmî WIDER FACE: IoU ≥ 0.5 (+1 piksel kuralı), 1000 eşik, skorlar bütün tespitler üzerinden min–max normalize, VOC AP |")
    w(f"| P / R / F1 | Ham skor ≥ {OP} (yoklama sistemindeki eşik); aynı eşleştirme ve grup kuralıyla |")
    w(f"| Belirsizlik | Görüntüler üzerinde eşleştirilmiş bootstrap, B = {params['bootstrap']['B']}, tohum {params['bootstrap']['seed']}; köşeli parantez = %95 aralık |")
    w("")
    w("### Boyut grubu tanımları")
    w("")
    w("| Şema | Grup | Tanım | Kaynak |")
    w("|---|---|---|---|")
    for k, spec in SCHEMES.items():
        for g, _, _, d in spec["groups"]:
            w(f"| {spec['title']}{' — **birincil**' if k == PRIMARY else ''} | {g} | {d} | "
              f"{'COCO cocoeval.py `areaRng`' if k == 'coco_area' else 'WIDER FACE makalesi, Bölüm 3.3'} |")
    w("")
    w("Birincil şema COCO'dur: alan tabanlıdır ve nesne tespitinde en yaygın küçük/orta/büyük tanımıdır. COCO'da GT alanı "
      "segmentasyon maskesinden gelir; WIDER FACE'te yalnızca kutu olduğu için kutu alanı kullanıldı (COCO'da tespitlerin "
      "alanı da kutudan, `w·h`, hesaplanır). Duyarlılık şeması WIDER FACE'in kendi makalesindeki yükseklik tabanlı tanımdır; "
      "bu şemada büyük grupta yalnızca birkaç yüz yüz vardır.")
    w("")
    w("**Easy/Medium/Hard ile ilişkisi.** Zorluk alt kümeleri EdgeBox tespit oranına göre tanımlanmıştır (makale, Bölüm 3.3); "
      "boyut grupları değildir. Aşağıdaki tablo, aynı boyut grubunun farklı zorluk listelerine dağıldığını gösterir:")
    w("")
    w("| Şema | Grup | Yüz | Easy listesinde | Medium listesinde | Yalnızca Hard'da |")
    w("|---|---|---|---|---|---|")
    for r in crosstab:
        w(f"| {r['scheme']} | {r['group']} | {r['faces']} | {r['in_easy']} (%{100 * r['in_easy'] / max(r['faces'], 1):.0f}) | "
          f"{r['in_medium']} (%{100 * r['in_medium'] / max(r['faces'], 1):.0f}) | {r['only_hard']} |")
    w("")
    w("## Sonuçlar: boyut gruplarına göre performans")
    w("")
    for scheme, spec in SCHEMES.items():
        w(f"### {spec['title']}{' (birincil)' if scheme == PRIMARY else ' (duyarlılık)'}")
        w("")
        w("| Grup | Yüz | AP | Precision @0.5 | Recall @0.5 | F1 @0.5 | TP / FP / FN | Recall (bütün tespitler) |")
        w("|---|---|---|---|---|---|---|---|")
        for r in [x for x in rows if x["scheme"] == scheme]:
            w(f"| {r['group']} | {r['faces']} | **{pct(r['ap'], 2)}** [{pct(r['ap_lo'], 2)}, {pct(r['ap_hi'], 2)}] | "
              f"{pct(r['precision'])} [{pct(r['precision_lo'])}, {pct(r['precision_hi'])}] | "
              f"{pct(r['recall'])} [{pct(r['recall_lo'])}, {pct(r['recall_hi'])}] | "
              f"{pct(r['f1'])} [{pct(r['f1_lo'])}, {pct(r['f1_hi'])}] | {r['tp']} / {r['fp']} / {r['fn']} | "
              f"{pct(r['recall_any'])} |")
        w("")
    w("![Gruplara göre metrikler](size_groups_metrics.png)")
    w("")
    w("![PR eğrileri](pr_curves_by_size.png)")
    w("")
    w("### Gruplar arası farklar (puan, eşleştirilmiş bootstrap, %95 aralık; * = aralık 0'ı içermiyor)")
    w("")
    w("| Şema | Karşılaştırma | Δ AP | Δ Precision | Δ Recall | Δ F1 |")
    w("|---|---|---|---|---|---|")
    for d in diffs:
        cells = [f"{100 * d[k]:+.2f} [{100 * d[k + '_lo']:+.2f}, {100 * d[k + '_hi']:+.2f}]{' *' if d[k + '_significant'] else ''}"
                 for k in ("ap", "precision", "recall", "f1")]
        w(f"| {d['scheme']} | {d['comparison']} | " + " | ".join(cells) + " |")
    w("")
    w("### İnce boyut aralıkları (√alan, COCO kuralıyla; nokta tahmini)")
    w("")
    w("| √alan (px) | Yüz | AP | Precision @0.5 | Recall @0.5 | F1 @0.5 | Recall (bütün tespitler) |")
    w("|---|---|---|---|---|---|---|")
    for r in fine:
        hi = r["sqrt_area_hi"]
        w(f"| {r['sqrt_area_lo']}–{hi if hi else '∞'} | {r['faces']} | {pct(r['ap'], 2)} | {pct(r['precision'])} | "
          f"{pct(r['recall'])} | {pct(r['f1'])} | {pct(r['recall_any'])} |")
    w("")
    w("![İnce aralıklar](metrics_vs_sqrt_area.png)")
    w("")
    w("### Ağ girdisindeki boyut")
    w("")
    ev = [r for r in face_rows if r["in_eval_set"]]
    for g in GROUPS:
        s = [r["net_sqrt_area"] for r in ev if r["group_coco"] == g]
        o = [r["sqrt_area"] for r in ev if r["group_coco"] == g]
        w(f"- COCO {g}: orijinalde √alan medyanı {np.median(o):.1f} px → 640 girdide {np.median(s):.1f} px "
          f"(görüntü başına ölçek 640 / uzun kenar; WIDER görüntülerinde çoğunlukla 0.625).")
    w("")
    miss_section(w)
    w("## Dosyalar")
    w("")
    w("| Dosya | İçerik |")
    w("|---|---|")
    w("| `params.json` | tanımlar, kaynaklar, eşikler, bootstrap |")
    w("| `results.csv` | grup başına AP, P, R, F1, TP/FP/FN ve %95 aralıkları |")
    w("| `differences.csv` | gruplar arası eşleştirilmiş farklar |")
    w("| `fine_bins.csv` | ince √alan aralıkları |")
    w("| `face_sizes.csv` | her GT yüz: w, h, alan, √alan, iki şemadaki grubu, E/M/H üyeliği, bulundu mu, öznitelikler, ağdaki boyut |")
    w("| `emh_crosstab.csv` | boyut grubu × zorluk listesi |")
    w("| `small_misses.csv`, `small_misses_summary.json` | küçük yüzlerde kaçırma nedenleri (`misses` komutu) |")
    w("| `examples/` | GT ve tahmin örnek görselleri (`examples` komutu) |")
    w("| `bootstrap_samples.npz` | bootstrap örnekleri |")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def miss_section(w):
    path = OUT / "small_misses_summary.json"
    if not path.exists():
        w("## Küçük yüzlerde kaçırılan tespitler")
        w("")
        w("Henüz çalıştırılmadı: `python scripts/widerface_size_groups.py misses`.")
        w("")
        return
    s = json.loads(path.read_text(encoding="utf-8"))
    w("## Küçük yüzlerde kaçırılan tespitler (COCO küçük, skor ≥ 0.5)")
    w("")
    w(f"Kaçırılan küçük yüz: **{s['missed']}** / {s['small_faces']} (%{100 * s['missed'] / s['small_faces']:.1f}). "
      f"Model ham çapalarla yeniden çalıştırıldı (640 girdi, `widerface_audit_native.upstream_forward`); NMS sonrası "
      f"tespitler kayıtlı tahminlerle {s['reproduced']} görüntüde aynı. Her yüz ilk uyan nedene atandı:")
    w("")
    w("| Neden | Yüz | Pay |")
    w("|---|---|---|")
    for k, text in MISS_CATEGORIES.items():
        c = s["categories"][k]
        w(f"| {text} | {c} | %{100 * c / s['missed']:.1f} |")
    w("")
    w("**√alana göre (küçük grubun içinde):**")
    w("")
    w("| √alan (px) | Küçük yüz | Recall @0.5 | Kaçırılan | " + " | ".join(MISS_CATEGORIES) + " |")
    w("|---|---|---|---|" + "---|" * len(MISS_CATEGORIES))
    for r in s["by_sqrt_area"]:
        w(f"| {r['bin']} | {r['faces']} | {pct(r['recall_op'])} | {r['missed']} | " +
          " | ".join(f"%{100 * r[k] / max(r['missed'], 1):.0f}" for k in MISS_CATEGORIES) + " |")
    w("")
    w("**Özniteliklere göre küçük yüz recall'u (skor ≥ 0.5).** Tek değişkenli kırılımlardır; bulanıklık, örtme ve boyut "
      "birbirine karışır (ör. bulanık küçük yüzler ortalamada daha küçüktür). Son sütun: o değerdeki yüzlerin √alan medyanı.")
    w("")
    w("| Öznitelik | Değer | Küçük yüz | Recall @0.5 | Kaçırılanlar içindeki payı | √alan medyanı |")
    w("|---|---|---|---|---|---|")
    for r in s["by_attribute"]:
        w(f"| {r['attribute']} | {r['value']} | {r['faces']} | {pct(r['recall_op'])} | %{100 * r['share_of_missed']:.1f} | "
          f"{r['median_sqrt_area']:.1f} |")
    w("")
    w("**Aynı boyutta bulanıklığın etkisi** (√alan aralığı sabit tutularak, recall @0.5):")
    w("")
    w("| √alan (px) | " + " | ".join(s["blur_levels"]) + " |")
    w("|---|" + "---|" * len(s["blur_levels"]))
    for r in s["blur_by_size"]:
        w(f"| {r['bin']} | " + " | ".join(f"{pct(r[b])} (n={r[b + '_n']})" if r[b] is not None else "–"
                                          for b in s["blur_levels"]) + " |")
    w("")
    w("![Küçük yüz kaçırmaları](small_misses.png)")
    w("")


# --------------------------------------------------------------------------
# misses
# --------------------------------------------------------------------------

def cmd_misses(args):
    import face_models as fm
    from widerface_audit_native import arm_candidates, nms_post, xyxy_to_xywh
    ort.set_default_logger_severity(3)
    rows = list(csv.DictReader(open(OUT / "face_sizes.csv", encoding="utf-8")))
    images = load_ground_truth()
    by_file = {im["file"]: im for im in images}
    small = [r for r in rows if r["in_eval_set"] == "True" and r["group_coco"] == "küçük"]
    missed = [r for r in small if r["found_op"] != "True"]
    targets = {}
    for r in missed:
        targets.setdefault(r["image"], []).append(r)
    print(f"Küçük yüz {len(small)}, kaçırılan {len(missed)} ({len(targets)} görüntü)")
    session = fm.SCRFD(input_size=640).session
    saved_dir = RESULTS_DIR / RUN / "predictions"
    out_rows, reproduced = [], 0
    t0 = time.time()
    for k, (file, faces) in enumerate(targets.items()):
        im = by_file[file]
        img = cv2.imread(str(wd.image_dir("val") / file))
        cand, _, scale, _ = arm_candidates(session, img, "A")
        post = nms_post(cand)
        sv = read_prediction(saved_dir / f"{im['event']}/{im['name']}.txt")
        mine = np.column_stack([xyxy_to_xywh(post[:, :4]), post[:, 4]]) if len(post) else np.zeros((0, 5))
        reproduced += sv.shape == mine.shape and np.allclose(np.sort(sv, axis=0), np.sort(mine, axis=0), atol=0.006)
        o_all = overlap_matrix(xyxy_to_xywh(post[:, :4]), im["boxes"]) if len(post) else np.zeros((0, len(im["boxes"])))
        best_gt = o_all.argmax(axis=1) if len(post) else np.zeros(0, int)
        pre = cand[cand[:, 4] >= EVAL_SCORE_THRESHOLD]
        for r in faces:
            g = int(r["gt_index"])
            box = im["boxes"][g]
            out = dict(r)
            if r["found_any"] == "True":
                cat = "esik_alti"
            else:
                o = o_all[:, g] if len(post) else np.zeros(0)
                if len(post) and (o >= 0.5).any() and (best_gt[o >= 0.5] != g).all():
                    cat = "komsu_yuze_atandi"
                    out["neighbor_score"] = float(post[o >= 0.5, 4].max())
                else:
                    op_ = overlap_matrix(xyxy_to_xywh(pre[:, :4]), box[None])[:, 0] if len(pre) else np.zeros(0)
                    if len(pre) and (op_ >= 0.5).any():
                        cat = "nms"
                    elif len(pre) and (op_ >= 0.1).any():
                        cat = "konum"
                        j = int(np.argmax(np.where(op_ >= 0.1, pre[:, 4], -1)))
                        out["near_iou"] = float(op_[j])
                        out["near_size_ratio"] = float(math.sqrt(max((pre[j, 2] - pre[j, 0]) * (pre[j, 3] - pre[j, 1]), 0))
                                                       / max(float(r["sqrt_area"]), 1e-6))
                    else:
                        cat = "tespit_yok"
            out["miss_category"] = cat
            o_any = overlap_matrix(xyxy_to_xywh(cand[:, :4]), box[None])[:, 0]
            j = int(o_any.argmax())
            out["best_iou_any"], out["best_iou_any_score"], out["best_iou_any_stride"] = \
                float(o_any[j]), float(cand[j, 4]), int(cand[j, 5])
            inside = ((cand[:, 6] >= box[0]) & (cand[:, 6] <= box[0] + box[2]) &
                      (cand[:, 7] >= box[1]) & (cand[:, 7] <= box[1] + box[3]) & (cand[:, 5] == 8))
            out["max_score_stride8_inside"] = float(cand[inside, 4].max()) if inside.any() else None
            out_rows.append(out)
        if (k + 1) % 200 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(targets)} görüntü ({el:.0f} s, kalan ≈ {el / (k + 1) * (len(targets) - k - 1) / 60:.1f} dk)",
                  flush=True)
    write_csv(OUT / "small_misses.csv", out_rows)
    summary = miss_summary(small, out_rows, reproduced, len(targets))
    (OUT / "small_misses_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["categories"], ensure_ascii=False))
    plot_misses(summary)
    print("Raporu güncellemek için: python scripts/widerface_size_groups.py run")


def miss_summary(small, missed_rows, reproduced, n_images):
    cats = {k: sum(r["miss_category"] == k for r in missed_rows) for k in MISS_CATEGORIES}
    sq = lambda r: float(r["sqrt_area"])
    by_size = []
    for lo, hi in zip(SMALL_BINS[:-1], SMALL_BINS[1:]):
        s = [r for r in small if lo <= sq(r) < hi]
        m = [r for r in missed_rows if lo <= sq(r) < hi]
        by_size.append({"bin": f"{lo}–{hi}", "faces": len(s), "missed": len(m),
                        "recall_op": 1 - len(m) / len(s) if s else float("nan"),
                        **{k: sum(r["miss_category"] == k for r in m) for k in MISS_CATEGORIES}})
    by_attr = []
    for a in ATTRS:
        for v in wd.ATTRIBUTE_VALUES[a].values():
            s = [r for r in small if r[a] == v]
            if not s:
                continue
            m = [r for r in missed_rows if r[a] == v]
            by_attr.append({"attribute": a, "value": v, "faces": len(s), "recall_op": 1 - len(m) / len(s),
                            "share_of_missed": len(m) / len(missed_rows), "median_sqrt_area": float(np.median([sq(r) for r in s]))})
    levels = list(wd.ATTRIBUTE_VALUES["blur"].values())
    missed_keys = {(r["image"], r["gt_index"]) for r in missed_rows}
    blur_by_size = []
    for lo, hi in zip(SMALL_BINS[:-1], SMALL_BINS[1:]):
        row = {"bin": f"{lo}–{hi}"}
        for b in levels:
            s = [r for r in small if lo <= sq(r) < hi and r["blur"] == b]
            row[b] = (1 - sum((r["image"], r["gt_index"]) in missed_keys for r in s) / len(s)) if len(s) >= 30 else None
            row[b + "_n"] = len(s)
        blur_by_size.append(row)
    return {"small_faces": len(small), "missed": len(missed_rows), "images": n_images,
            "reproduced": f"{reproduced}/{n_images}", "categories": cats, "by_sqrt_area": by_size,
            "by_attribute": by_attr, "blur_levels": levels, "blur_by_size": blur_by_size,
            "best_iou_any_median_tespit_yok": float(np.median([r["best_iou_any"] for r in missed_rows
                                                               if r["miss_category"] == "tespit_yok"] or [float("nan")]))}


def plot_misses(s):
    _, plt = _plt()
    colors = {"esik_alti": "#2a78d6", "komsu_yuze_atandi": "#eda100", "nms": "#9b59b6", "konum": "#eb6834",
              "tespit_yok": "#6b6b6b"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    bins = [r["bin"] for r in s["by_sqrt_area"]]
    bottom = np.zeros(len(bins))
    for k in MISS_CATEGORIES:
        v = np.array([100 * r[k] / max(r["missed"], 1) for r in s["by_sqrt_area"]])
        ax.bar(bins, v, bottom=bottom, color=colors[k], edgecolor="white", linewidth=1, label=MISS_CATEGORIES[k])
        bottom += v
    for i, r in enumerate(s["by_sqrt_area"]):
        ax.text(i, 101.5, f"recall {pct(r['recall_op'])}\nn={r['faces']}", ha="center", va="bottom", fontsize=7.5, color=TEXT_2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Kaçırılan küçük yüzlerin dağılımı (%)", color=TEXT)
    ax.set_xlabel("√(kutu alanı), px", color=TEXT)
    ax.set_title("Kaçırma nedenleri, boyuta göre", color=TEXT, fontsize=10)
    handles, legend_labels = ax.get_legend_handles_labels()
    style_axes(ax)
    ax = axes[1]
    rows = [r for r in s["by_attribute"] if r["attribute"] in ("blur", "occlusion", "pose", "illumination")]
    labels = [f"{r['attribute']}: {r['value']}" for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [100 * r["recall_op"] for r in rows], color="#2a78d6", edgecolor="white", height=0.7)
    for yi, r in zip(y, rows):
        ax.text(100 * r["recall_op"] + 1, yi, f"{pct(r['recall_op'])} (n={r['faces']}, √alan med. {r['median_sqrt_area']:.0f})",
                va="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Küçük yüz recall @ skor ≥ 0.5 (%)", color=TEXT)
    ax.set_title("Özniteliklere göre (tek değişkenli)", color=TEXT, fontsize=10)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "small_misses.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# examples
# --------------------------------------------------------------------------

def cmd_examples(args):
    import face_models as fm
    from widerface_audit_native import arm_candidates, dashed_rect, nms_post
    ort.set_default_logger_severity(3)
    rows = list(csv.DictReader(open(OUT / "face_sizes.csv", encoding="utf-8")))
    misses_path = OUT / "small_misses.csv"
    miss_cat = {}
    if misses_path.exists():
        miss_cat = {(r["image"], r["gt_index"]): r["miss_category"] for r in csv.DictReader(open(misses_path, encoding="utf-8"))}
    ev = [r for r in rows if r["in_eval_set"] == "True"]
    rnd = random.Random(args.seed)
    plan = []
    for g, n_found, n_missed in (("küçük", 3, 0), ("orta", 2, 2), ("büyük", 2, 2)):
        found = [r for r in ev if r["group_coco"] == g and r["found_op"] == "True"]
        miss = [r for r in ev if r["group_coco"] == g and r["found_op"] != "True"]
        plan += [(g, "bulundu", r) for r in rnd.sample(found, min(n_found, len(found)))]
        plan += [(g, "kacirildi", r) for r in rnd.sample(miss, min(n_missed, len(miss)))]
    for cat in MISS_CATEGORIES:
        pool = [r for r in ev if miss_cat.get((r["image"], r["gt_index"])) == cat]
        plan += [("küçük", f"kacirildi_{cat}", r) for r in rnd.sample(pool, min(2, len(pool)))]
    out = OUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    session = fm.SCRFD(input_size=640).session
    images = {im["file"]: im for im in load_ground_truth()}
    index, tiles = [], []
    for i, (g, status, r) in enumerate(plan):
        im = images[r["image"]]
        img = cv2.imread(str(wd.image_dir("val") / r["image"]))
        cand, _, _, _ = arm_candidates(session, img, "A")
        post = nms_post(cand)
        tile, meta = render_example(img, im, int(r["gt_index"]), post, cand, g, status, r, dashed_rect)
        name = f"{i + 1:02d}_{ascii_name(g)}_{status}.jpg"
        cv2.imwrite(str(out / name), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles.append(tile)
        index.append({"file": name, "image": r["image"], "gt_index": r["gt_index"], "group_coco": g, "status": status,
                      "w": r["w"], "h": r["h"], "sqrt_area": r["sqrt_area"], **meta})
    write_csv(out / "index.csv", index)
    montage(tiles, out / "overview.jpg")
    print(f"{len(index)} örnek: {out}")


def ascii_name(g):
    return {"küçük": "kucuk", "orta": "orta", "büyük": "buyuk"}[g]


def render_example(img, im, g, post, cand, group, status, row, dashed_rect, size=360):
    """Yüz çevresinden kırpılmış, büyütülmüş görünüm. Kutular büyütülmüş koordinatlarda yeniden çizilir."""
    x, y, w, h = im["boxes"][g]
    side = max(w, h, 1)
    margin = max(1.5 * side, 24)
    x0, y0 = int(max(x - margin, 0)), int(max(y - margin, 0))
    x1, y1 = int(min(x + w + margin, img.shape[1])), int(min(y + h + margin, img.shape[0]))
    crop = img[y0:y1, x0:x1]
    z = size / max(crop.shape[:2])
    view = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA)
    P = lambda a, b: (int(round((a - x0) * z)), int(round((b - y0) * z)))
    gt_c, det_c, cand_c = (122, 175, 27), (214, 120, 42), (52, 104, 235)
    for k, (gx, gy, gw, gh) in enumerate(im["boxes"]):
        if gx + gw < x0 or gx > x1 or gy + gh < y0 or gy > y1:
            continue
        cv2.rectangle(view, P(gx, gy), P(gx + gw, gy + gh), gt_c, 3 if k == g else 1)
    for d in post[post[:, 4] >= OP]:
        if d[2] < x0 or d[0] > x1 or d[3] < y0 or d[1] > y1:
            continue
        cv2.rectangle(view, P(d[0], d[1]), P(d[2], d[3]), det_c, 2)
        cv2.putText(view, f"{d[4]:.2f}", P(d[0], d[1] - 2 / z), cv2.FONT_HERSHEY_SIMPLEX, 0.45, det_c, 1, cv2.LINE_AA)
    o = overlap_matrix(np.column_stack([cand[:, 0], cand[:, 1], cand[:, 2] - cand[:, 0], cand[:, 3] - cand[:, 1]]),
                       im["boxes"][g][None])[:, 0]
    j = int(o.argmax())
    meta = {"best_candidate_iou": round(float(o[j]), 3), "best_candidate_score": round(float(cand[j, 4]), 4),
            "best_candidate_stride": int(cand[j, 5])}
    if row["found_op"] != "True":
        dashed_rect(view, [(cand[j, 0] - x0) * z, (cand[j, 1] - y0) * z, (cand[j, 2] - x0) * z, (cand[j, 3] - y0) * z],
                    cand_c, dash=8)
    header = (f"{ascii_name(group)} | {status.replace('kacirildi_', 'kacirildi: ')} | "
              f"GT {w:.0f}x{h:.0f} (sqrt alan {math.sqrt(max(w * h, 0)):.0f})")
    if row["found_op"] == "True":
        sub = f"eslesen tespit skoru {float(row['matched_score']):.3f} | blur {row['blur']} occl {row['occlusion']}"
    else:
        sub = (f"en iyi aday (kesikli) IoU {o[j]:.2f} skor {cand[j, 4]:.3f} s{int(cand[j, 5])} | "
               f"blur {row['blur']} occl {row['occlusion']}")
    view = cv2.copyMakeBorder(view, 46, 0, 0, max(0, size - view.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(view, header, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(view, sub, (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    if view.shape[0] < size + 46:
        view = cv2.copyMakeBorder(view, 0, size + 46 - view.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return view, meta


def montage(tiles, path, cols=4):
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    blank = np.full_like(tiles[0], 255)
    pad = lambda t: cv2.copyMakeBorder(t, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    grid = np.vstack([np.hstack([pad(t) for t in r + [blank] * (cols - len(r))]) for r in rows])
    legend = np.full((40, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(legend, "Yesil: GT (hedef yuz kalin) | Mavi: SCRFD tespiti, skor >= 0.5 | Turuncu kesikli: kacirilan yuzle "
                        "en iyi ortusen aday (esiksiz)", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([legend, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--bootstrap", type=int, default=1000)
    r.add_argument("--seed", type=int, default=SEED)
    r.set_defaults(fn=cmd_run)
    sub.add_parser("misses").set_defaults(fn=cmd_misses)
    e = sub.add_parser("examples")
    e.add_argument("--seed", type=int, default=SEED)
    e.set_defaults(fn=cmd_examples)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
