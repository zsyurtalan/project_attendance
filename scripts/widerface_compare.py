"""
WIDER FACE deney karşılaştırması: resmî metrikler + eşleştirilmiş bootstrap güven
aralıkları + ek analizler + rapor.

Mevcut değerlendirme kodu (widerface_eval.py) değiştirilmez; aynı fonksiyonlar içe
aktarılarak kullanılır, bu yüzden buradaki AP'ler resmî protokolle birebir aynıdır
(script bunu her koşul için doğrular).

Eşleştirilmiş bootstrap: resmî PR eğrisinde her görüntünün katkısı (tespit sayısı,
bulunan yüz sayısı) toplanabilir. Görüntüler yerine konularak yeniden örneklenir
(B kez); her örnekte AP/P/R/F1 yeniden hesaplanır. Bütün koşullar AYNI örneklerle
hesaplandığı için koşullar arası farkların aralığı da (eşleştirilmiş) elde edilir.
%95 aralık = 2.5 ve 97.5 yüzdelikleri. Fark aralığı 0'ı içermiyorsa "anlamlı" denir.

Kullanım:
    python scripts/widerface_compare.py exp1 [--bootstrap 1000] [--seed 2026]

Çıktılar (outputs/widerface/exp1_resolution/comparison/):
    report.md                     otomatik üretilen sonuç raporu (tablolar + grafikler)
    results.csv                   koşul başına metrikler ve %95 aralıklar
    differences.csv               eşleştirilmiş farklar (%100'e göre ve Kol B − Kol A)
    size_bins.csv                 orijinal yüz boyutuna göre AP (resmî değil) ve recall (+aralık)
    density_bins.csv              yüz yoğunluğuna göre AP (resmî değil)
    effective_size_recall.csv     ağ girdisindeki yüz boyutuna göre recall
    scaled_gt_sensitivity.csv     küçültülmüş GT ile değerlendirme (ek analiz)
    bootstrap_samples.npz         bootstrap örnekleri (tekrarlanabilirlik için)
    *.png                         grafikler
"""

import argparse
import csv
import json
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from widerface_detect import RESULTS_DIR
from widerface_eval import (SIZE_BINS, SUBSETS, TEXT, TEXT_2, THRESH_NUM, evaluate_subset, load_ground_truth,
                            load_predictions, style_axes, voc_ap)
from widerface_experiment import EXP1, EXP1_CONDITIONS

OPERATING_THRESHOLD = 0.5
ARM_COLORS = {"fixed640": "#2a78d6", "native": "#eb6834"}
ARM_STYLES = {"fixed640": "-", "native": "--"}
ARM_MARKERS = {"fixed640": "o", "native": "s"}
ARM_NAMES = {"fixed640": "Kol A — girdi 640 (yoklama ayarı)", "native": "Kol B — yeniden boyutlandırma yok"}
ARM_SHORT = {"fixed640": "A", "native": "B"}
LEVEL_COLORS = {1.0: "#2a78d6", 0.75: "#eb6834", 0.5: "#1baf7a", 0.25: "#eda100"}  # doğrulanmış palet
SIZE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
EFFECTIVE_BINS = [0, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 1e9]
MIN_FACES = 50  # grafikte gösterilecek en küçük bin


# --------------------------------------------------------------------------
# Görüntü başına katkılar ve bootstrap
# --------------------------------------------------------------------------

def contributions(result, score_min, score_max, threshold):
    """
    Resmî PR eğrisine her görüntünün katkısı: C[i, t] = (hesaba katılan tespit, bulunan yüz).
    Toplamları widerface_eval.evaluate_subset'in eğrisini birebir verir. Ayrıca eşikte TP ve
    hesaba katılan tespit sayısı.
    """
    thresholds = result["thresholds_norm"]
    n = len(result["per_image"])
    C = np.zeros((n, THRESH_NUM, 2), np.float32)
    tp, prop = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for i, info in enumerate(result["per_image"]):
        if info is None:
            continue
        norm = (info["scores"] - score_min) / (score_max - score_min)  # azalan sırada
        counts = np.searchsorted(-norm, -thresholds, side="right")    # norm >= eşik olan tespit sayısı
        has = counts > 0
        cum_prop = np.concatenate([[0], np.cumsum(info["proposal"])])
        C[i, has, 0] = cum_prop[counts[has]]
        C[i, has, 1] = info["pred_recall"][counts[has] - 1]
        k = int((info["scores"] >= threshold).sum())
        if k:
            tp[i] = info["pred_recall"][k - 1]
            prop[i] = info["proposal"][:k].sum()
    return C, tp, prop


def voc_ap_batch(recall, precision):
    """widerface_eval.voc_ap'ın satır satır vektörel karşılığı. recall/precision: (B, T)."""
    B = recall.shape[0]
    mrec = np.hstack([np.zeros((B, 1)), recall, np.ones((B, 1))])
    mpre = np.hstack([np.zeros((B, 1)), np.nan_to_num(precision), np.zeros((B, 1))])
    mpre = np.maximum.accumulate(mpre[:, ::-1], axis=1)[:, ::-1]
    return ((mrec[:, 1:] - mrec[:, :-1]) * mpre[:, 1:]).sum(axis=1)


def prf(tp, prop, faces):
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(prop > 0, tp / prop, 0.0)
        r = np.where(faces > 0, tp / faces, 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    return p, r, f


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Koşul değerlendirmesi
# --------------------------------------------------------------------------

def read_image_info(run_dir):
    with open(run_dir / "image_info.csv", newline="", encoding="utf-8") as f:
        return {r["image"]: {k: float(v) for k, v in r.items() if k != "image"} for r in csv.DictReader(f)}


def evaluate_condition(name, mode, scale, images, W, faces_per_image):
    run = f"{EXP1}/{name}"
    run_dir = RESULTS_DIR / run
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    official = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    info = read_image_info(run_dir)
    preds = load_predictions(run, images)
    scores = np.concatenate([p[:, 4] for p in preds if len(p)])
    smin, smax = float(scores.min()), float(scores.max())

    out = {"name": name, "mode": mode, "scale": scale, "point": {}, "boot": {}, "params": params,
           "official": official}
    hard_result = None
    for s in SUBSETS:
        r = evaluate_subset(images, preds, s, smin, smax)
        C, tp, prop = contributions(r, smin, smax, OPERATING_THRESHOLD)
        f = faces_per_image[s]
        # Doğrulama: katkıların toplamı resmî sonucu vermeli
        total = C.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ap_check = voc_ap(total[:, 1] / f.sum(), total[:, 1] / total[:, 0])
        if abs(ap_check - r["ap"]) > 1e-7 or abs(r["ap"] - official["subsets"][s]["ap"]) > 1e-5:
            raise SystemExit(f"{name}/{s}: katkılar resmî AP'yi vermiyor ({ap_check} / {r['ap']} / "
                             f"{official['subsets'][s]['ap']})")
        # Bootstrap
        Cb = W @ C.reshape(len(images), -1)
        Cb = Cb.reshape(W.shape[0], THRESH_NUM, 2)
        fb = W @ f
        with np.errstate(divide="ignore", invalid="ignore"):
            ap_b = voc_ap_batch(Cb[:, :, 1] / fb[:, None], Cb[:, :, 1] / Cb[:, :, 0])
        p_b, r_b, f1_b = prf(W @ tp, W @ prop, fb)
        p, rc, f1 = prf(tp.sum(), prop.sum(), f.sum())
        out["point"][s] = {"ap": r["ap"], "precision": float(p), "recall": float(rc), "f1": float(f1)}
        out["boot"][s] = {"ap": ap_b, "precision": p_b, "recall": r_b, "f1": f1_b}
        if s == "hard":
            hard_result = r
    out["point"]["map"] = float(np.mean([out["point"][s]["ap"] for s in SUBSETS]))
    out["boot"]["map"] = np.mean([out["boot"][s]["ap"] for s in SUBSETS], axis=0)

    # Hard yüzleri: orijinal boyut, ağdaki boyut, eşikte / herhangi bir skorla bulundu mu
    sizes, eff, found_op, found_any, img_index = [], [], [], [], []
    for i, (im, per) in enumerate(zip(images, hard_result["per_image"])):
        meta = info[im["file"]]
        for g in im["valid"]["hard"]:
            w, h = im["boxes"][g, 2], im["boxes"][g, 3]
            sizes.append(max(w, h))
            eff.append(max(w * meta["sx"], h * meta["sy"]) * meta["model_scale"])
            hit = per is not None and per["found_by"][g] >= 0
            found_any.append(hit)
            found_op.append(hit and per["scores"][per["found_by"][g]] >= OPERATING_THRESHOLD)
            img_index.append(i)
    out["faces"] = {"size": np.array(sizes), "eff": np.array(eff), "found_op": np.array(found_op),
                    "found_any": np.array(found_any), "image": np.array(img_index)}

    # Ek analiz: küçültülmüş GT ile (dönüştürülmüş görüntünün koordinatlarında) değerlendirme
    if scale != 1.0:
        scaled_images, scaled_preds = [], []
        for im, p in zip(images, preds):
            meta = info[im["file"]]
            factor = np.array([meta["sx"], meta["sy"], meta["sx"], meta["sy"]])
            scaled_images.append({**im, "boxes": im["boxes"] * factor})
            q = p.copy()
            q[:, :4] *= factor
            scaled_preds.append(q)
        out["scaled_gt"] = {s: evaluate_subset(scaled_images, scaled_preds, s, smin, smax)["ap"] for s in SUBSETS}
    else:
        out["scaled_gt"] = {s: out["point"][s]["ap"] for s in SUBSETS}

    out["timing_ms"] = params.get("timing_ms_per_image", {}).get("median")
    out["net_px"] = params.get("network_input_mean_px")
    out["mean_eff_scale"] = float(np.mean([m["sx"] * m["model_scale"] for m in info.values()]))
    print(f"  {name:<15} AP easy {out['point']['easy']['ap']:.4f} medium {out['point']['medium']['ap']:.4f} "
          f"hard {out['point']['hard']['ap']:.4f} | Hard P/R/F1 {out['point']['hard']['precision']:.3f}/"
          f"{out['point']['hard']['recall']:.3f}/{out['point']['hard']['f1']:.3f}")
    return out


def size_bin_recall(cond, W, n_images):
    """Orijinal yüz boyutuna göre recall@eşik ve %95 aralık (görüntü bootstrap'i)."""
    rows = []
    fc = cond["faces"]
    for lo, hi, label in SIZE_BINS:
        sel = (fc["size"] >= lo) & (fc["size"] < hi)
        if sel.sum() < MIN_FACES:
            continue
        n_i = np.bincount(fc["image"][sel], minlength=n_images).astype(np.float32)
        k_i = np.bincount(fc["image"][sel], weights=fc["found_op"][sel], minlength=n_images).astype(np.float32)
        boot = (W @ k_i) / np.maximum(W @ n_i, 1)
        rows.append({"bin": label, "faces": int(sel.sum()), "recall": float(k_i.sum() / n_i.sum()),
                     "lo": ci(boot)[0], "hi": ci(boot)[1], "boot": boot})
    return rows


# --------------------------------------------------------------------------
# Grafikler
# --------------------------------------------------------------------------

LEVELS = [0.25, 0.5, 0.75, 1.0]


def by_arm(conds, mode):
    return sorted((c for c in conds if c["mode"] == mode), key=lambda c: c["scale"])


def errorbar_lines(ax, conds, metric_fn, ci_fn):
    series = {}
    for mode in ("fixed640", "native"):
        cs = by_arm(conds, mode)
        x = [100 * c["scale"] for c in cs]
        y = [100 * metric_fn(c) for c in cs]
        lo = [100 * ci_fn(c)[0] for c in cs]
        hi = [100 * ci_fn(c)[1] for c in cs]
        series[mode] = (x, y, lo, hi)
        ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=ARM_COLORS[mode],
                    linestyle=ARM_STYLES[mode], marker=ARM_MARKERS[mode], markersize=6, linewidth=2,
                    capsize=3, label=ARM_NAMES[mode])
    # Etiket: her x'te yüksek olan kol aralığının üstüne, düşük olan altına (çakışma olmasın)
    a, b = series["fixed640"], series["native"]
    for i in range(len(a[0])):
        upper, lower = (a, b) if a[1][i] >= b[1][i] else (b, a)
        ax.annotate(f"{upper[1][i]:.1f}", (upper[0][i], upper[3][i]), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.annotate(f"{lower[1][i]:.1f}", (lower[0][i], lower[2][i]), xytext=(0, -4),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color=TEXT)
    ax.margins(y=0.12)
    ax.set_xticks([25, 50, 75, 100], ["%25", "%50", "%75", "%100"])
    ax.set_xlim(15, 110)
    style_axes(ax)


def plot_ap(conds, path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, s in zip(axes, list(SUBSETS) + ["map"]):
        if s == "map":
            errorbar_lines(ax, conds, lambda c: c["point"]["map"], lambda c: ci(c["boot"]["map"]))
            ax.set_title("mAP (resmî değil)", color=TEXT, fontsize=10)
        else:
            errorbar_lines(ax, conds, lambda c, s=s: c["point"][s]["ap"], lambda c, s=s: ci(c["boot"][s]["ap"]))
            ax.set_title(f"{s.capitalize()} AP (resmî)", color=TEXT, fontsize=10)
        ax.set_xlabel("Kaynak çözünürlük", color=TEXT)
    axes[0].set_ylabel("AP (%)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Deney 1 — çözünürlüğe göre AP (hata çubukları: %95 bootstrap aralığı)", y=0.99, color=TEXT)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_prf(conds, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, metric, title in zip(axes, ("precision", "recall", "f1"), ("Precision", "Recall", "F1")):
        errorbar_lines(ax, conds, lambda c, m=metric: c["point"]["hard"][m],
                       lambda c, m=metric: ci(c["boot"]["hard"][m]))
        ax.set_title(f"Hard — {title} @ skor ≥ {OPERATING_THRESHOLD}", color=TEXT, fontsize=10)
        ax.set_xlabel("Kaynak çözünürlük", color=TEXT)
    axes[0].set_ylabel("%", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def effective_rows(conds):
    rows = []
    for c in conds:
        fc = c["faces"]
        for lo, hi in zip(EFFECTIVE_BINS[:-1], EFFECTIVE_BINS[1:]):
            sel = (fc["eff"] >= lo) & (fc["eff"] < hi)
            if not sel.any():
                continue
            rows.append({"condition": c["name"], "mode": c["mode"], "scale": c["scale"],
                         "eff_lo": lo, "eff_hi": hi if hi < 1e9 else None, "faces": int(sel.sum()),
                         "eff_median": float(np.median(fc["eff"][sel])),
                         "recall_op": float(fc["found_op"][sel].mean()), "recall_any": float(fc["found_any"][sel].mean())})
    return rows


def plot_effective(conds, rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    for ax, mode in zip(axes[:2], ("fixed640", "native")):
        for c in by_arm(conds, mode):
            sel = [r for r in rows if r["condition"] == c["name"] and r["faces"] >= MIN_FACES]
            ax.plot([r["eff_median"] for r in sel], [100 * r["recall_op"] for r in sel], marker="o", markersize=4,
                    linewidth=2, color=LEVEL_COLORS[c["scale"]], label=f"%{int(100 * c['scale'])}")
        ax.set_title(ARM_NAMES[mode], color=TEXT, fontsize=10)
    # Üçüncü panel: iki kol birlikte (aynı ağ-girdisi boyutunda karşılaştırma)
    for c in conds:
        sel = [r for r in rows if r["condition"] == c["name"] and r["faces"] >= MIN_FACES]
        axes[2].plot([r["eff_median"] for r in sel], [100 * r["recall_op"] for r in sel],
                     linestyle=ARM_STYLES[c["mode"]], marker=ARM_MARKERS[c["mode"]], markersize=3, linewidth=1.5,
                     color=LEVEL_COLORS[c["scale"]], label=f"{ARM_SHORT[c['mode']]} %{int(100 * c['scale'])}")
    axes[2].set_title("İki kol birlikte (düz: A, kesik: B)", color=TEXT, fontsize=10)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([4, 8, 16, 32, 64, 128], ["4", "8", "16", "32", "64", "128"])
        ax.set_xlabel("Ağ girdisindeki yüz boyutu (uzun kenar, px, log)", color=TEXT)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8, title="kaynak çözünürlük", title_fontsize=8, ncol=1 if ax is not axes[2] else 2)
    axes[0].set_ylabel(f"Hard recall @ skor ≥ {OPERATING_THRESHOLD} (%)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_size_bins(conds, size_rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, mode in zip(axes, ("fixed640", "native")):
        cs = by_arm(conds, mode)
        labels = [label for _, _, label in SIZE_BINS if any(r["bin"] == label for r in size_rows[cs[0]["name"]])]
        for k, label in enumerate(labels):
            x, y, lo, hi = [], [], [], []
            for c in cs:
                r = next(r for r in size_rows[c["name"]] if r["bin"] == label)
                x.append(100 * c["scale"])
                y.append(100 * r["recall"])
                lo.append(100 * r["lo"])
                hi.append(100 * r["hi"])
            ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], color=SIZE_COLORS[k], marker="o",
                        linewidth=2, capsize=3, label=label)
        ax.set_title(ARM_NAMES[mode], color=TEXT, fontsize=10)
        ax.set_xticks([25, 50, 75, 100], ["%25", "%50", "%75", "%100"])
        ax.set_xlabel("Kaynak çözünürlük", color=TEXT)
        style_axes(ax)
    axes[0].set_ylabel(f"Hard recall @ skor ≥ {OPERATING_THRESHOLD} (%)", color=TEXT)
    axes[1].legend(frameon=False, fontsize=8, title="orijinal yüz boyutu", title_fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def pct(v, digits=2):
    return "–" if v is None else f"{100 * v:.{digits}f}"


def with_ci(point, boot, digits=2):
    lo, hi = ci(boot)
    return f"{100 * point:.{digits}f} [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def diff_row(a, b, metric_path):
    """b − a (eşleştirilmiş): nokta, %95 aralık, anlamlı mı."""
    def get(c, kind):
        node = c[kind]
        for key in metric_path:
            node = node[key]
        return node
    d_point = get(b, "point") - get(a, "point")
    d_boot = get(b, "boot") - get(a, "boot")
    lo, hi = ci(d_boot)
    return d_point, lo, hi, not (lo <= 0 <= hi)


def fmt_diff(d, lo, hi, sig):
    return f"{100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]{' *' if sig else ''}"


def report(conds, size_rows, density, eff_rows, B, seed, out_dir):
    by_name = {c["name"]: c for c in conds}
    L = [
        "# Deney 1 — Görüntü çözünürlüğünün SCRFD yüz tespitine etkisi",
        "",
        f"Otomatik üretildi: {datetime.now():%Y-%m-%d %H:%M} · `python scripts/widerface_compare.py exp1` · "
        f"yorum ve sonuçlar: [yorum.md](yorum.md)",
        "",
        "## Tasarım",
        "",
        "| | |",
        "|---|---|",
        "| Veri | WIDER FACE val, 3226 görüntü; bütün koşullarda aynı görüntüler ve aynı Easy/Medium/Hard yüz listeleri |",
        "| Seviyeler | %100, %75, %50, %25; her biri orijinalden tek adımda `cv2.INTER_AREA` ile, en-boy korunarak; "
        "diske JPEG yazılmadı |",
        "| Kol A | SCRFD girdisi 640×640 (yoklama sistemindeki ayar): model küçültülmüş görüntüyü yeniden 640'a ölçekler |",
        "| Kol B | Yeniden boyutlandırma yok: görüntü olduğu gibi, kenarlar 32'nin katına dolgu (model dinamik girdili) |",
        "| Sabit | det_10g ağırlıkları, normalizasyon, skor eşiği 0.02, NMS 0.4 (OpenCV), P/R/F1 eşiği 0.5 |",
        "| Değerlendirme | Tahminler eksen başına gerçek ölçekle orijinal koordinatlara çevrildi → resmî WIDER FACE "
        "protokolü değiştirilmeden (IoU ≥ 0.5, 1000 eşik, VOC AP, alt küme dışı yüzler yok sayılır) |",
        f"| Belirsizlik | Görüntüler üzerinde eşleştirilmiş bootstrap, B = {B}, tohum {seed}; köşeli parantez = %95 "
        "aralık; * = fark aralığı 0'ı içermiyor |",
        "| Doğrulama | %100 / Kol A tahminleri temel deneyle (scrfd10g_640_val) bayt bayt aynı; her koşulun AP'si "
        "görüntü katkılarından yeniden hesaplanıp resmî değerlendirmeyle karşılaştırıldı |",
        "",
        "**Ağa giren yüz boyutu.** Kol A'da model her görüntüyü uzun kenarı 640 olacak şekilde ölçeklediği için bir yüzün "
        "ağdaki boyutu bütün seviyelerde aynıdır (orijinalin 640 / uzun kenar katı: 1024 px genişlikteki yatay görüntülerde 0.625, ortalama 0.584); değişen yalnızca görüntüdeki ayrıntıdır. "
        "Kol B'de ağdaki yüz boyutu kaynak ölçekle birlikte küçülür (%100'de orijinalin 1.0 katı, %25'te 0.25 katı).",
        "",
    ]
    L += ["| Koşul | Kaynak (uzun kenar) | Ağ girdisi | Yüz ölçeği (ağ / orijinal) | Ortalama ağ girdisi (MP) | "
          "Süre (ms/görüntü, medyan) |", "|---|---|---|---|---|---|"]
    for c in conds:
        L.append(f"| {c['name']} | {int(1024 * c['scale'])} px | {'640×640' if c['mode'] == 'fixed640' else 'kaynak (32 katı)'} "
                 f"| {c['mean_eff_scale']:.3f} | {c['net_px'] / 1e6:.2f} | {c['timing_ms']} |")

    for mode in ("fixed640", "native"):
        L += ["", f"## {ARM_NAMES[mode]}", "",
              "| Çözünürlük | Easy AP | Medium AP | Hard AP | mAP* | Hard Precision | Hard Recall | Hard F1 |",
              "|---|---|---|---|---|---|---|---|"]
        for c in sorted(by_arm(conds, mode), key=lambda c: -c["scale"]):
            P, Bt = c["point"], c["boot"]
            L.append(f"| %{int(100 * c['scale'])} | " + " | ".join(with_ci(P[s]["ap"], Bt[s]["ap"]) for s in SUBSETS)
                     + f" | {with_ci(P['map'], Bt['map'])} | "
                     + " | ".join(with_ci(P["hard"][m], Bt["hard"][m], 1) for m in ("precision", "recall", "f1")) + " |")
        L += ["", f"Easy/Medium P/R/F1 (skor ≥ {OPERATING_THRESHOLD}):", "",
              "| Çözünürlük | Easy P | Easy R | Easy F1 | Medium P | Medium R | Medium F1 |", "|---|---|---|---|---|---|---|"]
        for c in sorted(by_arm(conds, mode), key=lambda c: -c["scale"]):
            P = c["point"]
            L.append(f"| %{int(100 * c['scale'])} | " + " | ".join(
                pct(P[s][m], 1) for s in ("easy", "medium") for m in ("precision", "recall", "f1")) + " |")
    L += ["", "\\* mAP = Easy/Medium/Hard AP ortalaması (resmî değil).", "",
          "![AP](ap_vs_resolution.png)", "", "![Hard P/R/F1](prf_vs_resolution.png)", ""]

    # Farklar
    L += ["## Eşleştirilmiş farklar (puan, %95 aralık)", "",
          "### Kendi kolunun %100 koşuluna göre", "",
          "| Koşul | Δ Easy AP | Δ Medium AP | Δ Hard AP | Δ mAP | Δ Hard Recall | Δ Hard F1 |", "|---|---|---|---|---|---|---|"]
    diff_csv = []
    for mode in ("fixed640", "native"):
        ref = by_name[[n for n, m, s in EXP1_CONDITIONS if m == mode and s == 1.0][0]]
        for c in sorted(by_arm(conds, mode), key=lambda c: -c["scale"]):
            if c is ref:
                continue
            cells = []
            for path in (("easy", "ap"), ("medium", "ap"), ("hard", "ap"), ("map",), ("hard", "recall"), ("hard", "f1")):
                d = diff_row(ref, c, path)
                cells.append(fmt_diff(*d))
                diff_csv.append({"comparison": f"{c['name']} − {ref['name']}", "metric": ".".join(path),
                                 "diff": d[0], "lo": d[1], "hi": d[2], "significant": d[3]})
            L.append(f"| {c['name']} | " + " | ".join(cells) + " |")
    L += ["", "### Kol B − Kol A (aynı kaynak çözünürlükte)", "",
          "Pozitif: modelin yeniden boyutlandırması kapalıyken daha iyi.", "",
          "| Çözünürlük | Δ Easy AP | Δ Medium AP | Δ Hard AP | Δ mAP | Δ Hard Recall | Δ Hard F1 |", "|---|---|---|---|---|---|---|"]
    for scale in (1.0, 0.75, 0.5, 0.25):
        a = next(c for c in conds if c["mode"] == "fixed640" and c["scale"] == scale)
        b = next(c for c in conds if c["mode"] == "native" and c["scale"] == scale)
        cells = []
        for path in (("easy", "ap"), ("medium", "ap"), ("hard", "ap"), ("map",), ("hard", "recall"), ("hard", "f1")):
            d = diff_row(a, b, path)
            cells.append(fmt_diff(*d))
            diff_csv.append({"comparison": f"{b['name']} − {a['name']}", "metric": ".".join(path),
                             "diff": d[0], "lo": d[1], "hi": d[2], "significant": d[3]})
        L.append(f"| %{int(100 * scale)} | " + " | ".join(cells) + " |")

    # Yüz boyutu
    L += ["", "## Küçük, orta ve büyük yüzler (Hard, orijinal yüz boyutu)", "",
          "AP: o boyuttaki Hard yüzleri; eşleşmeyen tespit kendi boyutu aralık dışındaysa yok sayılır (resmî değil, "
          "nokta tahmini). Recall: skor ≥ 0.5, %95 bootstrap aralığıyla.", ""]
    labels = [label for _, _, label in SIZE_BINS if any(r["bin"] == label for r in size_rows[conds[0]["name"]])]
    L += ["| Koşul | " + " | ".join(f"{l} AP" for l in labels) + " | " + " | ".join(f"{l} recall" for l in labels) + " |",
          "|---|" + "---|" * (2 * len(labels))]
    for c in conds:
        ap_by_bin = {r["bin"]: r["ap"] for r in c["official"]["hard_breakdowns_ap_unofficial"]
                     if r["group"].startswith("yüz boyutu")}
        rec = {r["bin"]: r for r in size_rows[c["name"]]}
        L.append(f"| {c['name']} | " + " | ".join(pct(ap_by_bin.get(l), 1) for l in labels) + " | "
                 + " | ".join(f"{pct(rec[l]['recall'], 1)} [{pct(rec[l]['lo'], 1)}, {pct(rec[l]['hi'], 1)}]" for l in labels) + " |")
    L += ["", "![Boyuta göre recall](size_bins_vs_resolution.png)", ""]

    # Yoğunluk
    dens_labels = [r["bin"] for r in density[conds[0]["name"]]]
    L += ["## Yüz yoğunluğu (Hard AP, görüntüdeki yüz sayısına göre; resmî değil)", "",
          "| Koşul | " + " | ".join(dens_labels) + " |", "|---|" + "---|" * len(dens_labels)]
    for c in conds:
        d = {r["bin"]: r["ap"] for r in density[c["name"]]}
        L.append(f"| {c['name']} | " + " | ".join(pct(d.get(l), 1) for l in dens_labels) + " |")

    # Ağ girdisindeki yüz boyutu
    L += ["", "## Ağ girdisindeki yüz boyutuna göre recall (Hard, skor ≥ 0.5)", "",
          "Yüzün ağda kapladığı boyut = orijinal boyut × kaynak ölçek × modelin ölçeği. Kol A'nın bütün seviyeleri aynı "
          "ağ boyutlarında yer alır; aralarındaki fark yalnızca ayrıntı kaybından gelir. Kol B'de ağ boyutu ve ayrıntı "
          "birlikte değişir.", "",
          "![Ağ girdisindeki yüz boyutu](recall_vs_effective_size.png)", "",
          "| Ağdaki yüz boyutu (px) | " + " | ".join(c["name"] for c in conds) + " |", "|---|" + "---|" * len(conds)]
    for lo, hi in zip(EFFECTIVE_BINS[:-1], EFFECTIVE_BINS[1:]):
        cells = []
        for c in conds:
            r = next((r for r in eff_rows if r["condition"] == c["name"] and r["eff_lo"] == lo), None)
            cells.append(f"{pct(r['recall_op'], 1)} (n={r['faces']})" if r and r["faces"] >= MIN_FACES else "–")
        if any(x != "–" for x in cells):
            L.append(f"| {lo:g}–{hi:g} | " + " | ".join(cells) + " |" if hi < 1e9 else f"| ≥{lo:g} | " + " | ".join(cells) + " |")

    # Ek analiz: küçültülmüş GT
    L += ["", "## Ek analiz: küçültülmüş GT ile değerlendirme", "",
          "Asıl sonuçlar orijinal koordinatlarda. Burada GT ve tahminler küçültülmüş görüntünün koordinatlarına "
          "(yuvarlamadan) çevrilip aynı resmî kod çalıştırıldı. İki yol arasındaki tek fark, resmî IoU hesabındaki "
          "+1 piksel kuralının küçük kutularda eşleştirmeyi gevşetmesi.", "",
          "| Koşul | Easy AP (orijinal → küçültülmüş GT) | Medium AP | Hard AP |", "|---|---|---|---|"]
    for c in conds:
        if c["scale"] == 1.0:
            continue
        L.append(f"| {c['name']} | " + " | ".join(
            f"{pct(c['point'][s]['ap'])} → {pct(c['scaled_gt'][s])} ({100 * (c['scaled_gt'][s] - c['point'][s]['ap']):+.2f})"
            for s in SUBSETS) + " |")

    L += ["", "## Dosyalar", "",
          "`results.csv`, `differences.csv`, `size_bins.csv`, `density_bins.csv`, `effective_size_recall.csv`, "
          "`scaled_gt_sensitivity.csv`, `bootstrap_samples.npz`; her koşulun kendi klasöründe `params.json`, "
          "`detections.csv`, `image_info.csv`, `predictions/`, `eval/` (resmî rapor ve PR eğrileri), `samples/`.", ""]
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return diff_csv


def write_csv(path, rows):
    rows = list(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=["exp1"])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    out_dir = RESULTS_DIR / EXP1 / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    n = len(images)
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    faces_per_image = {s: np.array([len(im["valid"][s]) for im in images], np.float32) for s in SUBSETS}

    missing = [name for name, _, _ in EXP1_CONDITIONS
               if not (RESULTS_DIR / EXP1 / name / "eval" / "metrics.json").exists()]
    if missing:
        raise SystemExit(f"Tamamlanmamış koşullar: {missing}")

    print(f"Bootstrap: B={args.bootstrap}, tohum={args.seed}")
    conds = [evaluate_condition(name, mode, scale, images, W, faces_per_image) for name, mode, scale in EXP1_CONDITIONS]
    size_rows = {c["name"]: size_bin_recall(c, W, n) for c in conds}
    density = {c["name"]: [r for r in c["official"]["hard_breakdowns_ap_unofficial"] if r["group"].startswith("görüntü")]
               for c in conds}
    eff_rows = effective_rows(conds)

    # CSV'ler
    result_rows = []
    for c in conds:
        row = {"condition": c["name"], "arm": ARM_SHORT[c["mode"]], "input_mode": c["mode"], "scale": c["scale"],
               "source_long_side": int(1024 * c["scale"]), "face_scale_in_network": round(c["mean_eff_scale"], 4),
               "median_ms": c["timing_ms"], "mean_network_px": c["net_px"]}
        for s in SUBSETS:
            for m in ("ap", "precision", "recall", "f1"):
                lo, hi = ci(c["boot"][s][m])
                row[f"{s}_{m}"] = round(c["point"][s][m], 5)
                row[f"{s}_{m}_lo"], row[f"{s}_{m}_hi"] = round(lo, 5), round(hi, 5)
        lo, hi = ci(c["boot"]["map"])
        row["map_unofficial"], row["map_lo"], row["map_hi"] = round(c["point"]["map"], 5), round(lo, 5), round(hi, 5)
        result_rows.append(row)
    write_csv(out_dir / "results.csv", result_rows)
    write_csv(out_dir / "size_bins.csv", ({"condition": c["name"], "bin": r["bin"], "faces": r["faces"],
                                           "recall_op": round(r["recall"], 5), "recall_lo": round(r["lo"], 5),
                                           "recall_hi": round(r["hi"], 5),
                                           "ap_unofficial": next((x["ap"] for x in c["official"]["hard_breakdowns_ap_unofficial"]
                                                                  if x["group"].startswith("yüz boyutu") and x["bin"] == r["bin"]), None)}
                                          for c in conds for r in size_rows[c["name"]]))
    write_csv(out_dir / "density_bins.csv", ({"condition": c["name"], **r} for c in conds for r in density[c["name"]]))
    write_csv(out_dir / "effective_size_recall.csv", eff_rows)
    write_csv(out_dir / "scaled_gt_sensitivity.csv", ({"condition": c["name"], "subset": s,
                                                       "ap_original_coords": round(c["point"][s]["ap"], 5),
                                                       "ap_scaled_gt": round(c["scaled_gt"][s], 5)}
                                                      for c in conds for s in SUBSETS))
    np.savez_compressed(out_dir / "bootstrap_samples.npz", weights_seed=args.seed, B=args.bootstrap,
                        **{f"{c['name']}__{s}__{m}": c["boot"][s][m] for c in conds for s in SUBSETS
                           for m in ("ap", "precision", "recall", "f1")},
                        **{f"{c['name']}__map": c["boot"]["map"] for c in conds})

    plot_ap(conds, out_dir / "ap_vs_resolution.png")
    plot_prf(conds, out_dir / "prf_vs_resolution.png")
    plot_effective(conds, eff_rows, out_dir / "recall_vs_effective_size.png")
    plot_size_bins(conds, size_rows, out_dir / "size_bins_vs_resolution.png")
    diff_csv = report(conds, size_rows, density, eff_rows, args.bootstrap, args.seed, out_dir)
    write_csv(out_dir / "differences.csv", diff_csv)
    print(f"\nRapor: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
