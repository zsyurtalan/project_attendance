"""
WIDER FACE val değerlendirmesi — resmî MATLAB kodunun (eval_tools/evaluation.m)
birebir Python karşılığı, artı araştırma soruları için kırılımlar.

Resmî protokol (eval_tools/*.m dosyalarından):
  * Ground truth: eval_tools/ground_truth/wider_face_val.mat. Easy/Medium/Hard
    alt kümeleri wider_<alt küme>_val.mat içindeki gt_list ile belirlenir.
    Listede olmayan yüzler "yok sayılır": onlara eşleşen tespit ne doğru ne
    yanlış sayılır; kaçırılmaları recall'u düşürmez.
  * Skorlar bütün tespitler üzerinden min-max normalize edilir (norm_score.m).
  * Her görüntüde tespitler skor sırasıyla gezilir; her tespit, IoU'su en
    yüksek GT ile karşılaştırılır (boxoverlap.m, +1 piksel kuralı).
    IoU >= 0.5 ve GT yok sayılan ise tespit hesaptan çıkar; GT geçerli ve
    henüz bulunmamışsa doğru tespittir; zaten bulunmuşsa yanlış (tekrar).
  * 1000 eşikte precision/recall; AP = VOC tarzı tüm noktalı interpolasyon (VOCap.m).

Resmî olmayan, açıkça etiketlenen ek çıktılar:
  * mAP = Easy/Medium/Hard AP ortalaması (WIDER FACE resmî olarak üç AP verir).
  * Belirli bir skor eşiğinde (varsayılan 0.5, ham skor) Precision/Recall/F1.
  * Hard alt kümesinde yüz boyutu, yüz yoğunluğu ve öznitelik (bulanıklık,
    kapanma, aydınlatma, poz) kırılımlarında recall.

Kullanım:
    python scripts/widerface_eval.py --run scrfd10g_640_val
    python scripts/widerface_eval.py --run scrfd10g_640_val --operating-threshold 0.5

Çıktılar (outputs/widerface/<run>/eval/):
    metrics.json                tüm sayılar ve değerlendirme parametreleri
    summary.md                  Easy/Medium/Hard karşılaştırma tablosu ve kırılımlar
    pr_curves.png               üç alt kümenin precision–recall eğrisi
    pr_curve_<alt küme>.csv     1000 eşikte precision, recall, ham skor eşiği
    breakdown_hard.csv          boyut / yoğunluk / öznitelik kırılımları
    breakdown_hard.png          boyut ve yoğunluğa göre recall grafiği
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

import widerface_data as wd
from widerface_detect import RESULTS_DIR, read_prediction

GT_DIR = wd.ANNOTATION_DIR / "eval_tools" / "ground_truth"
SUBSETS = ("easy", "medium", "hard")
IOU_THRESHOLD = 0.5      # resmî
THRESH_NUM = 1000        # resmî
OPERATING_THRESHOLD = 0.5

SIZE_BINS = [(0, 10, "<10 px"), (10, 20, "10–19 px"), (20, 50, "20–49 px"),
             (50, 100, "50–99 px"), (100, 1e9, "≥100 px")]
DENSITY_BINS = [(1, 1, "1 yüz"), (2, 5, "2–5"), (6, 15, "6–15"), (16, 50, "16–50"),
                (51, 200, "51–200"), (201, 10**6, ">200")]
# Kontrol amaçlı yayımlanmış değerler. Kaynak: InsightFace deposu, detection/scrfd/README.md,
# "Pretrained-Models" tablosu, SCRFD_10G_KPS satırı ("evaluated on VGA resolution").
# README buffalo_l/det_10g'nin hangi model olduğunu söylemez; det_10g 5 yüz noktası
# ürettiği için _KPS sürümüyle eşleştirildi (çıkarım).
PUBLISHED = {"source": "Yayımlanan: InsightFace SCRFD README, SCRFD_10G_KPS, \"VGA resolution\" "
                       "(det_10g ↔ _KPS eşlemesi, modelin 5 yüz noktası üretmesinden çıkarım)",
             "easy": 95.40, "medium": 94.01, "hard": 82.80}
ATTRIBUTE_KEYS = {"blur": "blur_label_list", "occlusion": "occlusion_label_list",
                  "illumination": "illumination_label_list", "pose": "pose_label_list"}

# Grafik renkleri (dataviz referans paleti, kategorik sıra; doğrulandı)
SUBSET_COLORS = {"easy": "#2a78d6", "medium": "#eb6834", "hard": "#1baf7a"}
SUBSET_STYLES = {"easy": "-", "medium": "--", "hard": ":"}
# Doğrudan etiket: (eğri üzerindeki precision düzeyi, etiketin x konumu; None = eğrinin hemen solu)
LABEL_AT = {"easy": (0.85, 1.01), "medium": (0.5, 1.01), "hard": (0.9, None)}
MIN_BIN_FACES = 30       # grafikte gösterilecek en küçük aralık (CSV'de hepsi var)
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------

def load_ground_truth():
    gt = sio.loadmat(GT_DIR / "wider_face_val.mat")
    subsets = {s: sio.loadmat(GT_DIR / f"wider_{s}_val.mat")["gt_list"] for s in SUBSETS}
    images = []
    for i in range(len(gt["event_list"])):
        event = str(gt["event_list"][i][0][0])
        for j in range(len(gt["file_list"][i][0])):
            name = str(gt["file_list"][i][0][j][0][0])
            images.append({
                "event": event, "name": name, "file": f"{event}/{name}.jpg",
                "boxes": gt["face_bbx_list"][i][0][j][0].astype(float).reshape(-1, 4),
                "valid": {s: subsets[s][i][0][j][0].reshape(-1).astype(int) - 1 for s in SUBSETS},
                "attrs": {a: gt[k][i][0][j][0].reshape(-1).astype(int) for a, k in ATTRIBUTE_KEYS.items()},
            })
    return images


def load_predictions(run_name, images):
    """Her görüntü için (N, 5) [x, y, w, h, ham skor], skora göre azalan."""
    pred_dir = RESULTS_DIR / run_name / "predictions"
    missing = [im["file"] for im in images if not (pred_dir / f"{im['event']}/{im['name']}.txt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} görüntünün tespit dosyası yok (ilki: {missing[0]}). "
                         f"Önce widerface_detect.py run çalıştırın.")
    preds = []
    for im in images:
        p = read_prediction(pred_dir / f"{im['event']}/{im['name']}.txt")
        preds.append(p[np.argsort(-p[:, 4], kind="stable")])
    return preds


# --------------------------------------------------------------------------
# Resmî protokol
# --------------------------------------------------------------------------

def overlap_matrix(pred_xywh, gt_xywh):
    """boxoverlap.m: x2 = x + w; kesişim ve alanlar +1 piksel kuralıyla."""
    p = np.column_stack([pred_xywh[:, 0], pred_xywh[:, 1],
                         pred_xywh[:, 0] + pred_xywh[:, 2], pred_xywh[:, 1] + pred_xywh[:, 3]])
    g = np.column_stack([gt_xywh[:, 0], gt_xywh[:, 1],
                         gt_xywh[:, 0] + gt_xywh[:, 2], gt_xywh[:, 1] + gt_xywh[:, 3]])
    w = np.minimum(p[:, None, 2], g[None, :, 2]) - np.maximum(p[:, None, 0], g[None, :, 0]) + 1
    h = np.minimum(p[:, None, 3], g[None, :, 3]) - np.maximum(p[:, None, 1], g[None, :, 1]) + 1
    inter = w * h
    area_p = (p[:, 2] - p[:, 0] + 1) * (p[:, 3] - p[:, 1] + 1)
    area_g = (g[:, 2] - g[:, 0] + 1) * (g[:, 3] - g[:, 1] + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        o = inter / (area_p[:, None] + area_g[None, :] - inter)
    o[(w <= 0) | (h <= 0)] = 0
    return np.nan_to_num(o)


def match_image(pred, gt_xywh, valid_idx, ignore_unmatched=None):
    """
    image_evaluation.m. ignore_unmatched (yalnızca resmî olmayan boyut kırılımında):
    hiçbir GT'ye eşleşmeyen tespitlerden bu maskede True olanlar hesaptan çıkarılır.
    Döndürür:
      pred_recall[h]  ilk h+1 tespitle bulunan geçerli GT sayısı
      proposal[h]     tespit hesaba katılıyor mu (yok sayılan GT'ye eşleşenler hariç)
      status[h]       "tp" | "dup" | "fp" | "ignored"
      found_by[g]     GT g'yi ilk bulan tespitin sırası, bulunmadıysa -1
    """
    n, g = len(pred), len(gt_xywh)
    pred_recall = np.zeros(n, int)
    proposal = np.ones(n, bool)
    status = np.array(["fp"] * n, dtype=object)
    found_by = np.full(g, -1)
    if n == 0 or g == 0:
        return pred_recall, proposal, status, found_by
    valid = np.zeros(g, bool)
    valid[valid_idx] = True
    overlaps = overlap_matrix(pred[:, :4], gt_xywh)
    best, best_iou = overlaps.argmax(axis=1), overlaps.max(axis=1)
    recalled = 0
    for h in range(n):
        if best_iou[h] >= IOU_THRESHOLD:
            k = best[h]
            if not valid[k]:
                proposal[h] = False
                status[h] = "ignored"
            elif found_by[k] < 0:
                found_by[k] = h
                recalled += 1
                status[h] = "tp"
            else:
                status[h] = "dup"
        elif ignore_unmatched is not None and ignore_unmatched[h]:
            proposal[h] = False
            status[h] = "ignored"
        pred_recall[h] = recalled
    return pred_recall, proposal, status, found_by


def evaluate_subset(images, preds, subset, score_min, score_max,
                    valid_fn=None, unmatched_ignore_fn=None, image_mask=None):
    """
    Resmî değerlendirme (valid_fn, unmatched_ignore_fn, image_mask verilmezse).
    Resmî olmayan kırılımlar için:
      valid_fn(im)               -> sayılacak GT indeksleri (alt küme listesi yerine)
      unmatched_ignore_fn(pred)  -> eşleşmeyen tespitlerden yok sayılacakların maskesi
      image_mask[i]              -> False olan görüntüler tamamen dışarıda
    """
    thresholds = 1 - np.arange(1, THRESH_NUM + 1) / THRESH_NUM  # resmî: 0.999 … 0
    curve = np.zeros((THRESH_NUM, 2))   # [hesaba katılan tespit, bulunan GT]
    count_face = 0
    per_image = []
    for k, (im, pred) in enumerate(zip(images, preds)):
        if image_mask is not None and not image_mask[k]:
            per_image.append(None)
            continue
        valid_idx = valid_fn(im) if valid_fn else im["valid"][subset]
        count_face += len(valid_idx)
        if len(im["boxes"]) == 0 or len(pred) == 0:  # resmî kod bu görüntüleri atlar
            per_image.append(None)
            continue
        ignore = unmatched_ignore_fn(pred) if unmatched_ignore_fn else None
        pred_recall, proposal, status, found_by = match_image(pred, im["boxes"], valid_idx, ignore)
        norm = (pred[:, 4] - score_min) / (score_max - score_min)
        counts = (norm[None, :] >= thresholds[:, None]).sum(axis=1)  # azalan sırada: ilk "count" tespit
        has = counts > 0
        cum_prop = np.concatenate([[0], np.cumsum(proposal)])
        curve[has, 0] += cum_prop[counts[has]]
        curve[has, 1] += pred_recall[counts[has] - 1]
        per_image.append({"pred_recall": pred_recall, "proposal": proposal, "status": status,
                          "found_by": found_by, "scores": pred[:, 4]})
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = curve[:, 1] / curve[:, 0]
    recall = curve[:, 1] / count_face
    return {"thresholds_norm": thresholds, "precision": precision, "recall": recall,
            "ap": voc_ap(recall, precision), "faces": count_face, "per_image": per_image}


def voc_ap(recall, precision):
    """VOCap.m. Tespitin olmadığı en yüksek eşiklerde precision 0/0 = NaN; MATLAB'in
    max() fonksiyonu NaN'ı yok saydığı için burada 0 alınır (sonucu değiştirmez)."""
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], np.nan_to_num(precision), [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mpre[idx]))


# --------------------------------------------------------------------------
# Ek metrikler (resmî değil)
# --------------------------------------------------------------------------

def operating_point(result, threshold):
    """Ham skor >= threshold olan tespitlerle, resmî eşleştirme kurallarıyla P/R/F1."""
    tp = proposals = 0
    for info in result["per_image"]:
        if info is None:
            continue
        k = int((info["scores"] >= threshold).sum())
        if k:
            tp += info["pred_recall"][k - 1]
            proposals += int(info["proposal"][:k].sum())
    precision = float(tp / proposals) if proposals else 0.0
    recall = float(tp / result["faces"]) if result["faces"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"score_threshold": threshold, "true_positive": int(tp), "false_positive": int(proposals - tp),
            "false_negative": int(result["faces"] - tp),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def best_f1(result, score_min, score_max):
    p, r = np.nan_to_num(result["precision"]), result["recall"]
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    i = int(f1.argmax())
    raw = float(result["thresholds_norm"][i] * (score_max - score_min) + score_min)
    return {"score_threshold": round(raw, 4), "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4), "f1": round(float(f1[i]), 4)}


def breakdowns(images, result, threshold):
    """Hard alt kümesindeki geçerli yüzlerde, verilen eşikte ve en düşük eşikte recall."""
    rows = []

    def collect(group, label, selector):
        found_at = found_any = total = 0
        for im, info in zip(images, result["per_image"]):
            for g in im["valid"]["hard"]:
                if not selector(im, g):
                    continue
                total += 1
                if info is not None and info["found_by"][g] >= 0:
                    found_any += 1
                    found_at += info["scores"][info["found_by"][g]] >= threshold
        rows.append({"group": group, "bin": label, "faces": total,
                     f"recall@{threshold}": round(found_at / total, 4) if total else None,
                     "recall@all": round(found_any / total, 4) if total else None})

    for lo, hi, label in SIZE_BINS:
        collect("yüz boyutu (uzun kenar)", label,
                lambda im, g, lo=lo, hi=hi: lo <= max(im["boxes"][g, 2], im["boxes"][g, 3]) < hi)
    for lo, hi, label in DENSITY_BINS:
        collect("görüntüdeki yüz sayısı", label, lambda im, g, lo=lo, hi=hi: lo <= len(im["boxes"]) <= hi)
    for attr, names in (("blur", wd.ATTRIBUTE_VALUES["blur"]), ("occlusion", wd.ATTRIBUTE_VALUES["occlusion"]),
                        ("illumination", wd.ATTRIBUTE_VALUES["illumination"]), ("pose", wd.ATTRIBUTE_VALUES["pose"])):
        for value, name in names.items():
            collect(attr, name, lambda im, g, a=attr, v=value: im["attrs"][a][g] == v)
    return rows


def face_size(boxes):
    return np.maximum(boxes[:, 2], boxes[:, 3])


def ap_breakdowns(images, preds, score_min, score_max, threshold):
    """
    Hard alt kümesinde yüz boyutu ve yoğunluğuna göre AP ve P/R/F1 (resmî değil).

    Yoğunluk: yalnızca o aralıktaki görüntüler değerlendirilir; kurallar resmî
    protokolün aynısıdır (sadece görüntü alt kümesi).
    Boyut: yalnızca o boyuttaki Hard yüzleri sayılır, diğer yüzler yok sayılır;
    hiçbir yüze eşleşmeyen tespit, kendi boyutu aralığın dışındaysa yok sayılır
    (COCO'daki alan aralıklarıyla aynı mantık). Böylece büyük yanlış tespitler
    küçük yüz AP'sini düşürmez.
    """
    rows = []

    def add(group, label, result):
        if result["faces"] < MIN_BIN_FACES:
            return
        op = operating_point(result, threshold)
        rows.append({"group": group, "bin": label, "faces": result["faces"], "ap": round(result["ap"], 4),
                     "precision": op["precision"], "recall": op["recall"], "f1": op["f1"],
                     "true_positive": op["true_positive"], "false_positive": op["false_positive"]})
        print(f"    {group:<24} {label:<9} yüz {result['faces']:>6}  AP {result['ap'] * 100:6.2f}  "
              f"P {op['precision'] * 100:5.1f}  R {op['recall'] * 100:5.1f}  F1 {op['f1'] * 100:5.1f}")

    for lo, hi, label in SIZE_BINS:
        valid_fn = lambda im, lo=lo, hi=hi: np.array(
            [g for g in im["valid"]["hard"] if lo <= max(im["boxes"][g, 2], im["boxes"][g, 3]) < hi], int)
        outside_fn = lambda pred, lo=lo, hi=hi: (face_size(pred) < lo) | (face_size(pred) >= hi)
        add("yüz boyutu (uzun kenar)", label,
            evaluate_subset(images, preds, "hard", score_min, score_max, valid_fn, outside_fn))
    counts = np.array([len(im["boxes"]) for im in images])
    for lo, hi, label in DENSITY_BINS:
        add("görüntüdeki yüz sayısı", label,
            evaluate_subset(images, preds, "hard", score_min, score_max, image_mask=(counts >= lo) & (counts <= hi)))
    return rows


# --------------------------------------------------------------------------
# Değerlendiricinin kendi kendini sınaması
# --------------------------------------------------------------------------

def self_test():
    """
    Cevabı bilinen yapay tespitlerle değerlendiriciyi sınar:
      1. GT kutularının kendisi (rastgele skorlarla)         -> her alt kümede AP ≈ 1
      2. Her görüntüde GT'lerin yarısı                       -> AP ≈ bulunan geçerli yüz oranı
      3. GT'ler bir kutu genişliği kaydırılmış (IoU = 0)     -> AP = 0
      4. 1 + GT'lerden daha düşük skorlu rastgele yanlışlar  -> AP ≈ 1 (yanlışlar sıralamada sonda)
      5. 1 + GT'lerden daha yüksek skorlu rastgele yanlışlar -> AP, bilinen bir değerin altında kalır
    Beklenen değerlerden sapma resmî algoritmanın yanlış uygulandığını gösterir.
    """
    rng = np.random.default_rng(0)
    images = load_ground_truth()
    print(f"Öz-sınama: {len(images)} val görüntüsü\n")

    def gt_preds(keep_every=1, shift=False, extra=None):
        preds = []
        for im in images:
            b = im["boxes"][::keep_every].copy()
            if shift:
                b[:, 0] += b[:, 2] + 2
            p = np.column_stack([b, rng.uniform(0.5, 1.0, len(b))])
            if extra is not None:
                h = int(max(im["boxes"][:, 1].max() + im["boxes"][:, 3].max(), 200))
                n = len(b)
                fp = np.column_stack([rng.uniform(0, 1000, n), rng.uniform(0, h, n),
                                      rng.uniform(20, 60, n), rng.uniform(20, 60, n), rng.uniform(*extra, n)])
                p = np.vstack([p, fp])
            preds.append(p[np.argsort(-p[:, 4], kind="stable")])
        return preds

    def ap_all(preds):
        scores = np.concatenate([p[:, 4] for p in preds if len(p)])
        return {s: evaluate_subset(images, preds, s, scores.min(), scores.max()) for s in SUBSETS}

    def report(name, results, check):
        ok = all(check(s, results[s]) for s in SUBSETS)
        aps = "  ".join(f"{s} {results[s]['ap']:.4f}" for s in SUBSETS)
        print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name:<48} {aps}")
        return ok

    results = []
    perfect = ap_all(gt_preds())
    results.append(report("1. GT kutuları", perfect, lambda s, r: r["ap"] > 0.999))

    half = ap_all(gt_preds(keep_every=2))
    def half_expected(s):
        kept = sum(int(np.isin(im["valid"][s], np.arange(0, len(im["boxes"]), 2)).sum()) for im in images)
        return kept / sum(len(im["valid"][s]) for im in images)
    results.append(report("2. GT'lerin yarısı (beklenen: bulunan oran)", half,
                          lambda s, r: abs(r["ap"] - half_expected(s)) < 0.002))

    shifted = ap_all(gt_preds(shift=True))
    results.append(report("3. kaydırılmış kutular", shifted, lambda s, r: r["ap"] < 0.001))

    low_fp = ap_all(gt_preds(extra=(0.0, 0.49)))
    results.append(report("4. + düşük skorlu yanlışlar", low_fp, lambda s, r: r["ap"] > 0.999))

    high_fp = ap_all(gt_preds(extra=(0.0, 1.0)))
    results.append(report("5. + skorları karışık yanlışlar (AP düşmeli)", high_fp,
                          lambda s, r: r["ap"] < perfect[s]["ap"] - 0.05))

    # Örtüşme hesabı: elle hesaplanmış bir örnek (+1 kuralı)
    o = overlap_matrix(np.array([[0, 0, 10, 10]], float), np.array([[5, 5, 10, 10]], float))[0, 0]
    expected = (6 * 6) / (11 * 11 * 2 - 36)  # kesişim 6x6, alanlar 11x11
    ok = abs(o - expected) < 1e-9
    results.append(ok)
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] 6. boxoverlap +1 kuralı (elle hesap {expected:.5f})     bulunan {o:.5f}")

    print(f"\nSonuç: {sum(results)}/{len(results)} test geçti")
    return all(results)


# --------------------------------------------------------------------------
# Deney kaydı
# --------------------------------------------------------------------------

REGISTRY_FIELDS = ["run", "evaluated", "split", "images", "input_size", "det_score_threshold", "nms",
                   "image_transform", "ap_easy", "ap_medium", "ap_hard", "map_unofficial",
                   "operating_threshold", "precision_hard", "recall_hard", "f1_hard", "weights_sha256"]


def update_registry(metrics, params):
    """outputs/widerface/experiments.csv: her deney bir satır (aynı ad yeniden değerlendirilirse güncellenir)."""
    path = RESULTS_DIR / "experiments.csv"
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["run"] != metrics["run"]]
    s, d = metrics["subsets"], params["detector"]
    rows.append({
        "run": metrics["run"], "evaluated": metrics["evaluated"], "split": params["dataset"]["split"],
        "images": params["dataset"]["images"], "input_size": d["input_size"],
        "det_score_threshold": d["score_threshold"], "nms": d["nms"],
        "image_transform": json.dumps(params.get("image_transform"), ensure_ascii=False),
        "ap_easy": s["easy"]["ap"], "ap_medium": s["medium"]["ap"], "ap_hard": s["hard"]["ap"],
        "map_unofficial": metrics["map_unofficial"], "operating_threshold": metrics["operating_threshold_raw_score"],
        "precision_hard": s["hard"]["operating_point"]["precision"],
        "recall_hard": s["hard"]["operating_point"]["recall"], "f1_hard": s["hard"]["operating_point"]["f1"],
        "weights_sha256": d["weights_sha256"][:16],
    })
    rows.sort(key=lambda r: r["run"])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    pct = lambda v: f"{100 * float(v):.2f}"
    lines = ["# WIDER FACE deneyleri", "",
             "`widerface_eval.py` her çalıştığında güncellenir. AP'ler resmî protokolle (val, IoU ≥ 0.5); "
             "mAP resmî değildir (üç AP'nin ortalaması). P/R/F1: Hard alt kümesi, ham skor eşiği.", "",
             "| Deney | Girdi | NMS | Görüntü dönüşümü | Easy AP | Medium AP | Hard AP | mAP | Hard P / R / F1 (eşik) | Rapor |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nms = "OpenCV" if r["nms"].startswith("cv2") else "InsightFace ref."
        transform = "yok" if r["image_transform"] in ("null", "") else r["image_transform"]
        lines.append(f"| {r['run']} | {r['input_size']} | {nms} | {transform} | {pct(r['ap_easy'])} | "
                     f"{pct(r['ap_medium'])} | {pct(r['ap_hard'])} | {pct(r['map_unofficial'])} | "
                     f"{pct(r['precision_hard'])} / {pct(r['recall_hard'])} / {pct(r['f1_hard'])} "
                     f"({r['operating_threshold']}) | [summary.md]({r['run']}/eval/summary.md) |")
    (RESULTS_DIR / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Grafikler ve rapor
# --------------------------------------------------------------------------

def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2)


def plot_pr(results, run_name, path):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for s in SUBSETS:
        r = results[s]
        defined = ~np.isnan(r["precision"])  # tespit olmayan en yüksek eşikler çizilmez
        ax.plot(r["recall"][defined], r["precision"][defined], SUBSET_STYLES[s],
                color=SUBSET_COLORS[s], linewidth=2, label=f"{s.capitalize()}  AP {r['ap'] * 100:.2f}")
        # doğrudan etiket: eğrilerin birbirinden ayrıldığı farklı precision düzeylerinde
        target, text_x = LABEL_AT[s]
        k = int(np.argmax(np.nan_to_num(r["precision"]) < target))
        point = (r["recall"][k], target)
        label = f"{s.capitalize()} {r['ap'] * 100:.1f}"
        if text_x is None:
            ax.annotate(label, point, xytext=(-8, 0), textcoords="offset points", va="center", ha="right",
                        fontsize=9, color=TEXT)
        else:  # sağ boşlukta, eğriye ince çizgiyle bağlı
            ax.annotate(label, point, xytext=(text_x, target), va="center", ha="left", fontsize=9, color=TEXT,
                        arrowprops={"arrowstyle": "-", "color": TEXT_2, "linewidth": 0.8})
    ax.set_xlim(0, 1.14)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", color=TEXT)
    ax.set_ylabel("Precision", color=TEXT)
    ax.set_title(f"SCRFD — WIDER FACE val PR eğrileri\n{run_name} · IoU ≥ {IOU_THRESHOLD} · resmî protokol",
                 color=TEXT, fontsize=11)
    style_axes(ax)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_breakdown(rows, threshold, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, group, title in ((axes[0], "yüz boyutu (uzun kenar)", "Yüz boyutuna göre recall (Hard)"),
                             (axes[1], "görüntüdeki yüz sayısı", "Yüz yoğunluğuna göre recall (Hard)")):
        sel = [r for r in rows if r["group"] == group and r["faces"] >= MIN_BIN_FACES]
        x = np.arange(len(sel))
        w = 0.38
        for offset, key, color, label in ((-w / 2, "recall@all", "#86b6ef", "tüm tespitler (skor ≥ 0.02)"),
                                          (w / 2, f"recall@{threshold}", "#2a78d6", f"skor ≥ {threshold}")):
            values = [r[key] for r in sel]
            bars = ax.bar(x + offset, values, w - 0.04, color=color, label=label)
            for b, v in zip(bars, values):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v * 100:.0f}", ha="center",
                        fontsize=8, color=TEXT)
        ax.set_xticks(x, [f"{r['bin']}\n(n={r['faces']})" for r in sel], fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Recall", color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10)
        style_axes(ax)
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_csvs(results, score_min, score_max, rows, out_dir):
    for s in SUBSETS:
        r = results[s]
        with open(out_dir / f"pr_curve_{s}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["threshold_normalized", "threshold_raw_score", "precision", "recall"])
            for t, p, rc in zip(r["thresholds_norm"], r["precision"], r["recall"]):
                w.writerow([f"{t:.3f}", f"{t * (score_max - score_min) + score_min:.5f}",
                            "" if np.isnan(p) else f"{p:.5f}", f"{rc:.5f}"])
    with open(out_dir / "breakdown_hard.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary_markdown(metrics, rows, ap_rows, threshold, params):
    pct = lambda v: "–" if v is None else f"{100 * v:.2f}"
    d, p = metrics["detector"], metrics["protocol"]
    lines = [
        f"# WIDER FACE val değerlendirmesi — {metrics['run']}",
        "",
        f"Değerlendirme: {metrics['evaluated']} · `python scripts/widerface_eval.py --run {metrics['run']}`",
        "",
        "## Değerlendirme parametreleri",
        "",
        "| Parametre | Değer |",
        "|---|---|",
        f"| Veri | WIDER FACE **val**, {params['dataset']['images']} görüntü (train modelin eğitim verisi, "
        f"test etiketleri yayımlanmıyor) |",
        f"| Ground truth | `{p['ground_truth']}` + Easy/Medium/Hard listeleri (`{'`, `'.join(p['subset_lists'])}`) |",
        f"| Dedektör | {d['name']} · `{d['weights']}` (sha256 {d['weights_sha256'][:16]}…) |",
        f"| Girdi / ön işleme | {d['input_size']}×{d['input_size']} · {d['preprocessing']} |",
        f"| Görüntü dönüşümü | {params.get('image_transform') or 'yok (orijinal görüntüler)'} |",
        f"| Kaydedilen tespitlerin skor eşiği | {d['score_threshold']} (AP/PR eğrisi için düşük tutuldu) |",
        f"| NMS | {d['nms']} |",
        f"| **IoU eşleştirme eşiği** | **{p['iou_threshold']}** (resmî) |",
        f"| PR eğrisi | {p['threshold_count']} eşik; skorlar tüm tespitler üzerinden min–max normalize "
        f"({p['score_normalization']['min']:.4f}–{p['score_normalization']['max']:.4f}) (resmî) |",
        f"| AP | {p['ap']} (resmî) |",
        f"| Eşleştirme | {p['box_overlap']}; alt kümede olmayan yüzlere düşen tespitler yok sayılır (resmî) |",
        f"| **Confidence eşiği (P/R/F1)** | **ham skor ≥ {threshold}** (yoklama sistemindeki değer; resmî değil) |",
        "| mAP | Easy/Medium/Hard AP ortalaması (**resmî değil**; WIDER FACE üç AP raporlar) |",
        "",
        "## Easy / Medium / Hard",
        "",
        f"| Alt küme | Yüz | **AP (resmî)** | Yayımlanan AP* | Precision @{threshold} | Recall @{threshold} "
        f"| F1 @{threshold} | TP / FP / FN @{threshold} | En iyi F1 (eşik)** |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in SUBSETS:
        m = metrics["subsets"][s]
        op, bf = m["operating_point"], m["best_f1"]
        lines.append(f"| {s.capitalize()} | {m['faces']} | **{pct(m['ap'])}** | {PUBLISHED[s]:.2f} | "
                     f"{pct(op['precision'])} | {pct(op['recall'])} | {pct(op['f1'])} | "
                     f"{op['true_positive']} / {op['false_positive']} / {op['false_negative']} | "
                     f"{pct(bf['f1'])} ({bf['score_threshold']}) |")
    lines += [
        "",
        f"**mAP** (üç AP'nin ortalaması, resmî değil): **{pct(metrics['map_unofficial'])}**",
        "",
        f"\\* {PUBLISHED['source']}. \\** Eşik val setinin kendisinde seçildi; iyimser üst sınır.",
        "",
        "![Precision–recall eğrileri](pr_curves.png)",
        "",
        "## Hard alt kümesi: küçük ve yoğun yüzler",
        "",
        "Yüz boyutu = GT kutusunun uzun kenarı (piksel, orijinal görüntüde). Boyut satırlarında yalnızca o "
        "boyuttaki Hard yüzleri sayılır; eşleşmeyen bir tespit kendi boyutu aralık dışındaysa yok sayılır "
        "(COCO alan aralıklarıyla aynı mantık). Yoğunluk satırlarında yalnızca o aralıktaki görüntüler "
        "resmî kurallarla değerlendirilir. **Bu kırılımlar resmî değildir.**",
        "",
        f"| Grup | Aralık | Yüz | AP | Precision @{threshold} | Recall @{threshold} | F1 @{threshold} | "
        "Recall (tüm tespitler) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    recall_all = {(r["group"], r["bin"]): r["recall@all"] for r in rows}
    for r in ap_rows:
        lines.append(f"| {r['group']} | {r['bin']} | {r['faces']} | **{pct(r['ap'])}** | {pct(r['precision'])} | "
                     f"{pct(r['recall'])} | {pct(r['f1'])} | {pct(recall_all.get((r['group'], r['bin'])))} |")
    lines += [
        "",
        "![Boyut ve yoğunluğa göre recall](breakdown_hard.png)",
        "",
        "## Öznitelik kırılımları (Hard, recall)",
        "",
        "Tek değişkenli kırılımlardır: örneğin yoğun bulanık yüzler çoğunlukla aynı zamanda küçüktür; "
        "etkiler birbirine karışır. Neden-sonuç için yüz boyutu sabit tutularak bakılmalıdır.",
        "",
        f"| Öznitelik | Değer | Yüz | Recall @{threshold} | Recall (tüm tespitler) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        if r["faces"] and r["group"] in ATTRIBUTE_KEYS:
            lines.append(f"| {r['group']} | {r['bin']} | {r['faces']} | {pct(r[f'recall@{threshold}'])} | "
                         f"{pct(r['recall@all'])} |")
    lines += [
        "",
        "## Dosyalar",
        "",
        "| Dosya | İçerik |",
        "|---|---|",
        "| `../params.json` | deney parametreleri, ortam, süre |",
        "| `../detections.csv`, `../predictions/` | bütün tespitler (CSV ve resmî gönderim formatı) |",
        "| `metrics.json` | bu rapordaki bütün sayılar |",
        "| `pr_curves.png`, `pr_curve_<alt küme>.csv` | PR eğrileri (1000 eşik; ham skor karşılığıyla) |",
        "| `breakdown_hard_ap.csv`, `breakdown_hard.csv`, `breakdown_hard.png` | Hard kırılımları |",
        "| `../viz/index.html` | GT–tahmin karşılaştırmalı görseller (`widerface_visualize.py`) |",
        "| `../../experiments.md` | bütün deneylerin karşılaştırma tablosu |",
    ]
    lines += [
        "",
        "## Notlar",
        "",
        "- AP değerleri resmî MATLAB değerlendirmesinin birebir Python karşılığıyla hesaplandı "
        "(IoU ≥ 0.5, 1000 eşik, skor normalizasyonu, alt küme dışı yüzler yok sayılır).",
        f"- Precision/Recall/F1, ham skor ≥ {threshold} olan tespitlerle aynı eşleştirme kurallarıyla hesaplandı. "
        "Etiketlenmemiş gerçek yüzlere düşen tespitler yanlış pozitif sayılır; precision bu yüzden kötümserdir.",
        "- \"En iyi F1\" eşiği val setinin kendisinde seçildi; iyimser bir üst sınırdır, eşik seçimi için "
        "ayrı bir veriyle doğrulanmalıdır.",
        "- Resmî Hard alt kümesi 10 px altındaki yüzleri neredeyse tamamen dışarıda bırakır (val'de 1 yüz); "
        "bu yüzler yok sayıldığından ne recall'u düşürür ne de onlara düşen tespitler yanlış pozitif sayılır.\n"
        "- Hard listesinde, görüntü dışında başlayan hatalı bir kutu var "
        "(39_Ice_Skating_iceskiing_39_583, x=1026, w=−2). Hiçbir tespit onunla eşleşemez; resmî değerlendirmede de "
        "böyledir (etkisi ≤ 1/31958 recall).",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="outputs/widerface/<run> deney adı")
    parser.add_argument("--operating-threshold", type=float, default=OPERATING_THRESHOLD,
                        help="P/R/F1 için ham skor eşiği (varsayılan 0.5, yoklama sistemindeki değer)")
    parser.add_argument("--self-test", action="store_true", help="değerlendiriciyi yapay verilerle sına")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(0 if self_test() else 1)
    if not args.run:
        parser.error("--run gerekli (ya da --self-test)")

    run_dir = RESULTS_DIR / args.run
    params = json.loads((run_dir / "params.json").read_text(encoding="utf-8"))
    out_dir = run_dir / "eval"
    out_dir.mkdir(exist_ok=True)

    images = load_ground_truth()
    preds = load_predictions(args.run, images)
    all_scores = np.concatenate([p[:, 4] for p in preds if len(p)])
    score_min, score_max = float(all_scores.min()), float(all_scores.max())
    print(f"{len(images)} görüntü, {len(all_scores)} tespit; skor aralığı {score_min:.4f}–{score_max:.4f}")

    results, metrics_subsets = {}, {}
    for s in SUBSETS:
        r = evaluate_subset(images, preds, s, score_min, score_max)
        results[s] = r
        metrics_subsets[s] = {"faces": r["faces"], "ap": round(r["ap"], 5),
                              "operating_point": operating_point(r, args.operating_threshold),
                              "best_f1": best_f1(r, score_min, score_max),
                              "max_recall": round(float(r["recall"][-1]), 4)}
        print(f"  {s:<6} AP {r['ap'] * 100:6.2f}  | @{args.operating_threshold}: "
              f"{metrics_subsets[s]['operating_point']}")

    rows = breakdowns(images, results["hard"], args.operating_threshold)
    print("\n  Hard kırılımları (AP, resmî değil):")
    ap_rows = ap_breakdowns(images, preds, score_min, score_max, args.operating_threshold)
    metrics = {
        "run": args.run,
        "evaluated": datetime.now().isoformat(timespec="seconds"),
        "detector": params["detector"],
        "protocol": {
            "name": "WIDER FACE resmî değerlendirme (eval_tools/evaluation.m), Python karşılığı",
            "ground_truth": (GT_DIR / "wider_face_val.mat").relative_to(wd.ROOT).as_posix(),
            "subset_lists": [f"wider_{s}_val.mat" for s in SUBSETS],
            "iou_threshold": IOU_THRESHOLD, "threshold_count": THRESH_NUM,
            "score_normalization": {"min": score_min, "max": score_max},
            "ap": "VOC tüm noktalı interpolasyon (VOCap.m)",
            "box_overlap": "+1 piksel kuralı (boxoverlap.m)",
        },
        "operating_threshold_raw_score": args.operating_threshold,
        "subsets": metrics_subsets,
        "map_unofficial": round(float(np.mean([metrics_subsets[s]["ap"] for s in SUBSETS])), 5),
        "hard_breakdowns_recall": rows,
        "hard_breakdowns_ap_unofficial": ap_rows,
        "published_reference": PUBLISHED,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csvs(results, score_min, score_max, rows, out_dir)
    with open(out_dir / "breakdown_hard_ap.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ap_rows[0]))
        writer.writeheader()
        writer.writerows(ap_rows)
    plot_pr(results, args.run, out_dir / "pr_curves.png")
    plot_breakdown(rows, args.operating_threshold, out_dir / "breakdown_hard.png")
    (out_dir / "summary.md").write_text(summary_markdown(metrics, rows, ap_rows, args.operating_threshold, params),
                                        encoding="utf-8")
    update_registry(metrics, params)
    print(f"\nmAP (resmî değil): {metrics['map_unofficial'] * 100:.2f}")
    print(f"Çıktılar: {out_dir}")
    print(f"Deney tablosu: {RESULTS_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
