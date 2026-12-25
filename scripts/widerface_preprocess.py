"""
Deney 6 — Görüntü ön işleme yöntemlerinin SCRFD performansına etkisi (WIDER FACE val).

    python scripts/widerface_preprocess.py check     # hattın ve dönüşümlerin doğrulanması
    python scripts/widerface_preprocess.py run       # bütün koşullar: tespit + resmî değerlendirme (uzun sürer)
    python scripts/widerface_preprocess.py compare   # referansa göre eşleştirilmiş farklar, alt analizler, rapor

Her yöntem TEK BAŞINA uygulanır (birleştirme yok). Her koşulun ön işlemesiz bir referansı vardır:
  orijinal kaynak        -> temel deney (scrfd10g_640_val)
  %25 kaynak, 640 girdi  -> Deney 1 A_640_s025
  %25 kaynak, kaynak çözünürlükte (native) -> Deney 1 B_native_s025 (gerçek çözünürlük üst referansları:
                            B_native_s050, B_native_s100)
Düşük çözünürlüklü kaynak, Deney 1'deki gibi orijinalden tek adımda INTER_AREA ile %25'e küçültülerek üretilir
(WIDER'da doğal düşük çözünürlüklü görüntü yok). Yöntem bu düşük çözünürlüklü görüntüye uygulanır.

Parametreler sonuçlar görülmeden, OpenCV belgelerindeki varsayılan/yaygın değerlerden sabitlendi (val'de ayar yok):
  CLAHE       LAB L kanalında, clipLimit 2.0, tileGridSize 8×8
  Keskinleştirme  unsharp mask: Gauss σ = 1.0, miktar 1.0 (çıktı = 2·görüntü − bulanık)
  Gürültü azaltma cv2.fastNlMeansDenoisingColored(h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)
  Büyütme     ×2 ve ×4; INTER_LINEAR ve INTER_CUBIC (%25 kaynaktan)

Piksel yöntemlerinde geometri değişmez; büyütmede tahminler eksen başına toplam gerçek ölçekle orijinal
koordinatlara geri çevrilir ve resmî GT değişmeden kullanılır. SCRFD ayarları temel deneyle aynıdır.
Mevcut dosyalar değişmez; çıktılar outputs/widerface/exp6_preprocessing/ altına yazılır.
"""

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import face_models as fm
import widerface_data as wd
from widerface_detect import (DEFAULT_INPUT_SIZE, EVAL_SCORE_THRESHOLD, NMS_THRESHOLD, RESULTS_DIR, build_csv,
                              file_sha256, write_prediction)
from widerface_experiment import make_detector, network_input, resize_from_original, to_original

ROOT = Path(__file__).resolve().parents[1]
EXP6 = "exp6_preprocessing"
OUT = RESULTS_DIR / EXP6
SEED = 2026
OP = 0.5

CLAHE_PARAMS = {"color_space": "LAB, yalnızca L kanalı", "clipLimit": 2.0, "tileGridSize": [8, 8]}
SHARPEN_PARAMS = {"method": "unsharp mask", "gaussian_sigma": 1.0, "amount": 1.0,
                  "formula": "çıktı = (1 + miktar)·görüntü − miktar·GaussianBlur(görüntü, σ)"}
DENOISE_PARAMS = {"method": "cv2.fastNlMeansDenoisingColored", "h": 3, "hColor": 3, "templateWindowSize": 7,
                  "searchWindowSize": 21}
INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}

REF_ORIG = "scrfd10g_640_val"
REF_S025 = "exp1_resolution/A_640_s025"
REF_S025_NATIVE = "exp1_resolution/B_native_s025"

# ad, aile, kaynak ölçeği, yöntem, yöntem parametresi, mod, referans koşusu
CONDITIONS = [
    ("orig_clahe", "CLAHE", 1.0, "clahe", None, "fixed640", REF_ORIG),
    ("orig_sharpen", "Keskinleştirme", 1.0, "sharpen", None, "fixed640", REF_ORIG),
    ("orig_denoise", "Gürültü azaltma", 1.0, "denoise", None, "fixed640", REF_ORIG),
    ("s025_clahe", "CLAHE", 0.25, "clahe", None, "fixed640", REF_S025),
    ("s025_sharpen", "Keskinleştirme", 0.25, "sharpen", None, "fixed640", REF_S025),
    ("s025_denoise", "Gürültü azaltma", 0.25, "denoise", None, "fixed640", REF_S025),
    ("s025_up2_linear", "Büyütme", 0.25, "upscale", (2, "linear"), "fixed640", REF_S025),
    ("s025_up2_cubic", "Büyütme", 0.25, "upscale", (2, "cubic"), "fixed640", REF_S025),
    ("s025_up4_linear", "Büyütme", 0.25, "upscale", (4, "linear"), "fixed640", REF_S025),
    ("s025_up4_cubic", "Büyütme", 0.25, "upscale", (4, "cubic"), "fixed640", REF_S025),
    ("s025_native_up2_linear", "Büyütme (native)", 0.25, "upscale", (2, "linear"), "native", REF_S025_NATIVE),
    ("s025_native_up2_cubic", "Büyütme (native)", 0.25, "upscale", (2, "cubic"), "native", REF_S025_NATIVE),
    ("s025_native_up4_cubic", "Büyütme (native)", 0.25, "upscale", (4, "cubic"), "native", REF_S025_NATIVE),
]
UPPER_REFS = {(2, "native"): "exp1_resolution/B_native_s050", (4, "native"): "exp1_resolution/B_native_s100"}
SAMPLE = "2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_687.jpg"


# --------------------------------------------------------------------------
# Yöntemler
# --------------------------------------------------------------------------

_CLAHE = cv2.createCLAHE(clipLimit=CLAHE_PARAMS["clipLimit"], tileGridSize=tuple(CLAHE_PARAMS["tileGridSize"]))


def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = _CLAHE.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_sharpen(img):
    blur = cv2.GaussianBlur(img, (0, 0), SHARPEN_PARAMS["gaussian_sigma"])
    a = SHARPEN_PARAMS["amount"]
    return cv2.addWeighted(img, 1 + a, blur, -a, 0)


def apply_denoise(img):
    p = DENOISE_PARAMS
    return cv2.fastNlMeansDenoisingColored(img, None, p["h"], p["hColor"], p["templateWindowSize"], p["searchWindowSize"])


PIXEL = {"clahe": apply_clahe, "sharpen": apply_sharpen, "denoise": apply_denoise}


def transform(original, scale, method, arg):
    """Döndürür: (ön işleme öncesi görüntü (aynı çözünürlükte), modele giden görüntü, sx, sy) — sx/sy toplam ölçek."""
    low, sx, sy = resize_from_original(original, scale)
    if method in PIXEL:
        return low, PIXEL[method](low), sx, sy
    if method == "upscale":
        f, interp = arg
        h, w = low.shape[:2]
        up = cv2.resize(low, (round(w * f), round(h * f)), interpolation=INTERP[interp])
        oh, ow = original.shape[:2]
        return low, up, up.shape[1] / ow, up.shape[0] / oh
    if method is None:
        return low, low, sx, sy
    raise ValueError(method)


def lap_var(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detail_stats(ref, out, boxes, sx, sy):
    """GT yüz kutularında Laplacian varyansı oranı (yöntem / ön işlemesiz), aynı çözünürlükte. Küçük: √alan < 32 (orijinal)."""
    gr, go = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    small, alln = [], []
    for x, y, w, h in boxes:
        x0, y0 = int(round(x * sx)), int(round(y * sy))
        x1, y1 = int(round((x + w) * sx)), int(round((y + h) * sy))
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        a, b = lap_var(gr[y0:y1, x0:x1]), lap_var(go[y0:y1, x0:x1])
        if a <= 1e-6:
            continue
        r = b / a
        alln.append(r)
        if w * h < 32 ** 2:
            small.append(r)
    mse = np.mean((ref.astype(np.float64) - out.astype(np.float64)) ** 2)
    return {"psnr_vs_unprocessed": float("inf") if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 3),
            "lap_ratio_small_median": float(np.median(small)) if small else None, "n_small": len(small),
            "lap_ratio_all_median": float(np.median(alln)) if alln else None, "n_all": len(alln)}


def rms_contrast(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std() / 255.0)


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------

def cmd_check(args):
    ort.set_default_logger_severity(3)
    records = wd.load_annotations("val")
    sample = random.Random(SEED).sample(records, args.n)
    res, ok_all = {"images": len(sample), "tests": {}}, True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        res["tests"][name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    dets = {m: make_detector(m) for m in ("fixed640", "native")}
    for label, scale, mode, ref in (("orijinal, 640", 1.0, "fixed640", REF_ORIG), ("%25, 640", 0.25, "fixed640", REF_S025),
                                    ("%25, native", 0.25, "native", REF_S025_NATIVE)):
        same = 0
        with tempfile.TemporaryDirectory() as tmp:
            for r in sample:
                original = cv2.imread(str(wd.image_dir("val") / r["file"]))
                _, img, sx, sy = transform(original, scale, None, None)
                p = Path(tmp) / "p.txt"
                write_prediction(p, Path(r["file"]).stem, to_original(dets[mode].detect(img), sx, sy))
                same += p.read_bytes() == (RESULTS_DIR / ref / "predictions" / Path(r["file"]).with_suffix(".txt")).read_bytes()
        report(f"ön işlemesiz hat = referans ({label})", same == len(sample),
               f"{same}/{len(sample)} görüntüde tahmin dosyası {ref} ile bayt bayt aynı")
    shape_ok, det_ok = True, True
    for r in sample[:10]:
        original = cv2.imread(str(wd.image_dir("val") / r["file"]))
        for scale in (1.0, 0.25):
            for m in PIXEL:
                ref, a, _, _ = transform(original, scale, m, None)
                _, b, _, _ = transform(original, scale, m, None)
                shape_ok &= a.shape == ref.shape and a.dtype == np.uint8
                det_ok &= np.array_equal(a, b)
    report("piksel yöntemleri geometriyi değiştirmiyor", shape_ok, "çıktı boyutu ve türü = girdi (uint8, aynı H×W×3)")
    report("deterministik", det_ok, "aynı görüntü iki kez -> aynı pikseller (CLAHE, keskinleştirme, gürültü azaltma)")
    geo_ok, max_err = True, 0.0
    for r in sample[:10]:
        original = cv2.imread(str(wd.image_dir("val") / r["file"]))
        oh, ow = original.shape[:2]
        for f in (2, 4):
            low, up, sx, sy = transform(original, 0.25, "upscale", (f, "cubic"))
            geo_ok &= up.shape[1] == round(low.shape[1] * f) and up.shape[0] == round(low.shape[0] * f)
            box = np.array([[100.0, 50.0, 180.0, 140.0]])
            fwd = box * [sx, sy, sx, sy]
            back = to_original([{"box": fwd[0].tolist(), "score": 1.0, "kps": np.zeros((5, 2))}], sx, sy)[0]["box"]
            max_err = max(max_err, float(np.abs(np.array(back) - box[0]).max()))
    report("büyütme geometrisi", geo_ok and max_err < 1e-9,
           f"büyütülmüş boyut = round(düşük çözünürlük × f); ileri-geri koordinat dönüşümü hatası {max_err:.1e} px")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {OUT / 'check.json'}")
    if not ok_all:
        raise SystemExit("Doğrulama başarısız; deney başlatılmamalı.")


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def method_params(method, arg):
    return {"clahe": CLAHE_PARAMS, "sharpen": SHARPEN_PARAMS, "denoise": DENOISE_PARAMS}.get(method) or \
        {"factor": arg[0], "interpolation": f"cv2.INTER_{arg[1].upper()}"}


def run_condition(cond, say):
    name, family, scale, method, arg, mode, ref = cond
    out_dir = OUT / name
    records = wd.load_annotations("val")
    gt = {im["file"]: im for im in __import__("widerface_eval").load_ground_truth()}
    detector = make_detector(mode)
    params = {
        "experiment": f"{EXP6}/{name}", "family": family,
        "dataset": {"name": "WIDER FACE", "split": "val", "images": len(records)},
        "detector": {"name": "SCRFD-10GF (InsightFace buffalo_l det_10g)",
                     "weights": fm.DETECTOR_PATH.relative_to(wd.ROOT).as_posix(),
                     "weights_sha256": file_sha256(fm.DETECTOR_PATH),
                     "input_size": DEFAULT_INPUT_SIZE if mode == "fixed640" else "kaynak (32'nin katına dolgu)",
                     "input_mode": mode,
                     "preprocessing": "face_models.SCRFD (640, en-boy korunur)" if mode == "fixed640"
                     else "SCRFDNative (yeniden boyutlandırma yok)",
                     "score_threshold": EVAL_SCORE_THRESHOLD, "nms": f"cv2.dnn.NMSBoxes, IoU > {NMS_THRESHOLD}",
                     "nms_threshold": NMS_THRESHOLD},
        "image_transform": {"source": "orijinal" if scale == 1.0 else
                            f"orijinalden tek adımda INTER_AREA ile %{round(100 * scale)}",
                            "method": method, "params": method_params(method, arg),
                            "coordinates": "piksel yönteminde değişmez" if method in PIXEL else
                            "tahminler eksen başına toplam gerçek ölçekle orijinal koordinatlara geri çevrilir"},
        "reference_run": ref,
        "environment": {"python": platform.python_version(), "onnxruntime": ort.__version__, "opencv": cv2.__version__},
    }
    params_path = out_dir / "params.json"
    if params_path.exists():
        prev = json.loads(params_path.read_text(encoding="utf-8"))
        if any(prev.get(k) != params[k] for k in ("dataset", "detector", "image_transform")):
            raise SystemExit(f"{out_dir} farklı parametrelerle oluşturulmuş; üzerine yazılmadı.")
        params["started"] = prev.get("started")
    else:
        params["started"] = datetime.now().isoformat(timespec="seconds")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    info_path = out_dir / "image_info.jsonl"
    t0, done, skipped = time.time(), 0, 0
    say(f"{name}: başladı ({family}, kaynak %{round(100 * scale)}, {mode})")
    for n, r in enumerate(records, 1):
        pred_path = out_dir / "predictions" / Path(r["file"]).with_suffix(".txt")
        if pred_path.exists():
            skipped += 1
            continue
        original = cv2.imread(str(wd.image_dir("val") / r["file"]))
        t = time.perf_counter()
        before, img, sx, sy = transform(original, scale, method, arg)
        t_pre = time.perf_counter() - t
        t = time.perf_counter()
        dets = detector.detect(img)
        t_det = time.perf_counter() - t
        write_prediction(pred_path, Path(r["file"]).stem, to_original(dets, sx, sy))
        row = {"image": r["file"], "orig_w": original.shape[1], "orig_h": original.shape[0], "in_w": img.shape[1],
               "in_h": img.shape[0], "sx": sx, "sy": sy, "contrast_rms_original": round(rms_contrast(original), 5),
               "preprocess_ms": round(1000 * t_pre, 2), "detect_ms": round(1000 * t_det, 1)}
        if method in PIXEL:
            bsx, bsy = before.shape[1] / original.shape[1], before.shape[0] / original.shape[0]
            row.update(detail_stats(before, img, gt[r["file"]]["boxes"][gt[r["file"]]["valid"]["hard"]], bsx, bsy))
        if mode == "native":
            row["net_w"], row["net_h"], _ = network_input(mode, detector, (img.shape[1], img.shape[0]))
        with open(info_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if r["file"] == SAMPLE:
            (out_dir / "samples").mkdir(exist_ok=True)
            cv2.imwrite(str(out_dir / "samples" / f"{Path(SAMPLE).stem}.png"), img)
        done += 1
        if n % 200 == 0 or n == len(records):
            rate = (time.time() - t0) / max(done, 1)
            say(f"{name}: {n}/{len(records)} (%{100 * n / len(records):.0f}) — {1000 * rate:.0f} ms/görüntü, "
                f"kalan ≈ {rate * (len(records) - n) / 60:.1f} dk")
    rows = {}
    for line in info_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["image"]] = row
    with open(out_dir / "image_info.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for v in rows.values() for k in v))
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows[r["file"]] for r in records)
    total = build_csv(out_dir, records, "val")
    vals = list(rows.values())
    params["finished"] = datetime.now().isoformat(timespec="seconds")
    params["timing_ms_per_image"] = {"preprocess_median": round(float(np.median([v["preprocess_ms"] for v in vals])), 2),
                                     "detect_median": round(float(np.median([v["detect_ms"] for v in vals])), 1)}
    params["total_detections"] = total
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    say(f"{name}: tespit bitti — {total} tespit")


def cmd_run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    chk = OUT / "check.json"
    if not chk.exists() or not all(t["ok"] for t in json.loads(chk.read_text(encoding="utf-8"))["tests"].values()):
        raise SystemExit("Önce `python scripts/widerface_preprocess.py check` başarıyla çalışmalı.")
    ort.set_default_logger_severity(3)
    log = open(OUT / "progress.log", "a", encoding="utf-8")

    def say(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    todo = [c for c in CONDITIONS if not args.only or c[0] in args.only]
    say(f"Deney 6 başladı — {len(todo)} koşul")
    for i, cond in enumerate(todo, 1):
        say(f"--- koşul {i}/{len(todo)}: {cond[0]}")
        run_condition(cond, say)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "widerface_eval.py"), "--run", f"{EXP6}/{cond[0]}"],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            say(r.stderr[-1500:])
            raise SystemExit(f"{cond[0]}: değerlendirme başarısız")
        m = json.loads((OUT / cond[0] / "eval" / "metrics.json").read_text(encoding="utf-8"))
        say(f"{cond[0]}: AP " + " ".join(f"{s} {m['subsets'][s]['ap']:.4f}" for s in ("easy", "medium", "hard")))
    say("Deney 6 tespitleri tamamlandı. Karşılaştırma: python scripts/widerface_preprocess.py compare")


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

def cmd_compare(args):
    from widerface_compare import ci, contributions, prf, voc_ap_batch
    from widerface_eval import SUBSETS, evaluate_subset, load_ground_truth, load_predictions
    from widerface_size_groups import SCHEMES, bootstrap as group_bootstrap, group_eval

    out = OUT / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    n = len(images)
    W = np.random.default_rng(args.seed).multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    faces_per = {s: np.array([len(im["valid"][s]) for im in images], np.float32) for s in SUBSETS}
    # Kontrast çeyrekleri (orijinal görüntünün RMS kontrastı; koşuldan bağımsız)
    info0 = {r["image"]: r for r in csv.DictReader(open(OUT / CONDITIONS[0][0] / "image_info.csv", encoding="utf-8"))}
    contrast = np.array([float(info0[im["file"]]["contrast_rms_original"]) for im in images])
    q_edges = np.quantile(contrast, [0, 0.25, 0.5, 0.75, 1])
    quart = np.clip(np.searchsorted(q_edges[1:-1], contrast, side="right"), 0, 3)
    illum_ext = [np.array([g for g in im["valid"]["hard"] if im["attrs"]["illumination"][g] == 1], int) for im in images]

    cache = {}

    def evaluate(run):
        if run in cache:
            return cache[run]
        preds = load_predictions(run, images)
        scores = np.concatenate([p[:, 4] for p in preds if len(p)])
        smin, smax = float(scores.min()), float(scores.max())
        e = {"point": {}, "boot": {}, "quart": {}, "groups": {}}
        for s in SUBSETS:
            res = evaluate_subset(images, preds, s, smin, smax)
            C, tp, prop = contributions(res, smin, smax, OP)
            f = faces_per[s]
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            e["point"][s] = {"ap": res["ap"], "precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0])}
            num, den, fb = W @ C[:, :, 1], W @ C[:, :, 0], W @ f
            with np.errstate(divide="ignore", invalid="ignore"):
                apb = voc_ap_batch(num / fb[:, None], num / den)
            pb, rb, f1b = prf(W @ tp, W @ prop, fb)
            e["boot"][s] = {"ap": apb, "precision": pb, "recall": rb, "f1": f1b}
            if s == "hard":
                # kontrast çeyrekleri: görüntü başına bulunan/yüz -> bootstrap
                found = np.array([0 if info is None else
                                  sum(1 for g in im["valid"]["hard"] if info["found_by"][g] >= 0 and
                                      info["scores"][info["found_by"][g]] >= OP) for im, info in zip(images, res["per_image"])],
                                 np.float32)
                for q in range(4):
                    m = (quart == q).astype(np.float32)
                    e["quart"][q] = {"recall": float((found * m).sum() / (f * m).sum()),
                                     "boot": (W @ (found * m)) / (W @ (f * m))}
                fe = np.array([0 if info is None or not len(ix) else
                               sum(1 for g in ix if info["found_by"][g] >= 0 and info["scores"][info["found_by"][g]] >= OP)
                               for ix, info in zip(illum_ext, res["per_image"])], np.float32)
                te = np.array([len(ix) for ix in illum_ext], np.float32)
                e["illum_ext"] = {"recall": float(fe.sum() / te.sum()), "boot": (W @ fe) / (W @ te), "faces": int(te.sum())}
        e["point"]["map"] = float(np.mean([e["point"][s]["ap"] for s in SUBSETS]))
        e["boot"]["map"] = np.mean([e["boot"][s]["ap"] for s in SUBSETS], axis=0)
        for g, lo, hi, _ in SCHEMES["coco_area"]["groups"]:
            res, C, tp, prop, f, _ = group_eval(images, preds, smin, smax, "area", lo, hi)
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            e["groups"][g] = {"ap": res["ap"], "recall": float(r[0]), "precision": float(p[0]),
                              "boot": group_bootstrap(C, tp, prop, f, W)}
        cache[run] = e
        print(f"  değerlendirildi: {run}")
        return e

    def diff(a, b, path):
        def get(e, boot):
            node = e["boot" if boot else "point"]
            for k in path:
                node = node[k]
            return node
        d = get(a, True) - get(b, True)
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        return {"diff": get(a, False) - get(b, False), "lo": float(lo), "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}

    rows = []
    for name, family, scale, method, arg, mode, ref in CONDITIONS:
        c, r0 = evaluate(f"{EXP6}/{name}"), evaluate(ref)
        row = {"condition": name, "family": family, "source": "orijinal" if scale == 1.0 else "%25", "mode": mode,
               "method": method if method in PIXEL else f"×{arg[0]} {arg[1]}", "reference": ref}
        for s in ("easy", "medium", "hard"):
            row[f"{s}_ap"], row[f"{s}_ap_ref"] = c["point"][s]["ap"], r0["point"][s]["ap"]
            row[f"d_{s}_ap"] = diff(c, r0, (s, "ap"))
        for k in ("precision", "recall", "f1"):
            row[f"hard_{k}"], row[f"hard_{k}_ref"] = c["point"]["hard"][k], r0["point"]["hard"][k]
            row[f"d_hard_{k}"] = diff(c, r0, ("hard", k))
        row["map"], row["map_ref"] = c["point"]["map"], r0["point"]["map"]
        for g in ("küçük", "orta", "büyük"):
            for k in ("ap", "recall"):
                row[f"{g}_{k}"], row[f"{g}_{k}_ref"] = c["groups"][g][k], r0["groups"][g][k]
                dd = c["groups"][g]["boot"][k] - r0["groups"][g]["boot"][k]
                lo, hi = np.nanpercentile(dd, [2.5, 97.5])
                row[f"d_{g}_{k}"] = {"diff": c["groups"][g][k] - r0["groups"][g][k], "lo": float(lo), "hi": float(hi),
                                     "sig": bool(lo > 0 or hi < 0)}
        for q in range(4):
            dd = c["quart"][q]["boot"] - r0["quart"][q]["boot"]
            lo, hi = np.nanpercentile(dd, [2.5, 97.5])
            row[f"q{q + 1}_recall"], row[f"q{q + 1}_recall_ref"] = c["quart"][q]["recall"], r0["quart"][q]["recall"]
            row[f"d_q{q + 1}_recall"] = {"diff": c["quart"][q]["recall"] - r0["quart"][q]["recall"], "lo": float(lo),
                                         "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}
        dd = c["illum_ext"]["boot"] - r0["illum_ext"]["boot"]
        lo, hi = np.nanpercentile(dd, [2.5, 97.5])
        row["illum_ext_recall"], row["illum_ext_recall_ref"] = c["illum_ext"]["recall"], r0["illum_ext"]["recall"]
        row["d_illum_ext_recall"] = {"diff": c["illum_ext"]["recall"] - r0["illum_ext"]["recall"], "lo": float(lo),
                                     "hi": float(hi), "sig": bool(lo > 0 or hi < 0)}
        info = list(csv.DictReader(open(OUT / name / "image_info.csv", encoding="utf-8")))
        if method in PIXEL:
            for k in ("lap_ratio_small_median", "lap_ratio_all_median", "psnr_vs_unprocessed"):
                v = [float(x[k]) for x in info if x.get(k) not in (None, "", "None", "inf")]
                row[k] = float(np.median(v)) if v else None
        row["preprocess_ms_median"] = float(np.median([float(x["preprocess_ms"]) for x in info]))
        upper = UPPER_REFS.get((arg[0], mode)) if method == "upscale" else None
        if upper:
            u = evaluate(upper)
            row["upper_reference"] = upper
            row["hard_ap_upper"] = u["point"]["hard"]["ap"]
            row["küçük_recall_upper"] = u["groups"]["küçük"]["recall"]
            row["d_hard_ap_vs_upper"] = diff(c, u, ("hard", "ap"))
        rows.append(row)
        print(f"  {name:24s} Δ Hard AP {100 * row['d_hard_ap']['diff']:+.2f} [{100 * row['d_hard_ap']['lo']:+.2f}, "
              f"{100 * row['d_hard_ap']['hi']:+.2f}] | Δ küçük R {100 * row['d_küçük_recall']['diff']:+.2f}")
    flat = [{k: (v["diff"] if isinstance(v, dict) else v) for k, v in r.items()} |
            {f"{k}_lo": v["lo"] for k, v in r.items() if isinstance(v, dict)} |
            {f"{k}_hi": v["hi"] for k, v in r.items() if isinstance(v, dict)} for r in rows]
    write_rows(out / "results.csv", flat)
    meta = {"contrast_quartile_edges": q_edges.tolist(), "bootstrap": {"B": args.bootstrap, "seed": args.seed},
            "illumination_extreme_faces": int(sum(len(x) for x in illum_ext))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_forest(rows, out)
    plot_resize(rows, cache, out)
    plot_contrast(rows, out)
    plot_detail(rows, out)
    sample_montage(out)
    report(rows, meta, out)
    print(f"-> {out / 'report.md'}")


def write_rows(path, rows):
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
    return plt


FAMILY_COLORS = {"CLAHE": "#2a78d6", "Keskinleştirme": "#eb6834", "Gürültü azaltma": "#1baf7a", "Büyütme": "#9b59b6",
                 "Büyütme (native)": "#eda100"}


def label_of(r):
    src = "orijinal" if r["source"] == "orijinal" else "%25"
    meth = {"clahe": "CLAHE", "sharpen": "keskinleştirme", "denoise": "gürültü azaltma"}.get(r["method"], r["method"])
    return f"{src} · {meth}" + (" · native" if r["mode"] == "native" else "")


def plot_forest(rows, out):
    from widerface_eval import TEXT, TEXT_2, style_axes
    plt = _plt()
    metrics = (("d_hard_ap", "Δ Hard AP"), ("d_hard_recall", "Δ Hard recall @0.5"), ("d_küçük_ap", "Δ küçük yüz AP"),
               ("d_küçük_recall", "Δ küçük yüz recall @0.5"))
    fig, axes = plt.subplots(1, 4, figsize=(17, 0.42 * len(rows) + 1.8), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, (k, title) in zip(axes, metrics):
        for yi, r in zip(y, rows):
            d = r[k]
            c = FAMILY_COLORS[r["family"]]
            ax.errorbar(100 * d["diff"], yi, xerr=[[100 * (d["diff"] - d["lo"])], [100 * (d["hi"] - d["diff"])]],
                        fmt="o", color=c, ecolor=c, capsize=2, markersize=5)
            ax.text(100 * d["hi"] + 0.15, yi, f"{100 * d['diff']:+.2f}", va="center", fontsize=7, color=TEXT)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xlabel("puan (referansa göre)", color=TEXT)
        style_axes(ax)
    axes[0].set_yticks(y, [label_of(r) for r in rows], fontsize=8)
    fig.suptitle("Her yöntem kendi ön işlemesiz referansına göre (eşleştirilmiş bootstrap %95 aralığı)", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "differences_forest.png", dpi=130)
    plt.close(fig)


def plot_resize(rows, cache, out):
    from widerface_eval import TEXT, style_axes
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, key, title in ((axes[0], "hard", "Hard AP"), (axes[1], "küçük", "Küçük yüz recall @0.5")):
        get = (lambda e: e["point"]["hard"]["ap"]) if key == "hard" else (lambda e: e["groups"]["küçük"]["recall"])
        bars = [("640 · ön işlemesiz\n(model içi LINEAR)", get(cache[REF_S025]), "#6b6b6b")]
        for r in rows:
            if r["family"] == "Büyütme":
                bars.append((f"640 · {r['method']}", get(cache[f"{EXP6}/{r['condition']}"]), "#9b59b6"))
        bars.append(("native · ön işlemesiz", get(cache[REF_S025_NATIVE]), "#6b6b6b"))
        for r in rows:
            if r["family"] == "Büyütme (native)":
                bars.append((f"native · {r['method']}", get(cache[f"{EXP6}/{r['condition']}"]), "#eda100"))
        for up in ("exp1_resolution/B_native_s050", "exp1_resolution/B_native_s100"):
            if up in cache:
                bars.append((f"native · gerçek %{50 if 's050' in up else 100}\n(üst referans)", get(cache[up]), "#1baf7a"))
        x = np.arange(len(bars))
        ax.bar(x, [100 * b[1] for b in bars], color=[b[2] for b in bars], width=0.7)
        for xi, b in zip(x, bars):
            ax.text(xi, 100 * b[1] + 0.8, f"{100 * b[1]:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, [b[0] for b in bars], rotation=60, ha="right", fontsize=7.5)
        ax.set_ylabel("%", color=TEXT)
        ax.set_title(f"%25 kaynak: {title}", color=TEXT, fontsize=10)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "resize_comparison.png", dpi=130)
    plt.close(fig)


def plot_contrast(rows, out):
    from widerface_eval import TEXT, TEXT_2, style_axes
    plt = _plt()
    sel = [r for r in rows if r["family"] in ("CLAHE", "Keskinleştirme", "Gürültü azaltma")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, src in zip(axes, ("orijinal", "%25")):
        for r in [x for x in sel if x["source"] == src]:
            d = [r[f"d_q{q}_recall"] for q in range(1, 5)]
            xs = np.arange(1, 5) + {"CLAHE": -0.15, "Keskinleştirme": 0, "Gürültü azaltma": 0.15}[r["family"]]
            ax.errorbar(xs, [100 * v["diff"] for v in d], yerr=[[100 * (v["diff"] - v["lo"]) for v in d],
                                                                 [100 * (v["hi"] - v["diff"]) for v in d]],
                        fmt="o-", color=FAMILY_COLORS[r["family"]], capsize=2, label=r["family"], markersize=4)
        ax.axhline(0, color=TEXT_2, linewidth=1)
        ax.set_xticks(range(1, 5), ["Ç1\n(en düşük kontrast)", "Ç2", "Ç3", "Ç4\n(en yüksek)"])
        ax.set_title(f"Kaynak: {src} — Δ Hard recall @0.5, kontrast çeyreğine göre", color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    axes[0].set_ylabel("puan (referansa göre)", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "contrast_quartiles.png", dpi=130)
    plt.close(fig)


def plot_detail(rows, out):
    from widerface_eval import TEXT, TEXT_2, style_axes
    plt = _plt()
    sel = [r for r in rows if r.get("lap_ratio_small_median") is not None]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sel))
    v = [r["lap_ratio_small_median"] for r in sel]
    ax.bar(x, v, color=[FAMILY_COLORS[r["family"]] for r in sel], width=0.6)
    for xi, vi in zip(x, v):
        ax.text(xi, vi, f"{vi:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.axhline(1, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_xticks(x, [label_of(r) for r in sel], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Laplacian varyansı oranı (yöntem / ön işlemesiz)", color=TEXT)
    ax.set_title("Küçük yüzlerde ayrıntı (medyan; 1 = değişmedi, < 1 = ayrıntı kaybı)", color=TEXT, fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "face_detail.png", dpi=130)
    plt.close(fig)


def sample_montage(out):
    original = cv2.imread(str(wd.image_dir("val") / SAMPLE))
    h, w = original.shape[:2]
    x0, y0, s = int(w * 0.35), int(h * 0.35), 160
    tiles = []
    for name, family, scale, method, arg, mode, ref in CONDITIONS:
        if method not in PIXEL:
            continue
        p = OUT / name / "samples" / f"{Path(SAMPLE).stem}.png"
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        before, _, _, _ = transform(original, scale, None, None)
        k = img.shape[1] / w
        crop = lambda im: cv2.resize(im[int(y0 * k):int((y0 + s) * k), int(x0 * k):int((x0 + s) * k)], (360, 360),
                                     interpolation=cv2.INTER_NEAREST)
        if not any(t[0] == f"{'orijinal' if scale == 1.0 else '%25'} · ön işlemesiz" for t in tiles):
            tiles.append((f"{'orijinal' if scale == 1.0 else '%25'} · ön işlemesiz", crop(before)))
        tiles.append((label_of({"source": "orijinal" if scale == 1.0 else "%25", "method": method, "mode": mode}), crop(img)))
    views = []
    for label, t in tiles:
        v = cv2.copyMakeBorder(t, 30, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(v, label.replace("ş", "s").replace("ı", "i").replace("ü", "u").replace("ğ", "g").replace("ç", "c")
                    .replace("ö", "o").replace("İ", "I"), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        views.append(v)
    if views:
        rows_ = [np.hstack(views[i:i + 4]) for i in range(0, len(views), 4)]
        wmax = max(r.shape[1] for r in rows_)
        rows_ = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows_]
        cv2.imwrite(str(out / "sample_crops.png"), np.vstack(rows_))


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def report(rows, meta, out):
    check = json.loads((OUT / "check.json").read_text(encoding="utf-8"))
    pc = lambda v, d=2: "–" if v is None else f"{100 * v:.{d}f}"
    fd = lambda d, k=2: f"{100 * d['diff']:+.{k}f} [{100 * d['lo']:+.{k}f}, {100 * d['hi']:+.{k}f}]{' *' if d['sig'] else ''}"
    L = []
    w = L.append
    w("# Deney 6 — Görüntü ön işleme yöntemlerinin SCRFD performansına etkisi")
    w("")
    w(f"Otomatik üretildi: {datetime.now():%Y-%m-%d %H:%M} · `python scripts/widerface_preprocess.py compare` · yorum: [yorum.md](yorum.md)")
    w("")
    w("## Tasarım")
    w("")
    w("| | |")
    w("|---|---|")
    w("| Veri | WIDER FACE val, 3226 görüntü; bütün koşullarda aynı görüntüler, aynı resmî GT ve Easy/Medium/Hard listeleri |")
    w("| Model | SCRFD-10GF, temel deneyle aynı ağırlık, skor ≥ 0.02 kayıt, NMS 0.4; P/R/F1 eşiği 0.5 |")
    w("| Kaynaklar | **orijinal** (≈1024 px) ve **%25** (orijinalden tek adımda INTER_AREA; WIDER'da doğal düşük çözünürlüklü görüntü yok) |")
    w("| Kural | Her yöntem tek başına; her koşul kendi ön işlemesiz referansıyla görüntü düzeyinde eşleştirilmiş olarak karşılaştırılır |")
    w(f"| CLAHE | {CLAHE_PARAMS['color_space']}; clipLimit {CLAHE_PARAMS['clipLimit']}, tileGridSize {CLAHE_PARAMS['tileGridSize'][0]}×{CLAHE_PARAMS['tileGridSize'][1]} |")
    w(f"| Keskinleştirme | unsharp mask, Gauss σ = {SHARPEN_PARAMS['gaussian_sigma']}, miktar {SHARPEN_PARAMS['amount']} ({SHARPEN_PARAMS['formula']}) |")
    w(f"| Gürültü azaltma | `cv2.fastNlMeansDenoisingColored`, h = {DENOISE_PARAMS['h']}, hColor = {DENOISE_PARAMS['hColor']}, şablon {DENOISE_PARAMS['templateWindowSize']}, arama {DENOISE_PARAMS['searchWindowSize']} (OpenCV varsayılanları) |")
    w("| Büyütme | %25 kaynaktan ×2 ve ×4; `INTER_LINEAR` ve `INTER_CUBIC`. 640 girdide model her görüntüyü yine 640'a ölçeklediği için büyütme ağdaki yüz boyutunu **değiştirmez**, yalnızca ara değerleme yolunu değiştirir; bu yüzden ek olarak yeniden boyutlandırmasız (native, Deney 1 Kol B) modda da denendi |")
    w("| Parametre seçimi | Bütün parametreler sonuçlar görülmeden OpenCV belgelerindeki varsayılan/yaygın değerlerden sabitlendi; val'de hiçbir ayar yapılmadı |")
    w("| Koordinatlar | Piksel yöntemlerinde değişmez. Büyütmede tahminler eksen başına toplam gerçek ölçekle orijinal koordinatlara geri çevrilir; GT değişmez |")
    w(f"| Belirsizlik | Görüntüler üzerinde eşleştirilmiş bootstrap, B = {meta['bootstrap']['B']}, tohum {meta['bootstrap']['seed']}; [ ] = %95 aralık; * = aralık 0'ı içermiyor |")
    w("")
    w("**Doğrulama (`check`):** " + "; ".join(f"{k}: {'PASS' if t['ok'] else 'FAIL'}" for k, t in check["tests"].items()))
    w("")
    w("## Sonuçlar: referansa göre farklar")
    w("")
    w("| Koşul | Referans | Hard AP (ref → yöntem) | Δ Hard AP | Δ Easy AP | Δ Medium AP | Δ Hard P | Δ Hard R | Δ Hard F1 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {label_of(r)} | `{r['reference'].split('/')[-1]}` | {pc(r['hard_ap_ref'])} → {pc(r['hard_ap'])} | {fd(r['d_hard_ap'])} | "
          f"{fd(r['d_easy_ap'])} | {fd(r['d_medium_ap'])} | {fd(r['d_hard_precision'])} | {fd(r['d_hard_recall'])} | "
          f"{fd(r['d_hard_f1'])} |")
    w("")
    w("![Farklar](differences_forest.png)")
    w("")
    w("## Küçük yüzler ve düşük çözünürlük (COCO boyut grupları, Deney 2 kuralı)")
    w("")
    w("| Koşul | Küçük AP (ref → yöntem) | Δ küçük AP | Küçük R (ref → yöntem) | Δ küçük R | Δ orta AP | Δ büyük AP |")
    w("|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {label_of(r)} | {pc(r['küçük_ap_ref'])} → {pc(r['küçük_ap'])} | {fd(r['d_küçük_ap'])} | "
          f"{pc(r['küçük_recall_ref'], 1)} → {pc(r['küçük_recall'], 1)} | {fd(r['d_küçük_recall'])} | {fd(r['d_orta_ap'])} | "
          f"{fd(r['d_büyük_ap'])} |")
    w("")
    w("## Büyütme: ara değerleme ve gerçek çözünürlük")
    w("")
    w("| Koşul | Hard AP | Δ ön işlemesiz referansa göre | Gerçek çözünürlük üst referansı | Δ üst referansa göre |")
    w("|---|---|---|---|---|")
    for r in [x for x in rows if x["family"].startswith("Büyütme")]:
        up = f"`{r['upper_reference'].split('/')[-1]}` {pc(r['hard_ap_upper'])}" if r.get("upper_reference") else "– (640 girdide ağ boyutu değişmez)"
        w(f"| {label_of(r)} | {pc(r['hard_ap'])} | {fd(r['d_hard_ap'])} | {up} | "
          f"{fd(r['d_hard_ap_vs_upper']) if r.get('d_hard_ap_vs_upper') else '–'} |")
    w("")
    w("![Büyütme](resize_comparison.png)")
    w("")
    w("## Düşük kontrastlı görüntüler (CLAHE için)")
    w("")
    e = meta["contrast_quartile_edges"]
    w(f"Kontrast = orijinal görüntünün gri tonlarının standart sapması / 255. Çeyrek sınırları: "
      f"{e[0]:.3f} | {e[1]:.3f} | {e[2]:.3f} | {e[3]:.3f} | {e[4]:.3f}. Hard recall @0.5, referansa göre fark. Ayrıca "
      f"\"aşırı aydınlatma\" etiketli {meta['illumination_extreme_faces']} Hard yüz.")
    w("")
    w("| Koşul | Δ R Ç1 (en düşük kontrast) | Δ R Ç2 | Δ R Ç3 | Δ R Ç4 | Δ R, aşırı aydınlatma |")
    w("|---|---|---|---|---|---|")
    for r in [x for x in rows if x["method"] in PIXEL]:
        w(f"| {label_of(r)} | " + " | ".join(fd(r[f"d_q{q}_recall"]) for q in range(1, 5)) + f" | {fd(r['d_illum_ext_recall'])} |")
    w("")
    w("![Kontrast](contrast_quartiles.png)")
    w("")
    w("## Yüz ayrıntısı (gürültü azaltma ve keskinleştirme ayrıntıyı nasıl değiştiriyor?)")
    w("")
    w("GT yüz kutularının içinde Laplacian varyansı (yüksek frekanslı ayrıntının ölçüsü), aynı çözünürlükteki ön işlemesiz "
      "görüntüye oranı; görüntü başına medyan, sonra görüntüler üzerinden medyan. PSNR: ön işlemesiz görüntüye göre.")
    w("")
    w("| Koşul | Küçük yüz ayrıntı oranı | Bütün yüzler ayrıntı oranı | PSNR (dB, medyan) | Ön işleme süresi (ms, medyan) |")
    w("|---|---|---|---|---|")
    for r in [x for x in rows if x["method"] in PIXEL]:
        f2 = lambda v: "–" if v is None else f"{v:.2f}"
        w(f"| {label_of(r)} | {f2(r.get('lap_ratio_small_median'))} | {f2(r.get('lap_ratio_all_median'))} | "
          f"{f2(r.get('psnr_vs_unprocessed'))} | {r['preprocess_ms_median']:.1f} |")
    w("")
    w("![Ayrıntı](face_detail.png)")
    w("")
    w("![Örnek](sample_crops.png)")
    w("")
    w("## Dosyalar")
    w("")
    w("`results.csv` (bütün noktalar ve farklar, aralıklarıyla), `meta.json`, `../check.json`, `../progress.log`; her koşulun "
      "klasöründe `params.json`, `image_info.csv` (ön işleme süresi, kontrast, ayrıntı oranı, PSNR), `predictions/`, "
      "`detections.csv`, `eval/`, `samples/`.")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=30)
    c.set_defaults(fn=cmd_check)
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="*", help="yalnızca bu koşullar")
    r.set_defaults(fn=cmd_run)
    m = sub.add_parser("compare")
    m.add_argument("--bootstrap", type=int, default=1000)
    m.add_argument("--seed", type=int, default=SEED)
    m.set_defaults(fn=cmd_compare)
    args = p.parse_args()
    ort.set_default_logger_severity(3)
    args.fn(args)


if __name__ == "__main__":
    main()
