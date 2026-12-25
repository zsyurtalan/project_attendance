"""
Deney 3 — JPEG sıkıştırma kalitesinin SCRFD performansına etkisi (WIDER FACE val).

    python scripts/widerface_jpeg.py check      # kodlama ve hattın doğrulanması (tespit deneyi değil)
    python scripts/widerface_jpeg.py run        # Q100, Q90, Q70, Q50, Q30: tespit + resmî değerlendirme
    python scripts/widerface_jpeg.py compare    # bootstrap, tablolar, grafikler, rapor

Kaynak: WIDER FACE val orijinalleri. 3226 dosyanın hepsi zaten JPEG'tir (IJG standart tablosu, kalite 75, 4:2:0,
baseline). Her orijinal bir kez çözülür (cv2.imread); her kalite seviyesi bu piksellerden TEK ADIMDA kodlanır
(zincirleme yok) ve hemen çözülür. Görüntü boyutu ve GT kutuları değişmez. Kodlanan baytlar diske yazılmaz
(deterministik; dosyaya yazıp okumakla aynıdır — `check` doğrular); her görüntünün bayt boyutu, SHA-256 özeti ve
PSNR'ı image_info.csv'ye yazılır. Birkaç örnek, gerçek .jpg dosyası olarak samples/ altına kaydedilir.

Referans koşul "orijinal" = temel deney (scrfd10g_640_val; dosya yeniden kodlanmadan). SCRFD ayarları temel
deneyle aynıdır (640 girdi, skor ≥ 0.02 kayıt, NMS 0.4). Mevcut dosyalar değiştirilmez; çıktılar
outputs/widerface/exp3_jpeg/ altına yazılır.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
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
from widerface_experiment import SAMPLE_IMAGES

EXP3 = "exp3_jpeg"
BASELINE_RUN = "scrfd10g_640_val"
QUALITIES = (100, 90, 70, 50, 30)
SOURCE_QUALITY = 75
OP = 0.5
SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
ENCODE_PARAMS_BASE = [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
                      cv2.IMWRITE_JPEG_OPTIMIZE, 0, cv2.IMWRITE_JPEG_PROGRESSIVE, 0]


def cond_name(q):
    return f"Q{q:03d}"


def libjpeg_version():
    line = next((l for l in cv2.getBuildInformation().splitlines() if l.strip().startswith("JPEG:")), "")
    return line.split(":", 1)[1].strip() if line else "bilinmiyor"


def encode(original, quality):
    """Orijinal piksellerden tek adımda JPEG kodlama. Döndürür: (baytlar, çözülmüş görüntü)."""
    ok, buf = cv2.imencode(".jpg", original, [cv2.IMWRITE_JPEG_QUALITY, quality] + ENCODE_PARAMS_BASE)
    if not ok:
        raise SystemExit("JPEG kodlanamadı")
    data = buf.tobytes()
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None or decoded.shape != original.shape:
        raise SystemExit(f"Çözülen görüntü boyutu farklı: {None if decoded is None else decoded.shape} ≠ {original.shape}")
    return data, decoded


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)


# IJG standart parlaklık tablosu (doğal sıra) — kalite tahmini için
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)


def ijg_quality(luma_table):
    """Nicemleme tablosuna en yakın IJG kalitesi ve toplam mutlak fark (0 = birebir standart tablo)."""
    t = np.array(luma_table, float)
    best = None
    for q in range(1, 101):
        s = 5000 // q if q < 50 else 200 - 2 * q    # libjpeg jpeg_quality_scaling: tam sayı bölmesi
        ref = np.clip(np.floor((STD_LUMA * s + 50) / 100), 1, 255)
        err = float(np.abs(t - ref).sum())
        if best is None or err < best[1]:
            best = (q, err)
    return best


def jpeg_header(data):
    from PIL import Image, JpegImagePlugin
    with Image.open(io.BytesIO(data)) as im:
        q, err = ijg_quality(im.quantization[0])
        return {"ijg_quality": q, "table_error": err, "sampling": JpegImagePlugin.get_sampling(im),
                "progressive": bool(im.info.get("progressive") or im.info.get("progression"))}


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------

def cmd_check(args):
    records = wd.load_annotations("val")
    rng = np.random.default_rng(SEED)
    sample = [records[i] for i in rng.choice(len(records), args.n, replace=False)]
    results = {"images": len(sample), "libjpeg": libjpeg_version(), "tests": {}}
    ok_all = True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        results["tests"][name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    det, hdr, dims, file_eq = True, [], True, True
    with tempfile.TemporaryDirectory() as tmp:
        for r in sample:
            original = cv2.imread(str(wd.image_dir("val") / r["file"]))
            for q in QUALITIES:
                a, dec = encode(original, q)
                b, _ = encode(original, q)
                det &= a == b
                dims &= dec.shape == original.shape
                h = jpeg_header(a)
                hdr.append((q, h["ijg_quality"], h["table_error"], h["sampling"], h["progressive"]))
                p = Path(tmp) / "x.jpg"
                p.write_bytes(a)
                file_eq &= np.array_equal(cv2.imread(str(p)), dec)
    report("deterministik kodlama", det, "aynı piksel + aynı kalite -> aynı baytlar (iki kez kodlandı)")
    report("boyut değişmiyor", dims, "çözülen görüntü (yükseklik, genişlik, kanal) = orijinal")
    report("bellekte çözme = dosyadan okuma", file_eq,
           "imdecode(baytlar) ile imread(diske yazılmış aynı baytlar) piksel piksel aynı")
    q_ok = all(q == est and err == 0 for q, est, err, _, _ in hdr)
    report("başlıktaki kalite = istenen kalite", q_ok,
           "üretilen dosyaların nicemleme tablosu, istenen kalitenin IJG standart tablosuyla birebir aynı")
    s_ok = all(s == 2 and not prog for _, _, _, s, prog in hdr)
    report("alt örnekleme 4:2:0, baseline", s_ok, "kaynakla aynı (Pillow get_sampling = 2, progressive değil)")

    # Hat: yeniden kodlama olmadan temel deneyin tahminlerini bayt bayt üretiyor mu?
    detector = fm.SCRFD(input_size=DEFAULT_INPUT_SIZE, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
    same = 0
    with tempfile.TemporaryDirectory() as tmp:
        for r in sample:
            original = cv2.imread(str(wd.image_dir("val") / r["file"]))
            p = Path(tmp) / "p.txt"
            write_prediction(p, Path(r["file"]).stem, detector.detect(original))
            base = RESULTS_DIR / BASELINE_RUN / "predictions" / Path(r["file"]).with_suffix(".txt")
            same += p.read_bytes() == base.read_bytes()
    report("hat = temel deney", same == len(sample),
           f"yeniden kodlamasız {same}/{len(sample)} görüntüde tahmin dosyası bayt bayt aynı")

    # Tek adım ile zincirleme kodlama farklıdır (deney tek adımı kullanır)
    original = cv2.imread(str(wd.image_dir("val") / sample[0]["file"]))
    _, d90 = encode(original, 90)
    report("tek adım ≠ zincirleme", encode(original, 50)[0] != encode(d90, 50)[0],
           "Q50(orijinal) ile Q50(Q90(orijinal)) farklı baytlar verir; deney tek adımı kullanır")

    out = RESULTS_DIR / EXP3
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {out / 'check.json'}")
    if not ok_all:
        raise SystemExit("Doğrulama başarısız; deney başlatılmamalı.")


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def condition_params(q, records):
    return {
        "experiment": f"{EXP3}/{cond_name(q)}",
        "dataset": {"name": "WIDER FACE", "split": "val", "images": len(records)},
        "detector": {
            "name": "SCRFD-10GF (InsightFace buffalo_l det_10g)",
            "implementation": "scripts/face_models.py::SCRFD (değiştirilmedi)",
            "weights": fm.DETECTOR_PATH.relative_to(wd.ROOT).as_posix(),
            "weights_sha256": file_sha256(fm.DETECTOR_PATH),
            "input_size": DEFAULT_INPUT_SIZE,
            "preprocessing": "en-boy korunarak uzun kenar 640'a ölçeklenir (face_models.SCRFD), sağ/alt siyah dolgu; "
                             "(piksel-127.5)/128, BGR->RGB",
            "score_threshold": EVAL_SCORE_THRESHOLD,
            "nms": f"cv2.dnn.NMSBoxes, IoU > {NMS_THRESHOLD} bastırılır",
            "nms_threshold": NMS_THRESHOLD,
        },
        "image_transform": {
            "type": "jpeg", "quality": q, "encoder": f"OpenCV {cv2.__version__} imencode ({libjpeg_version()})",
            "chroma_subsampling": "4:2:0 (kaynakla aynı)", "optimize": False, "progressive": False,
            "source": f"orijinal WIDER JPEG'i (IJG Q{SOURCE_QUALITY}, 4:2:0) bir kez çözülür; bu piksellerden tek adımda "
                      "kodlanır (zincirleme yok)",
            "storage": "bellekte kodlanıp çözüldü; diske yazılmadı (aynı baytlar; SHA-256 image_info.csv'de)",
            "geometry": "görüntü boyutu ve GT kutuları değişmez",
        },
        "environment": {"python": platform.python_version(), "onnxruntime": ort.__version__,
                        "opencv": cv2.__version__, "numpy": np.__version__, "provider": "CPUExecutionProvider"},
    }


def run_condition(q, progress):
    name = cond_name(q)
    out_dir = RESULTS_DIR / EXP3 / name
    records = wd.load_annotations("val")
    params = condition_params(q, records)
    params_path = out_dir / "params.json"
    if params_path.exists():
        previous = json.loads(params_path.read_text(encoding="utf-8"))
        if any(previous.get(k) != params[k] for k in ("dataset", "detector", "image_transform")):
            raise SystemExit(f"{out_dir} farklı parametrelerle oluşturulmuş; üzerine yazılmadı.")
        params["started"] = previous.get("started")
    else:
        params["started"] = datetime.now().isoformat(timespec="seconds")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    log = open(out_dir / "run.log", "a", encoding="utf-8")

    def say(message):
        line = f"[{datetime.now():%H:%M:%S}] {name}: {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        progress(line)

    detector = fm.SCRFD(input_size=DEFAULT_INPUT_SIZE, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
    info_path = out_dir / "image_info.jsonl"
    samples = out_dir / "samples"
    say(f"başladı — {len(records)} görüntü, JPEG kalite {q}")
    done, skipped, start = 0, 0, time.time()
    for n, r in enumerate(records, 1):
        pred_path = out_dir / "predictions" / Path(r["file"]).with_suffix(".txt")
        if pred_path.exists():
            skipped += 1
            continue
        src = wd.image_dir("val") / r["file"]
        original = cv2.imread(str(src))
        if original is None:
            raise SystemExit(f"Görüntü okunamadı: {r['file']}")
        t = time.perf_counter()
        data, image = encode(original, q)
        t_enc = time.perf_counter() - t
        t = time.perf_counter()
        detections = detector.detect(image)
        t_det = time.perf_counter() - t
        write_prediction(pred_path, Path(r["file"]).stem, detections)   # koordinat dönüşümü yok (boyut aynı)
        h, w = original.shape[:2]
        with open(info_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"image": r["file"], "w": w, "h": h, "source_bytes": src.stat().st_size,
                                "jpeg_bytes": len(data), "bpp": round(8 * len(data) / (w * h), 4),
                                "psnr_vs_original": round(psnr(original, image), 3),
                                "sha256": hashlib.sha256(data).hexdigest(),
                                "encode_ms": round(1000 * t_enc, 2), "detect_ms": round(1000 * t_det, 1)}) + "\n")
        if r["file"] in SAMPLE_IMAGES:
            samples.mkdir(exist_ok=True)
            (samples / f"{Path(r['file']).stem}.jpg").write_bytes(data)     # gerçek JPEG dosyası (örnek)
        done += 1
        if n % 200 == 0 or n == len(records):
            rate = (time.time() - start) / max(done, 1)
            say(f"{n}/{len(records)} (%{100 * n / len(records):.0f}) — {rate * 1000:.0f} ms/görüntü, "
                f"kalan ≈ {(len(records) - n) * rate / 60:.1f} dk")
    if skipped:
        say(f"{skipped} görüntü önceki çalıştırmada işlenmişti, atlandı.")
    rows = {}
    for line in info_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["image"]] = row
    with open(out_dir / "image_info.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[r["file"]] for r in records)
    total = build_csv(out_dir, records, "val")
    vals = list(rows.values())
    params["finished"] = datetime.now().isoformat(timespec="seconds")
    params["jpeg_stats"] = {
        "bpp_mean": round(float(np.mean([v["bpp"] for v in vals])), 4),
        "psnr_mean": round(float(np.mean([v["psnr_vs_original"] for v in vals])), 3),
        "psnr_median": round(float(np.median([v["psnr_vs_original"] for v in vals])), 3),
        "bytes_ratio_to_source_median": round(float(np.median([v["jpeg_bytes"] / v["source_bytes"] for v in vals])), 4)}
    params["timing_ms_per_image"] = {"detect_median": round(float(np.median([v["detect_ms"] for v in vals])), 1),
                                     "encode_median": round(float(np.median([v["encode_ms"] for v in vals])), 2)}
    params["total_detections"] = total
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    say(f"tespit bitti — {total} tespit; PSNR medyan {params['jpeg_stats']['psnr_median']} dB, "
        f"bpp ort. {params['jpeg_stats']['bpp_mean']}")
    return out_dir


def cmd_run(args):
    out = RESULTS_DIR / EXP3
    out.mkdir(parents=True, exist_ok=True)
    check = out / "check.json"
    if not check.exists() or not all(t["ok"] for t in json.loads(check.read_text(encoding="utf-8"))["tests"].values()):
        raise SystemExit("Önce `python scripts/widerface_jpeg.py check` başarıyla çalışmalı.")
    progress_log = open(out / "progress.log", "a", encoding="utf-8")

    def progress(line):
        progress_log.write(line + "\n")
        progress_log.flush()

    for q in args.qualities:
        run_condition(q, progress)
        name = cond_name(q)
        progress(f"[{datetime.now():%H:%M:%S}] {name}: resmî değerlendirme (widerface_eval.py)")
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "widerface_eval.py"), "--run", f"{EXP3}/{name}"],
                             capture_output=True, text=True, encoding="utf-8")
        if res.returncode != 0:
            progress(res.stderr[-2000:])
            raise SystemExit(f"{name}: değerlendirme başarısız")
        m = json.loads((RESULTS_DIR / EXP3 / name / "eval" / "metrics.json").read_text(encoding="utf-8"))
        aps = " ".join(f"{s} {m['subsets'][s]['ap']:.4f}" for s in ("easy", "medium", "hard"))
        progress(f"[{datetime.now():%H:%M:%S}] {name}: AP {aps}")
    progress(f"[{datetime.now():%H:%M:%S}] Deney 3 tespitleri tamamlandı. "
             "Karşılaştırma: python scripts/widerface_jpeg.py compare")


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

def conditions():
    out = [{"name": "orijinal", "label": f"Orijinal (Q{SOURCE_QUALITY} kaynak)", "quality": None, "run": BASELINE_RUN}]
    for q in QUALITIES:
        out.append({"name": cond_name(q), "label": f"Q{q}", "quality": q, "run": f"{EXP3}/{cond_name(q)}"})
    return out


def cmd_compare(args):
    from widerface_compare import ci, contributions, prf, voc_ap_batch
    from widerface_eval import SUBSETS, evaluate_subset, load_ground_truth, load_predictions, voc_ap
    from widerface_size_groups import SCHEMES, bootstrap as group_bootstrap, group_eval

    t0 = time.time()
    out = RESULTS_DIR / EXP3 / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    n = len(images)
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    faces_per = {s: np.array([len(im["valid"][s]) for im in images], np.float32) for s in SUBSETS}
    conds = conditions()
    print(f"Bootstrap B={args.bootstrap}, tohum={args.seed}")
    for c in conds:
        run_dir = RESULTS_DIR / c["run"]
        official = json.loads((run_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
        preds = load_predictions(c["run"], images)
        scores = np.concatenate([p[:, 4] for p in preds if len(p)])
        smin, smax = float(scores.min()), float(scores.max())
        c["point"], c["boot"], c["groups"] = {}, {}, {}
        for s in SUBSETS:
            res = evaluate_subset(images, preds, s, smin, smax)
            C, tp, prop = contributions(res, smin, smax, OP)
            f = faces_per[s]
            total = C.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ap_check = voc_ap(total[:, 1] / f.sum(), total[:, 1] / total[:, 0])
            if abs(ap_check - res["ap"]) > 1e-7 or abs(res["ap"] - official["subsets"][s]["ap"]) > 1e-5:
                raise SystemExit(f"{c['name']}/{s}: AP resmî değerlendirmeyle uyuşmuyor")
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            c["point"][s] = {"ap": res["ap"], "precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]),
                             "tp": int(tp.sum()), "fp": int(prop.sum() - tp.sum()), "fn": int(f.sum() - tp.sum())}
            num, den, fb = W @ C[:, :, 1], W @ C[:, :, 0], W @ f
            with np.errstate(divide="ignore", invalid="ignore"):
                ap_b = voc_ap_batch(num / fb[:, None], num / den)
            pb, rb, fb1 = prf(W @ tp, W @ prop, fb)
            c["boot"][s] = {"ap": ap_b, "precision": pb, "recall": rb, "f1": fb1}
        c["point"]["map"] = float(np.mean([c["point"][s]["ap"] for s in SUBSETS]))
        c["boot"]["map"] = np.mean([c["boot"][s]["ap"] for s in SUBSETS], axis=0)
        for g, lo, hi, _ in SCHEMES["coco_area"]["groups"]:
            res, C, tp, prop, f, _ = group_eval(images, preds, smin, smax, "area", lo, hi)
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            c["groups"][g] = {"point": {"faces": int(f.sum()), "ap": res["ap"], "precision": float(p[0]),
                                        "recall": float(r[0]), "f1": float(f1[0])},
                              "boot": group_bootstrap(C, tp, prop, f, W)}
        c["jpeg"] = jpeg_stats(c)
        print(f"  {c['name']:9s} AP E/M/H {100 * c['point']['easy']['ap']:.2f} / {100 * c['point']['medium']['ap']:.2f} / "
              f"{100 * c['point']['hard']['ap']:.2f} | Hard P/R/F1 {100 * c['point']['hard']['precision']:.1f} / "
              f"{100 * c['point']['hard']['recall']:.1f} / {100 * c['point']['hard']['f1']:.1f} | "
              f"küçük AP {100 * c['groups']['küçük']['point']['ap']:.2f} | PSNR {c['jpeg']['psnr_median']}")

    rows, diffs, grows = result_tables(conds, ci)
    write_csv(out / "results.csv", rows)
    write_csv(out / "differences.csv", diffs)
    write_csv(out / "size_groups.csv", grows)
    np.savez_compressed(out / "bootstrap_samples.npz",
                        **{f"{c['name']}__{s}__{k}": v for c in conds for s, b in c["boot"].items()
                           for k, v in (b.items() if isinstance(b, dict) else [("ap", b)])})
    plot_main(conds, out, ci)
    plot_groups(conds, out, ci)
    plot_differences(conds, out, ci)
    plot_quality(conds, out)
    sample_montage(out)
    report_md(conds, rows, diffs, grows, out, args)
    print(f"Bitti ({time.time() - t0:.0f} s): {out / 'report.md'}")


def jpeg_stats(c):
    if c["quality"] is None:
        rows = list(csv.DictReader(open(RESULTS_DIR / EXP3 / cond_name(QUALITIES[0]) / "image_info.csv", encoding="utf-8")))
        bpp = [8 * int(r["source_bytes"]) / (int(r["w"]) * int(r["h"])) for r in rows]
        return {"bpp_mean": float(np.mean(bpp)), "psnr_median": None, "psnr_mean": None,
                "bytes_ratio_to_source_median": 1.0,
                "total_mb": sum(int(r["source_bytes"]) for r in rows) / 2 ** 20}
    p = json.loads((RESULTS_DIR / c["run"] / "params.json").read_text(encoding="utf-8"))["jpeg_stats"]
    rows = list(csv.DictReader(open(RESULTS_DIR / c["run"] / "image_info.csv", encoding="utf-8")))
    ps = np.array([float(r["psnr_vs_original"]) for r in rows])
    return {**p, "psnr_p5": float(np.percentile(ps, 5)), "psnr_p95": float(np.percentile(ps, 95)),
            "total_mb": sum(int(r["jpeg_bytes"]) for r in rows) / 2 ** 20}


def result_tables(conds, ci):
    rows, diffs, grows = [], [], []
    ref = conds[0]
    for c in conds:
        row = {"condition": c["name"], "label": c["label"], "quality": c["quality"]}
        for s in ("easy", "medium", "hard"):
            for k in ("ap", "precision", "recall", "f1"):
                row[f"{s}_{k}"] = c["point"][s][k]
                row[f"{s}_{k}_lo"], row[f"{s}_{k}_hi"] = ci(c["boot"][s][k])
            row[f"{s}_tp"], row[f"{s}_fp"], row[f"{s}_fn"] = c["point"][s]["tp"], c["point"][s]["fp"], c["point"][s]["fn"]
        row["map"] = c["point"]["map"]
        row["map_lo"], row["map_hi"] = ci(c["boot"]["map"])
        row.update({f"jpeg_{k}": v for k, v in c["jpeg"].items()})
        rows.append(row)
        if c is not ref:
            d = {"condition": c["name"], "vs": ref["name"]}
            for s in ("easy", "medium", "hard"):
                for k in ("ap", "precision", "recall", "f1"):
                    lo, hi = ci(c["boot"][s][k] - ref["boot"][s][k])
                    d[f"{s}_{k}"] = c["point"][s][k] - ref["point"][s][k]
                    d[f"{s}_{k}_lo"], d[f"{s}_{k}_hi"] = lo, hi
                    d[f"{s}_{k}_sig"] = bool(lo > 0 or hi < 0)
            d["map"] = c["point"]["map"] - ref["point"]["map"]
            d["map_lo"], d["map_hi"] = ci(c["boot"]["map"] - ref["boot"]["map"])
            d["map_sig"] = bool(d["map_lo"] > 0 or d["map_hi"] < 0)
            for g in ("küçük", "orta", "büyük"):
                for k in ("ap", "recall"):
                    lo, hi = ci(c["groups"][g]["boot"][k] - ref["groups"][g]["boot"][k])
                    d[f"{g}_{k}"] = c["groups"][g]["point"][k] - ref["groups"][g]["point"][k]
                    d[f"{g}_{k}_lo"], d[f"{g}_{k}_hi"] = lo, hi
                    d[f"{g}_{k}_sig"] = bool(lo > 0 or hi < 0)
            diffs.append(d)
        for g in ("küçük", "orta", "büyük"):
            gr = {"condition": c["name"], "group": g, **c["groups"][g]["point"]}
            for k in ("ap", "precision", "recall", "f1"):
                gr[f"{k}_lo"], gr[f"{k}_hi"] = ci(c["groups"][g]["boot"][k])
            grows.append(gr)
    return rows, diffs, grows


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# Grafikler
# --------------------------------------------------------------------------

SUBSET_COLORS = {"easy": "#1baf7a", "medium": "#eda100", "hard": "#2a78d6"}
GROUP_COLORS = {"küçük": "#2a78d6", "orta": "#eb6834", "büyük": "#1baf7a"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def lines(ax, conds, series, ci):
    """series: [(etiket, renk, nokta_fn, boot_fn)]. x: koşul sırası (orijinal solda, kalite azalarak)."""
    from widerface_eval import TEXT, style_axes
    x = np.arange(len(conds))
    for label, color, pf, bf in series:
        y = np.array([100 * pf(c) for c in conds])
        lo = np.array([100 * ci(bf(c))[0] for c in conds])
        hi = np.array([100 * ci(bf(c))[1] for c in conds])
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, marker="o", markersize=5, linewidth=2, capsize=3,
                    label=label)
        ax.annotate(f"{y[0]:.1f}", (x[0], y[0]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=8, color=TEXT)
        ax.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=TEXT)
    ax.set_xticks(x, ["Orijinal\n(Q75)"] + [f"Q{c['quality']}" for c in conds[1:]])
    ax.set_xlim(-0.9, len(conds) - 0.1)
    ax.axvspan(-0.5, 0.5, color="#000000", alpha=0.04, linewidth=0)
    style_axes(ax)


def plot_main(conds, out, ci):
    from widerface_eval import TEXT
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    lines(axes[0], conds, [(s.capitalize(), SUBSET_COLORS[s], lambda c, s=s: c["point"][s]["ap"],
                            lambda c, s=s: c["boot"][s]["ap"]) for s in ("easy", "medium", "hard")], ci)
    axes[0].set_title("AP (resmî protokol)", color=TEXT, fontsize=10)
    axes[0].set_ylabel("AP (%)", color=TEXT)
    lines(axes[1], conds, [(k.capitalize() if k != "f1" else "F1", col, lambda c, k=k: c["point"]["hard"][k],
                            lambda c, k=k: c["boot"]["hard"][k])
                           for k, col in (("precision", "#1baf7a"), ("recall", "#2a78d6"), ("f1", "#eb6834"))], ci)
    axes[1].set_title("Hard — Precision / Recall / F1 @ skor ≥ 0.5", color=TEXT, fontsize=10)
    axes[1].set_ylabel("%", color=TEXT)
    for ax in axes:
        ax.set_xlabel("JPEG kalitesi (her biri orijinalden tek adımda; gri bant: referans)", color=TEXT)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "metrics_vs_quality.png", dpi=130)
    plt.close(fig)


def plot_groups(conds, out, ci):
    from widerface_eval import TEXT
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, k, title in ((axes[0], "ap", "AP"), (axes[1], "recall", "Recall @ skor ≥ 0.5")):
        lines(ax, conds, [(g, GROUP_COLORS[g], lambda c, g=g: c["groups"][g]["point"][k],
                           lambda c, g=g: c["groups"][g]["boot"][k]) for g in ("küçük", "orta", "büyük")], ci)
        ax.set_title(f"COCO boyut gruplarında {title} (Deney 2 tanımı)", color=TEXT, fontsize=10)
        ax.set_ylabel("%", color=TEXT)
        ax.set_xlabel("JPEG kalitesi", color=TEXT)
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(out / "size_groups_vs_quality.png", dpi=130)
    plt.close(fig)


def plot_differences(conds, out, ci):
    """Orijinale göre eşleştirilmiş farklar (puan) ve %95 aralıkları; sıfır çizgisi = fark yok."""
    from widerface_eval import TEXT, TEXT_2, style_axes
    plt = _plt()
    ref = conds[0]
    series = [("Hard AP", "#2a78d6", lambda c: c["boot"]["hard"]["ap"], lambda c: c["point"]["hard"]["ap"]),
              ("Hard recall @0.5", "#2a78d6", lambda c: c["boot"]["hard"]["recall"], lambda c: c["point"]["hard"]["recall"]),
              ("Küçük yüz AP", "#eb6834", lambda c: c["groups"]["küçük"]["boot"]["ap"],
               lambda c: c["groups"]["küçük"]["point"]["ap"]),
              ("Küçük yüz recall @0.5", "#eb6834", lambda c: c["groups"]["küçük"]["boot"]["recall"],
               lambda c: c["groups"]["küçük"]["point"]["recall"]),
              ("Easy AP", "#1baf7a", lambda c: c["boot"]["easy"]["ap"], lambda c: c["point"]["easy"]["ap"]),
              ("Hard precision @0.5", "#6b6b6b", lambda c: c["boot"]["hard"]["precision"],
               lambda c: c["point"]["hard"]["precision"])]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), sharex=True, sharey=True)
    x = np.arange(len(conds) - 1)
    for ax, (title, color, bf, pf) in zip(axes.ravel(), series):
        y = np.array([100 * (pf(c) - pf(ref)) for c in conds[1:]])
        b = [100 * (bf(c) - bf(ref)) for c in conds[1:]]
        lo = np.array([ci(v)[0] for v in b])
        hi = np.array([ci(v)[1] for v in b])
        ax.axhline(0, color=TEXT_2, linewidth=1)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, marker="o", markersize=5, linewidth=2, capsize=3)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:+.2f}", (xi, yi), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xticks(x, [f"Q{c['quality']}" for c in conds[1:]])
        ax.set_xlim(-0.4, len(x) - 0.4)
        style_axes(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Orijinale göre fark (puan)", color=TEXT)
    fig.suptitle("Orijinale (Q75 kaynak) göre eşleştirilmiş farklar; hata çubukları %95 bootstrap aralığı",
                 color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "differences_vs_quality.png", dpi=130)
    plt.close(fig)


def plot_quality(conds, out):
    from widerface_eval import TEXT, TEXT_2, style_axes
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(conds))
    labels = ["Orijinal\n(Q75)"] + [f"Q{c['quality']}" for c in conds[1:]]
    bpp = [c["jpeg"]["bpp_mean"] for c in conds]
    axes[0].bar(x, bpp, color="#2a78d6", width=0.6)
    for xi, v in zip(x, bpp):
        axes[0].text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    axes[0].set_ylabel("bit / piksel (ortalama)", color=TEXT)
    axes[0].set_title("Dosya boyutu", color=TEXT, fontsize=10)
    ps = [c["jpeg"]["psnr_median"] for c in conds[1:]]
    axes[1].bar(x[1:], ps, color="#eb6834", width=0.6)
    for xi, v in zip(x[1:], ps):
        axes[1].text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    axes[1].text(0, 1, "referans", ha="center", va="bottom", fontsize=8, color=TEXT_2)
    axes[1].set_ylabel("PSNR, orijinal piksellere göre (dB, medyan)", color=TEXT)
    axes[1].set_title("Bozulma (orijinal = çözülmüş Q75 kaynak)", color=TEXT, fontsize=10)
    for ax in axes:
        ax.set_xticks(x, labels)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "jpeg_stats.png", dpi=130)
    plt.close(fig)


def sample_montage(out):
    """Kalabalık örnek görüntüden bir bölgenin her kalitedeki hâli (gerçek .jpg örneklerinden), 3× büyütülmüş."""
    name = Path(SAMPLE_IMAGES[2]).stem
    original = cv2.imread(str(wd.image_dir("val") / SAMPLE_IMAGES[2]))
    h, w = original.shape[:2]
    y0, x0, size = int(h * 0.35), int(w * 0.35), 160
    tiles = [("Orijinal (Q75)", original)]
    for q in QUALITIES:
        p = RESULTS_DIR / EXP3 / cond_name(q) / "samples" / f"{name}.jpg"
        if p.exists():
            tiles.append((f"Q{q}", cv2.imread(str(p))))
    views = []
    for label, img in tiles:
        v = cv2.resize(img[y0:y0 + size, x0:x0 + size], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        v = cv2.copyMakeBorder(v, 34, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(v, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
        views.append(v)
    views += [np.full_like(views[0], 255)] * ((3 - len(views) % 3) % 3)
    cv2.imwrite(str(out / "sample_crops.png"), np.vstack([np.hstack(views[i:i + 3]) for i in range(0, len(views), 3)]))


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def p(v, d=1):
    return "–" if v is None else f"{100 * v:.{d}f}"


def report_md(conds, rows, diffs, grows, out, args):
    check = json.loads((RESULTS_DIR / EXP3 / "check.json").read_text(encoding="utf-8"))
    fmt = lambda d, k: f"{100 * d[k]:+.2f} [{100 * d[k + '_lo']:+.2f}, {100 * d[k + '_hi']:+.2f}]{' *' if d[k + '_sig'] else ''}"
    label = {c["name"]: c["label"] for c in conds}
    L = []
    w = L.append
    w("# Deney 3 — JPEG sıkıştırma kalitesinin SCRFD performansına etkisi")
    w("")
    w(f"Otomatik üretildi: {datetime.now():%Y-%m-%d %H:%M} · `python scripts/widerface_jpeg.py compare` · "
      "yorum: [yorum.md](yorum.md)")
    w("")
    w("## Tasarım")
    w("")
    w("| | |")
    w("|---|---|")
    w("| Veri | WIDER FACE val, 3226 görüntü; bütün koşullarda aynı görüntüler, aynı GT kutuları, aynı Easy/Medium/Hard listeleri |")
    w(f"| Kaynak | Orijinal val dosyalarının **hepsi zaten JPEG**: IJG standart nicemleme tablosu, kalite **{SOURCE_QUALITY}** (3226/3226 birebir), 4:2:0, baseline |")
    w("| Koşullar | Orijinal (yeniden kodlanmadı; = temel deney) ve Q100, Q90, Q70, Q50, Q30 |")
    w(f"| Kodlama | Orijinal dosya bir kez çözülür; her kalite bu piksellerden **tek adımda** kodlanır (zincirleme yok). OpenCV {cv2.__version__} `imencode` ({check['libjpeg']}), 4:2:0, optimize/progressive kapalı. Görüntü boyutu ve GT kutuları değişmez; tahminler dönüştürülmez |")
    w("| Saklama | Kodlanan baytlar bellekte çözüldü, diske yazılmadı (deterministik; dosyaya yazıp okumakla piksel piksel aynı — doğrulandı). Her görüntünün bayt boyutu, SHA-256 özeti ve PSNR'ı `<koşul>/image_info.csv`'de; örnek gerçek .jpg dosyaları `<koşul>/samples/` |")
    w("| SCRFD | Temel deneyle aynı: SCRFD-10GF, 640 girdi, skor ≥ 0.02 kayıt, NMS 0.4 (OpenCV) |")
    w("| Değerlendirme | Resmî WIDER FACE (IoU ≥ 0.5, 1000 eşik, VOC AP); P/R/F1 ham skor ≥ 0.5; boyut grupları Deney 2'deki COCO tanımı |")
    w(f"| Belirsizlik | Görüntüler üzerinde eşleştirilmiş bootstrap, B = {args.bootstrap}, tohum {args.seed}; [ ] = %95 aralık; * = farkın aralığı 0'ı içermiyor |")
    w("")
    w("**Yorum notu.** Kaynak Q75 olduğu için Q100 ve Q90 \"daha kaliteli\" değildir: Q75'te kaybolan bilgi geri gelmez; "
      "bu kopyalar yalnızca küçük bir ek kayıp ekler. Q100 − orijinal farkı yeniden kodlamanın kendi etkisini ölçer. "
      "Kaynağın altına inen gerçek bozulma Q70, Q50 ve Q30'dadır.")
    w("")
    w(f"### Doğrulama (`python scripts/widerface_jpeg.py check`, {check['images']} görüntü)")
    w("")
    w("| Test | Sonuç | Ayrıntı |")
    w("|---|---|---|")
    for name, t in check["tests"].items():
        w(f"| {name} | {'PASS' if t['ok'] else 'FAIL'} | {t['detail']} |")
    w("")
    w("## Sonuçlar")
    w("")
    w("| Koşul | Easy AP | Medium AP | Hard AP | mAP* | Hard Precision | Hard Recall | Hard F1 | bpp | PSNR (dB, medyan) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ps = r.get("jpeg_psnr_median")
        w(f"| {r['label']} | {p(r['easy_ap'], 2)} [{p(r['easy_ap_lo'], 2)}, {p(r['easy_ap_hi'], 2)}] | "
          f"{p(r['medium_ap'], 2)} [{p(r['medium_ap_lo'], 2)}, {p(r['medium_ap_hi'], 2)}] | "
          f"{p(r['hard_ap'], 2)} [{p(r['hard_ap_lo'], 2)}, {p(r['hard_ap_hi'], 2)}] | {p(r['map'], 2)} | "
          f"{p(r['hard_precision'])} | {p(r['hard_recall'])} | {p(r['hard_f1'])} | {r['jpeg_bpp_mean']:.2f} | "
          f"{'referans' if ps is None else f'{ps:.1f}'} |")
    w("")
    w("\\* mAP = Easy/Medium/Hard AP ortalaması (resmî değil). bpp = bit/piksel (dosya boyutu × 8 / piksel sayısı, ortalama).")
    w("")
    w("Easy ve Medium için P/R/F1 (skor ≥ 0.5):")
    w("")
    w("| Koşul | Easy P | Easy R | Easy F1 | Medium P | Medium R | Medium F1 |")
    w("|---|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['label']} | {p(r['easy_precision'])} | {p(r['easy_recall'])} | {p(r['easy_f1'])} | "
          f"{p(r['medium_precision'])} | {p(r['medium_recall'])} | {p(r['medium_f1'])} |")
    w("")
    w("![Metrikler](metrics_vs_quality.png)")
    w("")
    w("### Orijinale göre eşleştirilmiş farklar (puan, %95 aralık)")
    w("")
    w("| Koşul | Δ Easy AP | Δ Medium AP | Δ Hard AP | Δ mAP | Δ Hard P | Δ Hard R | Δ Hard F1 |")
    w("|---|---|---|---|---|---|---|---|")
    for d in diffs:
        w(f"| {label[d['condition']]} | {fmt(d, 'easy_ap')} | {fmt(d, 'medium_ap')} | {fmt(d, 'hard_ap')} | "
          f"{fmt(d, 'map')} | {fmt(d, 'hard_precision')} | {fmt(d, 'hard_recall')} | {fmt(d, 'hard_f1')} |")
    w("")
    w("![Farklar](differences_vs_quality.png)")
    w("")
    w("## Yüz boyutu gruplarına göre (COCO alanı; Deney 2 tanımı ve kuralı)")
    w("")
    w("| Koşul | Küçük AP | Küçük R | Orta AP | Orta R | Büyük AP | Büyük R |")
    w("|---|---|---|---|---|---|---|")
    for c in conds:
        g = {r["group"]: r for r in grows if r["condition"] == c["name"]}
        w(f"| {c['label']} | {p(g['küçük']['ap'], 2)} | {p(g['küçük']['recall'])} | {p(g['orta']['ap'], 2)} | "
          f"{p(g['orta']['recall'])} | {p(g['büyük']['ap'], 2)} | {p(g['büyük']['recall'])} |")
    w("")
    w("Orijinale göre farklar:")
    w("")
    w("| Koşul | Δ Küçük AP | Δ Küçük R | Δ Orta AP | Δ Orta R | Δ Büyük AP | Δ Büyük R |")
    w("|---|---|---|---|---|---|---|")
    for d in diffs:
        w(f"| {label[d['condition']]} | " +
          " | ".join(fmt(d, f"{g}_{k}") for g in ("küçük", "orta", "büyük") for k in ("ap", "recall")) + " |")
    w("")
    w("![Boyut grupları](size_groups_vs_quality.png)")
    w("")
    w("## Sıkıştırma istatistikleri")
    w("")
    w("| Koşul | bpp (ort.) | Kaynağa göre bayt oranı (medyan) | PSNR medyan [p5, p95] (dB) |")
    w("|---|---|---|---|")
    for c in conds:
        j = c["jpeg"]
        w(f"| {c['label']} | {j['bpp_mean']:.2f} | {j['bytes_ratio_to_source_median']:.2f} | " +
          ("referans |" if j.get("psnr_median") is None else
           f"{j['psnr_median']:.1f} [{j['psnr_p5']:.1f}, {j['psnr_p95']:.1f}] |"))
    w("")
    w("![Sıkıştırma](jpeg_stats.png)")
    w("")
    w("![Örnek kırpıntılar](sample_crops.png)")
    w("")
    w("Örnek: `2_Demonstration_Demonstration_Or_Protest_2_687` görüntüsünden bir bölge, her kalitede "
      "(gerçek .jpg dosyalarından), 3× büyütülmüş.")
    w("")
    w("## Dosyalar")
    w("")
    w("`results.csv`, `differences.csv`, `size_groups.csv`, `bootstrap_samples.npz`; her koşulun klasöründe "
      "`params.json`, `image_info.csv` (bayt, bpp, PSNR, SHA-256, süre), `predictions/`, `detections.csv`, `eval/`, `samples/`.")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=30)
    c.set_defaults(fn=cmd_check)
    r = sub.add_parser("run")
    r.add_argument("--qualities", type=int, nargs="+", default=list(QUALITIES))
    r.set_defaults(fn=cmd_run)
    m = sub.add_parser("compare")
    m.add_argument("--bootstrap", type=int, default=1000)
    m.add_argument("--seed", type=int, default=SEED)
    m.set_defaults(fn=cmd_compare)
    args = parser.parse_args()
    ort.set_default_logger_severity(3)
    args.fn(args)


if __name__ == "__main__":
    main()
