"""
Kontrollü WIDER FACE deneyleri: görüntü dönüşümü + dedektör girdi modu.

Mevcut dosyalar (face_models.py, widerface_detect.py, widerface_eval.py) değiştirilmez;
buradan yalnızca içe aktarılır. Temel deney (outputs/widerface/scrfd10g_640_val) korunur.

Deney 1 — çözünürlük (iki kol, seviyeler 1.0 / 0.75 / 0.5 / 0.25):
  Kol A (fixed640): kaynak görüntü küçültülür, SCRFD her zamanki gibi en-boy korunarak
                    640x640 girdiye ölçekler. Yoklama sisteminin kullandığı ayar.
  Kol B (native):   kaynak görüntü küçültülür, SCRFD'ye YENİDEN BOYUTLANDIRILMADAN verilir;
                    yalnızca sağ/alt kenar 32'nin katına siyahla tamamlanır (model dinamik girdili).
  * Her seviye orijinal görüntüden tek adımda cv2.INTER_AREA ile üretilir; diske JPEG
    olarak yazılmaz (ikinci bir bozulma eklememek için bellekte kalır).
  * Tahminler eksen başına gerçek ölçekle (yeni_boyut / eski_boyut) orijinal koordinatlara
    geri çevrilir; resmî değerlendirme (widerface_eval.py) olduğu gibi kullanılır.
  * Skor eşiği 0.02, NMS 0.4 (OpenCV), model ve ağırlık bütün koşullarda aynıdır.

Kullanım:
  python scripts/widerface_experiment.py check            # yerel mod, dönüşüm, geri ölçekleme testleri
  python scripts/widerface_experiment.py exp1             # Deney 1'in 8 koşulu: tespit + resmî değerlendirme
  python scripts/widerface_experiment.py verify-baseline  # A %100 tahminleri temel deneyle birebir aynı mı?
  python scripts/widerface_experiment.py run --name A_640_s050 --mode fixed640 --resize 0.5 [--limit 20]

Çıktılar (outputs/widerface/exp1_resolution/):
  progress.log                    bütün koşulların ilerlemesi (izlemek için)
  <koşul>/params.json             parametreler (dönüşüm ve girdi modu dahil)
  <koşul>/predictions/            resmî formatta tahminler (ORİJİNAL koordinatlarda)
  <koşul>/detections.csv          bütün tespitler
  <koşul>/image_info.csv          her görüntü: orijinal/yeni boyut, eksen ölçekleri, ağ girdisi, model ölçeği
  <koşul>/samples/*.png           birkaç dönüştürülmüş örnek görüntü
  <koşul>/eval/                   widerface_eval.py çıktıları
"""

import argparse
import csv
import filecmp
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import face_models as fm
import widerface_data as wd
from widerface_detect import (DEFAULT_INPUT_SIZE, EVAL_SCORE_THRESHOLD, NMS_THRESHOLD, RESULTS_DIR,
                              as_arrays, build_csv, file_sha256, iou_matrix, write_prediction)

ort.set_default_logger_severity(3)  # dinamik girdide zararsız şekil uyarılarını gizle

BASELINE_RUN = "scrfd10g_640_val"
EXP1 = "exp1_resolution"
# (koşul adı, girdi modu, ölçek) — hızlı ve doğrulayıcı koşullar önce: A %100 temel deneyle
# karşılaştırılır; eşleşmezse deney durur.
EXP1_CONDITIONS = [
    ("A_640_s100", "fixed640", 1.0), ("A_640_s075", "fixed640", 0.75),
    ("A_640_s050", "fixed640", 0.5), ("A_640_s025", "fixed640", 0.25),
    ("B_native_s025", "native", 0.25), ("B_native_s050", "native", 0.5),
    ("B_native_s075", "native", 0.75), ("B_native_s100", "native", 1.0),
]
SAMPLE_IMAGES = ["33--Running/33_Running_Running_33_891.jpg",
                 "58--Hockey/58_Hockey_icehockey_puck_58_262.jpg",
                 "2--Demonstration/2_Demonstration_Demonstration_Or_Protest_2_687.jpg"]
PAD_MULTIPLE = 32  # en büyük adım (stride)


# --------------------------------------------------------------------------
# Dedektörler
# --------------------------------------------------------------------------

class SCRFDNative(fm.SCRFD):
    """
    face_models.SCRFD ile aynı model, aynı normalizasyon, aynı çözme ve aynı NMS.
    Tek fark: görüntü yeniden boyutlandırılmaz; yalnızca sağ/alt kenar 32'nin katına
    siyahla tamamlanır. Koordinatlar zaten girdi görüntüsünün pikselindedir (ölçek 1).
    """

    def __init__(self, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD):
        super().__init__(input_size=DEFAULT_INPUT_SIZE, score_threshold=score_threshold,
                         nms_threshold=nms_threshold)
        self.last_input = None

    def detect(self, image):
        height, width = image.shape[:2]
        H = math.ceil(height / PAD_MULTIPLE) * PAD_MULTIPLE
        W = math.ceil(width / PAD_MULTIPLE) * PAD_MULTIPLE
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:height, :width] = image
        self.last_input = (W, H)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (W, H), (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        scores, boxes, keypoints = [], [], []
        levels = len(self.STRIDES)
        for i, stride in enumerate(self.STRIDES):
            score = outputs[i].reshape(-1)
            distances = outputs[i + levels].reshape(-1, 4) * stride
            offsets = outputs[i + 2 * levels].reshape(-1, 5, 2) * stride
            ys, xs = np.mgrid[0:H // stride, 0:W // stride]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, self.ANCHORS_PER_CELL, axis=0)
            keep = score >= self.score_threshold
            c, d = centers[keep], distances[keep]
            boxes.append(np.hstack([c - d[:, :2], c + d[:, 2:]]))
            keypoints.append(c[:, None, :] + offsets[keep])
            scores.append(score[keep])

        scores = np.concatenate(scores)
        if len(scores) == 0:
            return []
        boxes = np.concatenate(boxes)
        keypoints = np.concatenate(keypoints)
        xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
        kept = cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.score_threshold, self.nms_threshold)
        kept = sorted(np.asarray(kept).reshape(-1), key=lambda k: -scores[k])
        return [{"box": boxes[k].tolist(), "score": float(scores[k]), "kps": keypoints[k]} for k in kept]


def make_detector(mode):
    if mode == "fixed640":
        return fm.SCRFD(input_size=DEFAULT_INPUT_SIZE, score_threshold=EVAL_SCORE_THRESHOLD,
                        nms_threshold=NMS_THRESHOLD)
    if mode == "native":
        return SCRFDNative()
    raise ValueError(mode)


def network_input(mode, detector, size_wh):
    """(ağ girdisi genişlik, yükseklik, modelin uyguladığı ölçek)"""
    w, h = size_wh
    if mode == "fixed640":
        return DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE / max(w, h)
    W, H = detector.last_input
    return W, H, 1.0


# --------------------------------------------------------------------------
# Dönüşüm
# --------------------------------------------------------------------------

def resize_from_original(image, scale):
    """
    Orijinalden tek adımda küçültür. Döndürür: (görüntü, sx, sy); sx = yeni_genişlik / eski_genişlik.
    Ölçek 1.0 ise görüntüye hiç dokunulmaz (temel deneyle birebir aynılık için).
    """
    if scale == 1.0:
        return image, 1.0, 1.0
    if not 0 < scale < 1:
        raise ValueError("Ölçek (0, 1] aralığında olmalı")
    h, w = image.shape[:2]
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    out = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return out, new_w / w, new_h / h


def to_original(detections, sx, sy):
    """Dönüştürülmüş görüntüdeki kutuları orijinal koordinatlara çevirir (ölçek 1'de dokunmaz)."""
    if sx == 1.0 and sy == 1.0:
        return detections
    out = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        out.append({"box": [x1 / sx, y1 / sy, x2 / sx, y2 / sy], "score": d["score"],
                    "kps": d["kps"] / np.array([sx, sy])})
    return out


# --------------------------------------------------------------------------
# Çalıştırma
# --------------------------------------------------------------------------

def condition_params(experiment, name, mode, scale, records, limit, seed):
    preprocessing = {
        "fixed640": "en-boy korunarak uzun kenar 640'a ölçeklenir (face_models.SCRFD), sağ/alt siyah dolgu; "
                    "(piksel-127.5)/128, BGR->RGB",
        "native": "YENİDEN BOYUTLANDIRMA YOK; sağ/alt kenar 32'nin katına siyah dolgu; "
                  "(piksel-127.5)/128, BGR->RGB (SCRFDNative)",
    }[mode]
    return {
        "experiment": f"{experiment}/{name}",
        "dataset": {"name": "WIDER FACE", "split": "val", "images": len(records), "limit": limit,
                    "seed": seed if limit else None},
        "detector": {
            "name": "SCRFD-10GF (InsightFace buffalo_l det_10g)",
            "implementation": {"fixed640": "scripts/face_models.py::SCRFD (değiştirilmedi)",
                               "native": "scripts/widerface_experiment.py::SCRFDNative (face_models.SCRFD alt sınıfı)"}[mode],
            "weights": fm.DETECTOR_PATH.relative_to(wd.ROOT).as_posix(),
            "weights_sha256": file_sha256(fm.DETECTOR_PATH),
            "input_mode": mode,
            "input_size": DEFAULT_INPUT_SIZE if mode == "fixed640" else "kaynak",
            "preprocessing": preprocessing,
            "score_threshold": EVAL_SCORE_THRESHOLD,
            "nms": f"cv2.dnn.NMSBoxes, IoU > {NMS_THRESHOLD} bastırılır",
            "nms_threshold": NMS_THRESHOLD,
        },
        "image_transform": None if scale == 1.0 else {
            "type": "resize", "scale": scale, "interpolation": "cv2.INTER_AREA",
            "source": "orijinal görüntüden tek adımda; diske yazılmadı (JPEG bozulması yok)",
            "coordinates": "tahminler eksen başına gerçek ölçekle orijinal koordinatlara geri çevrildi",
        },
        "resolution_scale": scale,
        "environment": {"python": platform.python_version(), "onnxruntime": ort.__version__,
                        "opencv": cv2.__version__, "numpy": np.__version__, "provider": "CPUExecutionProvider"},
    }


def run_condition(experiment, name, mode, scale, limit=None, seed=0, progress=None):
    out_dir = RESULTS_DIR / experiment / name
    records = wd.load_annotations("val")
    if limit:
        import random
        records = random.Random(seed).sample(records, limit)
    params = condition_params(experiment, name, mode, scale, records, limit, seed)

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
        if progress:
            progress(line)

    detector = make_detector(mode)
    info_path = out_dir / "image_info.jsonl"  # kaldığı yerden devam için satır satır
    say(f"başladı — {len(records)} görüntü, mod={mode}, ölçek={scale}")
    times, done, skipped, start = [], 0, 0, time.time()
    samples_dir = out_dir / "samples"
    for n, record in enumerate(records, 1):
        pred_path = out_dir / "predictions" / Path(record["file"]).with_suffix(".txt")
        if pred_path.exists():
            skipped += 1
            continue
        original = cv2.imread(str(wd.image_dir("val") / record["file"]))
        if original is None:
            raise SystemExit(f"Görüntü okunamadı: {record['file']}")
        image, sx, sy = resize_from_original(original, scale)
        t = time.perf_counter()
        detections = detector.detect(image)
        times.append(time.perf_counter() - t)
        net_w, net_h, model_scale = network_input(mode, detector, (image.shape[1], image.shape[0]))
        write_prediction(pred_path, Path(record["file"]).stem, to_original(detections, sx, sy))
        with open(info_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"image": record["file"], "orig_w": original.shape[1], "orig_h": original.shape[0],
                                "new_w": image.shape[1], "new_h": image.shape[0], "sx": sx, "sy": sy,
                                "net_w": net_w, "net_h": net_h, "model_scale": model_scale,
                                "ms": round(1000 * times[-1], 1)}) + "\n")
        if record["file"] in SAMPLE_IMAGES and scale != 1.0:
            samples_dir.mkdir(exist_ok=True)
            cv2.imwrite(str(samples_dir / f"{Path(record['file']).stem}.png"), image)
        done += 1
        if n % 200 == 0 or n == len(records):
            rate = (time.time() - start) / max(done, 1)
            say(f"{n}/{len(records)} (%{100 * n / len(records):.0f}) — {rate * 1000:.0f} ms/görüntü, "
                f"kalan ≈ {(len(records) - n) * rate / 60:.1f} dk")
    if skipped:
        say(f"{skipped} görüntü önceki çalıştırmada işlenmişti, atlandı.")

    # image_info.csv (tekrarsız)
    rows = {}
    for line in info_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["image"]] = row
    with open(out_dir / "image_info.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows[r["file"]] for r in records)

    total = build_csv(out_dir, records, "val")
    ms = [r["ms"] for r in rows.values()]
    params["finished"] = datetime.now().isoformat(timespec="seconds")
    params["timing_ms_per_image"] = {"mean": round(float(np.mean(ms)), 1), "median": round(float(np.median(ms)), 1)}
    params["network_input_mean_px"] = round(float(np.mean([r["net_w"] * r["net_h"] for r in rows.values()])))
    params["total_detections"] = total
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    say(f"tespit bitti — {total} tespit")
    return out_dir


def verify_baseline(progress=print):
    """A %100 koşulunun tahmin dosyaları temel deneyle bayt bayt aynı mı?"""
    base = RESULTS_DIR / BASELINE_RUN / "predictions"
    new = RESULTS_DIR / EXP1 / "A_640_s100" / "predictions"
    files = sorted(p.relative_to(base) for p in base.rglob("*.txt"))
    missing = [f for f in files if not (new / f).exists()]
    different = [f for f in files if (new / f).exists() and not filecmp.cmp(base / f, new / f, shallow=False)]
    csv_same = filecmp.cmp(RESULTS_DIR / BASELINE_RUN / "detections.csv",
                           RESULTS_DIR / EXP1 / "A_640_s100" / "detections.csv", shallow=False)
    progress(f"Temel deney karşılaştırması: {len(files)} tahmin dosyası; eksik {len(missing)}, farklı {len(different)}; "
             f"detections.csv aynı: {csv_same}")
    if different:
        progress(f"  ilk farklı dosya: {different[0]}")
    return not missing and not different and csv_same


def exp1():
    exp_dir = RESULTS_DIR / EXP1
    exp_dir.mkdir(parents=True, exist_ok=True)
    progress_file = open(exp_dir / "progress.log", "a", encoding="utf-8")

    def progress(line):
        progress_file.write(line + "\n")
        progress_file.flush()

    progress(f"[{datetime.now():%H:%M:%S}] Deney 1 başladı: {len(EXP1_CONDITIONS)} koşul")
    for name, mode, scale in EXP1_CONDITIONS:
        out_dir = run_condition(EXP1, name, mode, scale, progress=progress)
        if name == "A_640_s100":
            ok = verify_baseline(lambda m: (print(m), progress(m)))
            if not ok:
                progress("HATA: A %100 temel deneyle aynı değil; deney durduruldu.")
                raise SystemExit("A %100 temel deneyle aynı değil — boru hattında fark var, deney durduruldu.")
        if not (out_dir / "eval" / "metrics.json").exists() or \
                (out_dir / "eval" / "metrics.json").stat().st_mtime < (out_dir / "detections.csv").stat().st_mtime:
            progress(f"[{datetime.now():%H:%M:%S}] {name}: resmî değerlendirme (widerface_eval.py)")
            result = subprocess.run([sys.executable, str(Path(__file__).with_name("widerface_eval.py")),
                                     "--run", f"{EXP1}/{name}"], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace")
            if result.returncode != 0:
                progress(f"HATA: {name} değerlendirmesi başarısız:\n{result.stderr[-2000:]}")
                raise SystemExit(result.stderr[-2000:])
            summary = json.loads((out_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))["subsets"]
            progress(f"[{datetime.now():%H:%M:%S}] {name}: AP easy {summary['easy']['ap']:.4f} "
                     f"medium {summary['medium']['ap']:.4f} hard {summary['hard']['ap']:.4f}")
    progress(f"[{datetime.now():%H:%M:%S}] Deney 1 tamamlandı. Karşılaştırma: python scripts/widerface_compare.py exp1")


# --------------------------------------------------------------------------
# Kontroller
# --------------------------------------------------------------------------

def check():
    ok = True
    record = next(r for r in wd.load_annotations("val") if r["file"] == SAMPLE_IMAGES[0])
    original = cv2.imread(str(wd.image_dir("val") / record["file"]))
    base, native = make_detector("fixed640"), SCRFDNative()

    print("[1] 640x640 görüntüde SCRFDNative = face_models.SCRFD (ölçek 1, dolgu yok)")
    square = original[:640, :640].copy()
    a, b = base.detect(square), native.detect(square)
    ba, sa = as_arrays(a)
    bb, sb = as_arrays(b)
    same = len(a) == len(b) and np.allclose(ba, bb, atol=1e-3) and np.allclose(sa, sb, atol=1e-6)
    ok &= same
    print(f"    tespit {len(a)} / {len(b)}; kutular ve skorlar aynı: {same}")

    print("[2] Kare olmayan görüntü: SCRFDNative (yükseklik 32'ye tamamlanır) vs SCRFD(input_size=1024) "
          "(1024x1024 kare, alt dolgu) — ölçek ikisinde de 1; yalnızca dolgu miktarı farklı")
    big = fm.SCRFD(input_size=1024, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
    for file in SAMPLE_IMAGES:
        img = cv2.imread(str(wd.image_dir("val") / file))
        if max(img.shape[:2]) != 1024:
            continue
        a = [d for d in big.detect(img) if d["score"] >= 0.5]
        b = [d for d in native.detect(img) if d["score"] >= 0.5]
        ba, _ = as_arrays(a)
        bb, _ = as_arrays(b)
        best = iou_matrix(ba, bb).max(axis=1) if len(a) and len(b) else np.zeros(0)
        matched = float((best > 0.95).mean()) if len(best) else 0.0
        passed = abs(len(a) - len(b)) <= max(1, 0.02 * len(a)) and matched >= 0.98
        ok &= passed
        print(f"    {Path(file).name[:40]:<40} {img.shape[1]}x{img.shape[0]} skor≥0.5 tespit {len(a)} / {len(b)}; "
              f"IoU>0.95 ile eşleşen %{100 * matched:.1f} {'✓' if passed else '✗'}")

    print("[3] Küçültme ve geri ölçekleme (yüzün GT'ye göre IoU'su, orijinal koordinatlarda)")
    gx, gy, gw, gh = record["boxes"][0]
    gt = [[gx, gy, gx + gw, gy + gh]]
    for scale in (1.0, 0.75, 0.5, 0.25):
        image, sx, sy = resize_from_original(original, scale)
        for mode, det in (("fixed640", base), ("native", native)):
            found = to_original(det.detect(image), sx, sy)
            boxes, _ = as_arrays(found)
            score = iou_matrix(boxes, gt)[:, 0].max() if len(boxes) else 0.0
            passed = score >= 0.85
            ok &= passed
            print(f"    ölçek {scale:<4} {image.shape[1]}x{image.shape[0]:<4} sx={sx:.4f} sy={sy:.4f} {mode:<8} "
                  f"IoU {score:.3f} {'✓' if passed else '✗'}")

    print("[4] Aynı görüntü iki kez çalıştırılınca aynı sonuç (belirlenimcilik)")
    a, b = native.detect(original), native.detect(original)
    same = len(a) == len(b) and np.array_equal(as_arrays(a)[0], as_arrays(b)[0])
    ok &= same
    print(f"    {same}")
    print("\nSonuç:", "GEÇTİ" if ok else "KALDI")
    if not ok:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "exp1", "verify-baseline", "run"])
    parser.add_argument("--experiment", default=EXP1)
    parser.add_argument("--name")
    parser.add_argument("--mode", choices=["fixed640", "native"])
    parser.add_argument("--resize", type=float, default=1.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "exp1":
        exp1()
    elif args.command == "verify-baseline":
        sys.exit(0 if verify_baseline() else 1)
    else:
        if not (args.name and args.mode):
            parser.error("run için --name ve --mode gerekli")
        run_condition(args.experiment, args.name, args.mode, args.resize, args.limit, args.seed)


if __name__ == "__main__":
    main()
