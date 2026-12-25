"""
SCRFD'yi WIDER FACE görüntülerinde çalıştırır ve tespitleri kaydeder.

Projede kullanılan SCRFD (face_models.SCRFD, models/buffalo_l/det_10g.onnx)
hiç değiştirilmeden kullanılır; yalnızca skor eşiği değerlendirme için
düşürülür (AP/PR eğrisi için düşük skorlu tespitler de gerekir).

Kullanım:
    python scripts/widerface_detect.py check                         # model, NMS ve ölçekleme testleri
    python scripts/widerface_detect.py run --name scrfd10g_640_val   # val setinde tespit
    python scripts/widerface_detect.py run --name deneme --limit 20  # hızlı deneme
    python scripts/widerface_detect.py check --run scrfd10g_640_val  # + GT'ye göre kutu kayması analizi

Çıktılar (outputs/widerface/<name>/):
    params.json                         deney parametreleri, model özeti, süre
    predictions/<olay>/<görüntü>.txt    resmî WIDER FACE formatı: ad, sayı, "x y w h skor" satırları
    detections.csv                      bütün tespitler tek tabloda
    run.log                             ilerleme (çalışırken izlenebilir)

Yarıda kalan bir çalıştırma aynı --name ve aynı parametrelerle yeniden
başlatılırsa kaldığı yerden devam eder; farklı parametrelerle başlatılırsa
mevcut sonuçların üzerine yazmamak için durur.
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import face_models as fm
import widerface_data as wd

RESULTS_DIR = wd.ROOT / "outputs" / "widerface"

# 640 dışındaki girdi boyutlarında ONNX Runtime, modelde kayıtlı sabit çıktı
# boyutu tutmadığı için uyarı basar; model dinamik girdili, uyarı zararsız.
ort.set_default_logger_severity(3)

# Değerlendirme için varsayılanlar. SCRFD makalesi WIDER FACE sonuçlarını
# 640 girdi ("VGA") ile verir; InsightFace değerlendirme betikleri de skor
# eşiği olarak 0.02 ve NMS eşiği olarak 0.4 kullanır.
DEFAULT_INPUT_SIZE = 640
EVAL_SCORE_THRESHOLD = 0.02
NMS_THRESHOLD = 0.4


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iou_matrix(a, b):
    """a (N,4), b (M,4) kutular [x1,y1,x2,y2] -> (N,M) IoU."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def reference_nms(boxes, scores, threshold):
    """
    InsightFace'in SCRFD koduyla (scrfd.py) aynı NMS: skora göre sırala,
    seçilen kutuyla IoU'su eşikten büyük olanları at. Alanlar +1 piksel
    kuralıyla hesaplanır. face_models.SCRFD'nin kullandığı cv2.dnn.NMSBoxes
    ile karşılaştırmak için.
    """
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][overlap <= threshold]
    return np.array(keep, int)


def as_arrays(detections):
    if not detections:
        return np.zeros((0, 4)), np.zeros(0)
    return np.array([d["box"] for d in detections]), np.array([d["score"] for d in detections])


# --------------------------------------------------------------------------
# Tespit
# --------------------------------------------------------------------------

def write_prediction(path, image_name, detections):
    """Resmî format: 1. satır görüntü adı, 2. satır sayı, sonra "x y w h skor"."""
    lines = [image_name, str(len(detections))]
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        lines.append(f"{x1:.2f} {y1:.2f} {x2 - x1:.2f} {y2 - y1:.2f} {d['score']:.5f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)  # yarım dosya kalmasın


def read_prediction(path):
    lines = path.read_text(encoding="utf-8").split("\n")
    count = int(lines[1])
    return np.array([[float(v) for v in line.split()] for line in lines[2:2 + count]]).reshape(-1, 5)


def run(args):
    out_dir = RESULTS_DIR / args.name
    records = wd.load_annotations(args.split)
    if args.limit:
        records = random.Random(args.seed).sample(records, args.limit)

    params = {
        "experiment": args.name,
        "dataset": {"name": "WIDER FACE", "split": args.split, "images": len(records),
                    "limit": args.limit, "seed": args.seed if args.limit else None},
        "detector": {
            "name": "SCRFD-10GF (InsightFace buffalo_l det_10g)",
            "implementation": "scripts/face_models.py::SCRFD (projede kullanılan sınıf, değiştirilmedi)",
            "weights": fm.DETECTOR_PATH.relative_to(wd.ROOT).as_posix(),
            "weights_sha256": file_sha256(fm.DETECTOR_PATH),
            "input_size": args.input_size,
            "preprocessing": "en-boy korunarak uzun kenar input_size'a ölçeklenir, sağ/alt siyah dolgu; "
                             "(piksel-127.5)/128, BGR->RGB",
            "score_threshold": args.score_threshold,
            "nms": (f"cv2.dnn.NMSBoxes, IoU > {args.nms_threshold} bastırılır" if args.nms_impl == "opencv" else
                    f"InsightFace referans NMS (+1 piksel alan kuralı), IoU > {args.nms_threshold} bastırılır; "
                    f"SCRFD sınıfının kendi NMS'i kapalı (nms_threshold=1.0)"),
            "nms_threshold": args.nms_threshold,
        },
        "image_transform": None,  # ileride: çözünürlük düşürme, JPEG kalitesi vb.
        "environment": {"python": platform.python_version(), "onnxruntime": ort.__version__,
                        "opencv": cv2.__version__, "numpy": np.__version__,
                        "provider": "CPUExecutionProvider"},
    }
    if args.split == "train":
        params["warning"] = "det_10g WIDER FACE train ile eğitildi; train sonuçları başarıyı ölçmez."

    params_path = out_dir / "params.json"
    if params_path.exists():
        previous = json.loads(params_path.read_text(encoding="utf-8"))
        same = all(previous.get(k) == params[k] for k in ("dataset", "detector", "image_transform"))
        if not same:
            raise SystemExit(f"{out_dir} farklı parametrelerle oluşturulmuş; üzerine yazılmadı. "
                             f"Başka bir --name verin.")
        params["started"] = previous.get("started")
    else:
        params["started"] = datetime.now().isoformat(timespec="seconds")
    out_dir.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.nms_impl == "opencv":
        detector = fm.SCRFD(input_size=args.input_size, score_threshold=args.score_threshold,
                            nms_threshold=args.nms_threshold)
        detect = detector.detect
    else:  # yan analiz: aynı adaylar, InsightFace'in NMS'i
        detector = fm.SCRFD(input_size=args.input_size, score_threshold=args.score_threshold, nms_threshold=1.0)

        def detect(image):
            candidates = detector.detect(image)
            boxes, scores = as_arrays(candidates)
            return [candidates[k] for k in reference_nms(boxes, scores, args.nms_threshold)] if candidates else []
    log = open(out_dir / "run.log", "a", encoding="utf-8")

    def say(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"Başladı: {len(records)} görüntü, split={args.split}, input={args.input_size}, "
        f"skor>={args.score_threshold}, NMS={args.nms_threshold}")
    times, done, skipped, start = [], 0, 0, time.time()
    for n, record in enumerate(records, 1):
        pred_path = out_dir / "predictions" / Path(record["file"]).with_suffix(".txt")
        if pred_path.exists():
            skipped += 1
            continue
        image = cv2.imread(str(wd.image_dir(args.split) / record["file"]))
        if image is None:
            raise SystemExit(f"Görüntü okunamadı: {record['file']}")
        t = time.perf_counter()
        detections = detect(image)
        times.append(time.perf_counter() - t)
        write_prediction(pred_path, Path(record["file"]).stem, detections)
        done += 1
        if n % 100 == 0 or n == len(records):
            rate = (time.time() - start) / max(done, 1)
            say(f"{n}/{len(records)} (%{100 * n / len(records):.0f}) — "
                f"{rate * 1000:.0f} ms/görüntü, kalan ≈ {(len(records) - n) * rate / 60:.1f} dk")
    if skipped:
        say(f"{skipped} görüntü önceki çalıştırmada zaten işlenmişti, atlandı.")

    rows = build_csv(out_dir, records, args.split)
    params["finished"] = datetime.now().isoformat(timespec="seconds")
    if times:
        params["timing_ms_per_image"] = {"mean": round(1000 * float(np.mean(times)), 1),
                                         "median": round(1000 * float(np.median(times)), 1),
                                         "measured_images": len(times)}
    params["total_detections"] = rows
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    say(f"Bitti. {rows} tespit -> {out_dir / 'detections.csv'}")


def build_csv(out_dir, records, split):
    """predictions/*.txt dosyalarından tek bir CSV üretir (tek doğru kaynak txt dosyalarıdır)."""
    total = 0
    with open(out_dir / "detections.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "event", "image", "det_id", "x", "y", "w", "h", "x2", "y2", "score"])
        for record in records:
            preds = read_prediction(out_dir / "predictions" / Path(record["file"]).with_suffix(".txt"))
            for k, (x, y, w, h, s) in enumerate(preds):
                writer.writerow([split, record["event"], record["file"], k, f"{x:.2f}", f"{y:.2f}",
                                 f"{w:.2f}", f"{h:.2f}", f"{x + w:.2f}", f"{y + h:.2f}", f"{s:.5f}"])
            total += len(preds)
    return total


# --------------------------------------------------------------------------
# Kontroller
# --------------------------------------------------------------------------

def check_model():
    print("\n[1] Model dosyası ve çıktı biçimi")
    session = ort.InferenceSession(str(fm.DETECTOR_PATH), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    print(f"    {fm.DETECTOR_PATH.relative_to(wd.ROOT)}  sha256={file_sha256(fm.DETECTOR_PATH)[:16]}…")
    print(f"    giriş: {inp.name} {inp.shape} (yükseklik/genişlik dinamik)")
    outputs = session.run(None, {inp.name: np.zeros((1, 3, 640, 640), np.float32)})
    expected = []
    for kind, width in (("skor", 1), ("kutu", 4), ("nokta", 10)):
        for stride in fm.SCRFD.STRIDES:
            expected.append((kind, stride, ((640 // stride) ** 2 * fm.SCRFD.ANCHORS_PER_CELL, width)))
    ok = True
    for (kind, stride, shape), out in zip(expected, outputs):
        match = out.shape == shape
        ok &= match
        print(f"    {kind:<5} adım {stride:>2}: {out.shape}  {'✓' if match else '✗ beklenen ' + str(shape)}")
    return ok


def check_nms(detector, images):
    """
    face_models.SCRFD'nin NMS'ini iki yolla sınar:
      a) Kalan hiçbir kutu çifti NMS eşiğinden fazla örtüşmemeli.
      b) NMS'siz adaylara InsightFace'in referans NMS'i uygulanınca aynı kutular kalmalı.
    """
    print(f"\n[2] NMS kontrolü (eşik {detector.nms_threshold})")
    no_nms = fm.SCRFD(input_size=detector.input_size, score_threshold=detector.score_threshold,
                      nms_threshold=1.0)  # IoU > 1 olamaz: NMS fiilen kapalı
    ok = True
    for name, image in images:
        kept_boxes, kept_scores = as_arrays(detector.detect(image))
        cand_boxes, cand_scores = as_arrays(no_nms.detect(image))
        overlaps = iou_matrix(kept_boxes, kept_boxes)
        np.fill_diagonal(overlaps, 0)
        max_overlap = overlaps.max() if len(kept_boxes) > 1 else 0.0
        ref = reference_nms(cand_boxes, cand_scores, detector.nms_threshold)
        ref_boxes = cand_boxes[ref]
        # İki kümeyi kutu koordinatlarına göre karşılaştır
        same = iou_matrix(kept_boxes, ref_boxes) > 0.999
        only_cv = int((~same.any(axis=1)).sum())
        only_ref = int((~same.any(axis=0)).sum())
        ok &= max_overlap <= detector.nms_threshold + 1e-6
        print(f"    {name[:45]:<45} aday {len(cand_boxes):>5} -> kalan {len(kept_boxes):>4} | "
              f"kalanlar arası en büyük IoU {max_overlap:.3f} | referans NMS: {len(ref_boxes):>4} "
              f"(yalnız OpenCV'de {only_cv}, yalnız referansta {only_ref})")
    return ok


def check_scaling(detector):
    """
    Koordinatların orijinal görüntüye doğru geri ölçeklendiğini sınar: bilinen
    bir yüz farklı boyut ve en-boy oranındaki tuvallere bilinen konumda
    yerleştirilir; tespit edilen kutu beklenen kutuyla karşılaştırılır.
    """
    print("\n[3] Koordinat ölçekleme kontrolü")
    record = next(r for r in wd.load_annotations("val") if r["file"].endswith("33_Running_Running_33_891.jpg"))
    image = cv2.imread(str(wd.image_dir("val") / record["file"]))
    base = detector.detect(image)[0]
    bx1, by1, bx2, by2 = base["box"]
    gx, gy, gw, gh = record["boxes"][0]
    print(f"    kaynak {record['file']} {image.shape[1]}x{image.shape[0]}: "
          f"tespit–GT IoU {iou_matrix([base['box']], [[gx, gy, gx + gw, gy + gh]])[0, 0]:.3f}")

    cases = []
    for factor in (0.4, 0.75, 1.5, 2.5):  # 0.4: girdiden küçük görüntü (büyütülür)
        resized = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        cases.append((f"ölçek x{factor}", resized, factor, (0, 0)))
    for label, (h, w), offset in (("uzun dikey tuval", (3000, 1024), (0, 1800)),
                                  ("geniş yatay tuval", (683, 2400), (1300, 0)),
                                  ("küçük kırpma (büyütülür)", (400, 500), (-250, -50))):
        canvas = np.full((h, w, 3), 90, np.uint8)
        ox, oy = offset
        src = image[max(0, -oy):, max(0, -ox):]
        ch, cw = min(h - max(oy, 0), src.shape[0]), min(w - max(ox, 0), src.shape[1])
        canvas[max(oy, 0):max(oy, 0) + ch, max(ox, 0):max(ox, 0) + cw] = src[:ch, :cw]
        cases.append((f"{label} {w}x{h}", canvas, 1.0, offset))

    ok = True
    for label, img, factor, (ox, oy) in cases:
        expected = np.array([bx1 * factor + ox, by1 * factor + oy, bx2 * factor + ox, by2 * factor + oy])
        found = detector.detect(img)
        if not found:
            print(f"    {label:<28} yüz bulunamadı ✗")
            ok = False
            continue
        boxes, _ = as_arrays(found)
        overlaps = iou_matrix(boxes, [expected])[:, 0]
        best = boxes[overlaps.argmax()]
        size = expected[2] - expected[0]
        shift = (best - expected) / size
        passed = overlaps.max() >= 0.9
        ok &= passed
        print(f"    {label:<28} {img.shape[1]:>4}x{img.shape[0]:<4} ağa giren ölçek {detector.input_size / max(img.shape[:2]):.3f} | "
              f"IoU {overlaps.max():.3f} | kenar kayması (yüz genişliğine oranla) "
              f"{np.abs(shift).max() * 100:.1f}% {'✓' if passed else '✗'}")
    return ok


def check_gt_bias(run_name):
    """
    Bir çalıştırmanın tespitlerini GT ile karşılaştırarak sistematik kayma arar:
    görüntü yüksekliğine göre gruplanmış ortalama merkez kayması ve boyut oranı.
    Ölçekleme hatalı olsaydı uzun görüntülerde y yönünde büyüyen bir kayma görülürdü.
    """
    print(f"\n[4] GT'ye göre kutu kayması ({run_name}; yüz ≥ 40 px, skor ≥ 0.5, IoU ≥ 0.5)")
    pred_dir = RESULTS_DIR / run_name / "predictions"
    groups = {"yükseklik < 700": [], "700–1100": [], "> 1100": []}
    for record in wd.load_annotations("val"):
        path = pred_dir / Path(record["file"]).with_suffix(".txt")
        if not path.exists():
            continue
        gt = np.array([[x, y, x + w, y + h] for x, y, w, h in record["boxes"] if max(w, h) >= 40], float)
        preds = read_prediction(path)
        preds = preds[preds[:, 4] >= 0.5]
        if not len(gt) or not len(preds):
            continue
        boxes = np.column_stack([preds[:, 0], preds[:, 1], preds[:, 0] + preds[:, 2], preds[:, 1] + preds[:, 3]])
        overlaps = iou_matrix(gt, boxes)
        height = cv2.imread(str(wd.image_dir("val") / record["file"]), cv2.IMREAD_REDUCED_GRAYSCALE_8).shape[0] * 8
        key = "yükseklik < 700" if height < 700 else "700–1100" if height <= 1100 else "> 1100"
        for g, row in zip(gt, overlaps):
            if row.max() < 0.5:
                continue
            p = boxes[row.argmax()]
            w, h = g[2] - g[0], g[3] - g[1]
            groups[key].append([((p[0] + p[2]) - (g[0] + g[2])) / 2 / w, ((p[1] + p[3]) - (g[1] + g[3])) / 2 / h,
                                (p[2] - p[0]) / w, (p[3] - p[1]) / h, row.max()])
    for key, values in groups.items():
        if not values:
            print(f"    {key:<16} eşleşme yok")
            continue
        v = np.array(values)
        print(f"    {key:<16} n={len(v):>5} | merkez kayması x {v[:, 0].mean() * 100:+.1f}%  y {v[:, 1].mean() * 100:+.1f}% | "
              f"boyut oranı w {v[:, 2].mean():.3f}  h {v[:, 3].mean():.3f} | ortalama IoU {v[:, 4].mean():.3f}")
    return True


def check(args):
    detector = fm.SCRFD(input_size=args.input_size, score_threshold=args.score_threshold,
                        nms_threshold=args.nms_threshold)
    records = wd.load_annotations("val")
    picks = [max(records, key=lambda r: len(r["boxes"]))] + random.Random(0).sample(records, 4)
    images = [(r["file"].split("/")[1], cv2.imread(str(wd.image_dir("val") / r["file"]))) for r in picks]
    results = {"model": check_model(), "nms": check_nms(detector, images), "scaling": check_scaling(detector)}
    if args.run:
        check_gt_bias(args.run)
    print("\nSonuç:", ", ".join(f"{k} {'GEÇTİ' if v else 'KALDI'}" for k, v in results.items()))
    if not all(results.values()):
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "check"])
    parser.add_argument("--name", help="run: deney adı (outputs/widerface/<name>)")
    parser.add_argument("--run", help="check: GT kayma analizi yapılacak mevcut deney")
    parser.add_argument("--split", choices=wd.SPLITS, default="val")
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--score-threshold", type=float, default=EVAL_SCORE_THRESHOLD)
    parser.add_argument("--nms-threshold", type=float, default=NMS_THRESHOLD)
    parser.add_argument("--nms-impl", choices=["opencv", "insightface"], default="opencv",
                        help="opencv: projedeki SCRFD sınıfının NMS'i (varsayılan); insightface: yan analiz")
    parser.add_argument("--limit", type=int, help="rastgele N görüntüyle hızlı deneme")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.command == "run":
        if not args.name:
            parser.error("run için --name gerekli")
        run(args)
    else:
        check(args)


if __name__ == "__main__":
    main()
