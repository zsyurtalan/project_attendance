"""
Deney 5 — SCRFD ve OpenCV Haar Cascade karşılaştırması (WIDER FACE val).

    python scripts/widerface_haar.py check      # Haar kurulumu ve "skor = komşu sayısı" eşdeğerliği (train alt kümesi)
    python scripts/widerface_haar.py validate   # parametre seçimi: WIDER train'den 1000 görüntülük doğrulama alt kümesi
    python scripts/widerface_haar.py run        # seçilen ayarla val'de tek koşu + resmî değerlendirme
    python scripts/widerface_haar.py compare    # SCRFD (temel deney) ↔ Haar: tablolar, grafikler, süre ölçümü, rapor
    python scripts/widerface_haar.py examples   # yan yana örnek görseller

Haar Cascade: OpenCV CascadeClassifier, models/haarcascades/ (opencv/opencv 4.10.0 data/haarcascades; SHA-256
params.json'da). Ön işleme: gri tonlama + cv2.equalizeHist (OpenCV resmî örneği); görüntü kendi çözünürlüğünde,
yeniden boyutlandırma yok. Sabit: scaleFactor = 1.1 (OpenCV varsayılanı), minSize = modelin pencere boyutu (varsayılan),
maxSize yok. Doğrulamada seçilen: model dosyası (default / alt / alt2) ve minNeighbors (1–10).

Skor: Haar bir güven skoru üretmez. detectMultiScale2'nin döndürdüğü, bir tespitte birleştirilen pencere sayısı
(numDetections) sıralama skoru olarak kullanılır (minNeighbors = k, numDetections ≥ k + 1 olan tespitleri tutar).
Bu skor SCRFD'nin olasılık benzeri skoruyla eşdeğer değildir: AP yalnızca her modelin kendi sıralamasıyla resmî
protokolde hesaplanır; asıl karşılaştırma her modelin kendi çalışma noktasındaki P/R/F1'dir.

SCRFD tarafı temel deneydir (scrfd10g_640_val; 640 girdi, skor ≥ 0.02, NMS 0.4, P/R/F1 eşiği 0.5); yeniden
çalıştırılmaz (yalnızca süre ölçümü için aynı görüntülerde zamanlanır). Mevcut dosyalar değişmez; çıktılar
outputs/widerface/exp5_haar/ altına yazılır.
"""

import argparse
import csv
import json
import math
import platform
import random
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
from widerface_detect import (DEFAULT_INPUT_SIZE, EVAL_SCORE_THRESHOLD, NMS_THRESHOLD, RESULTS_DIR, build_csv,
                              file_sha256, write_prediction)

ROOT = Path(__file__).resolve().parents[1]
EXP5 = "exp5_haar"
OUT = RESULTS_DIR / EXP5
BASELINE_RUN = "scrfd10g_640_val"
HAAR_DIR = ROOT / "models" / "haarcascades"
HAAR_SOURCE = "https://raw.githubusercontent.com/opencv/opencv/4.10.0/data/haarcascades/"
CASCADES = {k: HAAR_DIR / f"haarcascade_frontalface_{k}.xml" for k in ("default", "alt", "alt2")}
SCALE_FACTOR = 1.1
RAW_MIN_NEIGHBORS = 1          # en düşük kayıt eşiği: numDetections ≥ 2
MIN_NEIGHBORS_GRID = range(1, 11)
N_VALIDATION = 1000
SEED = 2026
SCRFD_OP = 0.5


# --------------------------------------------------------------------------
# Haar
# --------------------------------------------------------------------------

class Haar:
    def __init__(self, path, min_neighbors=RAW_MIN_NEIGHBORS, scale_factor=SCALE_FACTOR):
        self.path = Path(path)
        self.cc = cv2.CascadeClassifier(str(path))
        if self.cc.empty():
            raise SystemExit(f"Cascade yüklenemedi: {path}")
        self.min_neighbors = min_neighbors
        self.scale_factor = scale_factor
        self.window = tuple(int(v) for v in self.cc.getOriginalWindowSize())

    @staticmethod
    def preprocess(image):
        return cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

    def detect(self, image):
        """[{"box": [x1, y1, x2, y2], "score": numDetections}] skora göre azalan."""
        rects, nums = self.cc.detectMultiScale2(self.preprocess(image), scaleFactor=self.scale_factor,
                                                minNeighbors=self.min_neighbors)
        out = [{"box": [float(x), float(y), float(x + w), float(y + h)], "score": float(n)}
               for (x, y, w, h), n in zip(np.asarray(rects).reshape(-1, 4), np.asarray(nums).reshape(-1))]
        # OpenCV paralel tarar; eşit skorlu kutuların çıkış sırası değişebilir. Belirli sıra: skor, sonra koordinat.
        return sorted(out, key=lambda d: (-d["score"], *d["box"]))

    def detect_native(self, image, min_neighbors):
        rects = self.cc.detectMultiScale(self.preprocess(image), scaleFactor=self.scale_factor, minNeighbors=min_neighbors)
        return [tuple(int(v) for v in r) for r in np.asarray(rects).reshape(-1, 4)]


def cascade_info():
    return {k: {"path": p.relative_to(ROOT).as_posix(), "sha256": file_sha256(p), "source": HAAR_SOURCE + p.name,
                "window": list(Haar(p).window)} for k, p in CASCADES.items()}


# --------------------------------------------------------------------------
# Doğrulama alt kümesi (WIDER train) ve değerlendirme yardımcıları
# --------------------------------------------------------------------------

def validation_images():
    """WIDER train'den rastgele 1000 görüntü. Değerlendirilebilir yüz: invalid = 0 ve yükseklik > 10 px
    (resmî Hard listesinin yaklaşık karşılığı; train için resmî liste yok)."""
    records = wd.load_annotations("train")
    sample = random.Random(SEED).sample(records, N_VALIDATION)
    images = []
    for r in sample:
        boxes = np.array(r["boxes"], float).reshape(-1, 4)
        valid = np.array([g for g, (b, a) in enumerate(zip(boxes, r["attrs"])) if a["invalid"] == 0 and b[3] > 10], int)
        images.append({"file": r["file"], "event": r["event"], "name": Path(r["file"]).stem, "boxes": boxes,
                       "valid": {"hard": valid}})
    return images


def to_pred(dets):
    """(N, 5) [x, y, w, h, skor], skora göre azalan (widerface_eval formatı)."""
    if not dets:
        return np.zeros((0, 5))
    a = np.array([[d["box"][0], d["box"][1], d["box"][2] - d["box"][0], d["box"][3] - d["box"][1], d["score"]]
                  for d in dets])
    return a[np.argsort(-a[:, 4], kind="stable")]


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------

def cmd_check(args):
    OUT.mkdir(parents=True, exist_ok=True)
    info = cascade_info()
    images = validation_images()[:args.n]          # train alt kümesi: val'e dokunulmaz
    res = {"cascades": info, "opencv": cv2.__version__, "images": len(images), "tests": {}}
    ok_all = True

    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        res["tests"][name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    for k, v in info.items():
        print(f"  {k}: pencere {v['window']}, sha256 {v['sha256'][:16]}…")
    report("cascade dosyaları yüklendi", True, ", ".join(f"{k} {v['window'][0]}×{v['window'][1]}" for k, v in info.items()))

    # numDetections ≥ k+1 süzmesi = detectMultiScale(minNeighbors = k) mı?
    agree, total = 0, 0
    for k in (3, 5):
        for name, path in CASCADES.items():
            h = Haar(path)
            for im in images:
                img = cv2.imread(str(wd.image_dir("train") / im["file"]))
                filtered = sorted(tuple(int(v) for v in (d["box"][0], d["box"][1], d["box"][2] - d["box"][0],
                                                         d["box"][3] - d["box"][1]))
                                  for d in h.detect(img) if d["score"] >= k + 1)
                native = sorted(h.detect_native(img, k))
                agree += filtered == native
                total += 1
    report("skor süzmesi = minNeighbors", agree / total >= 0.95,
           f"numDetections ≥ k+1 süzmesi ile detectMultiScale(minNeighbors=k) {agree}/{total} görüntü-model-k "
           "üçlüsünde birebir aynı kutuları veriyor (k = 3, 5)")
    det_ok = True
    h = Haar(CASCADES["default"])
    for im in images[:10]:
        img = cv2.imread(str(wd.image_dir("train") / im["file"]))
        det_ok &= h.detect(img) == h.detect(img)
    report("deterministik", det_ok, "aynı görüntü iki kez -> aynı tespitler")
    res["filter_agreement"] = {"agree": agree, "total": total}
    (OUT / "check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {OUT / 'check.json'}")
    if not ok_all:
        raise SystemExit("Doğrulama başarısız.")


# --------------------------------------------------------------------------
# validate (parametre seçimi; yalnızca WIDER train alt kümesi)
# --------------------------------------------------------------------------

def progress_logger(path):
    """Satırı anında hem ekrana hem dosyaya yazar (arka plan koşularında ilerleme görünsün)."""
    f = open(path, "a", encoding="utf-8")

    def say(message):
        line = f"[{datetime.now():%H:%M:%S}] {message}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return say


def cmd_validate(args):
    from widerface_eval import evaluate_subset, operating_point
    out = OUT / "validation"
    out.mkdir(parents=True, exist_ok=True)
    say = progress_logger(out / "progress.log")
    images = validation_images()
    n_faces = sum(len(im["valid"]["hard"]) for im in images)
    say(f"Doğrulama başladı: WIDER train, {len(images)} görüntü (tohum {SEED}), {n_faces} değerlendirilebilir yüz; "
        f"{len(CASCADES)} cascade")
    rows = []
    for c_i, (name, path) in enumerate(CASCADES.items(), 1):
        h = Haar(path)
        t0 = time.time()
        preds = []
        for n, im in enumerate(images, 1):
            preds.append(to_pred(h.detect(cv2.imread(str(wd.image_dir("train") / im["file"])))))
            if n % 100 == 0:
                rate = (time.time() - t0) / n
                left = rate * (len(images) - n) + rate * len(images) * (len(CASCADES) - c_i)
                say(f"{name} ({c_i}/{len(CASCADES)}): {n}/{len(images)} — {1000 * rate:.0f} ms/görüntü, "
                    f"toplam kalan ≈ {left / 60:.1f} dk")
        elapsed = time.time() - t0
        scores = np.concatenate([p[:, 4] for p in preds if len(p)])
        smin, smax = float(scores.min()), float(scores.max())
        result = evaluate_subset(images, preds, "hard", smin, smax)
        for k in MIN_NEIGHBORS_GRID:
            op = operating_point(result, k + 1)
            rows.append({"cascade": name, "min_neighbors": k, "score_threshold": k + 1, **op,
                         "ap_ranking_by_neighbors": result["ap"], "ms_per_image": 1000 * elapsed / len(images)})
        best = max((r for r in rows if r["cascade"] == name), key=lambda r: (r["f1"], r["precision"]))
        say(f"{name} bitti: AP {100 * result['ap']:.2f} | en iyi F1 {100 * best['f1']:.2f} (minNeighbors "
            f"{best['min_neighbors']}, P {100 * best['precision']:.1f} R {100 * best['recall']:.1f}) | "
            f"{1000 * elapsed / len(images):.0f} ms/görüntü")
    selected = max(rows, key=lambda r: (r["f1"], r["precision"]))
    with open(out / "grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    choice = {"cascade": selected["cascade"], "min_neighbors": selected["min_neighbors"],
              "scale_factor": SCALE_FACTOR, "criterion": "doğrulama alt kümesinde en yüksek F1 (eşitlikte yüksek precision)",
              "validation": {"split": "train", "images": len(images), "seed": SEED, "faces": n_faces,
                             "face_definition": "invalid = 0 ve yükseklik > 10 px",
                             "f1": selected["f1"], "precision": selected["precision"], "recall": selected["recall"]},
              "grid": {"cascade": list(CASCADES), "min_neighbors": list(MIN_NEIGHBORS_GRID)},
              "fixed": {"scale_factor": SCALE_FACTOR, "min_size": "model penceresi (varsayılan)", "max_size": None,
                        "preprocessing": "gri + equalizeHist", "resize": "yok (kaynak çözünürlük)"},
              "created": datetime.now().isoformat(timespec="seconds")}
    (out / "selected.json").write_text(json.dumps(choice, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_grid(rows, choice, out)
    say(f"Seçilen: {choice['cascade']}, minNeighbors {choice['min_neighbors']} (F1 {100 * selected['f1']:.2f}) -> {out}")


def plot_grid(rows, choice, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from widerface_eval import TEXT, style_axes
    colors = {"default": "#2a78d6", "alt": "#eb6834", "alt2": "#1baf7a"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, key, title in zip(axes, ("f1", "precision", "recall"), ("F1", "Precision", "Recall")):
        for name in CASCADES:
            r = [x for x in rows if x["cascade"] == name]
            ax.plot([x["min_neighbors"] for x in r], [100 * x[key] for x in r], marker="o", color=colors[name],
                    linewidth=2, markersize=4, label=name)
        ax.axvline(choice["min_neighbors"], color=TEXT, linestyle=":", linewidth=1)
        ax.set_xlabel("minNeighbors", color=TEXT)
        ax.set_title(f"{title} (doğrulama: WIDER train, 1000 görüntü)", color=TEXT, fontsize=10)
        ax.set_xticks(list(MIN_NEIGHBORS_GRID))
        style_axes(ax)
    axes[0].set_ylabel("%", color=TEXT)
    axes[0].legend(frameon=False, fontsize=9, title="cascade")
    fig.tight_layout()
    fig.savefig(out / "validation_grid.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# run (val; tek koşu)
# --------------------------------------------------------------------------

def load_choice():
    p = OUT / "validation" / "selected.json"
    if not p.exists():
        raise SystemExit("Önce `python scripts/widerface_haar.py validate` çalışmalı.")
    return json.loads(p.read_text(encoding="utf-8"))


def cmd_run(args):
    choice = load_choice()
    path = CASCADES[choice["cascade"]]
    name = f"haar_{choice['cascade']}"
    out_dir = OUT / name
    records = wd.load_annotations("val")
    h = Haar(path)
    params = {
        "experiment": f"{EXP5}/{name}",
        "dataset": {"name": "WIDER FACE", "split": "val", "images": len(records)},
        "detector": {
            "name": f"OpenCV Haar Cascade ({path.name})", "implementation": "cv2.CascadeClassifier.detectMultiScale2",
            "weights": path.relative_to(ROOT).as_posix(), "weights_sha256": file_sha256(path), "source": HAAR_SOURCE + path.name,
            "window": list(h.window), "input_size": "kaynak (yeniden boyutlandırma yok)",
            "preprocessing": "gri tonlama + cv2.equalizeHist", "scale_factor": SCALE_FACTOR,
            "min_size": f"model penceresi {h.window[0]}×{h.window[1]} (varsayılan)", "max_size": None,
            "score": "numDetections (bir tespitte birleştirilen pencere sayısı); olasılık değildir",
            "score_threshold": f"kayıt: minNeighbors = {RAW_MIN_NEIGHBORS} (numDetections ≥ {RAW_MIN_NEIGHBORS + 1})",
            "operating_point": f"minNeighbors = {choice['min_neighbors']} (skor ≥ {choice['min_neighbors'] + 1}); "
                               "WIDER train doğrulama alt kümesinde seçildi",
            "nms": "OpenCV groupRectangles (detectMultiScale içindeki pencere birleştirme); ayrıca NMS uygulanmadı",
        },
        "image_transform": None,
        "selection": choice,
        "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
                        "opencv_threads": cv2.getNumThreads()},
    }
    params_path = out_dir / "params.json"
    if params_path.exists():
        prev = json.loads(params_path.read_text(encoding="utf-8"))
        if prev.get("detector") != params["detector"]:
            raise SystemExit(f"{out_dir} farklı parametrelerle oluşturulmuş; üzerine yazılmadı.")
    out_dir.mkdir(parents=True, exist_ok=True)
    params["started"] = datetime.now().isoformat(timespec="seconds")
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    say = progress_logger(OUT / "progress.log")
    say(f"{name}: val koşusu başladı — {len(records)} görüntü, minNeighbors kayıt {RAW_MIN_NEIGHBORS}")
    times = []
    t_all = time.time()
    with open(out_dir / "timing.csv", "w", newline="", encoding="utf-8") as tf:
        tw = csv.writer(tf)
        tw.writerow(["image", "ms"])
        for n, r in enumerate(records, 1):
            img = cv2.imread(str(wd.image_dir("val") / r["file"]))
            t = time.perf_counter()
            dets = h.detect(img)
            ms = 1000 * (time.perf_counter() - t)
            times.append(ms)
            tw.writerow([r["file"], round(ms, 2)])
            write_prediction(out_dir / "predictions" / Path(r["file"]).with_suffix(".txt"), Path(r["file"]).stem, dets)
            if n % 200 == 0 or n == len(records):
                rate = (time.time() - t_all) / n
                say(f"{name}: {n}/{len(records)} (%{100 * n / len(records):.0f}) — {np.mean(times):.0f} ms/görüntü, "
                    f"kalan ≈ {rate * (len(records) - n) / 60:.1f} dk")
    total = build_csv(out_dir, records, "val")
    params["finished"] = datetime.now().isoformat(timespec="seconds")
    params["timing_ms_per_image"] = {"mean": round(float(np.mean(times)), 1), "median": round(float(np.median(times)), 1)}
    params["total_detect_seconds"] = round(sum(times) / 1000, 1)
    params["total_wall_seconds"] = round(time.time() - t_all, 1)
    params["total_detections"] = total
    params_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    thr = choice["min_neighbors"] + 1
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / "widerface_eval.py"), "--run", f"{EXP5}/{name}",
                          "--operating-threshold", str(thr)], capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        print(res.stderr[-2000:])
        raise SystemExit("Değerlendirme başarısız")
    m = json.loads((out_dir / "eval" / "metrics.json").read_text(encoding="utf-8"))
    print(f"{name}: {total} tespit; AP " + " ".join(f"{s} {m['subsets'][s]['ap']:.4f}" for s in ("easy", "medium", "hard")))


# --------------------------------------------------------------------------
# compare
# --------------------------------------------------------------------------

def timing_benchmark(n, seed):
    """Aynı oturumda, aynı val görüntülerinde iki modelin süresi (ön işleme dahil, dosya okuma hariç)."""
    records = random.Random(seed).sample(wd.load_annotations("val"), n)
    ort.set_default_logger_severity(3)
    scrfd = fm.SCRFD(input_size=DEFAULT_INPUT_SIZE, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
    choice = load_choice()
    haar = Haar(CASCADES[choice["cascade"]])
    imgs = [cv2.imread(str(wd.image_dir("val") / r["file"])) for r in records]
    for img in imgs[:5]:      # ısınma
        scrfd.detect(img)
        haar.detect(img)
    out = {"SCRFD": [], "Haar": []}
    for img in imgs:          # sıralı, dönüşümlü: aynı sistem yükünde
        t = time.perf_counter(); scrfd.detect(img); out["SCRFD"].append(1000 * (time.perf_counter() - t))
        t = time.perf_counter(); haar.detect(img); out["Haar"].append(1000 * (time.perf_counter() - t))
    return {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                "total_s": float(np.sum(v) / 1000)} for k, v in out.items()} | {
        "images": n, "seed": seed, "cpu_threads": {"opencv": cv2.getNumThreads(),
                                                   "onnxruntime": "varsayılan (intra-op, bütün çekirdekler)"},
        "platform": platform.platform(), "processor": platform.processor()}


def cmd_compare(args):
    from widerface_compare import ci, contributions, prf, voc_ap_batch
    from widerface_eval import SUBSETS, evaluate_subset, load_ground_truth, load_predictions, voc_ap
    from widerface_size_groups import SCHEMES, bootstrap as group_bootstrap, group_eval

    choice = load_choice()
    haar_run = f"{EXP5}/haar_{choice['cascade']}"
    models = [{"name": "SCRFD", "run": BASELINE_RUN, "op": SCRFD_OP,
               "op_text": "skor ≥ 0.5 (yoklama sistemi)"},
              {"name": "Haar", "run": haar_run, "op": choice["min_neighbors"] + 1,
               "op_text": f"minNeighbors = {choice['min_neighbors']} (doğrulamada seçildi)"}]
    out = OUT / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    images = load_ground_truth()
    n = len(images)
    W = np.random.default_rng(args.seed).multinomial(n, np.full(n, 1 / n), size=args.bootstrap).astype(np.float32)
    faces_per = {s: np.array([len(im["valid"][s]) for im in images], np.float32) for s in SUBSETS}
    for m in models:
        official = json.loads((RESULTS_DIR / m["run"] / "eval" / "metrics.json").read_text(encoding="utf-8"))
        preds = load_predictions(m["run"], images)
        scores = np.concatenate([p[:, 4] for p in preds if len(p)])
        smin, smax = float(scores.min()), float(scores.max())
        m.update(point={}, boot={}, curves={}, groups={}, detections=int(len(scores)),
                 detections_op=int((scores >= m["op"]).sum()), distinct_scores=int(len(np.unique(scores))))
        for s in SUBSETS:
            res = evaluate_subset(images, preds, s, smin, smax)
            C, tp, prop = contributions(res, smin, smax, m["op"])
            f = faces_per[s]
            if abs(res["ap"] - official["subsets"][s]["ap"]) > 1e-5:
                raise SystemExit(f"{m['name']}/{s}: AP resmî değerlendirmeyle uyuşmuyor")
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            m["point"][s] = {"ap": res["ap"], "precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]),
                             "tp": int(tp.sum()), "fp": int(prop.sum() - tp.sum()), "fn": int(f.sum() - tp.sum())}
            num, den, fb = W @ C[:, :, 1], W @ C[:, :, 0], W @ f
            with np.errstate(divide="ignore", invalid="ignore"):
                ap_b = voc_ap_batch(num / fb[:, None], num / den)
            pb, rb, f1b = prf(W @ tp, W @ prop, fb)
            m["boot"][s] = {"ap": ap_b, "precision": pb, "recall": rb, "f1": f1b}
            m["curves"][s] = (res["recall"], res["precision"])
            if m["name"] == "Haar":     # duyarlılık: başka minNeighbors değerleri (seçim değişmez)
                from widerface_eval import operating_point
                m.setdefault("alt_ops", {})
                for k in (1, 2, 3):
                    m["alt_ops"].setdefault(k, {})[s] = operating_point(res, k + 1)
        m["point"]["map"] = float(np.mean([m["point"][s]["ap"] for s in SUBSETS]))
        m["boot"]["map"] = np.mean([m["boot"][s]["ap"] for s in SUBSETS], axis=0)
        for g, lo, hi, _ in SCHEMES["coco_area"]["groups"]:
            res, C, tp, prop, f, _ = group_eval(images, preds, smin, smax, "area", lo, hi)
            # group_eval eşik olarak OP=0.5 kullanır; Haar için kendi çalışma noktası yeniden hesaplanır
            C, tp, prop = contributions(res, smin, smax, m["op"])
            p, r, f1 = prf(np.array([tp.sum()]), np.array([prop.sum()]), np.array([f.sum()]))
            m["groups"][g] = {"faces": int(f.sum()), "ap": res["ap"], "precision": float(p[0]), "recall": float(r[0]),
                              "f1": float(f1[0]), "boot": group_bootstrap(C, tp, prop, f, W)}
        params = json.loads((RESULTS_DIR / m["run"] / "params.json").read_text(encoding="utf-8"))
        m["full_run"] = {"ms_mean": params.get("timing_ms_per_image", {}).get("mean"),
                         "ms_median": params.get("timing_ms_per_image", {}).get("median"),
                         "started": params.get("started"), "finished": params.get("finished"),
                         "total_detect_seconds": params.get("total_detect_seconds")}
        print(f"  {m['name']:6s} AP E/M/H {100 * m['point']['easy']['ap']:.2f} / {100 * m['point']['medium']['ap']:.2f} / "
              f"{100 * m['point']['hard']['ap']:.2f} | Hard P/R/F1 {100 * m['point']['hard']['precision']:.1f} / "
              f"{100 * m['point']['hard']['recall']:.1f} / {100 * m['point']['hard']['f1']:.1f}")
    scrfd_log = RESULTS_DIR / BASELINE_RUN / "run.log"
    print("Süre ölçümü (aynı oturum)…")
    bench = timing_benchmark(args.timing_images, args.seed)
    (out / "timing_benchmark.json").write_text(json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  SCRFD {bench['SCRFD']['median']:.0f} ms, Haar {bench['Haar']['median']:.0f} ms (medyan, {bench['images']} görüntü)")
    diffs = {}
    for s in list(SUBSETS) + ["map"]:
        for k in (("ap",) if s == "map" else ("ap", "precision", "recall", "f1")):
            a = models[1]["boot"][s] if s == "map" else models[1]["boot"][s][k]
            b = models[0]["boot"][s] if s == "map" else models[0]["boot"][s][k]
            pa = models[1]["point"][s] if s == "map" else models[1]["point"][s][k]
            pb = models[0]["point"][s] if s == "map" else models[0]["point"][s][k]
            lo, hi = ci(a - b)
            diffs[f"{s}_{k}"] = {"diff": pa - pb, "lo": lo, "hi": hi}
    rows = []
    for m in models:
        row = {"model": m["name"], "operating_point": m["op_text"], "detections_saved": m["detections"],
               "detections_op": m["detections_op"], "distinct_scores": m["distinct_scores"], "map": m["point"]["map"]}
        row["map_lo"], row["map_hi"] = ci(m["boot"]["map"])
        for s in SUBSETS:
            for k in ("ap", "precision", "recall", "f1"):
                row[f"{s}_{k}"] = m["point"][s][k]
                row[f"{s}_{k}_lo"], row[f"{s}_{k}_hi"] = ci(m["boot"][s][k])
            row[f"{s}_tp"], row[f"{s}_fp"], row[f"{s}_fn"] = m["point"][s]["tp"], m["point"][s]["fp"], m["point"][s]["fn"]
        for g, v in m["groups"].items():
            row[f"{g}_ap"], row[f"{g}_recall"], row[f"{g}_precision"] = v["ap"], v["recall"], v["precision"]
        rows.append(row)
    write_rows(out / "results.csv", rows)
    write_rows(out / "differences.csv", [{"metric": k, **v} for k, v in diffs.items()])
    plot_bars(models, out, ci)
    plot_pr(models, out)
    plot_groups(models, out, ci)
    plot_timing(bench, models, out)
    report(models, rows, diffs, bench, choice, out, args)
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

MODEL_COLORS = {"SCRFD": "#2a78d6", "Haar": "#eb6834"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_bars(models, out, ci):
    from widerface_eval import TEXT, style_axes
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), sharey=True)
    metrics = (("ap", "AP*"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
    for ax, (k, label) in zip(axes, metrics):
        x = np.arange(3)
        for j, m in enumerate(models):
            y = [100 * m["point"][s][k] for s in ("easy", "medium", "hard")]
            lo = [100 * ci(m["boot"][s][k])[0] for s in ("easy", "medium", "hard")]
            hi = [100 * ci(m["boot"][s][k])[1] for s in ("easy", "medium", "hard")]
            xx = x + (j - 0.5) * 0.38
            ax.bar(xx, y, 0.36, color=MODEL_COLORS[m["name"]], label=m["name"])
            ax.errorbar(xx, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="none", ecolor=TEXT, capsize=2, elinewidth=1)
            for xi, yi, h in zip(xx, y, hi):
                ax.text(xi, h + 1, f"{yi:.1f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, ["Easy", "Medium", "Hard"])
        ax.set_ylim(0, 108)
        ax.set_title(label, color=TEXT, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel("%", color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLORS[m["name"]]) for m in models]
    fig.legend(handles, [f"{m['name']} — {m['op_text']}" for m in models], loc="upper center", ncol=2, frameon=False,
               fontsize=9)
    fig.text(0.5, 0.01, "* AP her modelin kendi skor sıralamasıyla (SCRFD: güven skoru; Haar: birleştirilen pencere sayısı); "
                        "P/R/F1 her modelin kendi çalışma noktasında. Hata çubukları %95 bootstrap.",
             ha="center", fontsize=8, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(out / "metrics_comparison.png", dpi=130)
    plt.close(fig)


def plot_pr(models, out):
    from widerface_eval import TEXT, style_axes
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, s in zip(axes, ("easy", "medium", "hard")):
        for m in models:
            rec, prec = m["curves"][s]
            ax.plot(rec, prec, color=MODEL_COLORS[m["name"]], linewidth=2,
                    label=f"{m['name']}: AP {100 * m['point'][s]['ap']:.1f}")
            ax.scatter([m["point"][s]["recall"]], [m["point"][s]["precision"]], color=MODEL_COLORS[m["name"]], s=40,
                       zorder=3, edgecolor="white")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall", color=TEXT)
        ax.set_title(f"{s.capitalize()} (nokta: çalışma noktası)", color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        style_axes(ax)
    axes[0].set_ylabel("Precision", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png", dpi=130)
    plt.close(fig)


def plot_groups(models, out, ci):
    from widerface_eval import TEXT, style_axes
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    groups = ("küçük", "orta", "büyük")
    for ax, k, title in ((axes[0], "recall", "Recall (çalışma noktası)"), (axes[1], "ap", "AP*")):
        x = np.arange(3)
        for j, m in enumerate(models):
            y = [100 * m["groups"][g][k] for g in groups]
            lo = [100 * ci(m["groups"][g]["boot"][k])[0] for g in groups]
            hi = [100 * ci(m["groups"][g]["boot"][k])[1] for g in groups]
            xx = x + (j - 0.5) * 0.38
            ax.bar(xx, y, 0.36, color=MODEL_COLORS[m["name"]], label=m["name"])
            ax.errorbar(xx, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="none", ecolor=TEXT, capsize=2, elinewidth=1)
            for xi, yi, h in zip(xx, y, hi):
                ax.text(xi, h + 1, f"{yi:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [f"{g}\n(n={models[0]['groups'][g]['faces']})" for g in groups])
        ax.set_ylim(0, 108)
        ax.set_title(f"COCO boyut grupları — {title}", color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        style_axes(ax)
    axes[0].set_ylabel("%", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "size_groups_comparison.png", dpi=130)
    plt.close(fig)


def plot_timing(bench, models, out):
    from widerface_eval import TEXT, style_axes
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    names = [m["name"] for m in models]
    med = [bench[n]["median"] for n in names]
    p90 = [bench[n]["p90"] for n in names]
    ax.bar(names, med, color=[MODEL_COLORS[n] for n in names], width=0.5)
    ax.errorbar(names, med, yerr=[[0, 0], np.subtract(p90, med)], fmt="none", ecolor=TEXT, capsize=4)
    for i, (m, p) in enumerate(zip(med, p90)):
        ax.text(i, p + 2, f"medyan {m:.0f} ms\n(p90 {p:.0f})", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_ylabel("ms / görüntü", color=TEXT)
    ax.set_ylim(0, max(p90) * 1.35)
    ax.set_title(f"Görüntü başına süre (aynı oturum, {bench['images']} val görüntüsü)", color=TEXT, fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(out / "timing.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def report(models, rows, diffs, bench, choice, out, args):
    check = json.loads((OUT / "check.json").read_text(encoding="utf-8"))
    grid = list(csv.DictReader(open(OUT / "validation" / "grid.csv", encoding="utf-8")))
    pc = lambda v, d=1: f"{100 * v:.{d}f}"
    S, H = models
    L = []
    w = L.append
    w("# Deney 5 — SCRFD ve Haar Cascade karşılaştırması")
    w("")
    w(f"Otomatik üretildi: {datetime.now():%Y-%m-%d %H:%M} · `python scripts/widerface_haar.py compare` · yorum: [yorum.md](yorum.md)")
    w("")
    w("## Karşılaştırma koşulları")
    w("")
    w("| | SCRFD | Haar Cascade |")
    w("|---|---|---|")
    w(f"| Model | SCRFD-10GF (`det_10g.onnx`, temel deney; yeniden çalıştırılmadı) | OpenCV `{CASCADES[choice['cascade']].name}` "
      f"(opencv/opencv 4.10.0, SHA-256 {check['cascades'][choice['cascade']]['sha256'][:16]}…), pencere "
      f"{check['cascades'][choice['cascade']]['window'][0]}×{check['cascades'][choice['cascade']]['window'][1]} |")
    w("| Görüntüler / GT / alt kümeler | WIDER FACE val, 3226 görüntü; resmî `.mat` GT ve Easy/Medium/Hard listeleri | aynı |")
    w("| Girdi | 640 (en-boy korunur, sağ/alt dolgu) — yoklama sistemi ayarı | kaynak çözünürlük (yeniden boyutlandırma yok); gri + `equalizeHist` |")
    w("| Parametreler | skor ≥ 0.02 kayıt, NMS 0.4 (OpenCV), çalışma eşiği skor ≥ 0.5 | `scaleFactor` 1.1, `minSize` = pencere (varsayılan), "
      f"`maxSize` yok; kayıt `minNeighbors` = 1; çalışma noktası `minNeighbors` = **{choice['min_neighbors']}** |")
    w("| Skor | Sınıflandırıcı güven skoru (0–1) | **Güven skoru yok.** `detectMultiScale2`'nin `numDetections` değeri (birleştirilen pencere sayısı) sıralama skoru olarak kullanıldı |")
    w("| Çakışan tespitler | NMS (IoU > 0.4) | OpenCV `groupRectangles` (Haar'ın kendi birleştirmesi); ek NMS yok |")
    w("| Eşleştirme ve AP | Resmî WIDER protokolü: IoU ≥ 0.5, 1000 eşik, skor min–max normalize, VOC AP | aynı |")
    w("")
    w("**Parametre seçimi (yalnızca doğrulama verisi).** Haar'ın model dosyası ve `minNeighbors` değeri val'e dokunmadan, "
      f"WIDER train'den ayrılan {choice['validation']['images']} görüntülük doğrulama alt kümesinde (tohum {choice['validation']['seed']}, "
      f"{choice['validation']['faces']} yüz; yüz tanımı: {choice['validation']['face_definition']}) en yüksek F1 ölçütüyle seçildi; "
      "`scaleFactor` ve ön işleme sabit tutuldu. Train, SCRFD'nin eğitim verisidir ama Haar için bağımsızdır. "
      f"Seçilen: **{choice['cascade']}, minNeighbors {choice['min_neighbors']}** (doğrulama F1 {pc(choice['validation']['f1'])}). "
      "SCRFD'nin hiçbir ayarı değiştirilmedi.")
    w("")
    w("| Cascade | Doğrulama AP* | En iyi F1 | minNeighbors | P | R | ms/görüntü |")
    w("|---|---|---|---|---|---|---|")
    for c in CASCADES:
        r = [x for x in grid if x["cascade"] == c]
        b = max(r, key=lambda x: (float(x["f1"]), float(x["precision"])))
        w(f"| {c} | {pc(float(b['ap_ranking_by_neighbors']), 2)} | {pc(float(b['f1']))} | {b['min_neighbors']} | "
          f"{pc(float(b['precision']))} | {pc(float(b['recall']))} | {float(b['ms_per_image']):.0f} |")
    w("")
    w("![Doğrulama](../validation/validation_grid.png)")
    w("")
    w(f"**Skor süzmesinin geçerliliği.** `numDetections ≥ k+1` süzmesi, OpenCV'nin `minNeighbors = k` ile çalıştırılmasıyla "
      f"{check['filter_agreement']['agree']}/{check['filter_agreement']['total']} görüntü×model×k durumunda birebir aynı kutuları verdi "
      "(train alt kümesi). Bu yüzden tek bir koşudan hem PR eğrisi hem çalışma noktası elde edildi.")
    w("")
    w("**AP nasıl karşılaştırılmalı?** İki modelin skorları eşdeğer değildir. AP, her modelin kendi skor sıralamasıyla aynı resmî "
      f"protokolde hesaplandı. Haar'ın skoru yalnızca {H['distinct_scores']} farklı tam sayı değeri alır (SCRFD: {S['distinct_scores']}); "
      "PR eğrisi kaba basamaklıdır ve en düşük kayıt eşiğinde (`minNeighbors` = 1) kesilir. AP bu yüzden \"bu sıralamanın "
      "ne kadar iyi olduğu\" ölçüsüdür, olasılık kalibrasyonu karşılaştırması değildir. Asıl karşılaştırma, her modelin kendi "
      "(önceden belirlenmiş) çalışma noktasındaki P/R/F1 değerleri ve PR eğrilerinin bütünüdür.")
    w("")
    w("## Sonuçlar")
    w("")
    w("| Model | Easy AP* | Medium AP* | Hard AP* | mAP* | Tespit (çalışma noktası) |")
    w("|---|---|---|---|---|---|")
    for r in rows:
        w(f"| {r['model']} | {pc(r['easy_ap'], 2)} [{pc(r['easy_ap_lo'], 2)}, {pc(r['easy_ap_hi'], 2)}] | "
          f"{pc(r['medium_ap'], 2)} [{pc(r['medium_ap_lo'], 2)}, {pc(r['medium_ap_hi'], 2)}] | "
          f"{pc(r['hard_ap'], 2)} [{pc(r['hard_ap_lo'], 2)}, {pc(r['hard_ap_hi'], 2)}] | "
          f"{pc(r['map'], 2)} [{pc(r['map_lo'], 2)}, {pc(r['map_hi'], 2)}] | {r['detections_op']} |")
    w("")
    w("\\* AP her modelin kendi skor sıralamasıyla; mAP = üç AP'nin ortalaması (resmî değil).")
    w("")
    w("**Çalışma noktasında Precision / Recall / F1** (SCRFD: skor ≥ 0.5; Haar: minNeighbors "
      f"{choice['min_neighbors']}):")
    w("")
    w("| Model | Alt küme | Precision | Recall | F1 | TP / FP / FN |")
    w("|---|---|---|---|---|---|")
    for r in rows:
        for s in ("easy", "medium", "hard"):
            w(f"| {r['model']} | {s.capitalize()} | {pc(r[f'{s}_precision'])} [{pc(r[f'{s}_precision_lo'])}, {pc(r[f'{s}_precision_hi'])}] | "
              f"{pc(r[f'{s}_recall'])} [{pc(r[f'{s}_recall_lo'])}, {pc(r[f'{s}_recall_hi'])}] | "
              f"{pc(r[f'{s}_f1'])} [{pc(r[f'{s}_f1_lo'])}, {pc(r[f'{s}_f1_hi'])}] | "
              f"{r[f'{s}_tp']} / {r[f'{s}_fp']} / {r[f'{s}_fn']} |")
    w("")
    w("**Haar çalışma noktası duyarlılığı** (aynı koşu; seçim doğrulamada yapıldı ve değişmedi; minNeighbors 3 = OpenCV varsayılanı):")
    w("")
    w("| minNeighbors | Easy P / R / F1 | Medium P / R / F1 | Hard P / R / F1 |")
    w("|---|---|---|---|")
    for k, ops in H["alt_ops"].items():
        w(f"| {k}{' (seçilen)' if k == choice['min_neighbors'] else ''}{' (OpenCV varsayılanı)' if k == 3 else ''} | " +
          " | ".join(f"{pc(ops[s]['precision'])} / {pc(ops[s]['recall'])} / {pc(ops[s]['f1'])}"
                     for s in ("easy", "medium", "hard")) + " |")
    w("")
    w("**Fark (Haar − SCRFD, puan, eşleştirilmiş bootstrap %95 aralığı):** " + "; ".join(
        f"{k.replace('_', ' ')} {100 * v['diff']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]"
        for k, v in diffs.items() if k.endswith(("_ap", "_recall", "_f1"))))
    w("")
    w("![Metrikler](metrics_comparison.png)")
    w("")
    w("![PR eğrileri](pr_curves.png)")
    w("")
    w("## Yüz boyutuna göre (COCO; Deney 2 kuralı)")
    w("")
    w("| Model | Küçük R | Küçük AP* | Orta R | Orta AP* | Büyük R | Büyük AP* |")
    w("|---|---|---|---|---|---|---|")
    for m in models:
        g = m["groups"]
        w(f"| {m['name']} | {pc(g['küçük']['recall'])} | {pc(g['küçük']['ap'])} | {pc(g['orta']['recall'])} | "
          f"{pc(g['orta']['ap'])} | {pc(g['büyük']['recall'])} | {pc(g['büyük']['ap'])} |")
    w("")
    w("![Boyut grupları](size_groups_comparison.png)")
    w("")
    w("## İşlem süresi")
    w("")
    w(f"Aynı oturumda, aynı {bench['images']} val görüntüsünde (rastgele, tohum {bench['seed']}), iki model dönüşümlü "
      "zamanlandı; süre ön işlemeyi (Haar: gri + equalizeHist; SCRFD: yeniden boyutlandırma, normalizasyon, NMS) içerir, "
      f"dosya okumayı içermez. CPU: {bench['processor'] or bench['platform']}; OpenCV iş parçacığı {bench['cpu_threads']['opencv']}, "
      "onnxruntime varsayılan.")
    w("")
    w("| Model | Medyan (ms) | Ortalama (ms) | p90 (ms) | Tam val koşusu: ortalama ms/görüntü | Tam val koşusu: toplam tespit süresi |")
    w("|---|---|---|---|---|---|")
    for m in models:
        b = bench[m["name"]]
        fr = m["full_run"]
        tot = fr.get("total_detect_seconds")
        if tot is None and fr.get("ms_mean"):
            tot = fr["ms_mean"] * 3226 / 1000
        w(f"| {m['name']} | {b['median']:.0f} | {b['mean']:.0f} | {b['p90']:.0f} | "
          f"{fr['ms_mean'] if fr['ms_mean'] is not None else '–'} | {f'{tot / 60:.1f} dk' if tot else '–'} |")
    w("")
    w("Tam val koşularının süreleri farklı zamanlarda ölçüldü (SCRFD: temel deney); hız karşılaştırması için aynı oturumdaki ölçüm esas alınmalıdır.")
    w("")
    w("![Süre](timing.png)")
    w("")
    w("## Örnekler")
    w("")
    w("`examples/`: aynı görüntüde solda SCRFD (skor ≥ 0.5), sağda Haar (çalışma noktası); yeşil: bulunan GT, kırmızı: kaçırılan GT, "
      "turuncu: eşleşmeyen tespit, gri: değerlendirme dışı küçük GT.")
    w("")
    w("## Dosyalar")
    w("")
    w("`../validation/grid.csv`, `../validation/selected.json`, `../check.json`, `results.csv`, `differences.csv`, "
      "`timing_benchmark.json`; Haar koşusu: `../haar_<cascade>/` (`params.json`, `predictions/`, `detections.csv`, `timing.csv`, `eval/`).")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# examples
# --------------------------------------------------------------------------

def cmd_examples(args):
    from widerface_eval import load_ground_truth, load_predictions, overlap_matrix
    choice = load_choice()
    images = load_ground_truth()
    runs = {"SCRFD": (BASELINE_RUN, SCRFD_OP), "Haar": (f"{EXP5}/haar_{choice['cascade']}", choice["min_neighbors"] + 1)}
    preds = {k: load_predictions(r, images) for k, (r, _) in runs.items()}
    rnd = random.Random(args.seed)
    by_count = {"az (1–5)": [i for i, im in enumerate(images) if 1 <= len(im["boxes"]) <= 5],
                "orta (6–20)": [i for i, im in enumerate(images) if 6 <= len(im["boxes"]) <= 20],
                "kalabalık (>20)": [i for i, im in enumerate(images) if len(im["boxes"]) > 20]}
    out = OUT / "comparison" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    for label, pool in by_count.items():
        for i in rnd.sample(pool, 2):
            im = images[i]
            img = cv2.imread(str(wd.image_dir("val") / im["file"]))
            panels = []
            for name, (_, thr) in runs.items():
                p = preds[name][i]
                p = p[p[:, 4] >= thr]
                view = img.copy()
                valid = set(im["valid"]["hard"].tolist())
                o = overlap_matrix(p[:, :4], im["boxes"]) if len(p) and len(im["boxes"]) else np.zeros((len(p), len(im["boxes"])))
                found = set()
                for d in range(len(p)):     # skor sırasıyla açgözlü eşleşme (resmî kural)
                    if o.shape[1] and o[d].max() >= 0.5:
                        found.add(int(o[d].argmax()))
                t = max(1, round(max(img.shape[:2]) / 600))
                for g, (x, y, w, h) in enumerate(im["boxes"]):
                    c = (160, 160, 160) if g not in valid else ((122, 175, 27) if g in found else (60, 60, 220))
                    cv2.rectangle(view, (int(x), int(y)), (int(x + w), int(y + h)), c, t)
                for d in range(len(p)):
                    if not (o.shape[1] and o[d].max() >= 0.5):
                        x, y, w, h = p[d, :4]
                        cv2.rectangle(view, (int(x), int(y)), (int(x + w), int(y + h)), (0, 140, 255), t)
                nv = len(valid)
                nf = len(found & valid)
                fp = int(sum(1 for d in range(len(p)) if not (o.shape[1] and o[d].max() >= 0.5)))
                view = cv2.copyMakeBorder(view, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(view, f"{name}: bulunan {nf}/{nv}, eslesmeyen tespit {fp}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (30, 30, 30), 2, cv2.LINE_AA)
                panels.append(view)
            sep = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
            v = np.hstack([panels[0], sep, panels[1]])
            v = cv2.resize(v, None, fx=1600 / v.shape[1], fy=1600 / v.shape[1], interpolation=cv2.INTER_AREA)
            k += 1
            cv2.imwrite(str(out / f"{k:02d}_{label.split()[0]}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{k} örnek: {out}")


# --------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=50)
    c.set_defaults(fn=cmd_check)
    sub.add_parser("validate").set_defaults(fn=cmd_validate)
    sub.add_parser("run").set_defaults(fn=cmd_run)
    m = sub.add_parser("compare")
    m.add_argument("--bootstrap", type=int, default=1000)
    m.add_argument("--seed", type=int, default=SEED)
    m.add_argument("--timing-images", type=int, default=300)
    m.set_defaults(fn=cmd_compare)
    e = sub.add_parser("examples")
    e.add_argument("--seed", type=int, default=SEED)
    e.set_defaults(fn=cmd_examples)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
