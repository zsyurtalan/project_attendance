"""Haar + LBPH. No model or gallery imports from the neural pipelines."""
import argparse
import csv
import hashlib
import json
import os
import platform
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MTF = ROOT / "data/raw/MTF_face_recognition"
IMAGES = ROOT / "outputs/mtf_composite"
XML = ROOT / "models/haarcascades/haarcascade_frontalface_default.xml"
THREADS = min(6, os.cpu_count() or 1)
LOCAL = threading.local()
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def write_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path, rows, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rel(path):
    return path.relative_to(ROOT).as_posix()


def load_gray(path):
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("decode failed")
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def detect(gray, train=False, pad=0):
    if not hasattr(LOCAL, "cc"):
        LOCAL.cc = cv2.CascadeClassifier(str(XML))
        if LOCAL.cc.empty():
            raise RuntimeError(str(XML))
    h, w = gray.shape
    scale = min(1, 320 / max(h, w)) if train else 1
    small = cv2.resize(gray, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    sh, sw = small.shape
    view = cv2.equalizeHist(small)
    p = round(pad * min(sh, sw))
    if p:
        view = cv2.copyMakeBorder(view, p, p, p, p, cv2.BORDER_REPLICATE)
    boxes, counts = LOCAL.cc.detectMultiScale2(view, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    results = []
    for (x, y, a, b), n in zip(boxes, np.asarray(counts).flatten(), strict=True):
        x, y, a, b = int(x)-p, int(y)-p, int(a), int(b)
        box = [max(0, round(x*w/sw)), max(0, round(y*h/sh)),
               min(w, round((x+a)*w/sw)), min(h, round((y+b)*h/sh))]
        if box[2] > box[0] and box[3] > box[1]:
            results.append(dict(bbox_xyxy=box, neighbors=int(n)))
    def key(d):
        l, t, r, b = d["bbox_xyxy"]
        return (-(r-l)*(b-t), -d["neighbors"], l, t, r, b)
    return sorted(results, key=key)


def train_paths():
    return sorted(p for p in (MTF/"train").rglob("*") if p.is_file())


def pilot_one(path):
    row = dict(path=rel(path), width=None, height=None, plain=None, padded=None,
               plain_max_width=None, padded_max_width=None, error="")
    try:
        g = load_gray(path)
        row["height"], row["width"] = g.shape
        for name, pad in (("plain", 0), ("padded", .25)):
            ds = detect(g, train=True, pad=pad)
            row[name] = len(ds)
            if ds:
                x, _, r, _ = ds[0]["bbox_xyxy"]
                row[name+"_max_width"] = (r-x)/g.shape[1]
    except (OSError, ValueError, cv2.error) as e:
        row["error"] = str(e)
    return row


def pilot(out):
    # One portrait per identity, selected independently of detection outcomes.
    paths = {}
    for path in train_paths():
        paths.setdefault(path.parent.name, path)
    with ThreadPoolExecutor(THREADS) as pool:
        rows = list(pool.map(pilot_one, paths.values()))
    write_csv(out/"pilot.csv", rows)
    print("Pilot:", len(rows), "errors:", sum(bool(r["error"]) for r in rows))
    for k in ["plain", "padded"]:
        print(k, Counter(r[k] for r in rows), "median width:",
              np.median([r[k+"_max_width"] for r in rows if r[k]]))


def crop(g, box):
    l, t, r, b = box
    patch = g[t:b, l:r]
    method = cv2.INTER_AREA if min(patch.shape) >= 112 else cv2.INTER_LINEAR
    return cv2.resize(patch, (112, 112), interpolation=method)


def portrait(path):
    row = dict(path=rel(path), identity=path.parent.name, sha256="", width=None, height=None,
               count=0, candidates="[]", selected_box=None, status="error", error="")
    try:
        row["sha256"] = sha(path)
        g = load_gray(path)
        h, w = row["height"], row["width"] = g.shape
        ds = detect(g, train=True, pad=.25)
        row.update(count=len(ds), candidates=json.dumps(ds))
        row["status"] = "rejected_small" if ds else "missed"
        # These are single, tightly cropped portraits. Reject isolated small features.
        faces = [crop(g, d["bbox_xyxy"]) for d in ds]
        for d, face in zip(ds, faces):
            l, t, r, b = d["bbox_xyxy"]
            if min((r-l)/w, (b-t)/h) >= .5:
                row.update(selected_box=d["bbox_xyxy"], status="used")
                return row, face
    except (OSError, ValueError, cv2.error) as e:
        row.update(status="error", error=str(e))
    return row, None


def train(out):
    start = perf_counter()
    ids = sorted(p.name for p in (MTF/"train").iterdir() if p.is_dir())
    label = {name:i for i,name in enumerate(ids)}
    paths = train_paths()
    rows, faces, labels = [], [], []
    with ThreadPoolExecutor(THREADS) as pool:
        for i, (row, face) in enumerate(pool.map(portrait, paths), 1):
            row["label"] = label[row["identity"]]
            row["crop_index"] = len(faces) if face is not None else None
            rows.append(row)
            if face is not None:
                faces.append(face)
                labels.append(row["label"])
            if i % 300 == 0:
                print(i, len(faces), round(perf_counter()-start, 1), flush=True)
    write_csv(out/"train_detections.csv", rows)
    write_csv(out/"train_failures.csv", [r for r in rows if r["status"]!="used"], list(rows[0]))
    stats = []
    for name in ids:
        part = [r for r in rows if r["identity"]==name]
        c = Counter(r["status"] for r in part)
        stats.append(dict(identity=name, label=label[name], total=len(part),
                          detected=sum(r["count"]>0 for r in part), used=c["used"],
                          failed=len(part)-c["used"], missed=c["missed"], rejected_small=c["rejected_small"],
                          errors=c["error"], multiple=sum(r["count"]>1 for r in part)))
    write_csv(out/"train_identities.csv", stats)
    trained = {r["label"]:r["identity"] for r in stats if r["used"]}
    write_json(out/"labels.json", trained)
    np.savez_compressed(out/"train_crops.npz", faces=np.stack(faces), labels=np.array(labels,np.int32))
    val_ids = {p.parent.name for p in (MTF/"val").rglob("*") if p.is_file()}
    info = dict(python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
                cascade=rel(XML), cascade_sha256=sha(XML), scale_factor=1.1, min_neighbors=5,
                min_size=24, train_long_edge=320, train_border=.25, train_min_fraction=.5,
                face_size=112, lbph=dict(radius=1, neighbors=8, grid_x=8, grid_y=8),
                train_images=len(rows), raw_candidates=sum(r["count"] for r in rows),
                train_with_detections=sum(r["count"]>0 for r in rows), train_used=len(faces),
                status=dict(Counter(r["status"] for r in rows)), train_ids=len(ids), included=len(trained),
                excluded=sorted(set(ids)-set(trained.values())), val_ids=len(val_ids),
                val_outside_gallery=sorted(val_ids-set(trained.values())), unknown_threshold=None,
                preprocessing_seconds=perf_counter()-start)
    print(info,flush=True)
    model = cv2.face.LBPHFaceRecognizer_create(**info["lbph"])
    start = perf_counter()
    model.train(faces, np.asarray(labels,dtype=np.int32))
    info["training_seconds"] = perf_counter()-start
    path = out/"lbph.yml.gz"
    model.write(str(path))
    info["model_sha256"] = sha(path)
    write_json(out/"training.json", info)
    print("Saved", path, flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def predict(out):
    info = read(out/"training.json")
    path = out/"lbph.yml.gz"
    if sha(path) != info["model_sha256"] or sha(XML) != info["cascade_sha256"]:
        raise ValueError("Model changed")
    names = read(out/"labels.json")
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(str(path))
    if model.getLabels().size != info["train_used"]:
        raise ValueError("Incomplete model")
    preds = []
    images = sorted(IMAGES.glob("*.png"))
    if not images:
        raise FileNotFoundError(IMAGES)
    for image in images:
        pred = dict(image=image.name, sha256="", height=None, width=None, error="",
                    detections=[], detection_seconds=0, recognition_seconds=0)
        preds.append(pred)
        try:
            pred["sha256"] = sha(image)
            g = load_gray(image)
            pred["height"], pred["width"] = g.shape
            start = perf_counter()
            boxes = detect(g)
            pred["detection_seconds"] = perf_counter()-start
        except (cv2.error, ValueError, OSError) as e:
            pred["error"] = str(e)
            continue
        start = perf_counter()
        for i,d in enumerate(boxes,1):
            try:
                idx, dist = model.predict(crop(g, d["bbox_xyxy"]))
                d.update(label=int(idx), predicted_identity=names[str(idx)], lbph_distance=float(dist), error="")
            except (cv2.error, ValueError, KeyError) as e:
                d.update(label=None, predicted_identity="Unknown", lbph_distance=None, error=str(e))
            d["detection_id"] = i
            pred["detections"].append(d)
        pred["recognition_seconds"] = perf_counter()-start
        print(image.name, len(pred["detections"]), round(pred["recognition_seconds"],2), flush=True)
    write_json(out/"predictions.json", preds)
    write_json(out/"sealed.json", dict(images=len(preds), predictions_sha256=sha(out/"predictions.json"),
                                      model_sha256=sha(path), pipeline_sha256=sha(Path(__file__))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="replication", help="New subdirectory of this experiment")
    args = parser.parse_args()
    if Path(args.out).name != args.out or args.out in ("", ".", ".."):
        parser.error("Choose a new directory name")
    out = HERE / args.out
    out.mkdir(exist_ok=False)
    pilot(out)
    train(out)
    predict(out)
    from evaluate import evaluate
    evaluate(out)


if __name__ == "__main__":
    main()


