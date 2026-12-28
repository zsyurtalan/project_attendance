"""Test B. Run with .venv/Scripts/python.exe -B scripts/test_b_attendance.py."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ATTENDANCE = ROOT.parent / "project_attendance"
GALLERY = ATTENDANCE / "data/reference_db/mtf_reference.npz"
ARCFACE = ROOT.parent / "ICFD_yoklama_arsivi/models/buffalo_l/w600k_r50.onnx"
SCRFD = ROOT / "models/buffalo_l/det_10g.onnx"
COMPOSITES = ROOT / "outputs/mtf_composite"
DATASET = ROOT / "data/raw/MTF_face_recognition"
IOU_THRESHOLD = 0.4

sys.dont_write_bytecode = True
sys.path.insert(0, str(ATTENDANCE / "scripts"))
import face_models as fm


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_gallery(embedder, metadata):
    with np.load(GALLERY, allow_pickle=False) as db:
        vectors = db["embeddings"]
        labels = db["student_ids"].tolist()
        paths = db["image_paths"].tolist()
        aligned = db["aligned_faces"]

    if vectors.shape != (3662, 512) or len(labels) != len(paths) or len(paths) != len(vectors):
        raise ValueError("Beklenen MTF galeri boyutu 3662 × 512.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0):
        raise ValueError("Galeri embedding'leri sonlu ve L2-normalize olmalı.")
    if aligned.shape != (len(vectors), 112, 112, 3) or aligned.dtype != np.uint8:
        raise ValueError("Galerideki hizalanmış girişlerin biçimi uyumsuz.")

    for label, image_path in zip(labels, paths, strict=True):
        parts = PurePosixPath(image_path).parts
        if len(parts) != 3 or parts[0] != "train":
            raise ValueError(f"Beklenmeyen galeri yolu: {image_path}")
    manifest = metadata["students"]
    if sorted(zip(labels, paths)) != sorted(
        (label, path) for label, info in manifest.items() for path in info["used"]
    ):
        raise ValueError("Galeri NPZ ile JSON manifesti uyuşmuyor.")

    id_to_name = {}
    for label, image_path in zip(labels, paths, strict=True):
        name = PurePosixPath(image_path).parent.name
        if id_to_name.setdefault(label, name) != name:
            raise ValueError(f"Bir galeri etiketi birden çok kimlik içeriyor: {label}")
    if len(id_to_name) != 240 or len(set(id_to_name.values())) != 240:
        raise ValueError("Galeri 240 benzersiz kimlik içermeli.")

    indices = np.linspace(0, len(vectors) - 1, 8, dtype=int)
    check = np.stack([embedder.embed_aligned([aligned[i]])[0] for i in indices])
    if not np.allclose(check, vectors[indices], atol=1e-5, rtol=0):
        raise ValueError("ArcFace çıktıları galerideki örnek embedding'lerle uyuşmuyor.")
    compatibility = {
        "sample_count": len(indices),
        "max_absolute_component_error": float(np.max(np.abs(check - vectors[indices]))),
    }
    # Sort labels for the same tie-breaking order as the attendance scorer.
    order = sorted(range(len(labels)), key=labels.__getitem__)
    return (
        vectors[order],
        [id_to_name[labels[i]] for i in order],
        [paths[i] for i in order],
        compatibility,
    )


def predict(image_path, detector, embedder, gallery, names, paths):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {image_path}")
    predictions = []
    for detection in detector.detect(image):
        embedding, _ = embedder.embed(image, detection["kps"])
        if not np.allclose(np.linalg.norm(embedding), 1, atol=1e-5, rtol=0):
            raise ValueError(f"Geçersiz ArcFace embedding'i: {image_path.name}")
        scores = fm.cosine_similarity(embedding[None, :], gallery)[0]
        # Top-1 over all references is equivalent to top-1 over per-identity maxima.
        best = int(scores.argmax())
        predictions.append({
            "detection_id": len(predictions) + 1,
            "bbox_xyxy": detection["box"],
            "scrfd_score": detection["score"],
            "landmarks_xy": detection["kps"].tolist(),
            "predicted_identity": names[best],
            "cosine_similarity": float(scores[best]),
            "gallery_reference": paths[best],
        })
    return {"image": image_path.name, "height": image.shape[0], "width": image.shape[1],
            "detections": predictions}


def iou(a, b):
    overlap_width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_width * overlap_height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def evaluate(prediction, annotation, gallery_names):
    width, height = prediction["width"], prediction["height"]
    if (annotation["image_name"] != prediction["image"]
            or annotation["image_size"] != {"width": width, "height": height}
            or annotation["bbox_format"] != "xyxy; x1, y1 inclusive; x2, y2 exclusive"):
        raise ValueError(f"Ground Truth görüntü veya kutu biçimi uyuşmuyor: {prediction['image']}")

    people = annotation["people"]
    if len(people) != annotation["person_count"] or len({p["seat_id"] for p in people}) != len(people):
        raise ValueError(f"Ground Truth yüz sayısı veya koltuk kimlikleri geçersiz: {prediction['image']}")
    boxes = []
    for person in people:
        x1, y1, x2, y2 = (person["bbox"][v] for v in ("x1", "y1", "x2", "y2"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Geçersiz Ground Truth kutusu: {prediction['image']} / {person['seat_id']}")
        if person["identity_id"] not in gallery_names:
            raise ValueError(f"Kimlik galeride bulunamadı: {person['identity_id']}")
        boxes.append((x1, y1, x2, y2))

    detections = prediction["detections"]
    # Match by geometry only, in descending IoU order as in run_attendance.py.
    pairs = sorted(
        ((iou(det["bbox_xyxy"], box), d, g)
         for d, det in enumerate(detections) for g, box in enumerate(boxes)),
        reverse=True,
    )
    matched_detections, gt_matches = set(), {}
    for overlap, detection_id, gt_id in pairs:
        if overlap < IOU_THRESHOLD:
            break
        if detection_id not in matched_detections and gt_id not in gt_matches:
            matched_detections.add(detection_id)
            gt_matches[gt_id] = (detections[detection_id], overlap)

    def row(person, detection, overlap):
        truth = person["identity_id"] if person else None
        predicted = detection.get("predicted_identity")
        if person is None:
            outcome = "false_detection"
        elif not detection:
            outcome = "missed"
        elif predicted == "Unknown":
            outcome = "unknown"
        else:
            outcome = "correct" if predicted == truth else "wrong"
        return {
            "image": prediction["image"],
            "seat_id": person["seat_id"] if person else None,
            "true_identity": truth,
            "predicted_identity": predicted,
            "cosine_similarity": detection.get("cosine_similarity"),
            "result": outcome,
            "detection_id": detection.get("detection_id"),
            "scrfd_score": detection.get("scrfd_score"),
            "iou": overlap,
            "gallery_reference": detection.get("gallery_reference"),
        }

    rows = [row(person, *gt_matches.get(i, ({}, None))) for i, person in enumerate(people)]
    rows.extend(row(None, det, None) for i, det in enumerate(detections) if i not in matched_detections)
    return rows


def metrics(rows):
    total = sum(r["true_identity"] is not None for r in rows)
    detected = sum(r["detection_id"] is not None for r in rows)
    correct = sum(r["result"] == "correct" for r in rows)
    false_detections = sum(r["result"] == "false_detection" for r in rows)
    return {
        "gt_faces": total,
        "detections": detected,
        "matched_detections": detected - false_detections,
        "missed_faces": sum(r["result"] == "missed" for r in rows),
        "correct_identity": correct,
        "wrong_identity": sum(r["result"] == "wrong" for r in rows),
        "unknown": sum(r["predicted_identity"] == "Unknown" for r in rows),
        "false_detections": false_detections,
        "end_to_end_accuracy": correct / total if total else None,
        "correct_per_detection": correct / detected if detected else None,
    }


def verify_source_split(annotations, gallery_paths):
    test_paths = {ROOT / p["source_image"] for a in annotations for p in a["people"]}
    if any(not p.is_relative_to(DATASET / "test") for p in test_paths):
        raise ValueError("Kompozit kaynaklarından biri MTF test klasöründe bulunmuyor.")
    test_hashes = {digest(path): path for path in sorted(test_paths)}
    for relative in gallery_paths:
        path = DATASET / relative
        same_test = test_hashes.get(digest(path))
        if same_test:
            raise ValueError(f"Train/test kaynak içerikleri aynı: {path} / {same_test}")
    return {"unique_test_sources": len(test_paths), "gallery_photos_checked": len(gallery_paths),
            "exact_sha256_overlaps": 0}


def write_report(path, summary):
    overall = summary["overall"]
    lines = [
        "# Test B — SCRFD + ArcFace uçtan uca yoklama",
        "",
        f"**Uçtan uca doğruluk %{100 * overall['end_to_end_accuracy']:.2f} "
        f"({overall['correct_identity']}/{overall['gt_faces']}).** "
        "Payda tüm Ground Truth yüzlerini, kaçırılanlar dahil, kapsar.",
        "",
        f"SCRFD {overall['detections']} tespit üretti. "
        f"{overall['matched_detections']} tespit Ground Truth ile eşleşti "
        f"ve {overall['false_detections']} tespit eşleşme dışı kaldı. "
        f"Kaçırılan yüz sayısı {overall['missed_faces']}. "
        f"Doğru kimlik {overall['correct_identity']}, yanlış kimlik {overall['wrong_identity']}, "
        f"Unknown {overall['unknown']}.",
        "",
        "SCRFD ayarları 640×640 girdi, 0,50 tespit skoru eşiği ve 0,40 NMS eşiğidir. "
        "ArcFace, SCRFD'nin beş noktasından 112×112 hizalama ve 512 boyutlu embedding üretir. "
        "Kimlik skoru, o kimliğe ait train embedding'leri arasındaki en yüksek kosinüs benzerliğidir. "
        "Her tespit bağımsız top-1 kararı alır. Galeride kalibre edilmiş Unknown eşiği "
        "bulunmadığı için eşiksiz top-1 kullanıldı.",
        "",
        f"Ground Truth dosyaları {len(summary['per_image'])} görüntünün tahminleri kaydedildikten sonra okundu. "
        "Değerlendirmede kutular azalan IoU sırasıyla, IoU ≥ 0,40 koşuluyla birebir eşleştirildi. "
        "Kimlik bilgileri ancak bu eşleştirmeden sonra karşılaştırıldı.",
        "",
        "| Kompozit | GT | Tespit | Kaçan | Doğru | Yanlış | Unknown | Eşleşmeyen tespit | Doğruluk |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["per_image"]:
        lines.append(
            f"| {m['image']} | {m['gt_faces']} | {m['detections']} | {m['missed_faces']} | "
            f"{m['correct_identity']} | {m['wrong_identity']} | {m['unknown']} | "
            f"{m['false_detections']} | %{100 * m['end_to_end_accuracy']:.2f} |"
        )
    lines += [
        "",
        "Kimlik bazında sonuçlar [identities.csv](identities.csv), "
        "yüz bazında tahminler ve skorlar [faces.csv](faces.csv) dosyasında. "
        "Kaçırılan yüzlerin tahmini ve benzerlik skoru boş bırakıldı.",
        "",
    ]
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/arcface_test_b")
    parser.add_argument("--image-pattern", help="Kompozit klasöründe test edilecek PNG dosyalarının deseni.")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Yeni bir çıktı klasörü gerekli: {args.output}")

    pattern = args.image_pattern or "composite_*_near_08p_*.png"
    if Path(pattern).name != pattern or not pattern.endswith(".png"):
        parser.error("--image-pattern, .png ile biten bir dosya adı deseni olmalı.")
    images = sorted(path for path in COMPOSITES.glob(pattern) if path.is_file())
    if args.image_pattern is None and len(images) != 7:
        raise ValueError(f"Yedi kompozit bekleniyor, {len(images)} bulundu.")
    if not images:
        raise ValueError(f"Kompozit bulunamadı: {pattern}")
    manifest_path = GALLERY.with_suffix(".json")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata["models"] != {"detector": SCRFD.name, "embedder": ARCFACE.name}:
        raise ValueError("Model dosya adları galeri manifestiyle uyuşmuyor.")
    embedder = fm.ArcFace(ARCFACE)
    gallery, names, gallery_paths, compatibility = load_gallery(embedder, metadata)
    detector = fm.SCRFD(path=SCRFD, input_size=640, score_threshold=0.5, nms_threshold=0.4)
    model_and_gallery = {
        key: {"path": str(path), "sha256": digest(path)}
        for key, path in {
            "gallery": GALLERY, "gallery_manifest": manifest_path, "arcface": ARCFACE,
            "scrfd": SCRFD, "model_code": Path(fm.__file__),
        }.items()
    }

    predictions = []
    for image in images:
        prediction = predict(image, detector, embedder, gallery, names, gallery_paths)
        predictions.append(prediction)
        print(f"{image.name}: {len(prediction['detections'])} SCRFD", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "predictions.json", predictions)

    print("Tahminler kaydedildi. Ground Truth değerlendirmesi başlıyor.", flush=True)
    annotation_paths = [p.with_name(f"{p.stem}_ground_truth.json") for p in images]
    annotations = [json.loads(p.read_text(encoding="utf-8")) for p in annotation_paths]
    source_audit = verify_source_split(annotations, gallery_paths)
    gallery_names = set(names)
    all_rows, per_image = [], []
    for prediction, annotation in zip(predictions, annotations, strict=True):
        rows = evaluate(prediction, annotation, gallery_names)
        all_rows.extend(rows)
        per_image.append({"image": prediction["image"], **metrics(rows)})
    test_identities = sorted({r["true_identity"] for r in all_rows if r["true_identity"] is not None})
    per_identity = [
        {"identity": name, **metrics([r for r in all_rows if r["true_identity"] == name])}
        for name in test_identities
    ]
    summary = {
        "overall": metrics(all_rows),
        "per_image": per_image,
        "per_identity": per_identity,
        "settings": {
            "scrfd": {"input_size": 640, "score_threshold": 0.5, "nms_threshold": 0.4},
            "evaluation_iou_threshold": IOU_THRESHOLD,
            "unknown_threshold": None,
            "identity_score": "maximum_cosine_similarity_over_identity_references",
            "gallery_identities": len(gallery_names),
            "gallery_embeddings": len(gallery),
            "test_identities": len(test_identities),
        },
        "gallery_compatibility": compatibility,
        "source_audit": source_audit,
        "model_and_gallery": model_and_gallery,
        "image_and_annotation_files": {str(p): digest(p) for p in [*images, *annotation_paths]},
    }
    write_csv(args.output / "faces.csv", all_rows)
    write_csv(args.output / "images.csv", per_image)
    write_csv(args.output / "identities.csv", per_identity)
    write_report(args.output / "report.md", summary)
    write_json(args.output / "summary.json", summary)
    print(f"Rapor: {args.output / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
