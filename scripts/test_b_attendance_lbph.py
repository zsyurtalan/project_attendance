import argparse
import hashlib
import json
import time
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

if not hasattr(hashlib, "file_digest"):
    hashlib.file_digest = lambda f, d: hashlib.new(d, f.read())

import face_models as fm
import test_b_attendance as t

ROOT = Path(__file__).resolve().parents[1]

MODEL = ROOT / "data/reference_db/lbph_reference.yml"
METADATA = ROOT / "data/reference_db/lbph_reference.json"
GALLERY = ROOT / "data/reference_db/mtf_reference.npz"
SCRFD = ROOT / "models/buffalo_l/det_10g.onnx"

t.ROOT = ROOT
t.DATASET = ROOT / "data/MTF_Samples"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--classroom", required=True)
    args = parser.parse_args()

    classroom = args.classroom.zfill(2)

    composites = ROOT / f"outputs/mtf_composite_classroom_{classroom}"
    output = ROOT / f"outputs/classroom_{classroom}_lbph_1024_conf050_nms040"

    images = sorted(composites.glob("*_composite_*.png"))

    if not images:
        raise FileNotFoundError(composites)

    if output.exists():
        raise FileExistsError(output)

    metadata = json.loads(METADATA.read_text(encoding="utf-8"))

    with np.load(GALLERY, allow_pickle=False) as db:
        student_ids = db["student_ids"].tolist()
        gallery_paths = db["image_paths"].tolist()

    if metadata["image_paths"] != gallery_paths:
        raise ValueError("LBPH gallery paths do not match.")

    id_to_name = {}

    for sid, path in zip(student_ids, gallery_paths):
        name = PurePosixPath(path).parent.name

        if id_to_name.setdefault(sid, name) != name:
            raise ValueError("Identity mapping mismatch.")

    label_to_name = {
        int(label): id_to_name[sid]
        for label, sid in metadata["label_to_student_id"].items()
    }

    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(str(MODEL))

    detector = fm.SCRFD(
        SCRFD,
        input_size=1024,
        score_threshold=0.50,
        nms_threshold=0.40
    )

    predictions = []
    recognition_seconds = 0.0
    detection_seconds = 0.0

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read: {image_path}")

        start = time.perf_counter()
        detections = detector.detect(image)
        detection_seconds += time.perf_counter() - start

        faces = []

        for detection in detections:
            start = time.perf_counter()

            aligned = fm.align_face(image, detection["kps"])
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

            label, distance = model.predict(gray)

            recognition_seconds += time.perf_counter() - start

            faces.append({
                "detection_id": len(faces) + 1,
                "bbox_xyxy": np.asarray(detection["box"]).tolist(),
                "scrfd_score": float(detection["score"]),
                "landmarks_xy": detection["kps"].tolist(),
                "predicted_identity": label_to_name[label],
                "lbph_distance": float(distance)
            })

        predictions.append({
            "image": image_path.name,
            "height": image.shape[0],
            "width": image.shape[1],
            "detections": faces
        })

        print(f"{image_path.name}: {len(faces)} SCRFD", flush=True)

    output.mkdir(parents=True)

    t.write_json(output / "predictions.json", predictions)

    annotations = [
        json.loads(
            p.with_name(
                f"{p.stem}_ground_truth.json"
            ).read_text(encoding="utf-8")
        )
        for p in images
    ]

    source_audit = t.verify_source_split(
        annotations, gallery_paths
    )

    all_rows = []
    per_image = []

    for prediction, annotation in zip(predictions, annotations):
        rows = t.evaluate(
            prediction,
            annotation,
            set(id_to_name.values())
        )

        distances = {
            d["detection_id"]: d["lbph_distance"]
            for d in prediction["detections"]
        }

        for row in rows:
            row.pop("cosine_similarity", None)
            row.pop("gallery_reference", None)

            row["lbph_distance"] = distances.get(
                row["detection_id"]
            )

        all_rows.extend(rows)

        per_image.append({
            "image": prediction["image"],
            **t.metrics(rows)
        })

    identities = sorted({
        r["true_identity"]
        for r in all_rows
        if r["true_identity"] is not None
    })

    per_identity = [
        {
            "identity": name,
            **t.metrics([
                r for r in all_rows
                if r["true_identity"] == name
            ])
        }
        for name in identities
    ]

    overall = t.metrics(all_rows)

    gt = overall["gt_faces"]
    detected = overall["detections"]
    matched = overall["matched_detections"]
    correct = overall["correct_identity"]

    precision = matched / detected if detected else 0
    recall = matched / gt if gt else 0

    overall.update({
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        ),
        "recognition_accuracy_matched": (
            correct / matched if matched else 0
        )
    })

    summary = {
        "method": "SCRFD + LBPH",
        "classroom": classroom,
        "overall": overall,
        "per_image": per_image,
        "per_identity": per_identity,
        "settings": {
            "scrfd": {
                "input_size": 1024,
                "score_threshold": 0.50,
                "nms_threshold": 0.40
            },
            "lbph": {
                "radius": model.getRadius(),
                "neighbors": model.getNeighbors(),
                "grid_x": model.getGridX(),
                "grid_y": model.getGridY()
            },
            "evaluation_iou_threshold": t.IOU_THRESHOLD,
            "unknown_threshold": None,
            "gallery_images": len(gallery_paths),
            "gallery_identities": len(id_to_name)
        },
        "timing": {
            "detection_seconds": detection_seconds,
            "recognition_seconds": recognition_seconds,
            "total_inference_seconds": (
                detection_seconds + recognition_seconds
            )
        },
        "source_audit": source_audit
    }

    t.write_csv(output / "faces.csv", all_rows)
    t.write_csv(output / "images.csv", per_image)
    t.write_csv(output / "identities.csv", per_identity)
    t.write_json(output / "summary.json", summary)

    report = [
        "# Test B - SCRFD + LBPH",
        "",
        f"Classroom: {classroom}",
        "",
        f"Ground Truth faces: {gt}",
        f"Detected faces: {detected}",
        f"Correct identities: {correct}",
        f"Wrong identities: {overall['wrong_identity']}",
        f"Missed faces: {overall['missed_faces']}",
        f"False detections: {overall['false_detections']}",
        f"End-to-end accuracy: {100 * correct / gt:.2f}%",
        f"Recognition accuracy: {100 * overall['recognition_accuracy_matched']:.2f}%",
        f"Detection precision: {100 * precision:.2f}%",
        f"Detection recall: {100 * recall:.2f}%",
        f"Detection F1: {100 * overall['detection_f1']:.2f}%",
        f"Detection time: {detection_seconds:.3f} seconds",
        f"Recognition time: {recognition_seconds:.3f} seconds",
        "",
        "SCRFD: 1024x1024 | CONF 0.50 | NMS 0.40",
        "LBPH: grayscale 112x112 | closed-set top-1",
        "Train/test exact SHA256 overlaps: 0"
    ]

    (output / "report.md").write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n".join(report))
    print("Output:", output)


if __name__ == "__main__":
    main()
