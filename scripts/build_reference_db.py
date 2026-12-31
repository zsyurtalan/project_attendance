
"""
MTF Reference Face Database

MTF train klasorundeki referans yuzler SCRFD ile tespit edilir.
ArcFace ile 512 boyutlu embedding uretilir.

MTF test klasoru referans veritabani olusturulurken kullanilmaz.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import face_models as fm

ROOT = Path(__file__).resolve().parents[1]

# Eski ICFD dataset ayarlari:
# DATASET_DIR = ROOT / "data" / "raw" / "ICFD_Samples"
# SPLITS_DIR = ROOT / "data" / "splits"

# MTF dataset ayarlari
DATASET_DIR = ROOT / "data" / "MTF_Samples"
DB_DIR = ROOT / "data" / "reference_db"
DEBUG_DIR = ROOT / "outputs" / "attendance"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# Eski ICFD referans secimi:
# def reference_rows():
#     with (SPLITS_DIR / "reference.csv").open(encoding="utf-8") as f:
#         return [
#             r for r in csv.DictReader(f)
#             if r["is_registered"] == "1"
#         ]


def reference_rows(dataset_dir):
    train_dir = dataset_dir / "train"

    if not train_dir.is_dir():
        raise FileNotFoundError(train_dir)

    folders = sorted(
        p for p in train_dir.iterdir()
        if p.is_dir()
    )

    if len(folders) != 240:
        raise ValueError(
            f"Expected 240 MTF identities, found {len(folders)}"
        )

    rows = []

    for index, folder in enumerate(folders, start=1):
        student_id = f"{index:03d}"

        for photo in sorted(folder.iterdir()):
            if (
                photo.is_file()
                and photo.suffix.lower() in IMAGE_EXTENSIONS
            ):
                rows.append({
                    "student_id": student_id,
                    "image_path": photo.relative_to(
                        dataset_dir
                    ).as_posix()
                })

    return rows


def gallery_sheet(student_faces, cell=80, per_row=10):
    rows = []

    for student_id, aligned in sorted(student_faces.items()):
        tiles = [
            cv2.resize(a, (cell, cell))
            for a in aligned[:per_row]
        ]

        tiles += [
            np.full((cell, cell, 3), 255, np.uint8)
            for _ in range(per_row - len(tiles))
        ]

        label = np.full((cell, 60, 3), 255, np.uint8)

        cv2.putText(
            label, student_id, (8, cell // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 0), 2
        )

        rows.append(np.hstack([label] + tiles))

    return np.vstack(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_DIR
    )

    parser.add_argument(
        "--name",
        default="mtf_reference"
    )

    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    name = args.name

    npz_path = DB_DIR / f"{name}.npz"
    json_path = DB_DIR / f"{name}.json"

    if npz_path.exists() or json_path.exists():
        raise FileExistsError(
            "Reference database already exists."
        )

    rows = reference_rows(dataset_dir)

    detector = fm.SCRFD(
        input_size=640,
        score_threshold=0.50,
        nms_threshold=0.40
    )

    embedder = fm.ArcFace()

    embeddings = []
    labels = []
    paths = []
    aligned_faces = []

    aligned_by_student = defaultdict(list)

    manifest = defaultdict(
        lambda: {
            "used": [],
            "no_face": []
        }
    )

    print(
        f"Total train images: {len(rows)}",
        flush=True
    )

    for idx, row in enumerate(rows, start=1):
        student_id = row["student_id"]
        image_path = row["image_path"]

        record = manifest[student_id]

        image = cv2.imread(
            str(dataset_dir / image_path)
        )

        face = None

        if image is not None:
            face = fm.detect_single_face(
                detector, image
            )

        if face is None:
            record["no_face"].append(image_path)

        else:
            embedding, aligned = embedder.embed(
                image, face["kps"]
            )

            embeddings.append(embedding)
            labels.append(student_id)
            paths.append(image_path)
            aligned_faces.append(aligned)

            aligned_by_student[student_id].append(
                aligned
            )

            record["used"].append(image_path)

        if idx % 50 == 0 or idx == len(rows):
            print(
                f"[{idx}/{len(rows)}] processed",
                flush=True
            )

    if len(set(labels)) != 240:
        raise ValueError(
            "Reference gallery must contain all 240 identities."
        )

    DB_DIR.mkdir(parents=True, exist_ok=True)

    np.savez(
        npz_path,
        embeddings=np.array(embeddings, np.float32),
        student_ids=np.array(labels),
        image_paths=np.array(paths),
        aligned_faces=np.array(aligned_faces, np.uint8)
    )

    info = {
        "name": name,
        "dataset": "MTF",
        "split": "train",
        "models": {
            "detector": fm.DETECTOR_PATH.name,
            "embedder": fm.EMBEDDER_PATH.name
        },
        "settings": {
            "input_size": 640,
            "score_threshold": 0.50,
            "nms_threshold": 0.40
        },
        "students": dict(sorted(manifest.items()))
    }

    json_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    out_dir = DEBUG_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    preview_faces = dict(
        sorted(aligned_by_student.items())[:20]
    )

    if preview_faces:
        cv2.imwrite(
            str(out_dir / "00_reference_gallery.png"),
            gallery_sheet(preview_faces)
        )

    print("\nReference database completed.")
    print("Unique identities:", len(set(labels)))
    print("Embedding shape:", np.array(embeddings).shape)
    print("Images without face:", len(rows) - len(embeddings))
    print("Database:", npz_path)
    print("Manifest:", json_path)


if __name__ == "__main__":
    main()
