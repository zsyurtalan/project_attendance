import cv2
import numpy as np
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GALLERY = ROOT / "data/reference_db/mtf_reference.npz"
OUTPUT = ROOT / "data/reference_db/lbph_reference.yml"
METADATA = ROOT / "data/reference_db/lbph_reference.json"

with np.load(GALLERY, allow_pickle=False) as db:
    faces = db["aligned_faces"]
    student_ids = db["student_ids"].tolist()
    paths = db["image_paths"].tolist()

assert faces.shape == (3662, 112, 112, 3)
assert len(student_ids) == len(paths) == len(faces)
assert all(p.startswith("train/") for p in paths)

unique_ids = sorted(set(student_ids))
assert len(unique_ids) == 240

id_to_label = {
    sid: i for i, sid in enumerate(unique_ids)
}

labels = np.array(
    [id_to_label[sid] for sid in student_ids],
    dtype=np.int32
)

gray_faces = [
    cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    for face in faces
]

model = cv2.face.LBPHFaceRecognizer_create(
    radius=1,
    neighbors=8,
    grid_x=8,
    grid_y=8
)

print("Training LBPH...", flush=True)

start = time.perf_counter()
model.train(gray_faces, labels)
elapsed = time.perf_counter() - start

model.write(str(OUTPUT))

metadata = {
    "method": "LBPH",
    "dataset": "MTF_Samples/train",
    "total_images": len(faces),
    "unique_identities": len(unique_ids),
    "image_size": [112, 112],
    "grayscale": True,
    "radius": 1,
    "neighbors": 8,
    "grid_x": 8,
    "grid_y": 8,
    "training_seconds": elapsed,
    "label_to_student_id": {
        str(i): sid for sid, i in id_to_label.items()
    },
    "image_paths": paths
}

METADATA.write_text(
    json.dumps(metadata, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("LBPH training completed.")
print("Total train images:", len(faces))
print("Unique identities:", len(unique_ids))
print("Training time:", round(elapsed, 2), "seconds")
print("Model:", OUTPUT)
print("Metadata:", METADATA)
