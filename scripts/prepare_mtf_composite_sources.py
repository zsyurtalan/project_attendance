"""Kompozit için train kopyaları hariç test fotoğraflarını listeler."""

import csv
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "MTF_face_recognition"
OUTPUT = ROOT / "data" / "mtf_composite"


def split_images(split_dir):
    images = sorted(
        path
        for path in split_dir.glob("*/*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not images:
        raise SystemExit(f"Kimlik klasörlerinde JPEG bulunamadı: {split_dir}")
    return images


def sha256(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").digest()


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    train_images = split_images(DATASET / "train")
    test_images = split_images(DATASET / "test")

    train_by_digest = defaultdict(list)
    for image in train_images:
        train_by_digest[sha256(image)].append(image.relative_to(ROOT).as_posix())

    eligible = []
    excluded = []
    for image in test_images:
        source = (image.parent.name, image.relative_to(ROOT).as_posix())
        train_matches = train_by_digest.get(sha256(image), ())
        if train_matches:
            excluded.extend((*source, match) for match in train_matches)
        else:
            eligible.append(source)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    columns = ("identity", "test_image")
    write_csv(OUTPUT / "eligible_test_images.csv", columns, eligible)
    write_csv(OUTPUT / "excluded_train_duplicates.csv", (*columns, "matching_train_image"), excluded)
    print(f"Train: {len(train_images)} | Test: {len(test_images)}")
    print(f"Kompozit: {len(eligible)} | Haric tutulan test: {len(test_images) - len(eligible)}")


if __name__ == "__main__":
    main()
