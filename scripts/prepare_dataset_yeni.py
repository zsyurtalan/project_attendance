"""
Özel veri seti (train / val / test klasör yapılı) için Faz 1 split üretici.

Beklenen klasör yapısı:
    data/raw/<DATASET_ADI>/
        train/<kisi_id>/*.jpg   (~20 görsel)
        val/<kisi_id>/*.jpg     (1 görsel)
        test/<kisi_id>/*.jpg    (2 görsel)

Kullanım:
    python scripts/prepare_dataset_custom.py --dataset-name YENI_DATASET --num-unknown 2
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_FIELDS = [
    "student_id", "image_path", "split", "purpose",
    "source", "group_id", "frame", "is_registered",
]


def list_person_images(split_dir: Path, person_folder: Path, dataset_dir: Path):
    exts = {".jpg", ".jpeg", ".png"}
    images = [p for p in sorted(person_folder.iterdir()) if p.suffix.lower() in exts]
    return [
        {
            "path": p.relative_to(dataset_dir).as_posix(),
            "frame": idx,
        }
        for idx, p in enumerate(images)
    ]


def build_splits(dataset_dir: Path, num_unknown: int):
    # train altındaki klasör isimlerini kişi listesi olarak al
    train_dir = dataset_dir / "train"
    if not train_dir.exists():
        raise SystemExit(f"Klasör bulunamadı: {train_dir}")

    person_folders = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    if len(person_folders) <= num_unknown:
        raise SystemExit("Kişi sayısı, kayıt dışı (unknown) sayısından büyük olmalı.")

    # Son `num_unknown` kişiyi kayıt dışı (Unknown) olarak ayır
    registered_folders = set(person_folders[:-num_unknown]) if num_unknown > 0 else set(person_folders)

    # Klasör adlarını sıfır dolgulu string ID'ye eşle ("01", "02", ...)
    id_map = {name: f"{i:02d}" for i, name in enumerate(person_folders, start=1)}

    splits = {"reference": [], "validation": [], "test": []}

    for folder_name in person_folders:
        student_id = id_map[folder_name]
        is_reg = folder_name in registered_folders

        # 1) TRAIN -> reference (kayıtlılar) veya unknown validation (kayıt dışılar)
        train_imgs = list_person_images(train_dir, train_dir / folder_name, dataset_dir)
        for img in train_imgs:
            if is_reg:
                splits["reference"].append({
                    "student_id": student_id,
                    "image_path": img["path"],
                    "split": "reference",
                    "purpose": "reference",
                    "source": "train",
                    "group_id": "train_session",
                    "frame": img["frame"],
                    "is_registered": 1,
                })
            else:
                splits["validation"].append({
                    "student_id": student_id,
                    "image_path": img["path"],
                    "split": "validation",
                    "purpose": "unknown_gallery_validation",
                    "source": "train",
                    "group_id": "train_session",
                    "frame": img["frame"],
                    "is_registered": 0,
                })

        # 2) VAL -> validation
        val_person = dataset_dir / "val" / folder_name
        if val_person.exists():
            for img in list_person_images(dataset_dir / "val", val_person, dataset_dir):
                splits["validation"].append({
                    "student_id": student_id,
                    "image_path": img["path"],
                    "split": "validation",
                    "purpose": "gallery_validation",
                    "source": "val",
                    "group_id": "val_session",
                    "frame": img["frame"],
                    "is_registered": int(is_reg),
                })

        # 3) TEST -> composite (kompozit sınıf görüntülerinde kullanılacak)
        test_person = dataset_dir / "test" / folder_name
        if test_person.exists():
            for img in list_person_images(dataset_dir / "test", test_person, dataset_dir):
                splits["test"].append({
                    "student_id": student_id,
                    "image_path": img["path"],
                    "split": "test",
                    "purpose": "composite",
                    "source": "test",
                    "group_id": "test_session",
                    "frame": img["frame"],
                    "is_registered": int(is_reg),
                })

    return splits, id_map, registered_folders


def write_csv(rows, path: Path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-name", required=True, help="data/raw/ altındaki klasör adı")
    parser.add_argument("--num-unknown", type=int, default=2, help="Kayıt dışı (Unknown) ayrılacak kişi sayısı")
    args = parser.parse_args()

    dataset_dir = ROOT / "data" / "raw" / args.dataset_name
    splits_dir = ROOT / "data" / "splits" / args.dataset_name
    splits_dir.mkdir(parents=True, exist_ok=True)

    splits, id_map, registered_folders = build_splits(dataset_dir, args.num_unknown)

    for split_name, rows in splits.items():
        write_csv(rows, splits_dir / f"{split_name}.csv")
        print(f"{split_name}.csv -> {len(rows)} kayıt yazıldı.")

    print(f"\nÇıktı klasörü: {splits_dir}")
    print(f"Kayıtlı kişi: {len(registered_folders)}, Kayıt dışı (Unknown): {len(id_map) - len(registered_folders)}")


if __name__ == "__main__":
    main()