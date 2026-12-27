"""Bir MTF kompoziti için farklı kimlikler, fotoğraflar ve koltuklar seçer."""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_LIST = ROOT / "data" / "mtf_composite" / "eligible_test_images.csv"
TEST_DIR = ROOT / "data" / "raw" / "MTF_face_recognition" / "test"


def select_people(template, count, seed):
    template_image = ROOT / "templates" / f"{template}.png"
    targets_file = template_image.with_name(f"{template}_faces.json")
    with targets_file.open(encoding="utf-8") as source:
        seats = [row["seat_id"] for row in json.load(source)["seats"]]

    photos_by_identity = defaultdict(set)
    with SOURCE_LIST.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            photos_by_identity[row["identity"]].add(row["test_image"])

    count = len(seats) if count is None else count
    max_people = min(len(seats), len(photos_by_identity))
    if not 1 <= count <= max_people:
        raise ValueError(f"Kişi sayısı 1 ile {max_people} arasında olmalı.")

    rng = random.Random(seed)
    identities = rng.sample(sorted(photos_by_identity), count)
    selected_seats = rng.sample(seats, count)

    people = []
    for seat, identity in zip(selected_seats, identities, strict=True):
        image_path = rng.choice(sorted(photos_by_identity[identity]))
        image = (ROOT / image_path).resolve()
        if not image.is_file() or image.parent != TEST_DIR.resolve() / identity:
            raise ValueError(f"Geçerli test fotoğrafı bulunamadı: {image_path}")
        people.append({"seat_id": seat, "identity": identity, "test_image": image_path})

    return {
        "template": template_image.relative_to(ROOT).as_posix(),
        "seed": seed,
        "people": sorted(people, key=lambda person: person["seat_id"]),
        "empty_seats": [seat for seat in seats if seat not in selected_seats],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", choices=("classroom_01", "classroom_02"), default="classroom_01")
    parser.add_argument("--count", type=int, help="Yerleştirilecek kişi sayısı. Varsayılan: tüm koltuklar.")
    parser.add_argument("--seed", type=int, help="Aynı seçimi yeniden üretmek için sayı.")
    parser.add_argument("--output", type=Path, help="Seçim planının yazılacağı yeni JSON dosyası.")
    args = parser.parse_args()

    seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(64)
    try:
        plan = select_people(args.template, args.count, seed)
        result = json.dumps(plan, ensure_ascii=False, indent=2)
        if args.output is None:
            print(result)
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(result + "\n")
            print(f"{len(plan['people'])} farklı kişi seçildi: {args.output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
