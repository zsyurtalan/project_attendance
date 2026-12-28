"""classroom_01 için ön sıradan başlayarak MTF portreleri seçer."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import random

import cv2
import numpy as np

from render_mtf_composite import ARCHIVE, ROOT, SOURCE_LIST, load_placement_engine, read_image


PROMPTS = ROOT / "data" / "MTF_Samples" / "Prompts" / "test"
ROWS = (
    (("seat_01", "male"), ("seat_02", "female"), ("seat_03", "female")),
    (("seat_04", "male"), ("seat_05", "male"), ("seat_06", "female")),
    (("seat_07", "male"), ("seat_08", "female")),
)
ROW_NAMES = ("front", "middle", "back")
EYE_LANDMARKS = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


def load_photo_pools():
    by_identity = defaultdict(set)
    with SOURCE_LIST.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            by_identity[row["identity"]].add(row["test_image"])

    pools = defaultdict(dict)
    for identity, photos in by_identity.items():
        prompt = PROMPTS / f"{identity}.txt"
        if prompt.is_file():
            fields = prompt.read_text(encoding="utf-8-sig").strip().split(",")
            if len(fields) > 1:
                pools[fields[1].strip().casefold()][identity] = photos

    # Curated local fallback for the identities used in classroom_09. The current
    # MTF_Samples tree has no Prompts/test directory, so preserve gender matching
    # without creating another dataset folder.
    gender_by_identity = {
        "Hema Malini":"female", "Salman Khan":"male", "Park Bo-gum":"male",
        "Yoo Joon Sang":"male", "Jung Hae-in":"male", "Christopher Lloyd":"male",
        "Forest Whitaker":"male", "Taraji Henson":"female", "Harrison Ford":"male",
        "Ranbir Kapoor":"male", "Rachel McAdams":"female", "Martin Sheen":"male",
        "Daniel Radcliffe":"male", "Aamir Khan":"male", "Lee Young-ae":"female",
        "Morgan Freeman":"male", "Song Ok-sook":"female", "Clint Eastwood":"male",
        "Ayushmann Khurrana":"male", "Yoon Yeo-jeong":"female", "Liu Xiaoqing":"female",
        "Katrina Kaif":"female", "Kang Ha-neul":"male", "Angelababy":"female",
        "Sunny Leone":"female", "Kim Hee-sun":"female", "Denzel Washington":"male",
        "Lee Min Ho":"male", "Kirsten Dunst":"female", "Jennifer Connelly":"female",
        "Nicole Kidman":"female", "Kerry Washington":"female", "Han Hyo-joo":"female",
        "Kim Go-eun":"female", "Andrew Garfield":"male", "Choi Ji-woo":"female",
        "Chris Rock":"male", "Jung Yu-mi":"female", "Keke Palmer":"female",
        "Neha Sharma":"female", "Lee Da-hae":"female", "Sean Connery":"male",
        "Tang Wei":"female", "Irrfan Khan":"male", "Gloria Stuart":"female",
        "Rakul Preet Singh":"female", "Disha Patani":"female", "Akshay Kumar":"male",
        "Yami Gautam":"female", "Angela Lansbury":"female", "Saif Ali Khan":"male",
        "Ranveer Singh Bhavnani":"male", "Donald Sutherland":"male", "Gong Hyo-jin":"female",
        "Lee Seung-gi":"male", "Kim Hye-ja":"female", "Im Ye-jin":"female",
        "Ko So-young":"female", "Pooja Hegde":"female", "Amitabh Bachchan":"male",
        "Ju Jingyi":"female", "Kang Han-na":"female", "Kim Ji-won":"female",
        "Kim Tae-ri":"female", "Park Bo-young":"female", "Park Min-young":"female",
        "Sameera Reddy":"female", "Samantha Ruth Prabhu":"female", "Liu Yifei":"female",
        "Jackie Chan":"male", "Samuel L. Jackson":"male", "Robert Downey Jr":"male",
        "Daniel Sharman":"male", "Han Seok Kyu":"male",
    }
    if not pools and by_identity:
        for identity, photos in by_identity.items():
            label = gender_by_identity.get(identity)
            if label:
                pools[label][identity] = photos
        print(f"UYARI: Prompts/test yok; yerel e?lemede erkek={len(pools['male'])}, kad?n={len(pools['female'])} kimlik.", flush=True)
    return pools


def portrait_score(photo, landmarks, rotation, faces, max_yaw=18.0):
    keys = faces.KEYPOINT_INDICES
    keypoints = {name: landmarks[index] for name, index in keys.items()}
    pose = faces.head_pose(rotation, keypoints)
    yaw, pitch, roll = (abs(pose[f"{angle}_deg"]) for angle in ("yaw", "pitch", "roll"))
    if yaw > max_yaw or pitch > 22 or roll > 15:
        return None

    for eye_indices in EYE_LANDMARKS:
        outer, upper_a, upper_b, inner, lower_b, lower_a = landmarks[list(eye_indices)]
        width = np.linalg.norm(outer - inner)
        opening = np.linalg.norm(upper_a - lower_a) + np.linalg.norm(upper_b - lower_b)
        if not width or opening < 0.28 * width:
            return None

    eye_axis = keypoints["right_eye"] - keypoints["left_eye"]
    if np.linalg.norm(eye_axis) < 45:
        return None
    brow = landmarks[faces.EYEBROW_TOP_INDICES].mean(axis=0)
    forehead_axis = keypoints["forehead"] - brow
    polygon = np.array([
        brow + fraction * forehead_axis + side * eye_axis
        for fraction, side in ((0.25, -0.48), (0.25, 0.48), (0.8, 0.48), (0.8, -0.48))
    ])
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(grey.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon).astype(np.int32), 1)
    forehead = grey[mask > 0]
    if not forehead.size:
        return None

    cheek_x, cheek_y = np.clip(
        np.round(landmarks[[50, 280]]).astype(int), (0, 0), (grey.shape[1] - 1, grey.shape[0] - 1)
    ).T
    cheek_light = np.median(grey[cheek_y, cheek_x])
    dark_fraction = float(np.mean(forehead < cheek_light - 32))

    # Ağızla çene arasındaki ten bölgesini, yanak rengini referans alarak
    # puanla. Mikrofon ve benzeri nesneler burada renk farkı yaratabilir.
    mouth = landmarks[[61, 291]].mean(axis=0)
    chin_axis = keypoints["chin"] - mouth
    chin_patch = np.array([
        mouth + fraction * chin_axis + side * eye_axis
        for fraction, side in ((0.48, -0.32), (0.48, 0.32), (0.88, 0.32), (0.88, -0.32))
    ])
    mask.fill(0)
    cv2.fillConvexPoly(mask, np.round(chin_patch).astype(np.int32), 1)
    lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB).astype(np.float32)
    chin = lab[mask > 0]
    if not chin.size:
        return None
    cheek = np.median(lab[cheek_y, cheek_x], axis=0)
    chroma_difference = np.linalg.norm(chin[:, 1:] - cheek[1:], axis=1)
    unusual_chin = (chroma_difference > 19) | (np.abs(chin[:, 0] - cheek[0]) > 60)
    obstruction_penalty = 36 * float(np.mean(unusual_chin))
    eye_width = np.linalg.norm(eye_axis)
    mouth_opening = np.linalg.norm(landmarks[13] - landmarks[14]) / eye_width

    # Gözleri aynı ölçeğe getirip iki gözden daha bulanık olanı puanla.
    eye_size = (round(0.52 * eye_width), round(0.36 * eye_width))
    eye_sharpness = []
    for eye in (keypoints["left_eye"], keypoints["right_eye"]):
        patch = cv2.getRectSubPix(grey, eye_size, tuple(eye))
        patch = cv2.resize(patch, (52, 36), interpolation=cv2.INTER_AREA)
        sharpness = cv2.Laplacian(cv2.GaussianBlur(patch, (3, 3), 0.6), cv2.CV_32F).var()
        eye_sharpness.append(float(sharpness))
    focus_bonus = 16 * math.log1p(min(eye_sharpness) / 12)
    return (
        1.5 * yaw + pitch + 0.55 * roll + 40 * dark_fraction
        + obstruction_penalty + 24 * mouth_opening - focus_bonus
    )


def rank_portraits(pool, faces, landmarker, rng, max_yaw=18.0):
    identities = rng.sample(sorted(pool), min(16, len(pool)))
    candidates = []
    for identity in identities:
        paths = sorted(pool[identity])
        for path in rng.sample(paths, min(2, len(paths))):
            photo = read_image(ROOT / path)
            landmarks, rotation = faces.detect_landmarks(landmarker, photo)
            if landmarks is not None:
                score = portrait_score(photo, landmarks, rotation, faces, max_yaw)
                if score is not None:
                    candidates.append((score, identity, path))
    return sorted(candidates)


def select_rows(through_row, seed, archive, base_plan=None, replace_seat=None, exclude_plan=None, max_yaw=18.0):
    occupied_rows = ROWS[: ROW_NAMES.index(through_row) + 1]
    occupied_seats = {seat for row in occupied_rows for seat, _ in row}
    previous_people = base_plan["people"] if base_plan is not None else []
    previous_by_seat = {person["seat_id"]: person for person in previous_people}
    used = {person["identity"] for person in previous_people}
    if base_plan is not None and (
        base_plan["template"] != "templates/classroom_01.png"
        or not previous_by_seat.keys() <= occupied_seats
        or len(previous_by_seat) != len(previous_people)
        or len(used) != len(previous_people)
    ):
        raise ValueError("Önceki planın şablonu ile benzersiz koltuk ve kimlikleri uyuşmalı.")
    if replace_seat is not None and replace_seat not in previous_by_seat:
        raise ValueError("Değiştirilecek koltuk önceki planda dolu olmalı.")

    excluded = set(base_plan.get("excluded_identities", ())) if base_plan is not None else set()
    if exclude_plan is not None:
        excluded.update(person["identity"] for person in exclude_plan["people"])
    if used & excluded:
        raise ValueError("Korunan koltuklardan birinin kimliği hariç tutulanlar arasında.")

    pools = load_photo_pools()
    engine = load_placement_engine(archive)
    rng = random.Random(seed)
    with engine.faces.create_landmarker() as landmarker:
        ranked = {
            label: rank_portraits(
                {identity: photos for identity, photos in pools[label].items() if identity not in excluded},
                engine.faces,
                landmarker,
                rng,
                max_yaw,
            )
            for label in ("male", "female")
        }

    people = [person for person in previous_people if person["seat_id"] != replace_seat]
    for row in occupied_rows:
        for seat, label in row:
            if replace_seat is not None and seat != replace_seat:
                continue
            if seat in previous_by_seat and seat != replace_seat:
                continue
            pick = next((candidate for candidate in ranked[label] if candidate[1] not in used), None)
            if pick is None:
                raise ValueError(f"{seat} için uygun aday bulunamadı. Başka bir --seed deneyin.")
            _, identity, path = pick
            used.add(identity)
            people.append({"seat_id": seat, "identity": identity, "test_image": path})

    filled_seats = {person["seat_id"] for person in people}
    plan = {
        "template": "templates/classroom_01.png",
        "seed": seed,
        "people": sorted(people, key=lambda person: person["seat_id"]),
        "empty_seats": [seat for row in ROWS for seat, _ in row if seat not in filled_seats],
        "keep_source_hair": False,
    }
    if base_plan is not None and base_plan.get("seat_fits"):
        plan["seat_fits"] = base_plan["seat_fits"]
    if base_plan is not None and base_plan.get("seat_scales"):
        plan["seat_scales"] = base_plan["seat_scales"]
    if excluded:
        plan["excluded_identities"] = sorted(excluded)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through-row", choices=ROW_NAMES, default="front")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--base-plan", type=Path, help="Daha önce doldurulan koltukları koruyan plan.")
    parser.add_argument("--replace-seat", help="Önceki planda yalnızca bu koltuğa farklı bir kimlik seç.")
    parser.add_argument("--exclude-plan", type=Path, help="Bu plandaki kimlikleri yeni seçimden çıkar.")
    parser.add_argument("--max-yaw", type=float, default=18.0, help="Yeni yüzlerin en fazla sağa/sola dönüşü, derece.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.max_yaw <= 18:
        parser.error("--max-yaw 0'dan büyük ve en fazla 18 olmalı.")
    try:
        base_plan = json.loads(args.base_plan.read_text(encoding="utf-8")) if args.base_plan else None
        exclude_plan = json.loads(args.exclude_plan.read_text(encoding="utf-8")) if args.exclude_plan else None
        plan = select_rows(
            args.through_row, args.seed, args.archive, base_plan, args.replace_seat, exclude_plan, args.max_yaw
        )
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(plan, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
