"""Yeni classroom_02.jpeg şablonu için MTF kompozitleri ve ground truth üretir."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

import cv2
import numpy as np

from prepare_mtf_composite_sources import DATASET, sha256, split_images
from render_mtf_composite import ARCHIVE, ROOT, load_placement_engine, place_portrait, read_image
from select_mtf_composite_rows import load_photo_pools, portrait_score


LAYOUT = ROOT / "templates" / "classroom_02_jpeg_faces.json"
OUTPUT = ROOT / "outputs" / "mtf_composite_classroom_02"
FIT_OPTIONS = (("landmarks", 1.02), ("landmarks", 1.09), ("full_ellipse", 1.0), ("full_ellipse", 1.05))
LANDMARK_NAMES = ("left_eye", "right_eye", "nose", "mouth", "chin")


@dataclass
class Portrait:
    identity: str
    path: str
    landmarks: np.ndarray
    pose: dict
    tone: np.ndarray
    cheek_light_difference: float
    quality: float
    forehead_ratio: float = 0.0


@dataclass
class Target:
    seat_id: str
    row: str
    prompt_label: str
    yaw: float
    offset: tuple
    patch: np.ndarray
    geometry: dict
    alpha: np.ndarray
    core: np.ndarray
    tone: np.ndarray
    min_forehead_coverage: float
    prefer_short_forehead: bool


def standard_photo(path):
    image = read_image(ROOT / path)
    height, width = image.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return image


def cheek_tones(engine, image, landmarks):
    lab = engine.to_lab(image)
    tones = []
    for loc in np.rint(landmarks[[50, 280]]).astype(int):
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.circle(mask, tuple(loc), max(4, image.shape[1] // 42), 1, -1)
        tones.append(np.median(lab[mask != 0], axis=0))
    return np.asarray(tones)


def visible_forehead_ratio(image, landmarks, faces):
    """Approximate the visible brow-to-hairline distance in eye-width units."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    axis = landmarks[473] - landmarks[468]
    eye_width = float(np.linalg.norm(axis))
    if eye_width == 0:
        return 0.6
    axis /= eye_width
    up = np.asarray((axis[1], -axis[0]))
    brow = landmarks[faces.EYEBROW_TOP_INDICES].mean(axis=0)
    depths = np.linspace(0.05, 0.58, 14)
    sides = np.linspace(-0.34, 0.34, 15)
    points = brow + eye_width * (depths[:, None, None] * up + sides[None, :, None] * axis)
    height, width = gray.shape
    x, y = np.clip(np.rint(points).astype(int), (0, 0), (width - 1, height - 1)).transpose(2, 0, 1)
    samples = gray[y, x].astype(np.float32)
    cx, cy = np.clip(np.rint(landmarks[[50, 280]]).astype(int), (0, 0), (width - 1, height - 1)).T
    reference = max(float(np.median(samples[:2])), float(np.median(gray[cy, cx])) - 13)
    dark_bands = np.mean(samples < reference - 27, axis=1) >= 0.60
    for i in range(len(depths) - 1):
        if dark_bands[i] and dark_bands[i+1]:
            return float(depths[i])
    return 0.60


def prepare_portraits(engine, seed, train_hashes, rejected_photos, labels=("male", "female")):
    pools = load_photo_pools()
    rng = random.Random(seed)
    selected = {}
    test_root = (DATASET / "test").resolve()
    with engine.faces.create_landmarker() as detector:
        for label in labels:
            pool = pools[label]
            identities = rng.sample(sorted(pool), min(48, len(pool)))
            portraits = []
            for identity in identities:
                paths = sorted(pool[identity])
                for path in rng.sample(paths, min(3, len(paths))):
                    source = (ROOT / path).resolve()
                    if source.parent != test_root / identity:
                        continue
                    if source.relative_to(test_root).as_posix() in rejected_photos or sha256(source) in train_hashes:
                        continue
                    photo = standard_photo(path)
                    landmarks, rotation = engine.faces.detect_landmarks(detector, photo)
                    if landmarks is None:
                        continue
                    quality = portrait_score(photo, landmarks, rotation, engine.faces, max_yaw=16)
                    if quality is None:
                        continue
                    points = {name: landmarks[i] for name, i in engine.faces.KEYPOINT_INDICES.items()}
                    pose = engine.faces.head_pose(rotation, points)
                    tones = cheek_tones(engine, photo, landmarks)
                    if np.isfinite(tones).all():
                        difference = float(abs(tones[0, 0] - tones[1, 0]))
                        forehead = visible_forehead_ratio(photo, landmarks, engine.faces)
                        portraits.append(Portrait(identity, path, landmarks, pose, tones.mean(axis=0),
                                                  difference, quality, forehead))
            if not portraits:
                raise ValueError(f"{label} etiketi için uygun MTF fotoğrafı bulunamadı.")
            selected[label] = portraits
            print(f"{label}: {len(portraits)} uygun portre", flush=True)
    return selected


def prepare_target(engine, template, seat):
    outline = np.asarray(seat["face_outline"], np.int32)
    low, high = outline.min(axis=0), outline.max(axis=0)
    x0, y0 = np.maximum(low - 12, 0).tolist()
    x1, y1 = np.minimum(high + 13, (template.shape[1], template.shape[0])).tolist()
    offset = (x0, y0)
    patch = template[y0:y1, x0:x1]
    local_outline = outline - np.asarray(offset, np.int32)
    points = {name: (np.asarray(point) - offset).tolist() for name, point in seat["keypoints"].items()}
    eye_line = np.asarray(points["right_eye"]) - points["left_eye"]
    tilt = float(np.degrees(np.arctan2(eye_line[1], eye_line[0])))
    geometry = {
        "face_center": ((low + high) / 2 - offset).tolist(),
        "face_width": float(high[0] - low[0]),
        "face_height": float(high[1] - low[1]),
        "keypoints": points,
        "tilt_deg": tilt,
    }

    hard = np.zeros(patch.shape[:2], np.uint8)
    cv2.fillPoly(hard, [local_outline], 1)
    distance = cv2.distanceTransform(hard, cv2.DIST_L2, 5)
    edge_width = seat.get("edge_feather_px", max(2.8, geometry["face_width"] * 0.060))
    min_forehead_coverage = seat.get("min_forehead_coverage", 0.0)
    if min_forehead_coverage:
        # Keep the transition narrow where the measured boundary meets the hairline.
        eye_y = (points["left_eye"][1] + points["right_eye"][1]) / 2
        transition = np.clip((np.arange(hard.shape[0])[:, None] - eye_y + 13) / 8, 0, 1)
        edge_width = 1.6 + transition * (edge_width - 1.6)
    if "left_edge_feather_px" in seat:
        # Match the visible cheek boundary without a wide strip of template skin.
        left_width = seat["left_edge_feather_px"]
        center_x = geometry["face_center"][0]
        transition = np.clip((np.arange(hard.shape[1])[None, :] - center_x + 5) / 5, 0, 1)
        edge_width = left_width + transition * (edge_width - left_width)
    blend = np.clip((distance - 0.8) / edge_width, 0, 1)
    alpha = blend**2 * (3 - 2 * blend)
    core = distance >= edge_width + 0.8
    tone = engine.skin_tone(engine.to_lab(patch), core.astype(np.float32))
    return Target(seat["seat_id"], seat["row"], seat["prompt_label"], seat["yaw_deg"], offset,
                  patch, geometry, alpha, core, tone, min_forehead_coverage,
                  seat.get("prefer_short_forehead", False))


def place_on_outline(engine, target, photo, landmarks, oval_indices, fit, scale):
    skin_region = engine.target_skin_region
    skin_weight = engine.template_skin_weight
    tone_meet = engine.TONE_MEET
    try:
        # Use the observed hairline and jaw boundary in this template.
        engine.target_skin_region = lambda lab, face: (target.alpha, target.tone)
        engine.template_skin_weight = lambda lab, face, tone: np.zeros_like(target.alpha)
        engine.TONE_MEET = np.asarray((0.65, 0.82, 0.82))
        return place_portrait(engine, target.patch, target.geometry, photo, landmarks, oval_indices, fit, scale)
    finally:
        engine.target_skin_region = skin_region
        engine.template_skin_weight = skin_weight
        engine.TONE_MEET = tone_meet


def suitability(portrait, target):
    delta = np.abs(portrait.tone - target.tone)
    pose = abs(portrait.pose["yaw_deg"] - target.yaw)
    light_penalty = 0.18 * max(portrait.cheek_light_difference - 4, 0)
    forehead_penalty = 0.0
    if target.prefer_short_forehead:
        forehead_penalty = 40 * max(portrait.forehead_ratio - 0.22, 0) + 0.40 * abs(portrait.pose["pitch_deg"])
    return (
        0.17 * portrait.quality + 0.30 * pose + light_penalty + forehead_penalty
        + float(delta @ np.asarray((0.15, 0.13, 0.13)))
    )


def choose_fit(engine, target, portraits, used, oval_indices):
    eligible = [p for p in portraits if p.identity not in used]
    if target.prefer_short_forehead:
        eligible = [p for p in eligible if p.forehead_ratio <= 0.39 and abs(p.pose["pitch_deg"]) <= 12.5]
    ranked = sorted(eligible, key=lambda p: suitability(p, target))
    shortlist = {}
    for portrait in ranked:
        shortlist.setdefault(portrait.identity, portrait)
        if len(shortlist) == 9:
            break

    best = None
    height = target.geometry["face_height"]
    points = target.geometry["keypoints"]
    fit_options = FIT_OPTIONS
    forehead = None
    if target.min_forehead_coverage:
        eye_y = (points["left_eye"][1] + points["right_eye"][1]) / 2
        forehead = (target.alpha > 0.5) & (np.arange(target.alpha.shape[0])[:, None] < eye_y - 5)
        fit_options += (("full_ellipse", 1.09), ("full_ellipse", 1.13), ("landmarks", 1.14))
    for portrait in shortlist.values():
        photo = standard_photo(portrait.path)
        for fit, scale in fit_options:
            placed = place_on_outline(engine, target, photo, portrait.landmarks, oval_indices, fit, scale)
            covered = placed["alpha"] > 0.5
            coverage = float(np.mean(covered[target.core]))
            if coverage < 0.90:
                continue
            forehead_penalty = 0.0
            if forehead is not None:
                forehead_coverage = float(np.mean(covered[forehead]))
                if forehead_coverage < target.min_forehead_coverage:
                    continue
                forehead_penalty = 50 * (1 - forehead_coverage)
            point_error = np.mean([np.linalg.norm(placed["keypoints"][name] - points[name]) for name in LANDMARK_NAMES])
            score = suitability(portrait, target) + 46 * (1 - coverage) + forehead_penalty + 24 * point_error / height
            if best is None or score < best[0]:
                best = (score, portrait, placed, fit, scale, coverage, point_error / height)
    if best is None:
        raise ValueError(f"{target.seat_id} için yüz alanını yeterince kapatan bir portre bulunamadı.")
    return best[1:]


def apply_face(canvas, target, portrait, placed, fit, scale, coverage, point_error):
    x0, y0 = target.offset
    height, width = target.alpha.shape
    patch = canvas[y0:y0+height, x0:x0+width]
    affected = target.alpha > 0
    patch[affected] = placed["alpha_result"][affected]
    mask = (placed["alpha"] > 0.5).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    record = {
        "seat_id": target.seat_id,
        "row": target.row,
        "identity_id": portrait.identity,
        "source_image": portrait.path,
        "bbox": {"x1": x0+x, "y1": y0+y, "x2": x0+x+w, "y2": y0+y+h},
        "placement": {
            "alignment": fit,
            "scale": scale,
            "source_pose_deg": portrait.pose,
            "interior_coverage": round(coverage, 4),
            "anchor_error_fraction_of_face_height": round(float(point_error), 4),
        },
    }
    if target.prefer_short_forehead:
        record["placement"]["visible_forehead_to_eye_width"] = round(portrait.forehead_ratio, 3)
    return record


def build_scene(engine, template, targets, portraits, used):
    canvas = template.copy()
    people = []
    oval_indices = engine.faces.face_oval_indices()
    for target in targets:
        result = choose_fit(engine, target, portraits[target.prompt_label], used, oval_indices)
        people.append(apply_face(canvas, target, *result))
        portrait = result[0]
        used.add(portrait.identity)
    return canvas, people


def save_scene(name, canvas, annotation):
    png_path = OUTPUT / f"{name}.png"
    annotation_path = OUTPUT / f"{name}_ground_truth.json"
    if png_path.exists() or annotation_path.exists():
        raise FileExistsError(f"Çıktı zaten var: {name}")
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError(f"PNG kodlanamadı: {name}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with png_path.open("xb") as output:
        output.write(png.tobytes())
    with annotation_path.open("x", encoding="utf-8") as output:
        json.dump({**annotation, "image_name": png_path.name}, output, ensure_ascii=False, indent=2)
        output.write("\n")


def render(seed, count, archive):
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    template_path = LAYOUT.parent / layout["template"]
    template = read_image(template_path)
    height, width = template.shape[:2]
    if layout["image_size"] != [width, height] or len(layout["seats"]) != 8:
        raise ValueError("Bu şablon için sekiz yüz konumu ve doğru görüntü ölçüleri gerekli.")
    names = [f"classroom_02_composite_{i:02}" for i in range(1, count + 1)]
    for name in names:
        if (OUTPUT / f"{name}.png").exists() or (OUTPUT / f"{name}_ground_truth.json").exists():
            raise FileExistsError(f"Çıktı zaten var: {name}")

    train_hashes = {sha256(path) for path in split_images(DATASET / "train")}
    engine = load_placement_engine(archive)
    engine.KEEP_SOURCE_HAIR = False
    targets = [prepare_target(engine, template, seat) for seat in layout["seats"]]
    portraits = prepare_portraits(engine, seed, train_hashes, layout.get("rejected_test_photos", {}))
    scenes = []
    used = set()
    for name in names:
        canvas, people = build_scene(engine, template, targets, portraits, used)
        print(f"{name}: {len(people)} yüz yerleştirildi", flush=True)
        scenes.append((name, canvas, people))

    for name, canvas, people in scenes:
        annotation = {
            "template": template_path.relative_to(ROOT).as_posix(),
            "image_size": {"width": width, "height": height},
            "bbox_format": "xyxy; x1, y1 inclusive; x2, y2 exclusive",
            "identity_id_convention": "MTF identity folder name",
            "person_count": len(people),
            "seed": seed,
            "people": people,
        }
        save_scene(name, canvas, annotation)


def revise(base_path, name, replace_seat, refit_seat, seed, archive, exclude_paths, refit_scale, refit_method):
    if replace_seat and replace_seat == refit_seat:
        raise ValueError("Kimliği değiştirilecek koltuk ve yeniden hizalanacak koltuk farklı olmalı.")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    template_path = LAYOUT.parent / layout["template"]
    if base["template"] != template_path.relative_to(ROOT).as_posix() or Path(base["image_name"]).name != base["image_name"]:
        raise ValueError("Temel anotasyon bu şablona ve geçerli bir görüntüye ait olmalı.")
    template = read_image(template_path)
    canvas = read_image(base_path.parent / base["image_name"])
    if template.shape != canvas.shape:
        raise ValueError("Şablon ve önceki kompozit boyutları farklı.")

    engine = load_placement_engine(archive)
    engine.KEEP_SOURCE_HAIR = False
    targets = {seat["seat_id"]: prepare_target(engine, template, seat) for seat in layout["seats"]}
    people = {person["seat_id"]: person for person in base["people"]}
    requested = {seat for seat in (replace_seat, refit_seat) if seat}
    if not requested <= people.keys() or not people.keys() <= targets.keys():
        raise ValueError("Düzenlenecek koltuklar temel kompozitte ve şablonda bulunmalı.")
    used = {person["identity_id"] for person in people.values()}
    for exclude_path in exclude_paths:
        extra = json.loads(exclude_path.read_text(encoding="utf-8"))
        used.update(person["identity_id"] for person in extra["people"])

    train_hashes = {sha256(path) for path in split_images(DATASET / "train")}
    oval = engine.faces.face_oval_indices()
    revision = {"base_image": base["image_name"], "seed": seed}
    if replace_seat:
        label = targets[replace_seat].prompt_label
        pools = prepare_portraits(engine, seed, train_hashes, layout.get("rejected_test_photos", {}), (label,))
        replacement = choose_fit(engine, targets[replace_seat], pools[label], used, oval)
        people[replace_seat] = apply_face(canvas, targets[replace_seat], *replacement)
        revision["replaced_seat"] = replace_seat
    if refit_seat:
        old = people[refit_seat]
        if sha256(ROOT / old["source_image"]) in train_hashes:
            raise ValueError("Yeniden hizalanacak fotoğraf train klasöründe de bulunuyor.")
        target = targets[refit_seat]
        photo = standard_photo(old["source_image"])
        with engine.faces.create_landmarker() as detector:
            landmarks, _ = engine.faces.detect_landmarks(detector, photo)
        if landmarks is None:
            raise ValueError("Yeniden hizalanacak portrede yüz noktaları bulunamadı.")
        fit, scale = refit_method, refit_scale
        placed = place_on_outline(engine, target, photo, landmarks, oval, fit, scale)
        coverage = float(np.mean(placed["alpha"][target.core] > 0.5))
        points = target.geometry["keypoints"]
        point_error = np.mean([
            np.linalg.norm(placed["keypoints"][key] - points[key]) for key in LANDMARK_NAMES
        ]) / target.geometry["face_height"]
        portrait = Portrait(old["identity_id"], old["source_image"], landmarks, old["placement"]["source_pose_deg"],
                            target.tone, 0.0, 0.0)
        people[refit_seat] = apply_face(canvas, target, portrait, placed, fit, scale, coverage, point_error)
        revision["refitted_seat"] = refit_seat
    save_scene(name, canvas, {**base, "people": list(people.values()), "revision": revision})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=127, type=int)
    parser.add_argument("--count", default=2, type=int, choices=(1, 2))
    parser.add_argument("--archive", default=ARCHIVE, type=Path)
    parser.add_argument("--revise", type=Path, help="Yerel bir kompozitin ground truth dosyası.")
    parser.add_argument("--name", help="Düzenlenen kompozitin dosya adı.")
    parser.add_argument("--replace-seat", help="Farklı kimlik atanacak koltuk.")
    parser.add_argument("--refit-seat", help="Aynı fotoğrafla yeniden hizalanacak koltuk.")
    parser.add_argument("--refit-scale", default=1.07, type=float)
    parser.add_argument("--refit-method", default="full_ellipse", choices=("landmarks", "full_ellipse"))
    parser.add_argument("--exclude-annotation", type=Path, action="append", default=[],
                        help="Bu anotasyondaki kimlikleri yeni seçimden çıkar; tekrarlanabilir.")
    args = parser.parse_args()
    try:
        if args.revise:
            if not args.name or Path(args.name).name != args.name or not (args.replace_seat or args.refit_seat):
                parser.error("--revise için --name ve düzenlenecek en az bir koltuk gerekli.")
            if not 0.85 <= args.refit_scale <= 1.15:
                parser.error("--refit-scale 0.85 ile 1.15 arasında olmalı.")
            revise(args.revise, args.name, args.replace_seat, args.refit_seat, args.seed, args.archive,
                   args.exclude_annotation, args.refit_scale, args.refit_method)
        else:
            render(args.seed, args.count, args.archive)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
