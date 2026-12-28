"""Onaylı maskelerle mevcut MTF portrelerini aynı koltuklara yeniden yerleştirir."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_mtf_composite_sources import DATASET, sha256, split_images
from render_mtf_classroom_02 import (
    ARCHIVE,
    LANDMARK_NAMES,
    ROOT,
    Portrait,
    apply_face,
    load_placement_engine,
    place_on_outline,
    prepare_target,
    read_image,
    save_scene,
    standard_photo,
    visible_forehead_ratio,
)
from render_mtf_composite import SOURCE_LIST


LAYOUT = ROOT / "templates" / "classroom_02_jpeg_faces_approved.json"
FIT_OPTIONS = (("landmarks", 1.05), ("landmarks", 1.10), ("landmarks", 1.14),
               ("full_ellipse", 1.0), ("full_ellipse", 1.06), ("full_ellipse", 1.11))


def approved_fit(engine, target, photo, landmarks, person, oval):
    original = person["placement"]
    options = dict.fromkeys(((original["alignment"], original["scale"]), *FIT_OPTIONS))
    visible = target.alpha > 0.50
    points = target.geometry["keypoints"]
    best = None
    for fit, scale in options:
        placed = place_on_outline(engine, target, photo, landmarks, oval, fit, scale)
        coverage = np.divide(placed["alpha"], target.alpha, out=np.zeros_like(target.alpha), where=target.alpha > 0)
        known = (coverage >= 0.92) & (target.alpha > 0.35)
        covered_fraction = float(np.mean(known[visible]))
        gaps = cv2.distanceTransform((~known).astype(np.uint8), cv2.DIST_L2, 5)
        max_gap = float(gaps[visible].max())
        if covered_fraction < 0.93 or max_gap > 5.1:
            continue
        point_error = float(np.mean([
            np.linalg.norm(placed["keypoints"][key] - points[key]) for key in LANDMARK_NAMES
        ]) / target.geometry["face_height"])
        score = 22 * point_error + 30 * (1 - covered_fraction) + 0.14 * max_gap
        if best is None or score < best[0]:
            best = (score, placed, fit, scale, coverage, known, covered_fraction, max_gap, point_error)
    if best is None:
        raise ValueError(f"Onaylı maskeyi yeterince dolduran hizalama bulunamadı: {target.seat_id}")
    return best[1:]


def close_edge_gaps(placed, target, coverage, known):
    # Onaylı konturu sabit tut, yalnızca dar açıklıklara en yakın yüz pikselini taşı.
    _, labels = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    donor = placed["aligned"]
    colors = np.zeros((int(labels.max()) + 1, 3), np.uint8)
    colors[labels[known]] = donor[known]
    weight = np.clip(coverage / 0.92, 0, 1)[:, :, None]
    aligned = weight * donor + (1 - weight) * colors[labels]
    alpha = target.alpha[:, :, None]
    return {
        **placed,
        "alpha": target.alpha,
        "alpha_result": np.rint(alpha * aligned + (1 - alpha) * target.patch).astype(np.uint8),
    }


def replay(annotation_path, layout_path, archive, name):
    base = json.loads(annotation_path.read_text(encoding="utf-8"))
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    if layout.get("review_status") != "approved":
        raise ValueError("Kompozit üretimi için onaylanmış maskeler gerekli.")
    template_path = ROOT / "templates" / layout["template"]
    if base["template"] != template_path.relative_to(ROOT).as_posix():
        raise ValueError("Temel anotasyon ile maske şablonu uyuşmuyor.")
    template = read_image(template_path)
    if [template.shape[1], template.shape[0]] != layout["image_size"]:
        raise ValueError("Maske ve şablon çözünürlükleri uyuşmuyor.")

    people = base["people"]
    seats = {seat["seat_id"]: seat for seat in layout["seats"]}
    if len(people) != 8 or {p["seat_id"] for p in people} != seats.keys() or len({p["identity_id"] for p in people}) != 8:
        raise ValueError("Her koltuk için ayrı bir kayıtlı kimlik gerekli.")
    with SOURCE_LIST.open(encoding="utf-8", newline="") as source:
        allowed = {(p["identity"], p["test_image"]) for p in csv.DictReader(source)}
    train_hashes = {sha256(path) for path in split_images(DATASET / "train")}
    test_root = (DATASET / "test").resolve()
    for person in people:
        path = (ROOT / person["source_image"]).resolve()
        if path.parent != test_root / person["identity_id"] or (person["identity_id"], person["source_image"]) not in allowed:
            raise ValueError(f"Uygun MTF test kaynağı bulunamadı: {path}")
        if sha256(path) in train_hashes:
            raise ValueError(f"Kaynak fotoğrafın train klasöründe birebir kopyası var: {path}")

    engine = load_placement_engine(archive)
    engine.KEEP_SOURCE_HAIR = False
    oval = engine.faces.face_oval_indices()
    canvas = template.copy()
    output_people = []
    with engine.faces.create_landmarker() as detector:
        for person in people:
            target = prepare_target(engine, template, seats[person["seat_id"]])
            photo = standard_photo(person["source_image"])
            landmarks, rotation = engine.faces.detect_landmarks(detector, photo)
            if landmarks is None:
                raise ValueError(f"Kaynak fotoğrafta yüz bulunamadı: {person['source_image']}")
            points = {key: landmarks[i] for key, i in engine.faces.KEYPOINT_INDICES.items()}
            pose = engine.faces.head_pose(rotation, points)
            placed, fit, scale, coverage, known, fraction, gap, error = approved_fit(
                engine, target, photo, landmarks, person, oval,
            )
            filled = close_edge_gaps(placed, target, coverage, known)
            forehead_ratio = visible_forehead_ratio(photo, landmarks, engine.faces) if target.prefer_short_forehead else 0.0
            portrait = Portrait(
                person["identity_id"], person["source_image"], landmarks, pose, target.tone, 0, 0,
                forehead_ratio,
            )
            row = apply_face(
                canvas, target, portrait, filled, fit, scale,
                float(np.mean(filled["alpha"][target.core] > 0.5)), error,
            )
            row["placement"].update(raw_mask_coverage=round(fraction, 4), max_edge_extension_px=round(gap, 2))
            output_people.append(row)

    revision = {"base_image": base["image_name"], "approved_layout": layout_path.resolve().relative_to(ROOT).as_posix()}
    save_scene(name, canvas, {**base, "people": output_people, "revision": revision})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("--layout", type=Path, default=LAYOUT)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--name", default="classroom_02_composite_02_v2")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name:
        parser.error("--name yalnızca bir dosya adı olmalı.")
    try:
        replay(args.annotation, args.layout, args.archive, args.name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

