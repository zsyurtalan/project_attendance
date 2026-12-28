"""Onaylı üçüncü sınıf şablonundan tek bir MTF kompoziti üretir."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_mtf_composite_sources import DATASET, sha256, split_images
from render_mtf_classroom_02 import (
    Portrait, apply_face, cheek_tones, prepare_target, standard_photo,
    suitability, visible_forehead_ratio,
)
from render_mtf_composite import ARCHIVE, ROOT, load_placement_engine, read_image
from replay_classroom_02_approved_masks import approved_fit, close_edge_gaps
from select_mtf_composite_rows import load_photo_pools, portrait_score


LAYOUT = ROOT / "templates" / "classroom_03_jpeg_faces_approved.json"
OUTPUT = ROOT / "outputs" / "mtf_composite_classroom_03"
NAME = "classroom_03_composite_01"


def comparison_records():
    outputs = ROOT / "outputs"
    records = set(outputs.glob("mtf_composite*/*_ground_truth.json"))
    records.update(outputs.glob("mtf_composite*/*_annotation.json"))
    records.update((ROOT / "data" / "mtf_composite").glob("*_selection.json"))
    records.discard(OUTPUT / f"{NAME}_ground_truth.json")
    records = sorted(records)
    ids, sources = set(), set()
    for record in records:
        for person in json.loads(record.read_text(encoding="utf-8"))["people"]:
            ids.add(person.get("identity_id") or person["identity"])
            sources.add(Path(person.get("source_image") or person["test_image"]).as_posix())
    return records, ids, sources


def eligible_sources(old_sources):
    train_images = split_images(DATASET / "train")
    enrolled = {path.parent.name for path in train_images}
    blocked_hashes = {sha256(path) for path in train_images}
    blocked_hashes.update(sha256(ROOT / source) for source in old_sources if (ROOT / source).is_file())
    test_root = (DATASET / "test").resolve()
    pools = defaultdict(dict)
    for label, identities in load_photo_pools().items():
        for identity, paths in identities.items():
            if identity not in enrolled:
                continue
            for source in sorted(paths - old_sources):
                path = (ROOT / source).resolve()
                if path.parent == test_root / identity and path.is_file():
                    digest = sha256(path)
                    if digest not in blocked_hashes:
                        pools[label][source] = (identity, digest)
    return pools


def measure_portrait(engine, detector, identity, path):
    photo = standard_photo(path)
    landmarks, rotation = engine.faces.detect_landmarks(detector, photo)
    if landmarks is None:
        return None
    quality = portrait_score(photo, landmarks, rotation, engine.faces, max_yaw=16)
    if quality is None:
        return None
    points = {name: landmarks[i] for name, i in engine.faces.KEYPOINT_INDICES.items()}
    pose = engine.faces.head_pose(rotation, points)
    tones = cheek_tones(engine, photo, landmarks)
    if not np.isfinite(tones).all():
        return None
    difference = float(abs(tones[0, 0] - tones[1, 0]))
    return Portrait(identity, path, landmarks, pose, tones.mean(axis=0), difference, quality,
                    visible_forehead_ratio(photo, landmarks, engine.faces))


def measure_pool(engine, sources, used_ids, reuse_identities=False):
    result = defaultdict(list)
    with engine.faces.create_landmarker() as detector:
        for label, entries in sorted(sources.items()):
            entries = [(source, identity) for source, (identity, _) in sorted(entries.items())
                       if (identity in used_ids) == reuse_identities]
            for source, identity in entries:
                portrait = measure_portrait(engine, detector, identity, source)
                if portrait is not None:
                    result[label].append(portrait)
            print(f"{label}: {len(result[label])}/{len(entries)} uygun portre", flush=True)
    return result


def fit_portrait(engine, target, portrait, oval):
    photo = standard_photo(portrait.path)
    initial_fit = {"placement": {"alignment": "landmarks", "scale": 1.02}}
    placed, fit, scale, coverage, known, fraction, gap, error = approved_fit(
        engine, target, photo, portrait.landmarks, initial_fit, oval,
    )
    filled = close_edge_gaps(placed, target, coverage, known)
    # Compare tones near the contour, where a mismatch is most visible.
    near_edge = (target.alpha >= 0.65) & (target.alpha < 1.0)
    if not near_edge.any():
        near_edge = target.core
    delta = np.abs(engine.to_lab(filled["alpha_result"])[near_edge] - engine.to_lab(target.patch)[near_edge])
    tone_error = float(np.mean(delta @ np.asarray((0.55, 0.30, 0.30))))
    score = (suitability(portrait, target) + 0.22 * abs(portrait.pose["pitch_deg"])
             + 26 * error + 38 * (1 - fraction) + 0.22 * gap + 0.5 * tone_error)
    return score, filled, fit, scale, fraction, gap, error


def candidates(engine, target, portraits, oval, limit):
    ordered = sorted(portraits, key=lambda p: suitability(p, target) + 0.22 * abs(p.pose["pitch_deg"]))
    accepted = []
    per_identity = defaultdict(int)
    for portrait in ordered:
        if target.prefer_short_forehead and (portrait.forehead_ratio > 0.39 or abs(portrait.pose["pitch_deg"]) > 12.5):
            continue
        if limit is not None and per_identity[portrait.identity] >= 2:
            continue
        try:
            result = fit_portrait(engine, target, portrait, oval)
        except ValueError:
            continue
        accepted.append((portrait, result))
        per_identity[portrait.identity] += 1
        if limit is not None and len(accepted) >= limit:
            break
    return sorted(accepted, key=lambda pair: pair[1][0])


def load_template(engine):
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    if layout.get("review_status") != "approved":
        raise ValueError("Yüz yerleştirmek için maskeler onaylanmış olmalı.")
    path = LAYOUT.parent / layout["template"]
    template = read_image(path)
    seats = layout["seats"]
    if list(template.shape[:2][::-1]) != layout["image_size"] or len(seats) != 8 or len({s["seat_id"] for s in seats}) != 8:
        raise ValueError("Onaylı maske planı ile şablon boyutu veya koltuk sayısı uyuşmuyor.")
    return path, template, [prepare_target(engine, template, seat) for seat in seats]


def render(archive, selection=None, output_dir=OUTPUT):
    if any((output_dir / filename).exists() for filename in (f"{NAME}.png", f"{NAME}_ground_truth.json")):
        raise FileExistsError(f"Çıktı zaten var: {NAME}")
    records, old_ids, old_sources = comparison_records()
    sources = eligible_sources(old_sources)
    engine = load_placement_engine(archive)
    engine.KEEP_SOURCE_HAIR = False
    path, template, targets = load_template(engine)
    oval = engine.faces.face_oval_indices()
    if selection is not None and set(selection) != {t.seat_id for t in targets}:
        raise ValueError("Seçim dosyasında sekiz koltuğun her biri için bir kaynak gerekli.")
    fresh = measure_pool(engine, sources, old_ids) if selection is None else None
    reused = None
    ids, digests = set(), set()
    placed_people = {}
    canvas = template.copy()
    with engine.faces.create_landmarker() as detector:
        for target in sorted(targets, key=lambda t: not t.prefer_short_forehead):
            label = target.prompt_label
            if selection is None:
                eligible = [p for p in fresh[label] if p.identity not in ids and sources[label][p.path][1] not in digests]
                ranked = candidates(engine, target, eligible, oval, 24)
                if not ranked:
                    if reused is None:
                        reused = measure_pool(engine, sources, old_ids, reuse_identities=True)
                    eligible = [p for p in reused[label] if p.identity not in ids and sources[label][p.path][1] not in digests]
                    ranked = candidates(engine, target, eligible, oval, 24)
            else:
                source = selection[target.seat_id]
                entry = sources[label].get(source)
                if entry is None or entry[0] in ids or entry[1] in digests:
                    raise ValueError(f"{target.seat_id}: önceki, yinelenen veya uygun olmayan kaynak: {source}")
                portrait = measure_portrait(engine, detector, entry[0], source)
                ranked = candidates(engine, target, [portrait], oval, 1) if portrait is not None else []
            if not ranked:
                raise ValueError(f"{target.seat_id}: onaylı maskeyi dolduran uygun fotoğraf bulunamadı.")
            portrait, (_, filled, fit, scale, fraction, gap, error) = ranked[0]
            ids.add(portrait.identity)
            digests.add(sources[label][portrait.path][1])
            interior_coverage = float(np.mean(filled["alpha"][target.core] > 0.5))
            row = apply_face(canvas, target, portrait, filled, fit, scale, interior_coverage, error)
            row["identity_previously_used"] = portrait.identity in old_ids
            row["placement"].update(raw_mask_coverage=round(fraction, 4), max_edge_extension_px=round(gap, 2))
            placed_people[target.seat_id] = row
            print(f"{target.seat_id}: {Path(portrait.path).name}", flush=True)

    height, width = canvas.shape[:2]
    annotation = {
        "template": path.relative_to(ROOT).as_posix(),
        "approved_layout": LAYOUT.relative_to(ROOT).as_posix(),
        "image_size": {"width": width, "height": height},
        "bbox_format": "xyxy; x1, y1 inclusive; x2, y2 exclusive",
        "identity_id_convention": "MTF identity folder name",
        "person_count": len(placed_people),
        "people": [placed_people[target.seat_id] for target in targets],
        "source_comparison": {
            "reference_gallery": (DATASET / "train").relative_to(ROOT).as_posix(),
            "previous_records": [record.relative_to(ROOT).as_posix() for record in records],
            "previous_identity_count": len(old_ids),
            "previous_source_photo_count": len(old_sources),
        },
    }
    png_path = output_dir / f"{NAME}.png"
    annotation_path = output_dir / f"{NAME}_ground_truth.json"
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError(f"PNG kodlanamadı: {NAME}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with png_path.open("xb") as output:
        output.write(png.tobytes())
    with annotation_path.open("x", encoding="utf-8") as output:
        json.dump({**annotation, "image_name": png_path.name}, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--selection", type=Path, help="İsteğe bağlı, koltuktan onaylı test fotoğrafına eşleme.")
    args = parser.parse_args()
    try:
        selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.selection else None
        render(args.archive, selection)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
