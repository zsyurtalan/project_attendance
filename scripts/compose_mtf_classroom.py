"""Onaylı çokgen maskelerden MTF kompozitleri ve değerlendirme kayıtları üretir."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

import cv2
import numpy as np

from prepare_mtf_composite_sources import DATASET, sha256
from render_mtf_classroom_02 import apply_face, prepare_target
from render_mtf_classroom_03 import candidates, eligible_sources, measure_portrait
from render_mtf_composite import ARCHIVE, ROOT, load_placement_engine, read_image


HISTORY = ROOT / "data" / "mtf_composite" / "composite_history.sqlite3"
REQUIRED_POINTS = {"left_eye", "right_eye", "nose", "mouth", "chin", "forehead"}


def project_path(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def load_targets(template_path, masks_path, engine):
    layout = json.loads(masks_path.read_text(encoding="utf-8"))
    seats = layout.get("seats") if isinstance(layout, dict) else None
    if not isinstance(seats, list) or not seats or not all(isinstance(seat, dict) for seat in seats):
        raise ValueError("Maske JSON dosyasında en az bir koltuk tanımlanmalı.")
    if any("face_outline" not in seat for seat in seats):
        raise ValueError("Her koltukta face_outline gerekli. classroom_01 elips biçimi bu komutta desteklenmiyor.")
    if layout.get("review_status") != "approved":
        raise ValueError("Kompozit üretimi için review_status değeri approved olmalı.")
    name = layout.get("template")
    if not isinstance(name, str) or Path(name).name != template_path.name:
        raise ValueError("Maske JSON dosyasındaki şablon adı --template ile uyuşmuyor.")
    template_digest = sha256(template_path).hex()
    if layout.get("template_sha256", template_digest) != template_digest:
        raise ValueError("Şablon içeriği maske dosyasındaki SHA-256 kaydıyla uyuşmuyor.")
    template = read_image(template_path)
    height, width = template.shape[:2]
    if layout.get("image_size") not in ([width, height], {"width": width, "height": height}):
        raise ValueError(f"Maske çözünürlüğü şablonla uyuşmuyor. Şablon: {width}x{height}.")
    rejected = layout.get("rejected_test_photos", {})
    if not isinstance(rejected, dict):
        raise ValueError("rejected_test_photos, test fotoğrafı yollarından oluşan bir JSON nesnesi olmalı.")
    rejected_paths = {project_path((DATASET / "test" / source).resolve()) for source in rejected}

    targets = []
    occupied = np.zeros((height, width), dtype=bool)
    seat_ids = set()
    for seat in seats:
        seat_id = seat.get("seat_id")
        if not isinstance(seat_id, str) or not seat_id.strip() or seat_id in seat_ids:
            raise ValueError("Koltuk kimlikleri boş olamaz ve benzersiz olmalı.")
        seat_ids.add(seat_id)
        try:
            outline = np.asarray(seat["face_outline"], dtype=float)
            if (outline.ndim != 2 or outline.shape[1] != 2 or len(outline) < 3
                    or not np.isfinite(outline).all() or (outline < 0).any()
                    or (outline >= (width, height)).any() or not np.array_equal(outline, np.rint(outline))):
                raise ValueError("Kontur, görüntü sınırları içinde en az üç tam sayı piksel noktası içermeli.")
            if cv2.contourArea(outline.astype(np.int32)) == 0:
                raise ValueError("Konturun alanı sıfır.")
            points = seat["keypoints"]
            if not isinstance(points, dict) or not REQUIRED_POINTS <= points.keys():
                raise ValueError("Göz, burun, ağız, çene ve alın hizalama noktaları gerekli.")
            anchors = np.asarray(list(points.values()), dtype=float)
            if anchors.shape != (len(points), 2) or not np.isfinite(anchors).all():
                raise ValueError("Hizalama noktaları ikişer sonlu piksel koordinatı içermeli.")
            if not isinstance(seat["row"], str) or not isinstance(seat["prompt_label"], str):
                raise ValueError("Sıra ve portre etiketi metin olmalı.")
            if type(seat["yaw_deg"]) not in (int, float) or not np.isfinite(seat["yaw_deg"]):
                raise ValueError("Hedef baş açısı sonlu bir sayı olmalı.")
            for field in ("edge_feather_px", "left_edge_feather_px"):
                if field in seat and not 0 < float(seat[field]) < float("inf"):
                    raise ValueError(f"{field} pozitif ve sonlu olmalı.")
            if not 0 <= float(seat.get("min_forehead_coverage", 0)) <= 1:
                raise ValueError("min_forehead_coverage 0 ile 1 arasında olmalı.")
            target = prepare_target(engine, template, seat)
        except (KeyError, IndexError, TypeError, ValueError, cv2.error) as error:
            raise ValueError(f"{seat_id}: geçersiz maske veya hedef geometri. {error}") from error

        x0, y0 = target.offset
        h, w = target.alpha.shape
        region = occupied[y0:y0+h, x0:x0+w]
        support = target.alpha > 0
        if np.count_nonzero(target.alpha > 0.5) == 0 or not target.core.any():
            raise ValueError(f"{seat_id}: maskede kullanılabilir bir yüz alanı yok.")
        if np.any(region & support):
            raise ValueError(f"{seat_id}: yerleştirme maskesi başka bir koltukla çakışıyor.")
        region |= support
        targets.append(target)
    return template, targets, occupied, template_digest, rejected_paths


def previous_usage(db, output_dir):
    # Eski seçim planları ve anotasyonlar, yeni kayıt defteri oluşturulmadan önceki geçmişi taşır.
    legacy_outputs = list((ROOT / "outputs").glob("mtf_composite*"))
    records = set((ROOT / "data" / "mtf_composite").glob("*_selection.json"))
    for folder in {*legacy_outputs, output_dir}:
        records.update(folder.glob("*_ground_truth.json"))
        records.update(folder.glob("*_annotation.json"))
    identities, paths, digests = set(), set(), set()
    for record in sorted(records):
        try:
            for person in json.loads(record.read_text(encoding="utf-8"))["people"]:
                identities.add(person.get("identity_id") or person["identity"])
                source = person.get("source_image") or person["test_image"]
                paths.add(project_path((ROOT / source).resolve()))
                if person.get("source_sha256"):
                    digests.add(person["source_sha256"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Önceki kompozit kaydı okunamadı: {record}") from error
    for identity, source, digest in db.execute("SELECT identity_id, source_image, source_sha256 FROM source_usage"):
        identities.add(identity)
        paths.add(project_path((ROOT / source).resolve()))
        digests.add(digest)
    # Allow source photo reuse across different composites.
    # Identity and photo uniqueness within each composite is preserved.
    return records, identities, set(), set()


def compose_scene(template, targets, engine, detector, measured, sources, history_ids, history_digests):
    canvas = template.copy()
    oval = engine.faces.face_oval_indices()
    identities, digests = set(), set()
    placements, warnings = {}, []
    for target in sorted(targets, key=lambda item: not item.prefer_short_forehead):
        entries = sources.get(target.prompt_label, {})
        ranked = []
        for reuse in (False, True):
            portraits = []
            for path, (identity, digest) in sorted(entries.items()):
                if (identity in history_ids) != reuse or identity in identities or digest in digests:
                    continue
                if digest.hex() in history_digests:
                    continue
                key = (path, digest)
                if key not in measured:
                    measured[key] = measure_portrait(engine, detector, identity, path)
                if measured[key] is not None:
                    portraits.append(measured[key])
            ranked = candidates(engine, target, portraits, oval, limit=16)
            if ranked:
                break
        if not ranked:
            raise ValueError(f"{target.seat_id}: maskeye uyan benzersiz bir MTF test fotoğrafı bulunamadı.")
        portrait, (_, placed, fit, scale, fraction, gap, error) = ranked[0]
        digest = entries[portrait.path][1]
        coverage = float(np.mean(placed["alpha"][target.core] > 0.5))
        row = apply_face(canvas, target, portrait, placed, fit, scale, coverage, error)
        row.update(source_image_absolute=str((ROOT / portrait.path).resolve()),
                   source_sha256=digest.hex(), identity_previously_used=reuse)
        row["placement"].update(raw_mask_coverage=round(fraction, 4), max_edge_extension_px=round(gap, 2))
        if reuse:
            warnings.append(f"{target.seat_id}: {portrait.identity} farklı bir kaynak fotoğrafla tekrar kullanıldı.")
        if fraction < 0.98:
            warnings.append(f"{target.seat_id}: kenar doldurma öncesi maske kapsamı %{100*fraction:.1f}.")
        placements[target.seat_id] = row
        identities.add(portrait.identity)
        digests.add(digest)
        print(f"  {target.seat_id}: {Path(portrait.path).name}", flush=True)
    return canvas, [placements[target.seat_id] for target in targets], warnings


def validate_scene(template, canvas, occupied, targets, people, previous_paths, previous_digests):
    count = len(targets)
    if len(people) != count or len({p["identity_id"] for p in people}) != count:
        raise ValueError("Yerleştirilen kimlik sayısı koltuk sayısıyla uyuşmuyor veya kimlik tekrarı var.")
    if len({p["source_sha256"] for p in people}) != count:
        raise ValueError("Bu kompozitte aynı kaynak fotoğraf birden fazla kullanılmış.")
    if not np.array_equal(canvas[~occupied], template[~occupied]):
        raise ValueError("Kompozit pikselleri onaylı maskelerin dışına taşmış.")
    height, width = template.shape[:2]
    for target, person in zip(targets, people, strict=True):
        source = Path(person["source_image_absolute"])
        canonical = project_path(source)
        digest = person["source_sha256"]
        if canonical in previous_paths or digest in previous_digests or sha256(source).hex() != digest:
            raise ValueError(f"{target.seat_id}: kaynak tekrar ediyor veya üretim sırasında değişti.")
        x0, y0 = target.offset
        x, y, w, h = cv2.boundingRect((target.alpha > 0.5).astype(np.uint8))
        x1, y1, x2, y2 = x0+x, y0+y, x0+x+w, y0+y+h
        bbox = person["bbox"]
        if (person["seat_id"] != target.seat_id or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                or (x1, y1, x2, y2) != tuple(bbox[k] for k in ("x1", "y1", "x2", "y2"))):
            raise ValueError(f"{target.seat_id}: Ground Truth kutusu hedef maskeyle uyuşmuyor.")
        th, tw = target.alpha.shape
        pixels = canvas[y0:y0+th, x0:x0+tw]
        if np.array_equal(pixels[target.core], target.patch[target.core]):
            raise ValueError(f"{target.seat_id}: yüz bölgesine kaynak fotoğraf uygulanmamış.")
    return {"seat_count": count, "unique_identities": count, "unique_source_photos": count,
            "source_history_check_passed": None,
        "cross_classroom_photo_reuse_allowed": True, "boxes_match_masks": True, "outside_masks_unchanged": True}


def check_detections(detector, canvas, people):
    detections = detector.detect(canvas)
    unmatched = {person["seat_id"]: person["bbox"] for person in people}
    matches = []
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        cx, cy = (x1+x2)/2, (y1+y2)/2
        options = []
        for seat_id, box in unmatched.items():
            if box["x1"] <= cx < box["x2"] and box["y1"] <= cy < box["y2"]:
                area = max(0, min(x2, box["x2"]) - max(x1, box["x1"])) * max(0, min(y2, box["y2"]) - max(y1, box["y1"]))
                options.append((area, seat_id))
        if options:
            _, seat_id = max(options)
            unmatched.pop(seat_id)
            matches.append({"seat_id": seat_id, "score": float(detection["score"])})
    return {"input_size": detector.input_size, "score_threshold": detector.score_threshold,
            "nms_threshold": detector.nms_threshold, "expected_count": len(people),
            "detected_count": len(detections), "matches": matches, "unmatched_seats": sorted(unmatched)}


def next_name(template_path, output_dir, db):
    prefix = f"{template_path.stem}_composite_"
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)(?:_ground_truth\.json|_run\.json|\.png)$")
    entries = {entry.name for entry in output_dir.iterdir()}
    for (ground_truth,) in db.execute("SELECT DISTINCT ground_truth FROM source_usage"):
        path = Path(ground_truth)
        if path.parent == output_dir:
            entries.add(path.name)
    indices = [int(match[1]) for name in entries if (match := pattern.fullmatch(name))]
    return f"{prefix}{max(indices, default=0)+1:02d}"


def write_scene(output_dir, name, canvas, truth, log, written):
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError(f"PNG kodlanamadı: {name}")
    truth_bytes = (json.dumps(truth, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    log_bytes = (json.dumps(log, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    # Ground Truth en son yazılır. Dosyalar mevcutsa açma işlemi başarısız olur.
    for filename, content in ((f"{name}.png", encoded.tobytes()), (f"{name}_run.json", log_bytes),
                              (f"{name}_ground_truth.json", truth_bytes)):
        path = output_dir / filename
        with path.open("xb") as stream:
            written.append(path)
            stream.write(content)


def run(args):
    template_path, masks_path, output_dir = (path.resolve() for path in (args.template, args.masks, args.output))
    archive = args.archive.resolve()
    for module in ("generate_composites.py", "prepare_faces.py", "define_seats.py"):
        dependency = archive / "scripts" / module
        if not dependency.is_file():
            raise FileNotFoundError(f"Yerleştirme motoru eksik: {dependency}. --archive yolunu kontrol edin.")
    engine = load_placement_engine(archive)
    face_model = (args.landmarker_model or engine.faces.MODEL_PATH).resolve()
    if not face_model.is_file():
        raise FileNotFoundError(f"MediaPipe Face Landmarker modeli bulunamadı: {face_model}. --landmarker-model ile yol verilebilir.")
    layout_digest = sha256(masks_path).hex()
    template, targets, occupied, template_digest, rejected_paths = load_targets(template_path, masks_path, engine)
    detector = None
    if args.check_scrfd:
        from face_models import DETECTOR_PATH, SCRFD

        if not DETECTOR_PATH.is_file():
            raise FileNotFoundError(f"SCRFD modeli bulunamadı: {DETECTOR_PATH}")
        detector = SCRFD()
    output_dir.mkdir(parents=True, exist_ok=True)

    old_hair, old_model = engine.KEEP_SOURCE_HAIR, engine.faces.MODEL_PATH
    engine.KEEP_SOURCE_HAIR, engine.faces.MODEL_PATH = False, face_model
    measured = {}
    labels = {target.prompt_label for target in targets}
    try:
        with closing(sqlite3.connect(HISTORY, timeout=10)) as db, engine.faces.create_landmarker() as landmarker:
            db.execute("""CREATE TABLE IF NOT EXISTS source_usage (
                ground_truth TEXT NOT NULL, identity_id TEXT NOT NULL, source_image TEXT NOT NULL,
                source_sha256 TEXT NOT NULL, PRIMARY KEY (ground_truth, identity_id))""")
            for _ in range(args.count):
                written = []
                try:
                    with db:
                        db.execute("BEGIN IMMEDIATE")
                        records, past_ids, past_sources, past_digests = previous_usage(db, output_dir)
                        name = next_name(template_path, output_dir, db)
                        sources = {label: entries for label, entries in eligible_sources(past_sources | rejected_paths).items()
                                   if label in labels}
                        print(f"{name}: {len(targets)} maske, geçmişte {len(past_ids)} kimlik", flush=True)
                        canvas, people, warnings = compose_scene(template, targets, engine, landmarker, measured,
                                                                 sources, past_ids, past_digests)
                        checks = validate_scene(template, canvas, occupied, targets, people, past_sources, past_digests)
                        checks["sources_checked_against_train"] = True
                        if detector is not None:
                            result = check_detections(detector, canvas, people)
                            checks["scrfd"] = result
                            print(f"  SCRFD: {result['detected_count']} tespit, {len(result['matches'])}/{len(people)} eşleşen koltuk")
                            if result["unmatched_seats"] or result["detected_count"] != len(people):
                                warnings.append("SCRFD tespitleri tüm Ground Truth koltuklarıyla birebir eşleşmedi.")
                        if sha256(template_path).hex() != template_digest or sha256(masks_path).hex() != layout_digest:
                            raise ValueError("Şablon veya maske dosyası üretim sırasında değişti.")
                        height, width = canvas.shape[:2]
                        truth = {"image_name": f"{name}.png", "template": project_path(template_path),
                                 "approved_layout": project_path(masks_path), "image_size": {"width": width, "height": height},
                                 "bbox_format": "xyxy; x1, y1 inclusive; x2, y2 exclusive",
                                 "identity_id_convention": "MTF identity folder name", "person_count": len(people), "people": people}
                        gt_path = output_dir / f"{name}_ground_truth.json"
                        log = {"image_name": truth["image_name"], "ground_truth": gt_path.name,
                               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "template_sha256": template_digest, "approved_layout_sha256": layout_digest,
                               "placement_archive": str(archive), "landmarker_model": str(face_model),
                               "reference_gallery": project_path(DATASET / "train"),
                               "history_registry": project_path(HISTORY),
                               "previous_records": [project_path(record) for record in sorted(records)],
                               "previous_identity_count": len(past_ids), "previous_source_count": len(past_sources),
                               "layout_rejected_source_count": len(rejected_paths),
                               "validation": checks, "warnings": warnings}
                        write_scene(output_dir, name, canvas, truth, log, written)
                        db.executemany("INSERT INTO source_usage VALUES (?, ?, ?, ?)",
                                       ((str(gt_path), person["identity_id"], person["source_image_absolute"], person["source_sha256"])
                                        for person in people))
                except BaseException:
                    for path in reversed(written):
                        path.unlink(missing_ok=True)
                    raise
                print(f"Kaydedildi: {output_dir / truth['image_name']}", flush=True)
    finally:
        engine.KEEP_SOURCE_HAIR, engine.faces.MODEL_PATH = old_hair, old_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="Sınıf şablonunun görsel dosyası.")
    parser.add_argument("--masks", type=Path, required=True, help="Onaylı çokgen maske JSON dosyası.")
    parser.add_argument("--output", type=Path, required=True, help="Bu şablonun çıktı klasörü.")
    parser.add_argument("--count", type=int, default=1, help="Üretilecek kompozit sayısı (varsayılan: 1).")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="generate_composites.py bulunan arşiv klasörü.")
    parser.add_argument("--landmarker-model", type=Path, help="Varsayılan arşiv modelinin yerine Face Landmarker dosyası.")
    parser.add_argument("--check-scrfd", action="store_true", help="SCRFD tespitlerini mevcut varsayılan ayarlarla kaydet.")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count en az 1 olmalı.")
    try:
        run(args)
    except (ImportError, OSError, ValueError, sqlite3.Error, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
