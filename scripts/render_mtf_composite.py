"""MTF yerleşim planından sınıf PNG'si ve değerlendirme anotasyonu üretir."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT
SOURCE_LIST = ROOT / "data" / "mtf_composite" / "eligible_test_images.csv"
OUTPUT_DIR = ROOT / "outputs" / "mtf_composite"


def load_placement_engine(archive):
    scripts = str(archive.resolve() / "scripts")
    original_setting = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, scripts)
    try:
        import generate_composites
        return generate_composites
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = original_setting


def read_image(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return image


def place_portrait(engine, canvas, seat, photo, landmarks, oval_indices, fit, scale=1.0):
    align = "ellipse" if fit == "full_ellipse" else "landmarks"
    transform_name = "ellipse_similarity" if align == "ellipse" else "landmark_similarity"
    original_transform = getattr(engine, transform_name)
    source_mask_expand = engine.SOURCE_MASK_EXPAND

    def scaled_transform(*args):
        result = original_transform(*args)
        matrix = result if align == "ellipse" else result[0]
        # Kaynak yüzü hedefin merkezi çevresinde ölçekle. Şablon maskesi aynı kalır.
        adjusted = matrix * scale
        adjusted[:, 2] += (1 - scale) * np.asarray(seat["face_center"])
        return adjusted if align == "ellipse" else (adjusted, result[1])

    try:
        if align == "ellipse":
            engine.SOURCE_MASK_EXPAND = 1.13
        if scale != 1.0:
            setattr(engine, transform_name, scaled_transform)
        return engine.place_face(canvas, seat, photo, landmarks, oval_indices, align=align)
    finally:
        engine.SOURCE_MASK_EXPAND = source_mask_expand
        if scale != 1.0:
            setattr(engine, transform_name, original_transform)


def render(selection, archive):
    plan = json.loads(selection.read_text(encoding="utf-8"))
    name = selection.stem.removesuffix("_selection")
    png_path = OUTPUT_DIR / f"{name}.png"
    annotation_path = OUTPUT_DIR / f"{name}_annotation.json"
    if png_path.exists() or annotation_path.exists():
        raise FileExistsError(f"Bu isim için çıktı zaten var: {name}")

    template_path = ROOT / plan["template"]
    if template_path.parent != ROOT / "templates":
        raise ValueError(f"Şablon templates klasöründe olmalı: {template_path}")
    targets_file = template_path.with_name(f"{template_path.stem}_faces.json")
    targets = json.loads(targets_file.read_text(encoding="utf-8"))
    targets_by_seat = {seat["seat_id"]: seat for seat in targets["seats"]}

    with SOURCE_LIST.open(encoding="utf-8", newline="") as source:
        eligible = {(row["identity"], row["test_image"]) for row in csv.DictReader(source)}
    people = plan["people"]
    occupied = {person["seat_id"] for person in people}
    if len(occupied) != len(people) or not occupied <= targets_by_seat.keys():
        raise ValueError("Her koltuk şablonda bulunmalı ve en fazla bir kez kullanılmalı.")
    identities = {person["identity"] for person in people}
    if len(identities) != len(people):
        raise ValueError("Bir kompozitte aynı kimlik yalnızca bir kez yer alabilir.")
    if identities.intersection(plan.get("excluded_identities", ())):
        raise ValueError("Planda bu kompozitten hariç tutulan bir kimlik bulunuyor.")
    if any((person["identity"], person["test_image"]) not in eligible for person in people):
        raise ValueError("Plandaki tüm fotoğraflar uygun MTF test listesinde bulunmalı.")
    seat_fits = plan.get("seat_fits", {})
    if not seat_fits.keys() <= occupied or set(seat_fits.values()) - {"landmarks", "full_ellipse"}:
        raise ValueError("Yerleşim ayarı dolu bir koltuk ve geçerli bir yöntem belirtmeli.")
    seat_scales = plan.get("seat_scales", {})
    if not seat_scales.keys() <= occupied or any(
        type(scale) not in (int, float) or not 0.85 <= scale <= 1.15 for scale in seat_scales.values()
    ):
        raise ValueError("Koltuk ölçeği dolu bir koltuk için 0.85 ile 1.15 arasında olmalı.")

    engine = load_placement_engine(archive)
    engine.KEEP_SOURCE_HAIR = plan.get("keep_source_hair", engine.KEEP_SOURCE_HAIR)
    canvas = read_image(template_path)
    oval_indices = engine.faces.face_oval_indices()
    placed_people = []
    with engine.faces.create_landmarker() as landmarker:
        for person in people:
            seat_id = person["seat_id"]
            image_path = ROOT / person["test_image"]
            photo = read_image(image_path)
            landmarks, _ = engine.faces.detect_landmarks(landmarker, photo)
            if landmarks is None:
                raise ValueError(f"{seat_id} için seçilen fotoğrafta yüz bulunamadı: {image_path}")
            fit = seat_fits.get(seat_id, "landmarks")
            scale = seat_scales.get(seat_id, 1.0)
            placed = place_portrait(
                engine, canvas, targets_by_seat[seat_id], photo, landmarks, oval_indices, fit, scale
            )
            if not all(placed["face_bbox"][2:]):
                raise ValueError(f"Yerleştirilen yüz kutusu boş: {seat_id}")
            canvas = placed["alpha_result"]
            placed_people.append({**person, "face_bbox": placed["face_bbox"]})

    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("Sınıf görüntüsü PNG olarak kodlanamadı.")
    height, width = canvas.shape[:2]
    annotation = {
        "image": png_path.relative_to(ROOT).as_posix(),
        "template": plan["template"],
        "image_size": {"width": width, "height": height},
        "face_bbox_format": "xywh",
        "people": placed_people,
        "empty_seats": [seat for seat in targets_by_seat if seat not in occupied],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with png_path.open("xb") as output:
        output.write(encoded.tobytes())
    with annotation_path.open("x", encoding="utf-8") as output:
        json.dump(annotation, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return png_path, annotation_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="Koltuk ve test fotoğrafı eşleşmelerini içeren JSON dosyası.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Yerleştirme kodu ve modelin bulunduğu arşiv.")
    args = parser.parse_args()
    try:
        png_path, annotation_path = render(args.selection, args.archive)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(png_path)
    print(annotation_path)


if __name__ == "__main__":
    main()
