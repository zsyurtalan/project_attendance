"""Yüz yerleştirmeden, şablon maskelerinin onay önizlemesini üretir."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from render_mtf_classroom_02 import ARCHIVE, OUTPUT, ROOT, load_placement_engine, prepare_target, read_image


def label(image, text, x, y):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (width, height), _ = cv2.getTextSize(text, font, 0.48, 1)
    cv2.rectangle(image, (x-4, y-height-4), (x+width+4, y+4), (30, 30, 30), -1)
    cv2.putText(image, text, (x, y), font, 0.48, (250, 250, 250), 1, cv2.LINE_AA)


def preview(layout_path, name):
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    template = read_image(ROOT / "templates" / layout["template"])
    if [template.shape[1], template.shape[0]] != layout["image_size"]:
        raise ValueError("Şablonun piksel ölçüleri maske planıyla uyuşmuyor.")
    engine = load_placement_engine(ARCHIVE)
    overview = template.copy()
    details = []
    color = np.array([236, 209, 43], np.float32)
    for seat in layout["seats"]:
        target = prepare_target(engine, template, seat)
        outline = np.asarray(seat["face_outline"], np.int32)
        x0, y0 = target.offset
        h, w = target.alpha.shape
        opacity = (0.63 * target.alpha)[:, :, None]
        view = np.rint((1 - opacity) * target.patch + opacity * color).astype(np.uint8)
        local_outline = (outline - np.array([x0, y0], np.int32)).astype(np.int32)
        cv2.polylines(view, [local_outline], True, (25, 215, 255), 1, cv2.LINE_AA)
        overview[y0:y0+h, x0:x0+w] = view
        label(overview, seat["seat_id"], int(outline[:, 0].min()), int(outline[:, 1].max() + 17))

        zoom = min(254 / w, 211 / h)
        zoomed = cv2.resize(view, (round(w*zoom), round(h*zoom)), interpolation=cv2.INTER_LINEAR)
        zh, zw = zoomed.shape[:2]
        tile = np.full((247, 274, 3), 27, np.uint8)
        x = (274 - zw) // 2
        tile[28:28+zh, x:x+zw] = zoomed
        label(tile, seat["seat_id"], 12, 18)
        details.append(tile)
    if len(details) != 8:
        raise ValueError("Sekiz koltuk için maske bekleniyor.")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = (
        (OUTPUT / f"{name}_overlay.png", overview),
        (OUTPUT / f"{name}_details.png", np.vstack((np.hstack(details[:4]), np.hstack(details[4:])))),
    )
    if any(path.exists() for path, _ in outputs):
        raise FileExistsError("Bu isimle maske önizlemesi zaten var.")
    for path, image in outputs:
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"PNG kodlanamadı: {path}")
        with path.open("xb") as file:
            file.write(png.tobytes())
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path, help="Önizlenecek yüz koordinatları ve maskeler.")
    parser.add_argument("--name", default="classroom_02_masks_proposed")
    args = parser.parse_args()
    if not args.name or Path(args.name).name != args.name:
        parser.error("--name yalnızca bir dosya adı olmalı.")
    try:
        preview(args.layout, args.name)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
