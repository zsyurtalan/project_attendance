"""
Yüzleri boş (göz/burun/ağız içermeyen) ama saçlı sınıf şablonunda her
öğrencinin hedef yüz geometrisini çıkarır.

MediaPipe Face Landmarker bu boş yüzlerde güvenilir sonuç vermez (yüz
özellikleri yok); her koltuk için denenir ve sonucu JSON'a not edilir.
Hedef geometri bunun yerine boş yüz bölgesinin kendisinden çıkarılır:
  1. classroom_02_seeds.json'daki yaklaşık merkezlerden başlanır
     (bir defalık şablon tanımı).
  2. Her yüz GrabCut ile segmente edilir ve kenarlarına aykırı noktalara
     dayanıklı bir elips uydurulur (define_seats.py ile aynı yöntem).
  3. Göz, burun, ağız ve çene noktaları; önden çekilmiş ICFD yüzlerinde
     MediaPipe yüz ovaline göre ölçülen oranlarla elips içine yerleştirilir.

Boş yüz ovali (saç çizgisinden çeneye, yanaktan yanağa) MediaPipe'ın yüz
ovaliyle aynı bölgeye karşılık gelir; yerleştirmede kaynak yüzün ovali bu
elipse eşlenir.

Kullanım:
    python scripts/define_face_targets.py --template templates/classroom_02.png

Çıktılar:
    templates/<şablon>_faces.json
    outputs/debug/<şablon>_faces_overlay.png
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import define_seats as seats
import prepare_faces as faces

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "templates" / "classroom_01.png"
DEBUG_DIR = ROOT / "outputs" / "debug"

SEED_SEARCH_RADIUS = 20   # tohum noktası çevresinde yüz merkezi araması (px)
SEED_SAMPLE_RADIUS = 6    # yüz rengi tohum noktalarının bu yarıçapında örneklenir
FACE_CHROMA_TOLERANCE = 6.0
FACE_DARK_TOLERANCE = 40  # yüz renginin bu kadar altındaki parlaklıklar maske dışı
INITIAL_ASPECT = 1.15     # kaba elips yükseklik/genişlik oranı
OVAL_POINT_COUNT = 36

# Bu şablonda boyun yüzle aynı tende; çene, altındaki gölgeye geçişte
# parlaklığın en sert düştüğü yerden bulunur.
CHIN_SEARCH_RANGE = (0.2, 1.4)  # merkezden aşağı arama aralığı / kaba yarı yükseklik
CHIN_STRIP_HALF_WIDTH = 0.15    # profilin ortalandığı şerit / kaba yarı genişlik
CHIN_MARGIN = 0.08              # çenenin bu kadar üstündeki kenar noktaları kullanılır / yarı yükseklik
CHIN_WEIGHT = 15                # elips uydurmada çene noktasının tekrar sayısı

# MediaPipe yüz ovaline uydurulan elipsin koordinatlarında (u: yatay, v: dikey,
# ikisi de [-1, 1]; v = -1 tepe, +1 çene) noktaların ortalama konumu.
# data/selected_faces içindeki 6 önden yüzde ölçüldü.
FACE_OVAL_PROPORTIONS = {
    "left_eye": (-0.45, -0.32),
    "right_eye": (0.45, -0.32),
    "nose": (0.0, 0.14),
    "mouth": (0.0, 0.49),
    "chin": (0.0, 0.99),
    "forehead": (0.0, -0.89),
}


def seed_face_color(image, face_seeds):
    """Boş yüzlerin rengi tohum noktalarından ölçülür (şablona göre değişir)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    r = SEED_SAMPLE_RADIUS
    samples = np.vstack([lab[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3) for x, y in face_seeds])
    return np.median(samples, axis=0)


def rough_face(mask, seed):
    """Tohum noktasının çevresindeki renk maskesinden kaba yüz elipsi."""
    count, labels = cv2.connectedComponents(mask)
    x, y = seed
    r = SEED_SEARCH_RADIUS
    window = labels[y - r:y + r + 1, x - r:x + r + 1]
    ids, counts = np.unique(window[window > 0], return_counts=True)
    if len(ids) == 0:
        raise SystemExit(f"Tohum noktası {seed} çevresinde yüz rengi bulunamadı.")
    blob = (labels == ids[np.argmax(counts)]).astype(np.uint8)

    distance = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    local = distance[y - r:y + r + 1, x - r:x + r + 1]
    dy, dx = np.unravel_index(np.argmax(local), local.shape)
    radius = float(local.max())
    center = (x - r + dx, y - r + dy)
    return seats.make_head(center, radius, INITIAL_ASPECT * radius, (0, 1))


def find_chin(lightness, face):
    """Yüz ekseni boyunca aşağı inerken parlaklığın en sert düştüğü nokta (çene altı gölgesi)."""
    down = face["down"]
    right = np.array([down[1], -down[0]])
    offsets = np.arange(CHIN_SEARCH_RANGE[0] * face["b"], CHIN_SEARCH_RANGE[1] * face["b"])
    strip = np.linspace(-1, 1, 9) * CHIN_STRIP_HALF_WIDTH * face["a"]

    samples = face["center"] + offsets[:, None, None] * down + strip[None, :, None] * right
    xs = samples[..., 0].astype(np.float32)
    ys = samples[..., 1].astype(np.float32)
    profile = cv2.remap(lightness, xs, ys, cv2.INTER_LINEAR).mean(axis=1)
    step = int(np.argmin(np.diff(profile)))
    return face["center"] + (offsets[step] + 0.5) * down


def refine_face(image, lightness, rough):
    """
    GrabCut bölgesinin çene üstündeki kenar noktalarına ve gölgeden bulunan
    çene noktasına elips uydurur. Çene altı (boyun) kullanılmaz.
    """
    blob, seed, radius = seats.grabcut_region(image, rough)
    initial = seats.fit_head(blob, seed, radius)
    chin = find_chin(lightness, initial)

    points = seats.head_edge_points(blob, seed, radius)
    height_from_chin = (points - chin) @ initial["down"]
    points = points[height_from_chin < -CHIN_MARGIN * initial["b"]]
    points = np.vstack([points, np.repeat(chin[None], CHIN_WEIGHT, axis=0)]).astype(np.float32)
    return seats.head_from_ellipse(fit_upright_ellipse_robust(points))


def fit_upright_ellipse(points):
    """Eksenleri yatay/dikey elips: P·x² + Q·y² + R·x + S·y = 1 (en küçük kareler)."""
    x, y = points[:, 0].astype(np.float64), points[:, 1].astype(np.float64)
    p, q, r, s = np.linalg.lstsq(np.column_stack([x * x, y * y, x, y]), np.ones_like(x), rcond=None)[0]
    cx, cy = -r / (2 * p), -s / (2 * q)
    k = 1 + p * cx * cx + q * cy * cy
    return (cx, cy), (2 * math.sqrt(k / p), 2 * math.sqrt(k / q)), 0.0


def fit_upright_ellipse_robust(points, iterations=3):
    """
    Boş yüzde eğimi ölçecek simetrik bir özellik yok; bir yanda saç, öbür
    yanda kulak/ışık olması serbest açılı elipsi yatırır. Bu nedenle dik elips
    uydurulur ve sınırdan belirgin sapan noktalar atılarak tekrarlanır.
    """
    inliers = points
    for _ in range(iterations):
        residual = seats.ellipse_residual(points, fit_upright_ellipse(inliers))
        inliers = points[residual <= max(seats.OUTLIER_MIN_RESIDUAL, 3 * np.median(residual))]
    return fit_upright_ellipse(inliers)


def mediapipe_finds_face(landmarker, image, face):
    """Boş yüz çevresindeki kesitte MediaPipe bir yüz buluyor mu (bilgi amaçlı)."""
    cx, cy = (int(round(v)) for v in face["center"])
    half = int(2 * face["b"])
    crop = image[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    points, _ = faces.detect_landmarks(landmarker, crop)
    return points is not None


def face_record(seat_id, row_name, row_index, face, mediapipe_detected):
    oval = [seats.head_point(face, math.sin(t), -math.cos(t))
            for t in np.linspace(0, 2 * math.pi, OVAL_POINT_COUNT, endpoint=False)]
    keypoints = {name: seats.head_point(face, u, v) for name, (u, v) in FACE_OVAL_PROPORTIONS.items()}

    cx, cy = face["center"]
    dx, dy = face["down"]
    half_w = math.hypot(face["a"] * dy, face["b"] * dx)
    half_h = math.hypot(face["a"] * dx, face["b"] * dy)
    return {
        "seat_id": seat_id,
        "row": row_name,
        "row_index": row_index,
        "face_center": seats.rounded(face["center"]),
        "face_width": round(2 * face["a"], 1),
        "face_height": round(2 * face["b"], 1),
        "tilt_deg": round(seats.tilt_degrees(face), 2),
        "face_bbox": [round(cx - half_w, 1), round(cy - half_h, 1), round(2 * half_w, 1), round(2 * half_h, 1)],
        "mediapipe_detected": mediapipe_detected,
        "keypoints": {name: seats.rounded(p) for name, p in keypoints.items()},
        "face_oval": [seats.rounded(p) for p in oval],
    }


def draw_overlay(image, records):
    overlay = image.copy()
    for seat in records:
        center = tuple(int(round(v)) for v in seat["face_center"])
        axes = (int(round(seat["face_width"] / 2)), int(round(seat["face_height"] / 2)))
        cv2.ellipse(overlay, center, axes, seat["tilt_deg"], 0, 360, (0, 255, 0), 2)
        for name, (x, y) in seat["keypoints"].items():
            color = (255, 0, 255) if "eye" in name else (0, 0, 255)
            cv2.circle(overlay, (int(round(x)), int(round(y))), 3, color, -1)
        x, y, _, _ = (int(round(v)) for v in seat["face_bbox"])
        cv2.putText(overlay, seat["seat_id"], (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(overlay, seat["seat_id"], (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    args = parser.parse_args()

    template = args.template.resolve()
    image = cv2.imread(str(template))
    if image is None:
        raise SystemExit(f"Şablon okunamadı: {template}")
    config = json.loads(template.with_name(f"{template.stem}_seeds.json").read_text(encoding="utf-8"))

    face_color = seed_face_color(image, config["face_seeds"])
    mask = seats.head_color_mask(image, face_color, FACE_CHROMA_TOLERANCE, face_color[0] - FACE_DARK_TOLERANCE)
    lightness = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32), (0, 0), 2)
    detected = [refine_face(image, lightness, rough_face(mask, seed)) for seed in config["face_seeds"]]

    records = []
    with faces.create_landmarker() as landmarker:
        for seat_id, row_name, row_index, face in seats.assign_seats(detected, config["rows"]):
            found = mediapipe_finds_face(landmarker, image, face)
            records.append(face_record(seat_id, row_name, row_index, face, found))

    height, width = image.shape[:2]
    data = {
        "template": template.name,
        "image_size": {"width": width, "height": height},
        "method": "seed + grabcut + robust ellipse (MediaPipe boş yüzlerde güvenilir değil)",
        "conventions": {
            "units": "piksel, orijinal şablon çözünürlüğü",
            "face_region": "boş yüz ovali: saç çizgisinden çeneye, yanaktan yanağa",
            "left_right": "görüntüye bakan kişiye göre (left_eye = görüntünün solundaki göz)",
            "tilt_deg": "yüz ekseninin dikeyle açısı; pozitif = tepe görüntüde sağa yatık",
            "keypoints": "tahmini; önden ICFD yüzlerinde ölçülen FACE_OVAL_PROPORTIONS ile",
        },
        "face_oval_proportions": FACE_OVAL_PROPORTIONS,
        "seats": records,
    }
    json_path = template.with_name(f"{template.stem}_faces.json")
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    overlay_path = DEBUG_DIR / f"{template.stem}_faces_overlay.png"
    cv2.imwrite(str(overlay_path), draw_overlay(image, records))

    print(f"{'Koltuk':<8} {'Sıra':<7} {'Merkez':>16} {'G×Y':>11} {'Eğim':>7}  MediaPipe")
    for s in records:
        print(f"{s['seat_id']:<8} {s['row']:<7} {str(s['face_center']):>16} "
              f"{s['face_width']:>5.0f}×{s['face_height']:<5.0f} {s['tilt_deg']:>6.1f}°  "
              f"{'buldu' if s['mediapipe_detected'] else 'bulamadı'}")
    print(f"\nJSON:    {json_path}")
    print(f"Kontrol: {overlay_path}")


if __name__ == "__main__":
    main()
