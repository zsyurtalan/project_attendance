"""
Faz 3 — ICFD yüzlerini kompozit için hazırlar.

Her fotoğraf için:
  1. MediaPipe Face Landmarker ile 478 yüz noktası ve baş pozu bulunur.
  2. Yüz ovali noktalarından yumuşak kenarlı bir yüz maskesi oluşturulur.
  3. Yüz, maskesi ve noktalarıyla birlikte kırpılıp kaydedilir.

Yalnızca split dosyalarında "composite" amaçlı ayrılmış fotoğraflar işlenir;
böylece referans fotoğrafları yanlışlıkla kompozitlere girmez.

SCRFD burada bilinçli olarak kullanılmaz: kompozit üretiminde bir filtre
olsaydı, SCRFD'nin zaten bulabildiği yüzleri seçip değerlendirmeyi
etkilemiş olurduk.

Kullanım:
    python scripts/prepare_faces.py --image Gallery/01/sub01t_0349.jpg
    python scripts/prepare_faces.py --student 01
    python scripts/prepare_faces.py --all

Çıktılar (her yüz için):
    data/prepared_faces/<öğrenci>/<fotoğraf>/face.png       kırpılmış yüz
    data/prepared_faces/<öğrenci>/<fotoğraf>/mask.png       yumuşak yüz maskesi (0–255)
    data/prepared_faces/<öğrenci>/<fotoğraf>/face_info.json kimlik, noktalar, poz
    data/prepared_faces/index.csv                           hazırlanan yüzlerin listesi
    outputs/debug/faces/<öğrenci>_<fotoğraf>.png            kaynak | noktalar | maskeli yüz
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # MediaPipe'ın C++ log kalabalığını kıs

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "raw" / "ICFD_Samples"
SPLITS_DIR = ROOT / "data" / "splits"
OUTPUT_DIR = ROOT / "data" / "prepared_faces"
INDEX_PATH = OUTPUT_DIR / "index.csv"
DEBUG_DIR = ROOT / "outputs" / "debug" / "faces"
MODEL_PATH = ROOT / "models" / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")

# ICFD görüntüleri sıkı yüz kırpımları; kenara dayanan yüzlerde landmarker'ın
# yüzü bulabilmesi için görüntünün etrafına siyah dolgu eklenir.
DETECTION_PAD_RATIO = 0.25
CROP_MARGIN_RATIO = 0.08   # kırpma kutusuna yüz genişliğine göre eklenen pay
FEATHER_RATIO = 0.05       # maske kenar yumuşatma genişliği / yüz genişliği
# MediaPipe ovali alında çoğu zaman saç çizgisinin üstüne çıkar. Saçsız şablon
# kafalarına koyu bir saç bandı taşımamak için kaş hattının üstündeki alnın
# yalnızca bu oranı maskede tutulur.
FOREHEAD_KEEP_RATIO = 0.5
EYEBROW_TOP_INDICES = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]

# MediaPipe yüz noktası indisleri. MediaPipe "sağ/sol"u kişiye göre adlandırır;
# biz şablonla tutarlı olmak için görüntüye göre adlandırıyoruz.
KEYPOINT_INDICES = {
    "left_eye": 468,    # kişinin sağ irisi = görüntünün solundaki göz
    "right_eye": 473,   # kişinin sol irisi = görüntünün sağındaki göz
    "nose": 1,
    "mouth_left": 61,
    "mouth_right": 291,
    "chin": 152,
    "forehead": 10,
}
MOUTH_CENTER = (13, 14)  # iç üst ve iç alt dudak

INDEX_FIELDS = [
    "student_id", "image_path", "face_dir", "is_registered",
    "yaw_deg", "pitch_deg", "roll_deg", "chin_visible", "oval_visible_ratio",
]


# --------------------------------------------------------------------------
# Veri seçimi
# --------------------------------------------------------------------------

def load_split_rows():
    rows = {}
    for split_file in sorted(SPLITS_DIR.glob("*.csv")):
        with split_file.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["image_path"]] = row
    return rows


def select_rows(args, split_rows):
    composite = [r for r in split_rows.values() if r["purpose"] == "composite"]
    if args.image:
        image_path = Path(args.image).as_posix()
        row = split_rows.get(image_path)
        if row is None:
            raise SystemExit(f"Split dosyalarında bulunamadı: {image_path}")
        if row["purpose"] != "composite":
            raise SystemExit(
                f"{image_path} '{row['purpose']}' amacıyla ayrılmış. Kompozitlerde yalnızca "
                "'composite' fotoğrafları kullanılır (veri sızıntısını önlemek için)."
            )
        return [row]
    if args.student:
        return [r for r in composite if r["student_id"] == args.student]
    return composite


# --------------------------------------------------------------------------
# Yüz noktaları
# --------------------------------------------------------------------------

def create_landmarker():
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model dosyası yok: {MODEL_PATH}\nİndirin: {MODEL_URL}")
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def face_oval_indices():
    """Yüz ovali bağlantılarını sıralı bir çokgen indis listesine çevirir."""
    next_of = {c.start: c.end for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL}
    start = next(iter(next_of))
    order, current = [start], next_of[start]
    while current != start:
        order.append(current)
        current = next_of[current]
    return order


def detect_landmarks(landmarker, image):
    """
    478 yüz noktasını orijinal görüntünün piksel koordinatlarında döndürür.
    Görüntünün dışına taşan noktalar (ör. kesilmiş çene) da tahmin edilir.
    """
    height, width = image.shape[:2]
    pad = int(DETECTION_PAD_RATIO * max(height, width))
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.face_landmarks:
        return None, None

    padded_h, padded_w = padded.shape[:2]
    points = np.array([(p.x * padded_w - pad, p.y * padded_h - pad) for p in result.face_landmarks[0]])
    rotation = np.array(result.facial_transformation_matrixes[0])[:3, :3]
    return points, rotation


def head_pose(rotation, keypoints):
    """
    yaw  > 0: yüz görüntünün sağına dönük
    pitch > 0: aşağı bakıyor
    roll > 0: gözler hattı saat yönünde dönük (sağdaki göz daha aşağıda);
              şablondaki tilt_deg ile aynı yön
    """
    yaw = math.degrees(math.asin(-np.clip(rotation[2, 0], -1, 1)))
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    eye_vector = keypoints["right_eye"] - keypoints["left_eye"]
    roll = math.degrees(math.atan2(eye_vector[1], eye_vector[0]))
    return {"yaw_deg": round(yaw, 1), "pitch_deg": round(pitch, 1), "roll_deg": round(roll, 1)}


# --------------------------------------------------------------------------
# Maske ve kırpma
# --------------------------------------------------------------------------

def trim_forehead(oval, landmarks):
    """
    Ovalin kaş hattının üstünde kalan noktalarını yüzün dikey ekseni boyunca
    kaş hattına doğru çeker (FOREHEAD_KEEP_RATIO). Eksen çene → alın yönünde
    alındığı için eğik başlarda da doğru çalışır.
    """
    chin = landmarks[KEYPOINT_INDICES["chin"]]
    up = landmarks[KEYPOINT_INDICES["forehead"]] - chin
    up /= np.linalg.norm(up)
    brow_height = (landmarks[EYEBROW_TOP_INDICES] - chin) @ up
    brow_level = brow_height.mean()

    height = (oval - chin) @ up
    excess = np.maximum(height - brow_level, 0)
    return oval - np.outer(excess * (1 - FOREHEAD_KEEP_RATIO), up)


def face_mask(shape, oval):
    """
    Yüz ovalinden yumuşak maske. Yumuşatma içe doğru yapılır: maske hiçbir
    zaman oval dışındaki (saç/arka plan) pikselleri kapsamaz. Görüntü kenarı
    da maske sınırı sayılır; böylece kesilmiş çene düz bir çizgi bırakmaz.
    """
    hard = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(hard, [np.round(oval).astype(np.int32)], 1)

    face_width = np.ptp(oval[:, 0])
    feather = max(2.0, FEATHER_RATIO * face_width)
    bordered = cv2.copyMakeBorder(hard, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(bordered, cv2.DIST_L2, 5)[1:-1, 1:-1]
    alpha = np.clip(distance / feather, 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)  # smoothstep: yumuşak geçiş
    return (alpha * 255).round().astype(np.uint8), hard


def crop_box(shape, oval):
    """Yüz ovalini kapsayan, görüntü sınırlarına kırpılmış kutu (x0, y0, x1, y1)."""
    margin = CROP_MARGIN_RATIO * np.ptp(oval[:, 0])
    x0, y0 = np.floor(oval.min(axis=0) - margin).astype(int)
    x1, y1 = np.ceil(oval.max(axis=0) + margin).astype(int)
    height, width = shape[:2]
    return max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)


def polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


# --------------------------------------------------------------------------
# Tek yüz hazırlama
# --------------------------------------------------------------------------

def prepare_face(landmarker, row, oval_indices):
    image_path = DATASET_DIR / row["image_path"]
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Görüntü okunamadı: {image_path}")

    landmarks, rotation = detect_landmarks(landmarker, image)
    if landmarks is None:
        return None

    oval = landmarks[oval_indices]
    mask_outline = trim_forehead(oval, landmarks)
    mask, hard_mask = face_mask(image.shape, mask_outline)
    x0, y0, x1, y1 = crop_box(image.shape, oval)
    offset = np.array([x0, y0])

    keypoints = {name: landmarks[i] for name, i in KEYPOINT_INDICES.items()}
    keypoints["mouth"] = landmarks[list(MOUTH_CENTER)].mean(axis=0)
    pose = head_pose(rotation, keypoints)

    height, width = image.shape[:2]
    chin = keypoints["chin"]
    chin_visible = bool(0 <= chin[0] < width and 0 <= chin[1] < height - 1)
    oval_visible_ratio = float(hard_mask.sum() / max(polygon_area(mask_outline), 1))

    face_dir = OUTPUT_DIR / row["student_id"] / Path(row["image_path"]).stem
    face_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(face_dir / "face.png"), image[y0:y1, x0:x1])
    cv2.imwrite(str(face_dir / "mask.png"), mask[y0:y1, x0:x1])

    to_patch = lambda p: [round(float(p[0] - offset[0]), 2), round(float(p[1] - offset[1]), 2)]
    info = {
        "identity": {
            "student_id": row["student_id"],
            "is_registered": row["is_registered"] == "1",
            "source_image": row["image_path"],
            "split": row["split"],
            "purpose": row["purpose"],
            "session": row["group_id"],
            "frame": int(row["frame"]),
        },
        "source_size": {"width": width, "height": height},
        "crop_box": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
        "patch_size": {"width": int(x1 - x0), "height": int(y1 - y0)},
        "pose": pose,
        "quality": {
            "chin_visible": chin_visible,
            "oval_visible_ratio": round(min(oval_visible_ratio, 1.0), 3),
            "face_width_px": round(float(np.ptp(oval[:, 0])), 1),
            "inter_eye_px": round(float(np.linalg.norm(keypoints["right_eye"] - keypoints["left_eye"])), 1),
        },
        "conventions": {
            "coordinates": "piksel, face.png (kırpılmış yüz) koordinatları; görüntü dışına taşan noktalar negatif veya boyuttan büyük olabilir",
            "left_right": "görüntüye bakan kişiye göre (left_eye = görüntünün solundaki göz)",
            "pose": "yaw>0 yüz görüntünün sağına dönük, pitch>0 aşağı bakış, roll>0 göz hattı saat yönünde",
        },
        "keypoints": {name: to_patch(p) for name, p in keypoints.items()},
        "face_oval": [to_patch(p) for p in oval],
        "mask_outline": [to_patch(p) for p in mask_outline],
        "landmarks_478": [to_patch(p) for p in landmarks],
    }
    (face_dir / "face_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")

    save_debug(image, landmarks, oval, mask_outline, keypoints, mask, row)
    return {
        "student_id": row["student_id"],
        "image_path": row["image_path"],
        "face_dir": face_dir.relative_to(ROOT).as_posix(),
        "is_registered": row["is_registered"],
        "yaw_deg": pose["yaw_deg"],
        "pitch_deg": pose["pitch_deg"],
        "roll_deg": pose["roll_deg"],
        "chin_visible": int(chin_visible),
        "oval_visible_ratio": info["quality"]["oval_visible_ratio"],
    }


# --------------------------------------------------------------------------
# Kontrol görseli ve indeks
# --------------------------------------------------------------------------

def save_debug(image, landmarks, oval, mask_outline, keypoints, mask, row):
    """
    Üç panel: kaynak yüz | yüz noktaları | maskelenmiş yüz (dama tahtası üstünde).
    Sarı: MediaPipe yüz ovali, camgöbeği: alnı kısaltılmış maske sınırı.
    """
    height, width = image.shape[:2]
    scale = max(1, round(width / 300))

    points_view = image.copy()
    for x, y in landmarks:
        cv2.circle(points_view, (int(round(x)), int(round(y))), 1, (0, 255, 0), -1)
    cv2.polylines(points_view, [np.round(oval).astype(np.int32)], True, (0, 255, 255), scale)
    cv2.polylines(points_view, [np.round(mask_outline).astype(np.int32)], True, (255, 255, 0), scale)
    for name, (x, y) in keypoints.items():
        color = (255, 0, 255) if name in ("left_eye", "right_eye") else (0, 0, 255)
        cv2.circle(points_view, (int(round(x)), int(round(y))), 3 * scale, color, -1)

    yy, xx = np.mgrid[0:height, 0:width]
    checker = np.where(((yy // 16 + xx // 16) % 2)[..., None] == 0, 200, 150).astype(np.uint8)
    checker = np.repeat(checker, 3, axis=2)
    alpha = (mask.astype(np.float32) / 255)[..., None]
    masked_view = (image * alpha + checker * (1 - alpha)).astype(np.uint8)

    panels = [image, points_view, masked_view]
    for panel, title in zip(panels, ["1. Kaynak", "2. Noktalar", "3. Maske"]):
        cv2.putText(panel, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(panel, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{row['student_id']}_{Path(row['image_path']).stem}.png"
    cv2.imwrite(str(DEBUG_DIR / name), np.hstack(panels))


def update_index(results):
    """index.csv'yi günceller; aynı fotoğraf yeniden işlenirse satırı yenilenir."""
    rows = {}
    if INDEX_PATH.exists():
        with INDEX_PATH.open(encoding="utf-8") as f:
            rows = {r["image_path"]: r for r in csv.DictReader(f)}
    for result in results:
        rows[result["image_path"]] = result
    with INDEX_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda r: r["image_path"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--image", help="Veri setine göre yol, ör. Gallery/01/sub01t_0349.jpg")
    target.add_argument("--student", help="Bir öğrencinin bütün kompozit fotoğrafları, ör. 01")
    target.add_argument("--all", action="store_true", help="Bütün kompozit fotoğrafları")
    args = parser.parse_args()

    rows = select_rows(args, load_split_rows())
    if not rows:
        raise SystemExit("İşlenecek fotoğraf bulunamadı.")

    oval_indices = face_oval_indices()
    results, failed = [], []
    with create_landmarker() as landmarker:
        for row in rows:
            result = prepare_face(landmarker, row, oval_indices)
            if result is None:
                failed.append(row["image_path"])
                print(f"  YÜZ BULUNAMADI  {row['image_path']}")
                continue
            results.append(result)
            print(f"  {row['image_path']:<32} yaw {result['yaw_deg']:>6.1f}°  pitch {result['pitch_deg']:>6.1f}°  "
                  f"roll {result['roll_deg']:>5.1f}°  çene {'görünür' if result['chin_visible'] else 'kesik  '}  "
                  f"oval %{100 * result['oval_visible_ratio']:.0f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    update_index(results)
    print(f"\n{len(results)} yüz hazırlandı, {len(failed)} başarısız.")
    print(f"Yüzler:   {OUTPUT_DIR}")
    print(f"Kontrol:  {DEBUG_DIR}")


if __name__ == "__main__":
    main()
