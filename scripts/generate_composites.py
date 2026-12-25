"""
Faz 4 — ICFD yüzünü saçlı sınıf şablonundaki boş yüze yerleştirir.

Şablon: yüzleri boş (göz/burun/ağız yok), saçları, kulakları, boyunları olan
yapay sınıf görüntüsü. Hedef yüz geometrisi define_face_targets.py ile
<şablon>_faces.json dosyasına çıkarılır.

Adımlar:
  1. Kaynak yüzün 478 noktası MediaPipe ile bulunur.
  2. Kaynak yüzün gözleri, burnu, ağzı ve çenesi hedef yüzün tahmini
     noktalarına benzerlik dönüşümüyle (en küçük kareler) eşlenir; ardından
     yüz genişliği hedef boş yüze sınırlı (±%8) bir yatay ölçekle uydurulur.
     (--align ellipse: eski elips-elips eşlemesi.)
  3. Kaynak yüz maskesi ovalin biraz dışına genişletilir; alında yalnızca
     ten renkli pikseller tutulur (kaynağın saçı taşınmaz), kenarlar geniş
     yumuşatılır. Maske, şablondaki boş yüz bölgesiyle sınırlanır: saç ve
     kulaklar örtülmez.
  4. Ten uyumu: kaynak yüz şablon tenine doğru az miktarda (TONE_MEET)
     kaydırılır; şablonun görünen teni (boş yüz kalıntısı, kulak, boyun) aynı
     ortak tona boyanır. Yerel ışık uyumu: yüzün ayrıntıları korunur, düşük
     frekanslı aydınlatma deseni şablondakine uyarlanır.
  5. Yüz alfa karıştırılır; alternatif olarak seamlessClone sonucu da üretilir.

Kaynak fotoğraf --source ile verilebilir ya da --student ile o öğrencinin
kompozit setindeki en önden fotoğrafı otomatik seçilir (referans/test ayrımı
korunur). --all-seats bütün koltuklara SEAT_ASSIGNMENT'a göre yerleştirir ve
outputs/composites/ ile outputs/annotations/ altına sınıf görüntüsü ve
anotasyon JSON'u yazar.

Kullanım:
    python scripts/generate_composites.py --seat seat_02 --student 07
    python scripts/generate_composites.py --seat seat_01 --source data/selected_faces/sub01_0001.jpg
    python scripts/generate_composites.py --all-seats --name class_001
    python scripts/generate_composites.py --assign seat_01=07 --name class_002
    python scripts/generate_composites.py --assign seat_01=07 --assign seat_02=data/selected_faces/sub07_0001.jpg --name class_003

Çıktılar (outputs/debug/face_swap/<koltuk>_<kaynak>/):
    01_source_landmarks.png   kaynak yüz ve noktaları
    02_target_landmarks.png   hedef yüz elipsi, tahmini noktalar ve hizalanmış kaynak noktaları
    03_aligned_face.png       hizalanmış ve ışığı uyarlanmış yüz (BGRA, alfa = maske)
    04_mask.png               nihai yerleştirme maskesi
    05_composite_alpha.png    alfa karıştırma sonucu (tam görüntü)
    06_composite_seamless.png seamlessClone sonucu (tam görüntü)
    07_comparison.png         büyütülmüş karşılaştırma
    placement.json            kimlik, dönüşüm, yüz kutusu ve yerleştirilmiş yüz noktaları
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

import define_seats as seats
import prepare_faces as faces

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "templates" / "classroom_01.png"
DATASET_DIR = ROOT / "data" / "raw" / "ICFD_Samples"
SPLITS_DIR = ROOT / "data" / "splits"
PREPARED_INDEX = ROOT / "data" / "prepared_faces" / "index.csv"
OUTPUT_DIR = ROOT / "outputs" / "debug" / "face_swap"
COMPOSITE_DIR = ROOT / "outputs" / "composites"
ANNOTATION_DIR = ROOT / "outputs" / "annotations"

# Plandaki ilk kompozit yerleşimi (koltuk → öğrenci)
SEAT_ASSIGNMENT = {
    "seat_01": "03", "seat_02": "01", "seat_03": "05",
    "seat_04": "08", "seat_05": "02", "seat_06": "07",
    "seat_07": "04", "seat_08": "06",
}

# Hizalama: kaynak ve hedef yüzde eşleşen noktalar
ALIGNMENT_POINTS = ["left_eye", "right_eye", "nose", "mouth", "chin"]
MAX_WIDTH_ADJUST = 0.08     # yüz genişliğini hedefe uydurmak için izin verilen yatay ölçek farkı

# Kaynak yüz maskesi
SOURCE_MASK_EXPAND = 1.04   # oval, merkezinden bu oranda dışa genişletilir
SOURCE_FEATHER = 0.08       # maske kenar yumuşatma / kaynak yüz genişliği
BROW_MARGIN = 0.03          # kaş hattının bu kadar üstünden itibaren alın sayılır / yüz yüksekliği
# ICFD fotoğrafları sıkı kırpılmış; alın çoğu zaman görüntünün üst kenarına
# dayanır. Kaynak, kenarlarından ayna yansımasıyla genişletilir (SOURCE_PAD) ve
# alındaki maske yukarı uzatılır (FOREHEAD_EXTEND). Üst sınırı şablonun saç
# çizgisi (hedef bölge) belirler; alın şablonun saçına kadar boşluksuz dolar.
SOURCE_PAD = 0.15           # yansıtma payı / kaynak yüz genişliği
FOREHEAD_EXTEND = 0.12      # alındaki maske uzatması / yüz yüksekliği (çene → alın)
# Alındaki ve şakaklardaki kaynak saçı tutulsun mu? Şablondaki öğrencilerin
# saçı koyu olduğundan kaynak kişinin kendi saç çizgisi şablon saçıyla doğal
# birleşir; filtre açıkken saç bölgesi boyanmış düz şablonla dolar ve yüz eksik
# görünür. Kel veya açık renk saçlı şablonlarda False yapın.
KEEP_SOURCE_HAIR = True

TARGET_EXPAND = 1.03        # hedef boş yüz elipsi bu oranda genişletilir (sınıra kadar örtmek için)
TARGET_EDGE_FEATHER = 0.04  # hedef yüz elipsi sınırında yumuşatma / yüz genişliği
HAIR_DARKNESS = 45          # şablon yüz tonundan bu kadar koyu pikseller saç sayılır (korunur)
HAIR_RAMP = 20              # saç korumasının yumuşak geçiş aralığı (L)
FACE_CHROMA_RAMP = (5, 10)  # boş yüz rengine a-b uzaklığı: bu aralıkta yüz bölgesinden çıkılır (kulak)

# Şablonun görünen teni (boş yüz kalıntısı + kulak + boyun)
SKIN_SEARCH_WIDTH = 0.9     # arama yarı genişliği / yüz genişliği
SKIN_SEARCH_DEPTH = 0.9     # çeneden aşağı arama / yüz yüksekliği
SKIN_CHROMA_TOL = 10.0
SKIN_DARK_TOL = 70
SKIN_BRIGHT_TOL = 25
# Kaynak yüz tonunun şablon tonuna doğru kaydırılma oranı (0 = hiç, 1 = tamamen).
# Ten koyuluğu (L) kimliğe ait olduğu için az kaydırılır; renk sapması (a, b)
# büyük ölçüde çekim ışığından (ICFD'de yeşilimsi floresan) geldiği için daha çok.
TONE_MEET = np.array([0.3, 0.7, 0.7])

LIGHTING_SIGMA = 0.2        # aydınlatma deseninin ölçeği / hedef yüz genişliği
LIGHTING_STRENGTH = 0.8     # şablon ışık deseninin aktarılma oranı (0 = hiç, 1 = tam)
SKIN_INNER_ALPHA = 0.95
SKIN_LIGHTNESS_RANGE = (25, 75)  # ten rengi: parlaklığın çeyrekler arası aralığı
YAW_WEIGHT = 1.5            # en önden fotoğraf seçiminde yaw, pitch'ten daha çok cezalandırılır
CROP_MARGIN = 0.6           # kontrol görsellerinde yüz kutusu çevresindeki pay


# --------------------------------------------------------------------------
# Girdiler
# --------------------------------------------------------------------------

def load_target(template_path, seat_id):
    data = json.loads(template_path.with_name(f"{template_path.stem}_faces.json").read_text(encoding="utf-8"))
    for seat in data["seats"]:
        if seat["seat_id"] == seat_id:
            return seat
    raise SystemExit(f"{seat_id} bulunamadı.")


def lookup_identity(source_path):
    """Kaynak fotoğrafın split bilgisini dosya adından bulur (veri sızıntısı kontrolü için)."""
    for split_file in sorted(SPLITS_DIR.glob("*.csv")):
        with split_file.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if Path(row["image_path"]).name == source_path.name:
                    return row
    return None


def select_source(student_id):
    """
    Öğrencinin kompozit setindeki en önden fotoğrafı (prepared_faces/index.csv
    pozlarına göre). Referans fotoğrafları bu listede yoktur.
    """
    if not PREPARED_INDEX.exists():
        raise SystemExit("prepared_faces/index.csv yok: önce prepare_faces.py --all çalıştırın.")
    with PREPARED_INDEX.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["student_id"] == student_id]
    if not rows:
        raise SystemExit(f"Öğrenci {student_id} için hazırlanmış kompozit fotoğrafı yok.")
    best = min(rows, key=lambda r: (YAW_WEIGHT * float(r["yaw_deg"])) ** 2 + float(r["pitch_deg"]) ** 2)
    return DATASET_DIR / best["image_path"]


def target_face(seat):
    tilt = math.radians(seat["tilt_deg"])
    return seats.make_head(seat["face_center"], seat["face_width"] / 2, seat["face_height"] / 2,
                           (-math.sin(tilt), math.cos(tilt)))


# --------------------------------------------------------------------------
# Hizalama
# --------------------------------------------------------------------------

def ellipse_similarity(src, dst):
    """
    Kaynak elipsi hedef elipse taşıyan benzerlik dönüşümü: merkez merkeze,
    eğim farkı kadar dönme, ölçek iki elipsin alanını eşitleyecek şekilde
    (yarı eksenlerin geometrik ortalaması). En-boy oranı korunur.
    """
    angle = math.radians(seats.tilt_degrees(dst) - seats.tilt_degrees(src))
    scale = math.sqrt((dst["a"] * dst["b"]) / (src["a"] * src["b"]))
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    linear = scale * rotation
    translation = dst["center"] - linear @ src["center"]
    return np.hstack([linear, translation[:, None]])


def similarity_transform(src, dst):
    """src noktalarını dst'ye taşıyan en küçük kareler benzerlik dönüşümü (Umeyama)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst

    covariance = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(covariance)
    d = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1, 1] = -1  # yansımayı engelle
    rotation = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / (src_c ** 2).sum(axis=1).mean()
    translation = mu_dst - scale * rotation @ mu_src
    return np.hstack([scale * rotation, translation[:, None]])


def source_alignment_points(landmarks):
    points = {name: landmarks[i] for name, i in faces.KEYPOINT_INDICES.items()}
    points["mouth"] = landmarks[list(faces.MOUTH_CENTER)].mean(axis=0)
    return points


def landmark_similarity(landmarks, oval, seat, dst_face):
    """
    Gözler, burun, ağız ve çene hedefteki tahmini noktalara en küçük karelerle
    eşlenir (göz hizası ve yüz yüksekliği). Benzerlik dönüşümü genişliği
    serbestçe uyduramadığından, kaynak oval genişliği hedef boş yüz
    genişliğine yüzün yatay ekseni boyunca sınırlı bir ölçekle getirilir.
    """
    src_points = source_alignment_points(landmarks)
    src = [src_points[name] for name in ALIGNMENT_POINTS]
    dst = [seat["keypoints"][name] for name in ALIGNMENT_POINTS]
    matrix = similarity_transform(src, dst)

    down = dst_face["down"]
    right = np.array([down[1], -down[0]])
    placed_width = np.ptp(apply_transform(matrix, oval) @ right)
    stretch = np.clip(2 * dst_face["a"] / placed_width, 1 - MAX_WIDTH_ADJUST, 1 + MAX_WIDTH_ADJUST)

    # Hedef yüz merkezi etrafında, yatay eksen boyunca ölçek
    axes = np.column_stack([right, down])
    adjust = axes @ np.diag([stretch, 1.0]) @ axes.T
    linear = adjust @ matrix[:, :2]
    translation = dst_face["center"] + adjust @ (matrix[:, 2] - dst_face["center"])
    return np.hstack([linear, translation[:, None]]), float(stretch)


def apply_transform(matrix, points):
    points = np.asarray(points, np.float64)
    return points @ matrix[:, :2].T + matrix[:, 2]


def warp_to_template(image, mask, matrix, size):
    """
    Görüntüyü ve maskeyi şablona taşır. Yüz büyük oranda küçüldüğünde önce
    INTER_AREA ile küçültülür (örtüşme/aliasing önlenir).
    """
    scale = math.sqrt(abs(np.linalg.det(matrix[:, :2])))
    if scale < 1:
        h, w = image.shape[:2]
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, new_size, interpolation=cv2.INTER_AREA)
        matrix = matrix @ np.diag([w / new_size[0], h / new_size[1], 1.0])

    warped = cv2.warpAffine(image, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_mask = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, warped_mask.astype(np.float32) / 255


# --------------------------------------------------------------------------
# Hedef bölge, renk ve ışık
# --------------------------------------------------------------------------

def ellipse_alpha(shape, face, feather):
    region = np.zeros(shape[:2], np.uint8)
    center = tuple(int(round(v)) for v in face["center"])
    axes = (int(round(face["a"])), int(round(face["b"])))
    cv2.ellipse(region, center, axes, seats.tilt_degrees(face), 0, 360, 1, -1)
    return np.clip(cv2.distanceTransform(region, cv2.DIST_L2, 5) / max(feather, 1.0), 0, 1)


def skin_tone(lab, weight):
    """Ağırlıklı bölgenin orta ten rengi: parlaklığın çeyrekler arası aralığındaki LAB medyanı."""
    samples = lab[weight > SKIN_INNER_ALPHA]
    if len(samples) == 0:
        samples = lab[weight > 0]
    low, high = np.percentile(samples[:, 0], SKIN_LIGHTNESS_RANGE)
    return np.median(samples[(samples[:, 0] >= low) & (samples[:, 0] <= high)], axis=0)


def feather_inward(mask, width):
    """
    İkili maskeyi içe doğru yumuşatır (smoothstep). Görüntü kenarı da sınır
    sayılır; kesik çene/yanak düz bir çizgi bırakmaz.
    """
    bordered = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(bordered, cv2.DIST_L2, 5)[1:-1, 1:-1]
    alpha = np.clip(distance / max(width, 1.0), 0, 1)
    return alpha * alpha * (3 - 2 * alpha)


def pad_source(source, landmarks, oval):
    """
    Kaynağı kenarlarından ayna yansımasıyla genişletir. Görüntü kenarı artık
    maske sınırı olmaz; kesik alın/yanak, yansıyan ten dokusuyla devam eder.
    """
    pad = int(round(SOURCE_PAD * np.ptp(oval[:, 0])))
    padded = cv2.copyMakeBorder(source, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    return padded, landmarks + pad


def source_face_mask(source, landmarks, oval):
    """
    Kaynak yüz maskesi (0–1). Oval biraz dışa genişletilir ki alın, yanak ve
    çene geçişleri yüzün kendi pikselleriyle yapılsın. Alında oval ayrıca
    yukarı uzatılır; üst sınırı şablonun saç çizgisi belirler.
    KEEP_SOURCE_HAIR False ise kaş hattının üstünde yalnızca ten renkli
    pikseller tutulur (alına düşen saç taşınmaz).
    """
    chin = landmarks[faces.KEYPOINT_INDICES["chin"]]
    up = landmarks[faces.KEYPOINT_INDICES["forehead"]] - chin
    face_height = np.linalg.norm(up)
    up /= face_height
    brow_level = ((landmarks[faces.EYEBROW_TOP_INDICES] - chin) @ up).mean() + BROW_MARGIN * face_height

    center = oval.mean(axis=0)
    expanded = center + SOURCE_MASK_EXPAND * (oval - center)
    above_brow = ((expanded - chin) @ up) > brow_level
    expanded[above_brow] += FOREHEAD_EXTEND * face_height * up
    hard = np.zeros(source.shape[:2], np.uint8)
    cv2.fillPoly(hard, [np.round(expanded).astype(np.int32)], 1)

    if KEEP_SOURCE_HAIR:
        keep = np.ones_like(hard)
    else:
        lab = to_lab(source)
        tone = skin_tone(lab, hard.astype(np.float32))
        skin_like = (lab[..., 0] > tone[0] - HAIR_DARKNESS).astype(np.uint8)
        ys, xs = np.mgrid[0:source.shape[0], 0:source.shape[1]]
        height = (xs - chin[0]) * up[0] + (ys - chin[1]) * up[1]
        keep = np.where(height > brow_level, skin_like, 1)

    mask = cv2.morphologyEx(hard * keep, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Kaş hattının altına bağlı bileşen; alındaki kopuk ten adacıkları atılır
    _, labels = cv2.connectedComponents(mask)
    nose = np.round(landmarks[faces.KEYPOINT_INDICES["nose"]]).astype(int)
    if labels[nose[1], nose[0]] > 0:
        mask = (labels == labels[nose[1], nose[0]]).astype(np.uint8)
    return feather_inward(mask, SOURCE_FEATHER * np.ptp(oval[:, 0])).astype(np.float32)


def target_skin_region(template_lab, face):
    """
    Şablondaki boş yüz bölgesi (0–1). Elips sınıra kadar örtmek için biraz
    genişletilir; elipse sarkan koyu saç pikselleri ve rengi boş yüzden
    farklı olan kulaklar dışarıda bırakılır.
    """
    expanded = dict(face, a=face["a"] * TARGET_EXPAND, b=face["b"] * TARGET_EXPAND)
    region = ellipse_alpha(template_lab.shape, expanded, TARGET_EDGE_FEATHER * 2 * face["a"])
    tone = skin_tone(template_lab, ellipse_alpha(template_lab.shape, face, 0.3 * face["a"]))
    lightness = template_lab[..., 0]
    not_hair = np.clip((lightness - (tone[0] - HAIR_DARKNESS - HAIR_RAMP)) / HAIR_RAMP, 0, 1)
    chroma = np.linalg.norm(template_lab[..., 1:] - tone[1:], axis=-1)
    low, high = FACE_CHROMA_RAMP
    face_colored = np.clip((high - chroma) / (high - low), 0, 1)
    return region * not_hair * face_colored, tone


def template_skin_weight(template_lab, face, tone):
    """
    Şablonun bu öğrenciye ait görünen teni (0–1): boş yüz, kulaklar, boyun.
    Yüz çevresinde ten rengine yakın ve yüze bağlı pikseller; saç, giysi ve
    masa renk/parlaklıkla dışarıda kalır.
    """
    cx, cy = face["center"]
    width, height = 2 * face["a"], 2 * face["b"]
    x0 = int(max(cx - SKIN_SEARCH_WIDTH * width, 0))
    x1 = int(min(cx + SKIN_SEARCH_WIDTH * width, template_lab.shape[1]))
    y0 = int(max(cy - face["b"], 0))
    y1 = int(min(cy + face["b"] + SKIN_SEARCH_DEPTH * height, template_lab.shape[0]))

    lightness = template_lab[..., 0]
    chroma = np.linalg.norm(template_lab[..., 1:] - tone[1:], axis=-1)
    similar = ((chroma < SKIN_CHROMA_TOL) & (lightness > tone[0] - SKIN_DARK_TOL)
               & (lightness < tone[0] + SKIN_BRIGHT_TOL))
    search = np.zeros(similar.shape, bool)
    search[y0:y1, x0:x1] = True

    face_area = ellipse_alpha(template_lab.shape, face, 1.0) > 0
    candidate = ((similar & search) | face_area).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, labels = cv2.connectedComponents(candidate)
    center = (int(round(cy)), int(round(cx)))
    connected = (labels == labels[center]).astype(np.float32)
    return cv2.GaussianBlur(connected, (0, 0), 1.5)


def smooth_within(values, weight, sigma):
    """Ağırlıklı (normalize) Gauss bulanıklığı: yalnızca bölge içindeki pikseller katkı verir."""
    numerator = cv2.GaussianBlur(values * weight, (0, 0), sigma)
    denominator = cv2.GaussianBlur(weight, (0, 0), sigma)
    return numerator / np.maximum(denominator, 1e-6)


def harmonize_lighting(face_lab, face_weight, template_lab, template_weight, sigma):
    """
    Kaynak yüzün düşük frekanslı aydınlatma desenini şablondaki yüzün
    deseniyle değiştirir. Ortalama parlaklık ve renk (a, b) korunur:
    ten rengi ve yüz ayrıntıları değişmez, yalnızca ışığın yönü uyarlanır.
    """
    face_l, template_l = face_lab[..., 0], template_lab[..., 0]
    face_light = smooth_within(face_l, face_weight, sigma)
    template_light = smooth_within(template_l, template_weight, sigma)
    face_mean = np.average(face_l, weights=face_weight + 1e-9)
    template_mean = np.average(template_l, weights=template_weight + 1e-9)

    adjusted = face_lab.copy()
    adjusted[..., 0] = face_l + LIGHTING_STRENGTH * ((template_light - template_mean) - (face_light - face_mean))
    return np.clip(adjusted, 0, 255)


def shift_tone(lab, from_tone, to_tone):
    """Bütün yüzün tonunu kaydırır: parlaklık oransal, a-b toplamsal (ayrıntılar korunur)."""
    shifted = lab.copy()
    shifted[..., 0] = lab[..., 0] * (to_tone[0] / from_tone[0])
    shifted[..., 1:] = lab[..., 1:] + (to_tone[1:] - from_tone[1:])
    return np.clip(shifted, 0, 255)


def recolor_region(template_lab, weight, from_tone, to_tone):
    """Bölgeyi yeni ten rengine taşır: parlaklık oransal (gölgeler korunur), a-b kaydırılır."""
    recolored = template_lab.copy()
    recolored[..., 0] = template_lab[..., 0] * (to_tone[0] / from_tone[0])
    recolored[..., 1:] = template_lab[..., 1:] - from_tone[1:] + to_tone[1:]
    w = weight[..., None]
    return np.clip(recolored * w + template_lab * (1 - w), 0, 255)


def to_bgr(lab):
    return cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2BGR)


def to_lab(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)


# --------------------------------------------------------------------------
# Karıştırma
# --------------------------------------------------------------------------

def blend_alpha(canvas, face, alpha):
    a = alpha[..., None]
    return (face * a + canvas * (1 - a)).round().astype(np.uint8)


def blend_seamless(canvas, face, alpha):
    """Poisson karıştırma (ikili maske), kenarlarda yumuşak alfa ile birleştirilir."""
    binary = (alpha > 0.5).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(binary)
    cloned = cv2.seamlessClone(face, canvas, binary, (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
    return blend_alpha(canvas, cloned, alpha)


# --------------------------------------------------------------------------
# Yerleştirme
# --------------------------------------------------------------------------

def place_face(template, seat, source, landmarks, oval_indices, align="landmarks"):
    """Kaynak yüzü bir koltuğa yerleştirir; ara aşamaları da döndürür."""
    height, width = template.shape[:2]
    source, landmarks = pad_source(source, landmarks, landmarks[oval_indices])
    oval = landmarks[oval_indices]
    src_face = seats.head_from_ellipse(cv2.fitEllipse(oval.astype(np.float32)))
    dst_face = target_face(seat)
    if align == "ellipse":
        matrix, stretch = ellipse_similarity(src_face, dst_face), 1.0
    else:
        matrix, stretch = landmark_similarity(landmarks, oval, seat, dst_face)

    source_mask = source_face_mask(source, landmarks, oval)
    warped, warped_mask = warp_to_template(source, (source_mask * 255).round().astype(np.uint8),
                                           matrix, (width, height))

    template_lab = to_lab(template)
    target_region, template_tone = target_skin_region(template_lab, dst_face)
    alpha = warped_mask * target_region

    # Ten uyumu: yüz şablon tonuna doğru TONE_MEET kadar kayar; şablonun
    # görünen teni (boş yüz kalıntısı, kulak, boyun) aynı ortak tona boyanır.
    warped_lab = to_lab(warped)
    source_tone = skin_tone(warped_lab, alpha)
    shared_tone = source_tone + TONE_MEET * (template_tone - source_tone)
    face_lab = shift_tone(warped_lab, source_tone, shared_tone)

    sigma = LIGHTING_SIGMA * 2 * dst_face["a"]
    face_lab = harmonize_lighting(face_lab, (warped_mask > 0.5).astype(np.float32),
                                  template_lab, (target_region > 0.5).astype(np.float32), sigma)
    aligned = to_bgr(face_lab)

    # Boyama yalnızca ten bölgesinde karıştırılır; LAB↔BGR dönüşümünün
    # yuvarlama farkı görüntünün geri kalanına (diğer öğrencilere) taşınmaz.
    skin_weight = template_skin_weight(template_lab, dst_face, template_tone)
    recolored = to_bgr(recolor_region(template_lab, np.ones_like(skin_weight), template_tone, shared_tone))
    canvas = blend_alpha(template, recolored, skin_weight)
    keypoints = {name: apply_transform(matrix, p) for name, p in source_alignment_points(landmarks).items()}

    return {
        "matrix": matrix,
        "width_stretch": stretch,
        "source": source,          # ayna yansımasıyla genişletilmiş kaynak
        "landmarks": landmarks,    # genişletilmiş kaynağın koordinatlarında
        "source_face": src_face,
        "target_face": dst_face,
        "aligned": aligned,
        "source_mask": source_mask,
        "alpha": alpha,
        "skin_weight": skin_weight,
        "alpha_result": blend_alpha(canvas, aligned, alpha),
        "seamless_result": blend_seamless(canvas, aligned, alpha),
        "keypoints": keypoints,
        "face_bbox": list(cv2.boundingRect((alpha > 0.5).astype(np.uint8))),
        "source_tone": source_tone,
        "template_tone": template_tone,
        "shared_tone": shared_tone,
    }


# --------------------------------------------------------------------------
# Kontrol görselleri
# --------------------------------------------------------------------------

def crop_box(seat, shape):
    x, y, w, h = seat["face_bbox"]
    margin = CROP_MARGIN * max(w, h)
    x0, y0 = int(max(x - margin, 0)), int(max(y - margin, 0))
    x1, y1 = int(min(x + w + margin, shape[1])), int(min(y + h + margin, shape[0]))
    return x0, y0, x1, y1


def enlarge(image, factor=3):
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def label(image, text):
    image = image.copy()
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return image


def draw_points(image, points, color, radius):
    for x, y in points:
        cv2.circle(image, (int(round(x)), int(round(y))), radius, color, -1)


def source_view(source, landmarks, oval_indices, source_mask):
    """Sarı: MediaPipe yüz ovali, camgöbeği: kullanılan maskenin sınırı, mor: hizalama noktaları."""
    view = source.copy()
    scale = max(1, round(source.shape[1] / 300))
    draw_points(view, landmarks, (0, 255, 0), 1)
    oval = landmarks[oval_indices]
    cv2.polylines(view, [np.round(oval).astype(np.int32)], True, (0, 255, 255), scale)
    contours, _ = cv2.findContours((source_mask > 0.01).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, (255, 255, 0), scale)
    draw_points(view, source_alignment_points(landmarks).values(), (255, 0, 255), 3 * scale)
    return view


def target_view(template, seat, placed, box, factor=3):
    """Hedef elips (yeşil), tahmini hedef noktalar (kırmızı), hizalanmış kaynak noktaları (camgöbeği)."""
    x0, y0, x1, y1 = box
    view = enlarge(template[y0:y1, x0:x1], factor)
    to_view = lambda p: ((np.asarray(p) - (x0, y0)) * factor)
    face = placed["target_face"]
    center = tuple(int(round(v)) for v in to_view(face["center"]))
    axes = (int(round(face["a"] * factor)), int(round(face["b"] * factor)))
    cv2.ellipse(view, center, axes, seats.tilt_degrees(face), 0, 360, (0, 255, 0), 2)
    draw_points(view, [to_view(p) for p in seat["keypoints"].values()], (0, 0, 255), 5)
    draw_points(view, [to_view(p) for p in placed["keypoints"].values()], (255, 255, 0), 4)
    return view


def save_outputs(out_dir, template, seat, source, landmarks, oval_indices, placed, identity, source_path):
    out_dir.mkdir(parents=True, exist_ok=True)
    box = crop_box(seat, template.shape)
    x0, y0, x1, y1 = box

    cv2.imwrite(str(out_dir / "01_source_landmarks.png"),
                source_view(placed["source"], placed["landmarks"], oval_indices, placed["source_mask"]))
    cv2.imwrite(str(out_dir / "01b_source_mask.png"), (placed["source_mask"] * 255).round().astype(np.uint8))
    cv2.imwrite(str(out_dir / "02_target_landmarks.png"), target_view(template, seat, placed, box))
    aligned_rgba = np.dstack([placed["aligned"], (placed["alpha"] * 255).round().astype(np.uint8)])
    cv2.imwrite(str(out_dir / "03_aligned_face.png"), aligned_rgba[y0:y1, x0:x1])
    cv2.imwrite(str(out_dir / "04_mask.png"), (placed["alpha"][y0:y1, x0:x1] * 255).round().astype(np.uint8))
    cv2.imwrite(str(out_dir / "04b_skin_recolor_weight.png"),
                (placed["skin_weight"][y0:y1, x0:x1] * 255).round().astype(np.uint8))
    cv2.imwrite(str(out_dir / "05_composite_alpha.png"), placed["alpha_result"])
    cv2.imwrite(str(out_dir / "06_composite_seamless.png"), placed["seamless_result"])

    checker = np.where(((np.indices((y1 - y0, x1 - x0)).sum(axis=0) // 8) % 2)[..., None] == 0, 200, 150)
    a = placed["alpha"][y0:y1, x0:x1, None]
    aligned_on_checker = (placed["aligned"][y0:y1, x0:x1] * a + checker * (1 - a)).astype(np.uint8)
    panels = [
        label(enlarge(template[y0:y1, x0:x1]), "sablon"),
        label(enlarge(aligned_on_checker), "hizali yuz"),
        label(enlarge(placed["alpha_result"][y0:y1, x0:x1]), "alfa"),
        label(enlarge(placed["seamless_result"][y0:y1, x0:x1]), "seamlessClone"),
    ]
    cv2.imwrite(str(out_dir / "07_comparison.png"), np.hstack(panels))

    matrix = placed["matrix"]
    info = {
        "seat_id": seat["seat_id"],
        "source_image": source_path.relative_to(ROOT).as_posix(),
        "identity": identity,
        "usable_for_evaluation": bool(identity and identity["purpose"] == "composite"),
        "transform": {
            "matrix": np.round(matrix, 5).tolist(),
            "scale": round(math.sqrt(abs(np.linalg.det(matrix[:, :2]))), 4),
            "rotation_deg": round(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])), 2),
            "width_stretch": round(placed["width_stretch"], 4),
            "source_aspect": round(placed["source_face"]["b"] / placed["source_face"]["a"], 3),
            "target_aspect": round(placed["target_face"]["b"] / placed["target_face"]["a"], 3),
        },
        "skin_tone_lab": {
            "source": np.round(placed["source_tone"], 1).tolist(),
            "template": np.round(placed["template_tone"], 1).tolist(),
            "shared": np.round(placed["shared_tone"], 1).tolist(),
        },
        "face_bbox": placed["face_bbox"],
        "placed_keypoints": {name: seats.rounded(p) for name, p in placed["keypoints"].items()},
    }
    (out_dir / "placement.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def place_and_report(landmarker, template_path, template, seat_id, source_path, align, oval_indices):
    """Tek koltuk: yerleştirir, ara aşamaları kaydeder, özet yazar."""
    seat = load_target(template_path, seat_id)
    source = cv2.imread(str(source_path))
    if source is None:
        raise SystemExit(f"Kaynak yüz okunamadı: {source_path}")
    landmarks, rotation = faces.detect_landmarks(landmarker, source)
    if landmarks is None:
        raise SystemExit(f"Kaynak fotoğrafta yüz bulunamadı: {source_path}")

    placed = place_face(template, seat, source, landmarks, oval_indices, align)
    identity = lookup_identity(source_path)
    out_dir = OUTPUT_DIR / f"{seat_id}_{source_path.stem}"
    info = save_outputs(out_dir, template, seat, source, landmarks, oval_indices, placed, identity, source_path)

    keypoints = {name: landmarks[i] for name, i in faces.KEYPOINT_INDICES.items()}
    pose = faces.head_pose(rotation, keypoints)
    info["pose"] = pose
    t = info["transform"]
    print(f"{source_path.name} → {seat_id}")
    print(f"  kaynak pozu: yaw {pose['yaw_deg']}°, pitch {pose['pitch_deg']}°, roll {pose['roll_deg']}°")
    print(f"  ölçek {t['scale']}, dönme {t['rotation_deg']}°, genişlik düzeltmesi ×{t['width_stretch']}, "
          f"en-boy oranı kaynak {t['source_aspect']} / hedef {t['target_aspect']}")
    tones = info["skin_tone_lab"]
    print(f"  ten rengi (LAB) kaynak {tones['source']}, şablon {tones['template']}, ortak {tones['shared']}")
    print(f"  yüz kutusu [x, y, w, h] = {info['face_bbox']}")
    if identity is None:
        print("  UYARI: kaynak fotoğraf split dosyalarında yok.")
    elif not info["usable_for_evaluation"]:
        print(f"  UYARI: kaynak fotoğraf '{identity['purpose']}' amacıyla ayrılmış; bu kompozit "
              "değerlendirmede kullanılmamalı (veri sızıntısı).")
    print(f"  çıktılar: {out_dir}")
    return placed, info


def resolve_source(value):
    """
    Yerleşimdeki değer: öğrenci numarası (ör. "07") → kompozit setindeki en
    önden fotoğrafı; dosya yolu (ör. data/selected_faces/sub07_0001.jpg) → o fotoğraf.
    """
    if value.isdigit():
        return select_source(value)
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        raise SystemExit(f"Kaynak fotoğraf bulunamadı: {path}")
    return path.resolve()


def compose_class(landmarker, template_path, template, name, align, oval_indices, assignment=SEAT_ASSIGNMENT):
    """
    Koltuklara verilen yerleşime (koltuk → öğrenci numarası veya fotoğraf yolu)
    göre yerleştirir; yerleşimde olmayan koltuklar boş kalır. Öğrenci numarası
    verilirse o öğrencinin kompozit setindeki en önden fotoğrafı kullanılır.
    Sınıf görüntüsü ve kimlik anotasyonu birlikte yazılır.
    """
    canvas = template
    people = []
    for seat_id, value in assignment.items():
        source_path = resolve_source(value)
        placed, info = place_and_report(landmarker, template_path, canvas, seat_id, source_path, align, oval_indices)
        canvas = placed["alpha_result"]
        identity = info["identity"] or {}
        people.append({
            "student_id": identity.get("student_id", value if value.isdigit() else None),
            "seat_id": seat_id,
            "is_registered": identity.get("is_registered") == "1",
            "source_image": identity.get("image_path", info["source_image"]),
            "source_split": identity.get("split"),
            "source_purpose": identity.get("purpose"),
            "usable_for_evaluation": info["usable_for_evaluation"],
            "face_bbox": info["face_bbox"],
            "keypoints": info["placed_keypoints"],
            "pose": info["pose"],
            "occlusion": None,
        })

    COMPOSITE_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    image_path = COMPOSITE_DIR / f"{name}.png"
    cv2.imwrite(str(image_path), canvas)
    targets = json.loads(template_path.with_name(f"{template_path.stem}_faces.json").read_text(encoding="utf-8"))
    empty_seats = [s["seat_id"] for s in targets["seats"] if s["seat_id"] not in assignment]
    annotation = {
        "image": image_path.relative_to(ROOT).as_posix(),
        "template": template_path.name,
        "image_size": {"width": template.shape[1], "height": template.shape[0]},
        "alignment": align,
        "blend": "alpha",
        "conventions": {
            "face_bbox": "[x, y, genişlik, yükseklik], yerleştirme maskesinin (alfa > 0.5) sınır kutusu",
            "keypoints": "yerleştirilmiş yüzün göz/burun/ağız/çene noktaları, şablon pikselleri",
            "empty_seats": "yüz yerleştirilmemiş koltuklar; şablonun boş yüzü görünür, kimse yok sayılır",
        },
        "people": people,
        "empty_seats": empty_seats,
    }
    annotation_path = ANNOTATION_DIR / f"{name}.json"
    annotation_path.write_text(json.dumps(annotation, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSınıf görüntüsü: {image_path}")
    print(f"Anotasyon:       {annotation_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--seat", default="seat_02")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="Kaynak yüz fotoğrafı")
    source.add_argument("--student", help="Öğrencinin kompozit setindeki en önden fotoğrafını kullan, ör. 07")
    source.add_argument("--all-seats", action="store_true", help="Bütün koltukları SEAT_ASSIGNMENT'a göre doldur")
    source.add_argument("--assign", action="append", metavar="KOLTUK=ÖĞRENCİ|FOTOĞRAF",
                        help="Yalnızca verilen koltukları doldur, ör. --assign seat_01=07 veya "
                             "--assign seat_02=data/selected_faces/sub07_0001.jpg (tekrarlanabilir)")
    parser.add_argument("--name", default="class_001", help="--all-seats / --assign için çıktı adı")
    parser.add_argument("--align", choices=["landmarks", "ellipse"], default="landmarks")
    args = parser.parse_args()

    template_path = args.template.resolve()
    template = cv2.imread(str(template_path))
    if template is None:
        raise SystemExit(f"Şablon okunamadı: {template_path}")
    oval_indices = faces.face_oval_indices()

    with faces.create_landmarker() as landmarker:
        if args.all_seats:
            compose_class(landmarker, template_path, template, args.name, args.align, oval_indices)
            return
        if args.assign:
            assignment = dict(item.split("=", 1) for item in args.assign)
            compose_class(landmarker, template_path, template, args.name, args.align, oval_indices, assignment)
            return
        if args.student:
            source_path = select_source(args.student)
        elif args.source:
            source_path = args.source.resolve()
        else:
            raise SystemExit("--source, --student veya --all-seats verin.")
        place_and_report(landmarker, template_path, template, args.seat, source_path, args.align, oval_indices)


if __name__ == "__main__":
    main()
