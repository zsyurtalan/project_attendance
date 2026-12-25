"""
Faz 2 — Sınıf şablonundaki kafaların yerleştirme koordinatlarını belirler.

Şablondaki kafalar düz, tek renkli (bej) ovaller olduğundan varsayılan modda
otomatik bulunur: renk maskesi kafaların kaba yerini verir, her kafa GrabCut
ile yeniden segmente edilir (gölgeli taraf dahil) ve kenarlarına aykırı
noktalara dayanıklı bir elips uydurulur. Otomatik tespit
başarısız olursa --manual ile Matplotlib üzerinde her kafa için 4 nokta
(tepe, çene, sol kenar, sağ kenar) tıklanarak tanımlanabilir.

Her iki modda da koltuk numaraları otomatik verilir: kafalar y koordinatına
göre sıralara (ön → arka), sıra içinde x koordinatına göre (soldan sağa)
ayrılır.

Kullanım:
    python scripts/define_seats.py
    python scripts/define_seats.py --manual
    python scripts/define_seats.py --template templates/classroom_02.png --rows 3,3,3,1

Çıktılar:
    templates/<şablon>_seats.json
    outputs/debug/<şablon>_seats_overlay.png
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Bu script yüzsüz manken şablonu içindir; yüzleri boş ama saçlı şablonlarda
# define_face_targets.py kullanılır.
DEFAULT_TEMPLATE = ROOT / "templates" / "archive" / "classroom_01_mannequin.png"
DEBUG_DIR = ROOT / "outputs" / "debug"

ROW_NAMES = ["front", "middle", "back"]

# Yüzsüz kafaların rengi (OpenCV LAB, 0–255 ölçeği) ve toleransları
HEAD_LAB = np.array([191, 140, 148], np.float32)
HEAD_CHROMA_TOLERANCE = 6.0  # a-b düzleminde uzaklık
HEAD_MIN_LIGHTNESS = 140     # gölgeli kafa kenarları dahil, eller/masa hariç

MIN_HEAD_RADIUS = 15         # px, kafanın yarı genişliği için alt sınır
MAX_RUN_RATIO = 1.5          # merkezden geçen yatay şerit / kafa genişliği (masa şeritlerini eler)
WIDE_ROW_RATIO = 1.15        # kafa genişliğini aşan satırlar (arkadan geçen masa çizgisi) atlanır
CHIN_WIDTH_RATIO = 0.75      # genişlik bu orana düşünce çene/boyun başlamış sayılır
OUTLIER_MIN_RESIDUAL = 0.03  # elips sınırından bu orandan az sapan noktalar asla atılmaz
MIN_ELLIPSE_FILL = 0.85      # kaba elipsin renk maskesiyle doluluk oranı
GRABCUT_ROI_SCALE = 1.8      # GrabCut penceresinin yarı boyu / kafa yarı yüksekliği
HEAD_ASPECT_RANGE = (1.05, 1.8)  # kafa yüksekliği / genişliği

# Kafa içindeki yüz noktaları, kafa yüksekliği/genişliği oranı olarak.
# v: tepeden (0) çeneye (1) dikey konum, u: merkezden yatay uzaklık / kafa genişliği.
# Antropometrik ortalamalar; Faz 4'te görsel sonuca göre ayarlanabilir.
FACE_PROPORTIONS = {
    "eye_v": 0.50,
    "eye_u": 0.21,     # göz bebekleri arası ≈ 0.42 × kafa genişliği
    "nose_v": 0.68,
    "mouth_v": 0.78,
    "chin_v": 1.00,
}


# --------------------------------------------------------------------------
# Kafa geometrisi: merkez, yarı eksenler (a: yatay, b: dikey) ve "aşağı" yönü
# --------------------------------------------------------------------------

def make_head(center, half_width, half_height, down):
    down = np.asarray(down, np.float64)
    down /= np.linalg.norm(down)
    if down[1] < 0:
        down = -down
    return {
        "center": np.asarray(center, np.float64),
        "a": float(half_width),
        "b": float(half_height),
        "down": down,
    }


def head_point(head, u, v):
    """Kafa koordinatından (u: sağa, v: aşağı; ikisi de [-1, 1]) görüntü koordinatına."""
    down = head["down"]
    right = np.array([down[1], -down[0]])
    return head["center"] + u * head["a"] * right + v * head["b"] * down


def tilt_degrees(head):
    """
    Kafa ekseninin dikeyle açısı. Pozitif: kafanın tepesi görüntüde sağa yatık
    (saat yönünde dönüş). cv2.ellipse ve cv2.fitEllipse açılarıyla aynı yöndedir.
    """
    dx, dy = head["down"]
    return math.degrees(math.atan2(-dx, dy))


# --------------------------------------------------------------------------
# Otomatik tespit
# --------------------------------------------------------------------------

def head_color_mask(image, reference=HEAD_LAB, tolerance=HEAD_CHROMA_TOLERANCE, min_lightness=HEAD_MIN_LIGHTNESS):
    """Kafa/yüz rengine yakın pikseller. Varsayılanlar manken şablonu içindir."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma_dist = np.linalg.norm(lab[..., 1:] - np.asarray(reference, np.float32)[1:], axis=-1)
    mask = ((chroma_dist < tolerance) & (lab[..., 0] > min_lightness)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return mask


def run_bounds(row, x):
    """Maskenin bir satırında x noktasını içeren şeridin (sol, sağ) sınırları."""
    if not row[x]:
        return None
    left = x
    while left > 0 and row[left - 1]:
        left -= 1
    right = x
    while right < len(row) - 1 and row[right + 1]:
        right += 1
    return left, right


def head_edge_points(blob, seed, radius):
    """
    Merkezden yukarı ve aşağı satır satır ilerleyerek kafanın sol/sağ kenar
    noktalarını toplar. Kafanın arkasından geçen masa çizgileri gibi aşırı
    geniş satırlar atlanır; aşağıda genişlik daralınca (çene/boyun) durulur.
    Çenenin altı kullanılmaz; elipsin simetrisinden çıkarılır.
    """
    sx, sy = int(seed[0]), int(seed[1])
    max_width = 2 * radius
    points = []

    for step in (-1, 1):  # önce yukarı, sonra aşağı
        x, y = sx, sy if step < 0 else sy + 1
        while 0 <= y < blob.shape[0]:
            bounds = run_bounds(blob[y], x)
            if bounds is None:
                break
            left, right = bounds
            width = right - left + 1
            if width > WIDE_ROW_RATIO * max_width:
                y += step
                continue
            if step > 0 and width < CHIN_WIDTH_RATIO * max_width:
                break
            max_width = max(max_width, width)
            points += [(left - 0.5, y), (right + 0.5, y)]
            x = (left + right) // 2
            y += step
    return np.array(points, np.float32)


def ellipse_fill(mask, head):
    region = np.zeros_like(mask)
    center = tuple(int(round(v)) for v in head["center"])
    axes = (int(round(head["a"])), int(round(head["b"])))
    cv2.ellipse(region, center, axes, tilt_degrees(head), 0, 360, 255, -1)
    return float((mask[region > 0] > 0).mean())


def ellipse_residual(points, ellipse):
    """Her noktanın elips sınırına normalize radyal uzaklığı (0 = tam sınırda)."""
    (cx, cy), (w, h), angle = ellipse
    theta = math.radians(angle)
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    u = dx * math.cos(theta) + dy * math.sin(theta)
    v = -dx * math.sin(theta) + dy * math.cos(theta)
    return np.abs(np.sqrt((u / (w / 2)) ** 2 + (v / (h / 2)) ** 2) - 1)


def fit_ellipse_robust(points, iterations=3):
    """
    Elips uydurup sınırdan belirgin biçimde sapan noktaları (kafanın arkasından
    geçen masa kenarı gibi çıkıntılar) atarak yeniden uydurur.
    """
    inliers = points
    for _ in range(iterations):
        residual = ellipse_residual(points, cv2.fitEllipse(inliers))
        inliers = points[residual <= max(OUTLIER_MIN_RESIDUAL, 3 * np.median(residual))]
    return cv2.fitEllipse(inliers)


def fit_head(blob, seed, radius):
    """Kafanın kenar noktalarına elips uydurur."""
    return head_from_ellipse(fit_ellipse_robust(head_edge_points(blob, seed, radius)))


def head_from_ellipse(ellipse):
    """cv2.fitEllipse sonucunu kafa geometrisine çevirir (uzun eksen dikey kabul edilir)."""
    (cx, cy), (w, h), angle = ellipse
    theta = math.radians(angle)
    axis_w = np.array([math.cos(theta), math.sin(theta)])   # w ekseninin yönü
    axis_h = np.array([-math.sin(theta), math.cos(theta)])  # h ekseninin yönü
    if h >= w:
        return make_head((cx, cy), w / 2, h / 2, axis_h)
    return make_head((cx, cy), h / 2, w / 2, axis_w)


def refine_head(image, rough):
    """
    Işık soldan geldiği için kafaların sağ tarafı gölgede kalır ve sabit renk
    eşiği bu kısmı kaçırır. Kaba elips etrafında GrabCut ile kafanın kendi
    renk dağılımı öğrenilerek yeniden segmente edilir ve elips tekrar uydurulur.
    """
    return fit_head(*grabcut_region(image, rough))


def grabcut_region(image, rough):
    """Kaba elips etrafında GrabCut ile bölge; (blob, merkez tohumu, iç yarıçap) döndürür."""
    cx, cy = (int(round(v)) for v in rough["center"])
    reach = int(GRABCUT_ROI_SCALE * rough["b"])
    x0, y0 = max(cx - reach, 0), max(cy - reach, 0)
    x1, y1 = min(cx + reach, image.shape[1]), min(cy + reach, image.shape[0])

    labels = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
    for scale, label in [(1.5, cv2.GC_PR_BGD), (1.05, cv2.GC_PR_FGD), (0.6, cv2.GC_FGD)]:
        axes = (int(rough["a"] * scale), int(rough["b"] * scale))
        cv2.ellipse(labels, (cx - x0, cy - y0), axes, tilt_degrees(rough), 0, 360, int(label), -1)
    bgd_model, fgd_model = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(image[y0:y1, x0:x1], labels, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)

    foreground = np.zeros(image.shape[:2], np.uint8)
    foreground[y0:y1, x0:x1] = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    _, components = cv2.connectedComponents(foreground)
    blob = (components == components[cy, cx]).astype(np.uint8)

    distance = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    sy, sx = np.unravel_index(np.argmax(distance), distance.shape)
    return blob, (sx, sy), float(distance.max())


def detect_heads(image):
    mask = head_color_mask(image)
    count, labels, _, _ = cv2.connectedComponentsWithStats(mask)

    heads = []
    for i in range(1, count):
        blob = (labels == i).astype(np.uint8)
        distance = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
        radius = float(distance.max())
        if radius < MIN_HEAD_RADIUS:
            continue
        sy, sx = np.unravel_index(np.argmax(distance), distance.shape)
        left, right = run_bounds(blob[sy], sx)
        if right - left + 1 > MAX_RUN_RATIO * 2 * radius:
            continue  # uzun ve basık: masa/dizüstü yüzeyi
        head = fit_head(blob, (sx, sy), radius)
        aspect = head["b"] / head["a"]
        if not HEAD_ASPECT_RANGE[0] <= aspect <= HEAD_ASPECT_RANGE[1]:
            continue
        if ellipse_fill(mask, head) < MIN_ELLIPSE_FILL:
            continue  # parçalı yüzey (dizüstü, kâğıt)
        heads.append(refine_head(image, head))
    return heads, mask


# --------------------------------------------------------------------------
# Elle tanımlama (Matplotlib)
# --------------------------------------------------------------------------

def head_from_clicks(top, chin, left, right):
    top, chin, left, right = (np.asarray(p, np.float64) for p in (top, chin, left, right))
    return make_head(
        center=(top + chin) / 2,
        half_width=np.linalg.norm(right - left) / 2,
        half_height=np.linalg.norm(chin - top) / 2,
        down=chin - top,
    )


def manual_heads(image, count):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_axis_off()

    heads = []
    for i in range(count):
        ax.set_title(
            f"Kafa {i + 1}/{count}: tepe → çene → sol kenar → sağ kenar "
            "(sıra fark etmez; sağ tık son noktayı siler)"
        )
        fig.canvas.draw()
        clicks = plt.ginput(4, timeout=0)
        if len(clicks) < 4:
            plt.close(fig)
            raise SystemExit("İşaretleme yarıda bırakıldı, dosya yazılmadı.")
        head = head_from_clicks(*clicks)
        heads.append(head)
        ax.add_patch(Ellipse(head["center"], 2 * head["a"], 2 * head["b"],
                             angle=tilt_degrees(head), fill=False, color="lime", lw=2))
    plt.close(fig)
    return heads


# --------------------------------------------------------------------------
# Koltuk ataması ve JSON
# --------------------------------------------------------------------------

def assign_seats(heads, row_sizes):
    """Kafaları ön sıradan (y büyük) arkaya, sıra içinde soldan sağa numaralar."""
    if len(heads) != sum(row_sizes):
        raise SystemExit(
            f"{sum(row_sizes)} kafa bekleniyordu, {len(heads)} bulundu. "
            "--rows değerini kontrol edin ya da --manual kullanın."
        )

    by_depth = sorted(heads, key=lambda h: -h["center"][1])
    seats, start = [], 0
    for row_index, size in enumerate(row_sizes):
        row = sorted(by_depth[start:start + size], key=lambda h: h["center"][0])
        row_name = ROW_NAMES[row_index] if len(row_sizes) == 3 else f"row_{row_index + 1}"
        for head in row:
            seats.append((f"seat_{len(seats) + 1:02d}", row_name, row_index, head))
        start += size
    return seats


def rounded(point):
    return [round(float(point[0]), 1), round(float(point[1]), 1)]


def seat_record(seat_id, row_name, row_index, head):
    p = FACE_PROPORTIONS
    to_v = lambda frac: 2 * frac - 1  # tepeden-çeneye oranı [-1, 1] aralığına
    landmarks = {
        "head_top": head_point(head, 0, -1),
        "left_eye": head_point(head, -2 * p["eye_u"], to_v(p["eye_v"])),
        "right_eye": head_point(head, 2 * p["eye_u"], to_v(p["eye_v"])),
        "nose": head_point(head, 0, to_v(p["nose_v"])),
        "mouth": head_point(head, 0, to_v(p["mouth_v"])),
        "chin": head_point(head, 0, to_v(p["chin_v"])),
    }
    eye_center = (landmarks["left_eye"] + landmarks["right_eye"]) / 2

    # Döndürülmüş elipsin eksene hizalı sınır kutusu
    cx, cy = head["center"]
    dx, dy = head["down"]
    half_w = math.hypot(head["a"] * dy, head["b"] * dx)
    half_h = math.hypot(head["a"] * dx, head["b"] * dy)

    return {
        "seat_id": seat_id,
        "row": row_name,
        "row_index": row_index,
        "head_center": rounded(head["center"]),
        "head_width": round(2 * head["a"], 1),
        "head_height": round(2 * head["b"], 1),
        "tilt_deg": round(tilt_degrees(head), 2),
        "head_bbox": [round(cx - half_w, 1), round(cy - half_h, 1),
                      round(2 * half_w, 1), round(2 * half_h, 1)],
        "eye_level_y": round(float(eye_center[1]), 1),
        "chin_y": round(float(landmarks["chin"][1]), 1),
        "landmarks": {name: rounded(pt) for name, pt in landmarks.items()},
    }


def draw_overlay(image, records):
    overlay = image.copy()
    for seat in records:
        center = tuple(int(round(v)) for v in seat["head_center"])
        axes = (int(round(seat["head_width"] / 2)), int(round(seat["head_height"] / 2)))
        cv2.ellipse(overlay, center, axes, seat["tilt_deg"], 0, 360, (0, 255, 0), 2)

        lm = {k: tuple(int(round(v)) for v in pt) for k, pt in seat["landmarks"].items()}
        cv2.line(overlay, lm["left_eye"], lm["right_eye"], (255, 128, 0), 1)
        for name, color in [("left_eye", (255, 128, 0)), ("right_eye", (255, 128, 0)),
                            ("nose", (0, 200, 255)), ("mouth", (0, 0, 255)), ("chin", (255, 0, 255))]:
            cv2.circle(overlay, lm[name], 3, color, -1)

        x, y, w, h = (int(round(v)) for v in seat["head_bbox"])
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), 1)
        cv2.putText(overlay, seat["seat_id"], (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(overlay, seat["seat_id"], (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--rows", default="3,3,2", help="Önden arkaya her sıradaki kafa sayısı")
    parser.add_argument("--manual", action="store_true", help="Kafaları Matplotlib ile elle işaretle")
    args = parser.parse_args()

    template = args.template.resolve()
    image = cv2.imread(str(template))
    if image is None:
        raise SystemExit(f"Şablon okunamadı: {template}")
    row_sizes = [int(n) for n in args.rows.split(",")]

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    if args.manual:
        heads = manual_heads(image, sum(row_sizes))
        method = "manual_matplotlib"
    else:
        heads, mask = detect_heads(image)
        cv2.imwrite(str(DEBUG_DIR / f"{template.stem}_head_mask.png"), mask)
        method = "auto_color_segmentation"

    records = [seat_record(*seat) for seat in assign_seats(heads, row_sizes)]

    height, width = image.shape[:2]
    data = {
        "template": template.name,
        "image_size": {"width": width, "height": height},
        "method": method,
        "conventions": {
            "units": "piksel, orijinal şablon çözünürlüğü",
            "left_right": "görüntüye bakan kişiye göre (left_eye = görüntünün solundaki göz)",
            "tilt_deg": "kafa ekseninin dikeyle açısı; pozitif = tepe görüntüde sağa yatık",
            "head_bbox": "[x, y, genişlik, yükseklik], kafa elipsini çevreleyen kutu",
            "landmarks": "yüzsüz kafada tahmini hedef noktalar (face_proportions ile hesaplandı)",
        },
        "face_proportions": FACE_PROPORTIONS,
        "seats": records,
    }

    json_path = template.with_name(f"{template.stem}_seats.json")
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    overlay_path = DEBUG_DIR / f"{template.stem}_seats_overlay.png"
    cv2.imwrite(str(overlay_path), draw_overlay(image, records))

    print(f"{'Koltuk':<8} {'Sıra':<7} {'Merkez':>16} {'G×Y':>11} {'Eğim':>7} {'Göz y':>7} {'Çene y':>7}")
    for s in records:
        print(f"{s['seat_id']:<8} {s['row']:<7} {str(s['head_center']):>16} "
              f"{s['head_width']:>5.0f}×{s['head_height']:<5.0f} {s['tilt_deg']:>6.1f}° "
              f"{s['eye_level_y']:>7.0f} {s['chin_y']:>7.0f}")
    print(f"\nJSON:    {json_path}")
    print(f"Kontrol: {overlay_path}")


if __name__ == "__main__":
    main()
