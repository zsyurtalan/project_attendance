"""
ICFD kompozit sınıf görüntülerindeki gerçek yüz boyutları; Kol A (640) ve Kol B (yeniden boyutlandırma yok)
ağ girdisindeki karşılıkları ve WIDER FACE'teki ~450 px büyük yüz sınırıyla ilişkisi.

    python scripts/icfd_face_size_analysis.py

Yeni bir tespit deneyi değildir; model çalıştırılmaz. Kompozitler, anotasyonlar ve şablonlar yalnızca okunur.

Ground truth: outputs/annotations/<sınıf>.json içindeki face_bbox. generate_composites.py tarafından,
yerleştirilen yüz maskesinin (alfa > 0.5) sınır kutusu olarak yazılmıştır (cv2.boundingRect; [x, y, w, h],
w ve h piksel sayısı). SCRFD tahmini değildir. Çapraz kontrol: şablonun hedef yüz geometrisi
(templates/<şablon>_faces.json, face_bbox).

Ağ girdisindeki boyutlar teorik katsayıyla değil, ön işleme kodunun kendisiyle ölçülür: her yüz için yalnızca
o yüzün kutusu beyaz olan bir maske görüntüsü fm.SCRFD.detect (Kol A) ve SCRFDNative.detect (Kol B)
içinden geçirilir; ONNX oturumunun yerine ağa giren tensörü kaydeden bir sahte oturum konur. Tensördeki
maske bölgesi (değer ≥ 0.5) ölçülür.

Çıktılar: outputs/icfd/composite_face_size_analysis/
"""

import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import face_models as fm
from widerface_experiment import SCRFDNative

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_DIR = ROOT / "outputs" / "annotations"
TEMPLATE_DIR = ROOT / "templates"
WIDER_EFFECTIVE = ROOT / "outputs" / "widerface" / "exp1_resolution" / "comparison" / "effective_size_recall.csv"
OUT = ROOT / "outputs" / "icfd" / "composite_face_size_analysis"

LARGE = 450                               # WIDER denetimindeki sınır: max(w, h) ≥ 450, ağ girdisinde
ABOVE = (400, 450, 500, 600)              # ≥ eşik
BELOW = (100, 200, 300, 400, 450)         # < eşik
CONDITIONS = ("orijinal", "A_640", "B_native")
CONDITION_TEXT = {"orijinal": "Orijinal kompozit", "A_640": "Kol A — girdi 640 (yoklama ayarı)",
                  "B_native": "Kol B — yeniden boyutlandırma yok"}
COLORS = {"orijinal": "#1baf7a", "A_640": "#2a78d6", "B_native": "#eb6834"}   # Deney 1 grafikleriyle aynı kol renkleri
SCALE = 640 / 1672


# --------------------------------------------------------------------------
# Ön işlemenin gerçek davranışı: ağa giren tensörü yakalayan sahte oturum
# --------------------------------------------------------------------------

class CaptureSession:
    """detect() içindeki session.run çağrısını karşılar: girdi tensörünü saklar, sıfır skorlu çıktılar döndürür
    (skor eşiğin altında kaldığı için detect() boş liste döndürür)."""

    def __init__(self):
        self.blob = None

    def run(self, output_names, feed):
        self.blob = next(iter(feed.values())).copy()
        H, W = self.blob.shape[2:]
        outs = []
        for width in (1, 4, 10):                       # skorlar, kutular, yüz noktaları; her biri stride 8/16/32
            for stride in fm.SCRFD.STRIDES:
                outs.append(np.zeros(((H // stride) * (W // stride) * fm.SCRFD.ANCHORS_PER_CELL, width), np.float32))
        return outs


def make_arms():
    ort.set_default_logger_severity(3)
    arm_a = fm.SCRFD(input_size=640)                    # run_attendance.py varsayılanı (--det-size 640)
    arm_b = SCRFDNative()                               # Deney 1 Kol B uygulaması
    for det in (arm_a, arm_b):
        det.session = CaptureSession()
    return {"A_640": arm_a, "B_native": arm_b}


def network_fraction(det, image):
    """Görüntüyü detect() ön işlemesinden geçirir; ağ girdisini 0–1 aralığında (piksel/255) döndürür."""
    det.detect(image)
    blob = det.session.blob
    return (blob[0, 0] * 128.0 + 127.5) / 255.0        # blobFromImage: (p − 127.5) / 128; kanallar eşit


def bbox_of(frac, threshold=0.5):
    ys, xs = np.where(frac >= threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def geometry(arms, shape):
    """Her kol için: ağ girdisi boyutu, içeriğin kapladığı bölge (dolgu nerede), eksen başına gerçek ölçek."""
    h, w = shape
    white = np.full((h, w, 3), 255, np.uint8)
    geo = {"orijinal": {"canvas_w": w, "canvas_h": h, "content": (0, 0, w, h), "sx": 1.0, "sy": 1.0,
                        "code_scale": 1.0, "pad_right": 0, "pad_bottom": 0}}
    for name, det in arms.items():
        frac = network_fraction(det, white)
        H, W = frac.shape
        cx, cy, cw, ch = bbox_of(frac)
        geo[name] = {"canvas_w": W, "canvas_h": H, "content": (cx, cy, cw, ch), "sx": cw / w, "sy": ch / h,
                     "code_scale": 640 / max(h, w) if name == "A_640" else 1.0,
                     "pad_right": W - (cx + cw), "pad_bottom": H - (cy + ch)}
    return geo


# --------------------------------------------------------------------------
# Veri
# --------------------------------------------------------------------------

def load_faces():
    """Yerleştirilen yüzler (GT) ve boş koltukların şablon yüzleri (yüz değil; ayrı tutulur)."""
    records, images = [], {}
    for path in sorted(ANNOTATION_DIR.glob("*.json")):
        ann = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem
        image_path = ROOT / ann["image"]
        template = json.loads((TEMPLATE_DIR / f"{Path(ann['template']).stem}_faces.json").read_text(encoding="utf-8"))
        target = {s["seat_id"]: s for s in template["seats"]}
        img = cv2.imread(str(image_path))
        if img is None:
            raise SystemExit(f"Görüntü okunamadı: {image_path}")
        if (img.shape[1], img.shape[0]) != (ann["image_size"]["width"], ann["image_size"]["height"]):
            raise SystemExit(f"{name}: görüntü boyutu anotasyonla uyuşmuyor")
        images[name] = {"path": image_path, "shape": img.shape[:2], "template": ann["template"],
                        "people": len(ann["people"]), "empty_seats": len(ann["empty_seats"])}
        for p in ann["people"]:
            t = target[p["seat_id"]]
            records.append({"image": name, "face_id": p["seat_id"], "kind": "yerlestirilen_yuz",
                            "student_id": p["student_id"], "row": t["row"], "bbox": [int(v) for v in p["face_bbox"]],
                            "template_bbox": t["face_bbox"], "pose": p.get("pose") or {}})
        for seat_id in ann["empty_seats"]:
            t = target[seat_id]
            x, y, w, h = t["face_bbox"]
            records.append({"image": name, "face_id": seat_id, "kind": "bos_koltuk_sablon_yuzu",
                            "student_id": None, "row": t["row"],
                            "bbox": [round(x), round(y), round(w), round(h)], "template_bbox": t["face_bbox"], "pose": {}})
    return records, images


def wider_reference():
    """WIDER val Hard: ağdaki yüz boyutu aralığına göre recall @0.5 (Deney 1, %100 koşulları)."""
    table = {"A_640_s100": [], "B_native_s100": []}
    with open(WIDER_EFFECTIVE, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] in table:
                table[r["condition"]].append((float(r["eff_lo"]), float(r["eff_hi"]) if r["eff_hi"] else math.inf,
                                              float(r["recall_op"]), int(r["faces"])))
    return table


def lookup(table, size):
    for lo, hi, recall, n in table:
        if lo <= size < hi:
            return recall, f"{lo:g}–{hi:g}" if hi < math.inf else f"≥{lo:g}", n
    return None, None, None


# --------------------------------------------------------------------------
# Ölçüm
# --------------------------------------------------------------------------

def measure(records, images, arms):
    geo_by_image = {name: geometry(arms, info["shape"]) for name, info in images.items()}
    checks = {"max_dev_position_px": 0.0, "max_dev_size_px": 0.0, "B_equals_original": True}
    wider = wider_reference()
    rows = []
    for r in records:
        h_img, w_img = images[r["image"]]["shape"]
        x, y, w, h = r["bbox"]
        mask = np.zeros((h_img, w_img, 3), np.uint8)
        mask[y:y + h, x:x + w] = 255
        geo = geo_by_image[r["image"]]
        row = {"image": r["image"], "face_id": r["face_id"], "kind": r["kind"], "student_id": r["student_id"],
               "row": r["row"]}
        tx, ty, tw, th = r["template_bbox"]
        row["template_w"], row["template_h"] = round(tw, 1), round(th, 1)
        row["template_max_side"] = round(max(tw, th), 1)
        for cond in CONDITIONS:
            g = geo[cond]
            if cond == "orijinal":
                bx, by, bw, bh = x, y, w, h
            else:
                frac = network_fraction(arms[cond], mask)
                bx, by, bw, bh = bbox_of(frac)
                # Teorik dönüşümle karşılaştırma (içerik sol üstte; dolgu sağ/alt)
                checks["max_dev_position_px"] = max(checks["max_dev_position_px"],
                                                    abs(bx - x * g["sx"]), abs(by - y * g["sy"]))
                checks["max_dev_size_px"] = max(checks["max_dev_size_px"], abs(bw - w * g["sx"]), abs(bh - h * g["sy"]))
                if cond == "B_native" and (bx, by, bw, bh) != (x, y, w, h):
                    checks["B_equals_original"] = False
            p = f"{cond}_"
            row.update({p + "x": bx, p + "y": by, p + "w": bw, p + "h": bh, p + "area": bw * bh,
                        p + "max_side": max(bw, bh),
                        p + "area_ratio": bw * bh / (w_img * h_img) if cond == "orijinal"
                        else bw * bh / (g["canvas_w"] * g["canvas_h"]),
                        p + "sx": round(g["sx"], 6), p + "sy": round(g["sy"], 6),
                        p + "canvas": f"{g['canvas_w']}x{g['canvas_h']}"})
        for cond, ref in (("A_640", "A_640_s100"), ("B_native", "B_native_s100")):
            recall, bin_text, n = lookup(wider[ref], row[f"{cond}_max_side"])
            row[f"{cond}_wider_bin"] = bin_text
            row[f"{cond}_wider_recall_op"] = round(recall, 4) if recall is not None else None
            row[f"{cond}_wider_bin_faces"] = n
        row["mask_vs_template_ratio"] = round(max(w, h) / max(tw, th), 3)
        row.update({"yaw_deg": r["pose"].get("yaw_deg"), "pitch_deg": r["pose"].get("pitch_deg"),
                    "roll_deg": r["pose"].get("roll_deg")})
        rows.append(row)
    return rows, geo_by_image, checks


def summarize(rows, images):
    faces = [r for r in rows if r["kind"] == "yerlestirilen_yuz"]
    summary = []
    for scope in list(images) + ["HEPSİ"]:
        sel = faces if scope == "HEPSİ" else [r for r in faces if r["image"] == scope]
        if not sel:
            continue
        for cond in CONDITIONS:
            s = np.array([r[f"{cond}_max_side"] for r in sel], float)
            imin, imax = int(s.argmin()), int(s.argmax())
            summary.append({
                "image": scope, "condition": cond, "faces": len(sel),
                "empty_seat_template_faces": sum(r["kind"] != "yerlestirilen_yuz" for r in rows
                                                 if scope == "HEPSİ" or r["image"] == scope),
                "min_max_side": s.min(), "min_face": f"{sel[imin]['image']}/{sel[imin]['face_id']}",
                "max_max_side": s.max(), "max_face": f"{sel[imax]['image']}/{sel[imax]['face_id']}",
                "mean_max_side": round(s.mean(), 2), "median_max_side": float(np.median(s)),
                "mean_w": round(np.mean([r[f"{cond}_w"] for r in sel]), 2),
                "mean_h": round(np.mean([r[f"{cond}_h"] for r in sel]), 2),
                "median_area": float(np.median([r[f"{cond}_area"] for r in sel])),
                **{f"n_ge_{t}": int((s >= t).sum()) for t in ABOVE},
                **{f"pct_lt_{t}": round(100 * float((s < t).mean()), 1) for t in BELOW},
            })
    return summary


# --------------------------------------------------------------------------
# Çıktılar
# --------------------------------------------------------------------------

def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_tables(rows, summary):
    base = ["image", "face_id", "kind", "student_id", "row"]
    write_csv(OUT / "face_measurements.csv", rows)
    for cond, name in (("orijinal", "faces_original.csv"), ("A_640", "faces_armA_640.csv"),
                       ("B_native", "faces_armB_native.csv")):
        cols = [c for c in rows[0] if c.startswith(cond + "_")]
        write_csv(OUT / name, rows, base + cols)
    write_csv(OUT / "summary.csv", summary)


def plots(rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from widerface_eval import GRID, TEXT, TEXT_2, style_axes

    faces = [r for r in rows if r["kind"] == "yerlestirilen_yuz"]
    bins = np.arange(0, 660, 10)

    def threshold_line(ax, label=True):
        ax.axvline(LARGE, color=TEXT, linewidth=1.2, linestyle="--")
        if label:
            ax.text(LARGE + 6, ax.get_ylim()[1] * 0.92, "450 px\n(WIDER: ağ girdisinde\nbüyük yüz sınırı)",
                    fontsize=8, color=TEXT, va="top")

    # 1) Orijinal dağılım + 450 eşiği
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    s = [r["orijinal_max_side"] for r in faces]
    ax = axes[0]
    ax.hist(s, bins=bins, color=COLORS["orijinal"], edgecolor="white", linewidth=1)
    ax.set_xlim(0, 650)
    ax.set_ylim(0, max(np.histogram(s, bins=bins)[0]) + 1.5)
    threshold_line(ax)
    ax.set_xlabel("Yüz boyutu: max(genişlik, yükseklik), orijinal piksel", color=TEXT)
    ax.set_ylabel("Yüz sayısı", color=TEXT)
    ax.set_title(f"Orijinal kompozitler: {len(s)} yerleştirilmiş yüz (0–650 px ölçeği)", color=TEXT, fontsize=10)
    style_axes(ax)
    ax = axes[1]
    order = sorted(faces, key=lambda r: (r["image"], r["orijinal_max_side"]))
    names = sorted({r["image"] for r in faces})
    for i, name in enumerate(names):
        sel = [r for r in order if r["image"] == name]
        ax.scatter([r["orijinal_max_side"] for r in sel], [i] * len(sel), s=46, color=COLORS["orijinal"],
                   edgecolor="white", linewidth=1, zorder=3)
        for r in sel:
            if r is sel[0] or r is sel[-1]:
                ax.annotate(f"{r['face_id'].replace('seat_', 's')} {r['orijinal_max_side']}",
                            (r["orijinal_max_side"], i), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=7.5, color=TEXT_2)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlim(40, 150)
    ax.set_xlabel("Yüz boyutu (px, orijinal) — yakınlaştırılmış", color=TEXT)
    ax.set_title("Görüntü başına yüzler (en küçük ve en büyük etiketli)", color=TEXT, fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "face_size_distribution.png", dpi=130)
    plt.close(fig)

    # 2) Kol A ↔ Kol B: aynı yüzlerin ağ girdisindeki boyutu
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for cond in ("A_640", "B_native"):
        ax.hist([r[f"{cond}_max_side"] for r in faces], bins=bins, color=COLORS[cond], alpha=0.85,
                edgecolor="white", linewidth=1, label=CONDITION_TEXT[cond])
    ax.set_xlim(0, 650)
    ax.set_ylim(0, 8)
    threshold_line(ax)
    ax.set_xlabel("Ağ girdisindeki yüz boyutu: max(genişlik, yükseklik), px", color=TEXT)
    ax.set_ylabel("Yüz sayısı", color=TEXT)
    ax.set_title("Aynı 17 yüz, iki ağ girdisi ayarında", color=TEXT, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    style_axes(ax)
    ax = axes[1]
    for r in faces:
        ax.plot([r["A_640_max_side"], r["B_native_max_side"]], [r["orijinal_max_side"]] * 2,
                color=GRID, linewidth=1, zorder=1)
    for cond in ("A_640", "B_native"):
        ax.scatter([r[f"{cond}_max_side"] for r in faces], [r["orijinal_max_side"] for r in faces], s=40,
                   color=COLORS[cond], edgecolor="white", linewidth=1, zorder=3, label=CONDITION_TEXT[cond])
    ax.set_xscale("log")
    ax.set_xticks([16, 24, 32, 48, 64, 96, 128, 256, 450], ["16", "24", "32", "48", "64", "96", "128", "256", "450"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.axvline(LARGE, color=TEXT, linewidth=1.2, linestyle="--")
    ax.set_xlim(14, 520)
    ax.set_xlabel("Ağ girdisindeki yüz boyutu (px, log)", color=TEXT)
    ax.set_ylabel("Orijinal yüz boyutu (px)", color=TEXT)
    ax.set_title("Yüz başına eşleştirilmiş: A (sol) ↔ B (sağ)", color=TEXT, fontsize=10)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "condition_comparison.png", dpi=130)
    plt.close(fig)

    # 3) min / medyan / ortalama / maks, görüntü × koşul
    fig, ax = plt.subplots(figsize=(10, 4.6))
    scopes = [s_ for s_ in dict.fromkeys(r["image"] for r in summary)]
    y = 0
    ticks, labels = [], []
    for scope in scopes:
        for cond in CONDITIONS:
            r = next(x for x in summary if x["image"] == scope and x["condition"] == cond)
            ax.plot([r["min_max_side"], r["max_max_side"]], [y, y], color=COLORS[cond], linewidth=3,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r["median_max_side"]], [y], marker="|", s=160, color=TEXT, zorder=3, linewidth=2)
            ax.scatter([r["mean_max_side"]], [y], marker="o", s=26, facecolor="white", edgecolor=TEXT, zorder=4)
            ax.text(r["max_max_side"] + 4, y, f"{r['min_max_side']:.0f}–{r['max_max_side']:.0f} "
                    f"(medyan {r['median_max_side']:.0f}, ort. {r['mean_max_side']:.0f})",
                    va="center", fontsize=7.5, color=TEXT_2)
            ticks.append(y)
            labels.append(f"{scope} · {cond}")
            y -= 1
        y -= 0.6
    ax.axvline(LARGE, color=TEXT, linewidth=1.2, linestyle="--")
    ax.text(LARGE - 6, 0.3, "450 px", fontsize=8, color=TEXT, ha="right")
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_xlim(0, 480)
    ax.set_xlabel("Yüz boyutu: max(genişlik, yükseklik), px (koşulun kendi koordinatında)", color=TEXT)
    ax.set_title("Çizgi: en küçük–en büyük · dikey çizgi: medyan · halka: ortalama", color=TEXT, fontsize=10)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "size_statistics.png", dpi=130)
    plt.close(fig)


def draw_examples(rows, images, arms, geo_by_image):
    out = OUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    gt_bgr, empty_bgr, text_bgr = (122, 175, 27), (160, 160, 160), (30, 30, 30)
    faces = [r for r in rows if r["kind"] == "yerlestirilen_yuz"]
    for name, info in images.items():
        img = cv2.imread(str(info["path"]))
        for r in [x for x in rows if x["image"] == name]:
            x, y, w, h = r["orijinal_x"], r["orijinal_y"], r["orijinal_w"], r["orijinal_h"]
            placed = r["kind"] == "yerlestirilen_yuz"
            color = gt_bgr if placed else empty_bgr
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), color, 2)
            label = (f"{r['face_id'].replace('seat_', 's')} {w}x{h} (A:{r['A_640_max_side']} B:{r['B_native_max_side']})"
                     if placed else f"{r['face_id'].replace('seat_', 's')} bos koltuk")
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), (255, 255, 255), -1)
            cv2.putText(img, label, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_bgr, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{name}_gt.png"), img)
        # Kol A'nın gerçek ağ girdisi (640×640, dolgu dahil) ve dönüştürülmüş kutular
        det = arms["A_640"]
        det.detect(cv2.imread(str(info["path"])))
        blob = det.session.blob[0]
        canvas = np.clip(blob.transpose(1, 2, 0)[:, :, ::-1] * 128 + 127.5, 0, 255).astype(np.uint8)  # RGB→BGR
        canvas = cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for r in [x for x in rows if x["image"] == name and x["kind"] == "yerlestirilen_yuz"]:
            x, y, w, h = (2 * r[f"A_640_{k}"] for k in "xywh")
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), gt_bgr, 2)
            cv2.putText(canvas, f"{r['A_640_max_side']}", (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        g = geo_by_image[name]["A_640"]
        cv2.putText(canvas, f"Kol A ag girdisi 640x640 (2x buyutuldu) - icerik {g['content'][2]}x{g['content'][3]}, "
                    f"alt dolgu {g['pad_bottom']} px", (10, 2 * 640 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{name}_armA_640_input.png"), canvas)
    # En küçük ve en büyük yüz: orijinal ve Kol A ağ girdisindeki görünümü yan yana
    for tag, r in (("en_kucuk", min(faces, key=lambda r: r["orijinal_max_side"])),
                   ("en_buyuk", max(faces, key=lambda r: r["orijinal_max_side"]))):
        info = images[r["image"]]
        img = cv2.imread(str(info["path"]))
        x, y, w, h = r["orijinal_x"], r["orijinal_y"], r["orijinal_w"], r["orijinal_h"]
        m = int(0.4 * max(w, h))
        x0, y0 = max(x - m, 0), max(y - m, 0)
        x1, y1 = min(x + w + m, img.shape[1]), min(y + h + m, img.shape[0])
        crop = img[y0:y1, x0:x1].copy()
        cv2.rectangle(crop, (x - x0, y - y0), (x - x0 + w - 1, y - y0 + h - 1), gt_bgr, 1)
        zoom = 4
        orig_view = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        # Aynı bölgenin Kol A ağ girdisindeki hâli (gerçek ön işleme çıktısı), aynı ekran boyutuna büyütülmüş
        det = arms["A_640"]
        det.detect(img)
        a = np.clip(det.session.blob[0].transpose(1, 2, 0)[:, :, ::-1] * 128 + 127.5, 0, 255).astype(np.uint8)
        g = geo_by_image[r["image"]]["A_640"]
        ax0, ay0 = int(round(x0 * g["sx"])), int(round(y0 * g["sy"]))
        ax1, ay1 = int(round(x1 * g["sx"])), int(round(y1 * g["sy"]))
        a_crop = a[ay0:ay1, ax0:ax1]
        a_view = cv2.resize(a_crop, (orig_view.shape[1], orig_view.shape[0]), interpolation=cv2.INTER_NEAREST)
        bx, by = (r["A_640_x"] - ax0) * orig_view.shape[1] / a_crop.shape[1], (r["A_640_y"] - ay0) * orig_view.shape[0] / a_crop.shape[0]
        bw, bh = r["A_640_w"] * orig_view.shape[1] / a_crop.shape[1], r["A_640_h"] * orig_view.shape[0] / a_crop.shape[0]
        cv2.rectangle(a_view, (int(bx), int(by)), (int(bx + bw), int(by + bh)), gt_bgr, 2)
        panels = []
        for view, text in ((orig_view, f"Orijinal / Kol B: {w}x{h} px (4x buyutuldu)"),
                           (a_view, f"Kol A ag girdisi: {r['A_640_w']}x{r['A_640_h']} px")):
            v = cv2.copyMakeBorder(view, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(v, text, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_bgr, 1, cv2.LINE_AA)
            panels.append(v)
        sep = np.full((panels[0].shape[0], 10, 3), 255, np.uint8)
        title = f"{tag}_{r['image']}_{r['face_id']}.png"
        cv2.imwrite(str(out / title), np.hstack([panels[0], sep, panels[1]]))


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def fmt(v, d=1):
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def report(rows, summary, images, geo_by_image, checks):
    faces = [r for r in rows if r["kind"] == "yerlestirilen_yuz"]
    empty = [r for r in rows if r["kind"] != "yerlestirilen_yuz"]
    allrow = {c: next(s for s in summary if s["image"] == "HEPSİ" and s["condition"] == c) for c in CONDITIONS}
    g0 = next(iter(geo_by_image.values()))
    shrink = [r["A_640_max_side"] / r["orijinal_max_side"] for r in faces]
    L = []
    w = L.append
    w("# ICFD kompozit görüntülerinde yüz boyutu analizi")
    w("")
    w("`python scripts/icfd_face_size_analysis.py` ile üretildi. Yeni bir tespit deneyi değildir: model çalıştırılmadı, "
      "kompozitler, anotasyonlar ve şablonlar yalnızca okundu.")
    w("")
    w("## 1. Veri ve ground truth")
    w("")
    w("| Kompozit | Görüntü | Şablon | Yerleştirilmiş yüz | Boş koltuk |")
    w("|---|---|---|---|---|")
    for name, info in images.items():
        h, wd = info["shape"]
        w(f"| {name} | {wd}×{h} PNG | {info['template']} | {info['people']} | {info['empty_seats']} |")
    w("")
    w(f"Toplam **{len(faces)} yerleştirilmiş yüz** (3 kompozit). class_001 ve class_003 aynı 8 koltuğu farklı "
      "öğrencilerle doldurur; class_002'de yalnızca 1 yüz yerleştirilmiş, 7 koltuk boştur.")
    w("")
    w("**Ground truth kaynağı.** `outputs/annotations/<sınıf>.json` içindeki `face_bbox`. Bu değeri `generate_composites.py` "
      "(`place_face`) kompozit oluşturulurken yazar: yerleştirilen yüz maskesinin (alfa > 0.5) sınır kutusu, "
      "`cv2.boundingRect` ile, `[x, y, genişlik, yükseklik]`, kompozit görüntünün piksel koordinatlarında. "
      "**SCRFD tahmini değildir**; yüzün görüntüye gerçekten yerleştirildiği bölgedir.")
    w("")
    ratio = [r["mask_vs_template_ratio"] for r in faces]
    w("**Tanım farkı ve çapraz kontrol.** Bu kutu yerleştirme maskesinin kutusudur: alından (şablonun saç çizgisine kadar) "
      "çeneye ve yanaktan yanağa kadar uzanır; WIDER FACE'teki elle çizilmiş kutularla aynı tanım değildir, ancak "
      "yakındır. Bağımsız ikinci kaynak olarak şablonun hedef yüz geometrisi (`templates/classroom_01_faces.json`, "
      "`face_bbox`) ile karşılaştırıldı: maske kutusunun uzun kenarı / şablon hedef yüzün uzun kenarı = "
      f"{min(ratio):.2f}–{max(ratio):.2f} (medyan {float(np.median(ratio)):.2f}). İki kaynak arasındaki fark, sonuçları "
      "değiştirecek büyüklükte değildir (450 px sınırı en büyük yüzün 3 katından fazladır).")
    w("")
    w(f"**Boş koltuklar.** class_002'deki {len(empty)} boş koltukta şablonun özelliksiz (göz/burun/ağız yok) boş yüzleri "
      "görünür. Bunlar yüz değildir, anotasyonda da \"kimse yok\" sayılır. İstatistiklere katılmadı; boyutları "
      "(şablon geometrisinden) `face_measurements.csv`'de `kind = bos_koltuk_sablon_yuzu` olarak ayrıca verilir: "
      f"{min(r['orijinal_max_side'] for r in empty)}–{max(r['orijinal_max_side'] for r in empty)} px.")
    w("")
    w("**Boyut tanımı.** WIDER denetimindeki (`widerface_audit_native.py`) tanımın aynısı: yüz boyutu = "
      "`max(genişlik, yükseklik)`; büyük yüz ölçütü `≥ 450` px ve **ağ girdisindeki** boyuta uygulanır. "
      "Orijinal boyut yalnızca Kol B'de ağ boyutuna eşittir.")
    w("")
    w("## 2. Koordinat sistemleri ve ölçekler")
    w("")
    gA, gB = g0["A_640"], g0["B_native"]
    h_img, w_img = next(iter(images.values()))["shape"]
    w("Ağ girdisindeki boyutlar teorik katsayıyla değil, ön işleme kodunun kendisiyle ölçüldü: her yüz için yalnızca o "
      "yüzün kutusu beyaz olan bir maske görüntüsü `fm.SCRFD.detect` (Kol A) ve `SCRFDNative.detect` (Kol B) içinden "
      "geçirildi; ONNX oturumu, ağa giren tensörü kaydeden bir sahte oturumla değiştirildi. Tensördeki maske bölgesi "
      "(değer ≥ 0.5) ölçüldü. Yeniden boyutlandırma (`cv2.resize`, INTER_LINEAR), dolgu ve `blobFromImage` gerçek "
      "koddan geçer.")
    w("")
    w("| Koşul | Koordinat sistemi | Ağ girdisi | İçerik bölgesi | Eksen başına ölçek (sx, sy) | Dolgu |")
    w("|---|---|---|---|---|---|")
    w(f"| Orijinal | kompozit PNG pikseli, sol üst (0,0) | – | {w_img}×{h_img} | 1, 1 | – |")
    w(f"| Kol A (`fm.SCRFD`, 640) | 640×640 ağ girdisi pikseli | {gA['canvas_w']}×{gA['canvas_h']} | "
      f"{gA['content'][2]}×{gA['content'][3]} (sol üst) | {gA['sx']:.6f}, {gA['sy']:.6f} | sağ {gA['pad_right']}, "
      f"alt {gA['pad_bottom']} px siyah |")
    w(f"| Kol B (`SCRFDNative`) | ağ girdisi = orijinal piksel | {gB['canvas_w']}×{gB['canvas_h']} | "
      f"{gB['content'][2]}×{gB['content'][3]} (sol üst) | {gB['sx']:.0f}, {gB['sy']:.0f} | sağ {gB['pad_right']}, "
      f"alt {gB['pad_bottom']} px siyah (32'nin katı) |")
    w("")
    w(f"- Kol A: kod tek bir katsayı kullanır, `scale = 640 / max(h, w) = 640 / {w_img} = {gA['code_scale']:.6f}`; "
      f"yeni boyut `round({w_img}·s) × round({h_img}·s)` = {gA['content'][2]}×{gA['content'][3]}. Yuvarlama yüzünden "
      f"içeriğin gerçek dikey ölçeği {gA['sy']:.6f}'dır (fark %{100 * abs(gA['sy'] / gA['code_scale'] - 1):.2f}; "
      f"görüntünün alt kenarında {h_img * abs(gA['sy'] - gA['code_scale']):.2f} px). Tespitleri geri çevirirken kod "
      f"{gA['code_scale']:.6f} kullanır; bu fark ihmal edilebilir.")
    w("- Dolgu iki kolda da yalnızca sağ ve alt kenardadır; içerik sol üstte başlar. Bu yüzden dolgu yüz koordinatlarını "
      "kaydırmaz ve boyutlarını değiştirmez.")
    w(f"- **Doğrulama.** Ölçülen ağ girdisi kutuları ile `x·sx, y·sy, w·sx, h·sy` arasındaki en büyük fark: konumda "
      f"{checks['max_dev_position_px']:.2f} px, boyutta {checks['max_dev_size_px']:.2f} px (kenar piksellerinin ara "
      f"değerlemesi; 1 px'in altında). Kol B'de bütün kutular orijinalle **birebir aynı**: "
      f"{'evet' if checks['B_equals_original'] else 'HAYIR'}.")
    w("")
    w("## 3. Sonuçlar: görüntü başına özet")
    w("")
    w("Yüz boyutu = max(genişlik, yükseklik), koşulun kendi koordinatında (px). Yalnızca yerleştirilmiş yüzler.")
    w("")
    w("| Görüntü | Koşul | Yüz | En küçük | En büyük | Ortalama | Medyan | Ort. genişlik × yükseklik |")
    w("|---|---|---|---|---|---|---|---|")
    for s in summary:
        w(f"| {s['image']} | {s['condition']} | {s['faces']} | {s['min_max_side']:.0f} ({s['min_face'].split('/')[1]}) | "
          f"{s['max_max_side']:.0f} ({s['max_face'].split('/')[1]}) | {s['mean_max_side']:.1f} | "
          f"{s['median_max_side']:.1f} | {s['mean_w']:.1f} × {s['mean_h']:.1f} |")
    w("")
    w("![Orijinal dağılım](face_size_distribution.png)")
    w("")
    w("![Kol A ↔ Kol B](condition_comparison.png)")
    w("")
    w("![Özet istatistikler](size_statistics.png)")
    w("")
    w("## 4. 450 px sınırı ve diğer eşikler (17 yüz)")
    w("")
    w("| Koşul | ≥ 400 | ≥ 450 | ≥ 500 | ≥ 600 | < 100 | < 200 | < 300 | < 400 | < 450 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for c in CONDITIONS:
        s = allrow[c]
        w(f"| {CONDITION_TEXT[c]} | {s['n_ge_400']} | {s['n_ge_450']} | {s['n_ge_500']} | {s['n_ge_600']} | "
          f"%{s['pct_lt_100']:.0f} | %{s['pct_lt_200']:.0f} | %{s['pct_lt_300']:.0f} | %{s['pct_lt_400']:.0f} | "
          f"%{s['pct_lt_450']:.0f} |")
    w("")
    biggest = allrow["orijinal"]["max_max_side"]
    w(f"- Orijinal kompozitlerde 450 px'ten büyük yüz **yok**; en büyük yüz {biggest:.0f} px "
      f"({allrow['orijinal']['max_face']}); 450 px sınırına oranı %{biggest / LARGE * 100:.0f}.")
    w(f"- Kol A'da yok; en büyük yüz ağda {allrow['A_640']['max_max_side']:.0f} px.")
    w(f"- Kol B'de yok; en büyük yüz ağda {allrow['B_native']['max_max_side']:.0f} px (orijinalle aynı).")
    w(f"- Boş koltukların şablon yüzleri de ({min(r['orijinal_max_side'] for r in empty)}–"
      f"{max(r['orijinal_max_side'] for r in empty)} px) sınırın çok altında.")
    w("")
    w("## 5. Yüz başına ölçümler ve WIDER bağlamı")
    w("")
    w("Son iki sütun: WIDER val Hard'da (Deney 1, %100 koşulları) aynı ağ boyutu aralığındaki yüzlerin recall'u "
      "(skor ≥ 0.5). **Yalnızca bağlamdır, bu görüntüler için tahmin değildir** (bkz. bölüm 7).")
    w("")
    w("| Görüntü | Yüz | Sıra | Orijinal w×h | Kol A w×h (max) | Kol B w×h (max) | WIDER recall, A aralığı | WIDER recall, B aralığı |")
    w("|---|---|---|---|---|---|---|---|")
    for r in faces:
        w(f"| {r['image']} | {r['face_id']} | {r['row']} | {r['orijinal_w']}×{r['orijinal_h']} | "
          f"{r['A_640_w']}×{r['A_640_h']} ({r['A_640_max_side']}) | {r['B_native_w']}×{r['B_native_h']} "
          f"({r['B_native_max_side']}) | {100 * r['A_640_wider_recall_op']:.1f} ({r['A_640_wider_bin']} px) | "
          f"{100 * r['B_native_wider_recall_op']:.1f} ({r['B_native_wider_bin']} px) |")
    w("")
    w("Not: WIDER Kol B eğrisinin \"≥128 px\" aralığı ağda 450 px'i aşan, modelin kaçırdığı yüzleri de içerir "
      "(`../../widerface/exp1_resolution/audit/denetim_raporu.md`); bu yüzden 128–135 px'lik yüzler için kötümserdir. "
      "Denetimdeki ölçek taramasında ağda 100–200 px olan yüzlerin recall'u %97.8'dir.")
    w("")
    w("## 6. Örnek görseller (`examples/`)")
    w("")
    w("- `<sınıf>_gt.png`: kompozit üzerinde GT kutuları (yeşil), koltuk ID'si, orijinal w×h ve Kol A / Kol B'deki "
      "max kenar; boş koltuklar gri.")
    w("- `<sınıf>_armA_640_input.png`: Kol A'nın gerçek ağ girdisi (640×640, alttaki siyah dolgu dahil; 2× büyütülmüş) "
      "ve dönüştürülmüş kutular.")
    w("- `en_kucuk_*.png`, `en_buyuk_*.png`: en küçük ve en büyük yüz; solda orijinal (Kol B ile aynı), sağda Kol A'nın "
      "ağ girdisindeki aynı bölge, aynı ekran boyutuna büyütülmüş.")
    w("")
    w("## 7. Yorum")
    w("")
    o, a, b = allrow["orijinal"], allrow["A_640"], allrow["B_native"]

    def rng(row, key):
        v = [r[key] for r in faces if r["row"] == row]
        return f"{min(v):g}–{max(v):g}"

    back_a_recall = sorted({r["A_640_wider_recall_op"] for r in faces if r["row"] == "back"})
    back_b_recall = sorted({r["B_native_wider_recall_op"] for r in faces if r["row"] == "back"})
    gain = float(np.median([r["B_native_max_side"] / r["A_640_max_side"] for r in faces]))
    w(f"**1. Yüzler hangi boyut aralığında?** {o['min_max_side']:.0f}–{o['max_max_side']:.0f} px (medyan "
      f"{o['median_max_side']:.0f}). Şablonun üç sırası üç kümeye ayrılır: arka sıra {rng('back', 'orijinal_max_side')}, "
      f"orta sıra {rng('middle', 'orijinal_max_side')}, ön sıra {rng('front', 'orijinal_max_side')} px. WIDER'ın boyut "
      "gruplarıyla hepsi 50–99 px ve ≥100 px gruplarına düşer; 50 px'ten küçük ya da 450 px'ten büyük yüz yoktur.")
    w("")
    w(f"**2. Kol A'da yüzler ne kadar küçülüyor?** Görüntü 1672 px genişlikten 640'a indiği için her yüz "
      f"{min(shrink):.3f}–{max(shrink):.3f} katına (yaklaşık %38) iner: ağda {a['min_max_side']:.0f}–"
      f"{a['max_max_side']:.0f} px (medyan {a['median_max_side']:.0f}). Ağdaki boyutlar arka sırada "
      f"{rng('back', 'A_640_max_side')}, orta sırada {rng('middle', 'A_640_max_side')}, ön sırada "
      f"{rng('front', 'A_640_max_side')} px'tir.")
    w("")
    w(f"**3. Kol B'de küçük yüzler açısından kazanç?** Kol B'de yüzler ağda orijinal boyutlarıyla kalır "
      f"({b['min_max_side']:.0f}–{b['max_max_side']:.0f} px), yani Kol A'nın yaklaşık {gain:.1f} katı. WIDER'daki ağ "
      f"boyutu–recall ilişkisinde Kol A'daki arka sıra yüzleri (ağda {rng('back', 'A_640_max_side')} px) recall'un "
      f"hâlâ yükseldiği bölgededir (WIDER Hard: %{100 * back_a_recall[0]:.1f}); Kol B'de aynı yüzler (ağda "
      f"{rng('back', 'B_native_max_side')} px) eğrinin düzleştiği bölgededir (WIDER Hard: "
      f"%{100 * back_b_recall[0]:.1f}). Yani Kol B bu görüntülerde ağ boyutu açısından avantajlıdır, ama yüzler Kol A'da "
      "da recall'un hızla düştüğü bölgenin (ağda ~16 px'in altı) dışındadır. **Gerçek kazanç ölçülmedi**: mevcut "
      "yoklama raporunda class_003'ün 8 yüzünün 8'i Kol A (640) ile zaten tespit edilmiştir. Kol B'nin kazancı, "
      "yüzlerin Kol A'da ağda ~16–20 px'in altına düştüğü daha kalabalık ya da daha geniş açılı sınıflarda anlam kazanır.")
    w("")
    w(f"**4. 450 px sorunu bu görüntülerde ortaya çıkar mı?** **Hayır.** Kol B'de en büyük yüz {b['max_max_side']:.0f} px, "
      f"sınırın {LARGE / b['max_max_side']:.1f} katı altında. WIDER taramasında recall'un düşmeye başladığı ~400 px'e de "
      "uzaktır. Sorun ancak bir yüz kaynak görüntüde (Kol B) ~400–450 px'i aştığında ortaya çıkar: örneğin kameraya çok "
      "yakın bir öğrenci, yüksek çözünürlüklü (4K) bir fotoğraf, ya da Kol B'de görüntüyü büyüten bir ön işleme. "
      "Mevcut 1672×941 kompozitlerde böyle bir yüz yok.")
    w("")
    w("**5. WIDER sonuçlarını kompozitlere aktarırken dikkat edilmesi gerekenler.**")
    w("")
    w("- **Ağ boyutu aktarılabilir, recall düzeyi aktarılamaz.** WIDER'dan aktarılabilir olan, recall'un ağdaki yüz "
      "boyutuna bağlı biçimidir (küçük yüzde düşük, ~24–400 px arasında yüksek, ~450 px üstünde çöküş). WIDER Hard'daki "
      "yüzler bulanık, örtülü, kalabalık ve farklı pozlardadır; kompozitlerdeki yüzler önden, net, örtüsüz ve tek tip "
      "ışıklıdır. Aynı ağ boyutunda kompozit yüzlerin recall'u büyük olasılıkla daha yüksektir; WIDER değerleri "
      "kötümser bir referanstır.")
    w("- **Kutu tanımı farklı.** GT, yerleştirme maskesinin kutusudur; WIDER'ın elle çizilmiş kutularıyla birebir aynı "
      f"değildir. Şablonun hedef yüz kutusuna oranı {min(ratio):.2f}–{max(ratio):.2f} (medyan "
      f"{float(np.median(ratio)):.2f}); yani tanıma bağlı olarak boyutlar %20'ye kadar farklı olabilir. Bu belirsizlik "
      "450 px sonucu için önemsizdir (en büyük yüz sınırın üçte birinden küçük), ama WIDER'ın ağ boyutu–recall "
      "eğrisine yerleştirirken bir aralık kayması yaratabilir.")
    w("- **Örneklem küçük ve tek şablonlu.** 17 yüz, 3 görüntü, tek şablon (classroom_01), 8 koltuk konumu. class_001 "
      "ve class_003 aynı koltuk geometrisini paylaştığı için 17 ölçüm bağımsız değildir; boyut dağılımını esas olarak "
      "şablon belirler. Başka şablonlar (ör. classroom_02) ya da gerçek sınıf fotoğrafları farklı dağılım verir.")
    w("- **Çözünürlük ilişkisi.** Bu görüntüler WIDER'dan (1024 px genişlik) daha geniştir (1672 px). Bu yüzden Kol A "
      "kompozitleri WIDER'dan daha çok küçültür (0.383 ↔ 0.625): aynı orijinal yüz boyutunda kompozit yüzler ağda "
      "WIDER'dakinden ~%39 daha küçük olur. WIDER Kol A sonuçlarını aktarırken orijinal boyut değil, ağ boyutu "
      "karşılaştırılmalıdır.")
    w("- **Ters yönde risk.** Daha kalabalık bir sınıf ya da daha geniş açılı bir kamera, yüzleri Kol A'da ağda "
      "16 px'in altına indirir; WIDER'a göre recall'un hızla düştüğü bölge burasıdır. Kol B ya da daha büyük bir girdi "
      "boyutu bu durumda faydalı olur, ancak en büyük yüzün ağda ~400 px'i aşmaması gerekir.")
    (OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arms = make_arms()
    records, images = load_faces()
    rows, geo_by_image, checks = measure(records, images, arms)
    summary = summarize(rows, images)
    write_tables(rows, summary)
    (OUT / "geometry.json").write_text(json.dumps({"images": geo_by_image, "checks": checks}, indent=2,
                                                  ensure_ascii=False), encoding="utf-8")
    plots(rows, summary)
    draw_examples(rows, images, arms, geo_by_image)
    report(rows, summary, images, geo_by_image, checks)
    print(json.dumps(checks, indent=1))
    for s in summary:
        if s["image"] == "HEPSİ":
            print(f"{s['condition']:9s} n={s['faces']} min {s['min_max_side']:.0f} max {s['max_max_side']:.0f} "
                  f"medyan {s['median_max_side']:.0f} ort {s['mean_max_side']:.1f} | ≥450: {s['n_ge_450']}")
    print(f"Çıktılar: {OUT}")


if __name__ == "__main__":
    main()
