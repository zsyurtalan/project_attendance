"""
Yoklama testi — 3. adım: bir sınıf görüntüsünde uçtan uca yoklama.

Aşamalar:
  1. Yüz tespiti: SCRFD ile bütün yüzler ve 5 yüz noktası bulunur.
  2. Yüz tanıma: her yüz hizalanır, ArcFace ile 512 boyutlu vektöre çevrilir;
     referans veri tabanındaki öğrencilerle kosinüs benzerliği hesaplanır
     (öğrenci skoru = o öğrencinin referanslarına en yüksek benzerlik).
  3. Kimlik eşleştirme: en yüksek skorlu (yüz, öğrenci) çiftinden başlayarak
     atanır; bir öğrenci en fazla bir yüze atanır. Skoru eşiğin altında kalan
     yüzler "Unknown" olur.
  4. Değerlendirme: tespitler kompozit anotasyonundaki gerçek yüzlerle
     kesişim/birleşim (IoU) oranına göre eşleştirilir; yoklama raporu ve
     metrikler üretilir.

Veri sızıntısı koruması: referans veri tabanında, görüntüde kullanılan bir
kaynak fotoğraf varsa test çalıştırılmaz.

Kullanım:
    python scripts/run_attendance.py --image outputs/composites/class_003.png \
        --annotation outputs/annotations/class_003.json --db class_003

Çıktılar (outputs/attendance/<görüntü>/):
    01_detections.png        SCRFD kutuları, skorları ve yüz noktaları
    02_gt_matching.png       gerçek yüzler (mavi) ile tespitlerin eşleşmesi ve IoU
    03_face_matches.png      her yüz: hizalanmış hali ve en benzer 3 öğrencinin referansı
    04_similarity_matrix.png yüz × öğrenci benzerlik tablosu
    05_attendance_result.png nihai kararlar (renkler sonucu gösterir)
    report.json, report.md   yoklama listesi ve metrikler
"""

import argparse
import json
from pathlib import Path, PurePosixPath

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import face_models as fm
from build_reference_db import DATASET_DIR, DB_DIR, DEBUG_DIR, ROOT
from prepare_mtf_composite_sources import DATASET as MTF_DATASET_DIR
from prepare_mtf_composite_sources import sha256

IOU_THRESHOLD = 0.4   # tespit ile gerçek yüz bu oranda örtüşürse aynı yüz sayılır
TOP_K = 3             # kontrol görselinde gösterilen en benzer öğrenci sayısı

# Sonuç türleri ve görsellerdeki renkleri (BGR)
OUTCOME_COLORS = {
    "correct": (0, 200, 0),            # kayıtlı öğrenci doğru tanındı
    "correct_unknown": (255, 160, 0),  # kayıt dışı kişi doğru olarak Unknown
    "wrong_student": (0, 0, 255),      # başka bir öğrenci sanıldı
    "missed_unknown": (0, 165, 255),   # kayıtlı öğrenci Unknown kaldı
    "false_accept": (255, 0, 255),     # kayıt dışı kişi bir öğrenci sanıldı
    "false_detection": (128, 128, 128),  # gerçek bir yüze karşılık gelmeyen tespit
}
OUTCOME_TEXT = {
    "correct": "doğru tanındı",
    "correct_unknown": "kayıt dışı, doğru olarak Unknown",
    "wrong_student": "yanlış öğrenciyle eşleşti",
    "missed_unknown": "kayıtlı ama Unknown kaldı",
    "false_accept": "kayıt dışı ama öğrenci sanıldı",
    "false_detection": "yanlış tespit (gerçek yüz değil)",
    "not_detected": "tespit edilemedi",
}


# --------------------------------------------------------------------------
# Girdiler
# --------------------------------------------------------------------------

def load_db(name):
    data = np.load(DB_DIR / f"{name}.npz")
    info = json.loads((DB_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return data, info


def annotation_dataset_dir(annotation, annotation_path):
    if not any("identity_id" in person for person in annotation["people"]):
        return DATASET_DIR

    relative_dataset = MTF_DATASET_DIR.relative_to(ROOT)
    for parent in annotation_path.resolve().parents:
        candidate = parent / relative_dataset
        if (candidate / "train").is_dir() and (candidate / "test").is_dir():
            return candidate
    return MTF_DATASET_DIR


def dataset_photo_path(path, dataset_dir):
    """Kompozit ve galeri yollarını aynı veri seti kökü altında çözer."""
    relative = PurePosixPath(str(path).replace("\\", "/"))
    parts = relative.parts
    if len(parts) >= 3 and parts[-3].casefold() in {"train", "val", "test", "gallery", "probe"}:
        return dataset_dir.joinpath(*parts[-3:])
    return dataset_dir / Path(relative.as_posix())


def check_leakage(annotation, db_paths, dataset_dir=DATASET_DIR):
    """Aynı fotoğraf içeriği hem kompozitte hem referansta varsa testi durdurur."""
    def photo_hashes(paths):
        hashes = {}
        resolved_paths = {dataset_photo_path(path, dataset_dir) for path in paths}
        for path in sorted(resolved_paths):
            try:
                hashes[sha256(path)] = path
            except OSError as error:
                raise SystemExit(
                    f"Veri sızıntısı kontrolü için fotoğraf okunamadı: {path}\n"
                    "--dataset-dir ile veri setinin kök klasörünü belirtin."
                ) from error
        return hashes

    used = photo_hashes(person["source_image"] for person in annotation["people"])
    reference = photo_hashes(db_paths)
    shared = used.keys() & reference.keys()
    if shared:
        pairs = sorted(f"{used[digest]} ↔ {reference[digest]}" for digest in shared)
        raise SystemExit("Veri sızıntısı: kompozit ve referansta birebir aynı fotoğraf içeriği (SHA-256):\n"
                         + "\n".join(pairs))


def mtf_reference_ids(db):
    """MTF klasör adlarını, referans veritabanındaki kimliklerle ilişkilendirir."""
    student_ids = db["student_ids"].tolist()
    train_names = {student_id: set() for student_id in student_ids}
    named_references = {}
    for student_id, image_path in zip(student_ids, db["image_paths"].tolist(), strict=True):
        path = PurePosixPath(str(image_path).replace("\\", "/"))
        if path.parent.parent.name.casefold() == "train":
            identity = path.parent.name
            train_names[student_id].add(identity)
            named_references.setdefault(identity, set()).add(student_id)
    return train_names, named_references


def ground_truth(annotation, db_info, db=None):
    """ICFD ve MTF anotasyonlarını değerlendirme için xyxy kutularına dönüştürür."""
    entries = annotation["people"]
    if any("identity_id" in p for p in entries):
        if db is None:
            raise ValueError("MTF Ground Truth için referans veri tabanı gerekli.")
        train_names, named_references = mtf_reference_ids(db)

    people = []
    for p in entries:
        if "identity_id" in p:
            identity = p["identity_id"]
            student_id = identity
            is_registered = p.get("is_registered", True)
            if is_registered:
                matches = named_references.get(identity, set())
                if identity in train_names:
                    matches = matches | {identity}
                if not matches:
                    raise ValueError(f"{p['seat_id']}: {identity!r} için MTF referansı veri tabanında bulunamadı.")
                if len(matches) != 1:
                    raise ValueError(f"{p['seat_id']}: {identity!r} birden fazla referans kimliğiyle eşleşiyor.")
                student_id = next(iter(matches))
                if train_names[student_id] - {identity}:
                    raise ValueError(f"{p['seat_id']}: {student_id!r} referans kimliği farklı MTF kişilerine ait.")
            try:
                box = [p["bbox"][key] for key in ("x1", "y1", "x2", "y2")]
            except (KeyError, TypeError) as error:
                raise ValueError(f"{p['seat_id']}: MTF yüz kutusunda x1, y1, x2, y2 gerekli.") from error
            if (not all(isinstance(value, (int, float)) and np.isfinite(value) for value in box)
                    or box[0] >= box[2] or box[1] >= box[3]):
                raise ValueError(f"{p['seat_id']}: geçersiz MTF yüz kutusu.")
        else:
            student_id = p["student_id"]
            is_registered = p["is_registered"]
            x, y, w, h = p["face_bbox"]
            box = [x, y, x + w, y + h]

        student = db_info["students"].get(student_id, {})
        people.append({
            "seat_id": p["seat_id"],
            "student_id": student_id,
            "is_registered": is_registered,
            "box": box,
            "source_image": p["source_image"],
            "session_overlap": bool(student.get("same_session_as_composite")),
        })
    return people


# --------------------------------------------------------------------------
# Tanıma ve eşleştirme
# --------------------------------------------------------------------------

def student_score_matrix(embeddings, db):
    """Yüz × öğrenci skor matrisi ve her hücre için en benzer referansın indisi."""
    similarities = fm.cosine_similarity(embeddings, db["embeddings"])
    students = sorted(set(db["student_ids"].tolist()))
    scores = np.zeros((len(embeddings), len(students)))
    best_ref = np.zeros((len(embeddings), len(students)), int)
    for j, s in enumerate(students):
        columns = np.flatnonzero(db["student_ids"] == s)
        scores[:, j] = similarities[:, columns].max(axis=1)
        best_ref[:, j] = columns[similarities[:, columns].argmax(axis=1)]
    return students, scores, best_ref


def assign_identities(scores, students, threshold):
    """
    En yüksek skorlu çiftten başlayarak atama; her öğrenci en fazla bir yüze.
    Eşiğin altındaki ya da öğrencisi başka yüze verilmiş yüzler "Unknown".
    """
    labels = ["Unknown"] * scores.shape[0]
    taken = set()
    for i, j in sorted(np.ndindex(scores.shape), key=lambda ij: -scores[ij]):
        if scores[i, j] < threshold:
            break
        if labels[i] == "Unknown" and students[j] not in taken:
            labels[i] = students[j]
            taken.add(students[j])
    return labels


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_ground_truth(detections, people):
    """Tespitleri gerçek yüzlerle IoU'ya göre birebir eşleştirir (en yüksek IoU önce)."""
    pairs = sorted(((iou(d["box"], p["box"]), i, k) for i, d in enumerate(detections)
                    for k, p in enumerate(people)), reverse=True)
    det_to_gt, gt_to_det, overlaps = {}, {}, {}
    for overlap, i, k in pairs:
        if overlap < IOU_THRESHOLD:
            break
        if i not in det_to_gt and k not in gt_to_det:
            det_to_gt[i], gt_to_det[k], overlaps[i] = k, i, overlap
    return det_to_gt, gt_to_det, overlaps


def outcome(label, person):
    if person is None:
        return "false_detection"
    if not person["is_registered"]:
        return "correct_unknown" if label == "Unknown" else "false_accept"
    if label == person["student_id"]:
        return "correct"
    return "missed_unknown" if label == "Unknown" else "wrong_student"


# --------------------------------------------------------------------------
# Metrikler
# --------------------------------------------------------------------------

def face_metrics(people, gt_to_det, results):
    """Yüz düzeyinde metrikler (verilen gerçek yüz alt kümesi için)."""
    n = len(people)
    detected = [k for k in range(n) if k in gt_to_det]
    correct = [k for k in detected if results[gt_to_det[k]]["outcome"] in ("correct", "correct_unknown")]
    ratio = lambda a, b: round(a / b, 4) if b else None
    return {
        "faces": n,
        "detected": len(detected),
        "detection_rate": ratio(len(detected), n),
        "correctly_identified": len(correct),
        "recognition_accuracy": ratio(len(correct), len(detected)),
    }


def attendance_metrics(roster, present, marked):
    tp = sorted(roster & present & marked)
    fp = sorted(marked - present)
    fn = sorted(present - marked)
    tn = sorted(roster - present - marked)
    ratio = lambda a, b: round(a / b, 4) if b else None
    return {
        "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn,
        "precision": ratio(len(tp), len(tp) + len(fp)),
        "recall": ratio(len(tp), len(tp) + len(fn)),
    }


# --------------------------------------------------------------------------
# Görseller
# --------------------------------------------------------------------------

def put_label(image, text, origin, color, scale=0.5):
    x, y = int(origin[0]), int(origin[1])
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(image, (x, y - h - 6), (x + w + 4, y), color, -1)
    cv2.putText(image, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def box_int(box):
    return tuple(int(round(v)) for v in box[:2]), tuple(int(round(v)) for v in box[2:])


def draw_detections(image, detections):
    view = image.copy()
    for i, d in enumerate(detections):
        p1, p2 = box_int(d["box"])
        cv2.rectangle(view, p1, p2, (0, 255, 255), 2)
        for x, y in d["kps"]:
            cv2.circle(view, (int(x), int(y)), 2, (0, 0, 255), -1)
        put_label(view, f"#{i} {d['score']:.2f}", p1, (0, 140, 140))
    return view


def draw_gt_matching(image, detections, people, det_to_gt, overlaps):
    view = image.copy()
    for p in people:
        p1, p2 = box_int(p["box"])
        cv2.rectangle(view, p1, p2, (255, 100, 0), 2)
        tag = p["student_id"] if p["is_registered"] else f"{p['student_id']} (kayıt dışı)"
        put_label(view, f"{p['seat_id']} gercek: {tag}", (p1[0], p2[1] + 18), (200, 80, 0), 0.45)
    for i, d in enumerate(detections):
        p1, p2 = box_int(d["box"])
        matched = i in det_to_gt
        color = (0, 255, 255) if matched else (0, 0, 255)
        cv2.rectangle(view, p1, p2, color, 1)
        put_label(view, f"#{i} IoU {overlaps[i]:.2f}" if matched else f"#{i} eslesmedi", p1,
                  (0, 140, 140) if matched else (0, 0, 200), 0.45)
    return view


def draw_face_matches(results, db, students):
    """Her yüz bir satır: hizalanmış yüz | en benzer 3 öğrencinin en benzer referansı."""
    cell, text_h = 112, 34
    rows = []
    for r in results:
        tiles = [tile(r["aligned"], [f"#{r['index']} {r['seat_id'] or '-'}",
                                     f"karar: {r['label']}"], OUTCOME_COLORS[r["outcome"]], cell, text_h)]
        for j in np.argsort(-r["scores"])[:TOP_K]:
            ref = db["aligned_faces"][r["best_ref"][j]]
            truth = r["truth"]
            color = (0, 160, 0) if students[j] == truth else (90, 90, 90)
            tiles.append(tile(ref, [f"ogrenci {students[j]}", f"skor {r['scores'][j]:.3f}"], color, cell, text_h))
        rows.append(np.hstack(tiles))
    return np.vstack(rows)


def tile(face, lines, color, cell, text_h):
    canvas = np.full((cell + text_h, cell + 6, 3), 255, np.uint8)
    canvas[:cell, 3:cell + 3] = cv2.resize(face, (cell, cell))
    cv2.rectangle(canvas, (2, 0), (cell + 3, cell - 1), color, 2)
    for n, line in enumerate(lines):
        cv2.putText(canvas, line, (4, cell + 14 + 15 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def draw_similarity_matrix(results, students, threshold, path):
    matrix = np.array([r["scores"] for r in results])
    rows = [f"#{r['index']} {r['seat_id'] or '-'} (gerçek {r['truth'] or 'yok'})" for r in results]
    fig, ax = plt.subplots(figsize=(1.0 * len(students) + 3, 0.5 * len(rows) + 1.5))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(students)), [f"öğr. {s}" for s in students])
    ax.set_yticks(range(len(rows)), rows)
    for (i, j), value in np.ndenumerate(matrix):
        chosen = results[i]["label"] == students[j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                color="black" if value > 0.6 else "white", fontweight="bold" if chosen else "normal")
    ax.set_title(f"Yüz × öğrenci kosinüs benzerliği (eşik {threshold:.2f}; kalın = atanan öğrenci)")
    fig.colorbar(image, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw_result(image, results, people, gt_to_det):
    view = image.copy()
    for r in results:
        p1, p2 = box_int(r["box"])
        color = OUTCOME_COLORS[r["outcome"]]
        cv2.rectangle(view, p1, p2, color, 2)
        put_label(view, f"{r['label']} {r['top_score']:.2f}", p1, color)
    for k, p in enumerate(people):
        if k not in gt_to_det:
            p1, p2 = box_int(p["box"])
            cv2.rectangle(view, p1, p2, (0, 0, 0), 2)
            put_label(view, f"tespit yok ({p['student_id']})", p1, (0, 0, 0))
    return view


# --------------------------------------------------------------------------
# Rapor
# --------------------------------------------------------------------------

def markdown_report(report):
    m, a = report["metrics"], report["attendance"]
    lines = [
        f"# Yoklama raporu — {report['image']}",
        "",
        f"- Referans veri tabanı: `{report['reference_db']}` · eşik: **{report['threshold']:.2f}**",
        f"- Tespit edilen yüz: {m['detections']} · gerçek yüz: {m['all_faces']['faces']}",
        "",
        "## Yoklama listesi",
        "",
        "| Öğrenci | Sistem | Gerçek | Sonuç | Skor | Koltuk |",
        "|---|---|---|---|---|---|",
    ]
    for row in a["roster"]:
        lines.append(f"| {row['student_id']} | {row['system']} | {row['truth']} | {row['result']} | "
                     f"{row['score'] if row['score'] is not None else '–'} | {row['seat_id'] or '–'} |")
    lines += ["", "## Yüzler", "", "| # | Koltuk | Gerçek kimlik | Karar | Skor | Sonuç | Oturum çakışması |",
              "|---|---|---|---|---|---|---|"]
    for f in report["faces"]:
        lines.append(f"| {f['index']} | {f['seat_id'] or '–'} | {f['truth'] or '–'} | {f['label']} | "
                     f"{f['top_score']:.3f} | {OUTCOME_TEXT[f['outcome']]} | {'evet' if f['session_overlap'] else 'hayır'} |")
    for p in report["not_detected"]:
        lines.append(f"| – | {p['seat_id']} | {p['student_id']} | – | – | {OUTCOME_TEXT['not_detected']} | – |")

    def fmt(v):
        return "–" if v is None else f"%{100 * v:.1f}"
    lines += [
        "", "## Metrikler", "",
        "| Metrik | Tüm yüzler | Oturum çakışması olmayan yüzler |", "|---|---|---|",
        f"| Detection Rate (tespit edilen / gerçek yüz) | {fmt(m['all_faces']['detection_rate'])} | {fmt(m['clean_faces']['detection_rate'])} |",
        f"| Recognition Accuracy (doğru kimlik / tespit edilen) | {fmt(m['all_faces']['recognition_accuracy'])} | {fmt(m['clean_faces']['recognition_accuracy'])} |",
        f"| Yüz sayısı | {m['all_faces']['faces']} | {m['clean_faces']['faces']} |",
        "",
        f"- **Tespit yanlış pozitifi** (gerçek yüze karşılık gelmeyen tespit): {m['false_detections']}",
        f"- **Unknown Rate** (Unknown denen tespit / tüm tespitler): {fmt(m['unknown_rate'])}",
        f"- **Yanlış öğrenciyle eşleşen yüz:** {m['wrong_matches']}",
        f"- **Öğrenci sanılan kayıt dışı kişi:** {m['false_accepts']}",
        f"- **Yoklama False Positive** (sınıfta yokken \"var\" denen öğrenci): {len(a['metrics']['false_positive'])} {a['metrics']['false_positive']}",
        f"- **Yoklama False Negative** (sınıftayken \"var\" denmeyen öğrenci): {len(a['metrics']['false_negative'])} {a['metrics']['false_negative']}",
        f"- Yoklama precision: {fmt(a['metrics']['precision'])} · recall: {fmt(a['metrics']['recall'])}",
        "",
        "Oturum çakışması: kişinin referans fotoğrafları, kompozitteki fotoğrafıyla aynı çekim oturumundan "
        "geliyor. Fotoğraflar farklı olsa da koşullar benzer olduğundan bu yüzlerin sonucu iyimser olabilir.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--db", required=True, help="Referans veri tabanı adı")
    parser.add_argument("--threshold", type=float, help="Elle eşik (varsayılan: tune_threshold.py sonucu)")
    parser.add_argument("--det-size", type=int, default=640, help="SCRFD girdi boyutu")
    parser.add_argument("--det-threshold", type=float, default=0.5, help="SCRFD yüz skoru eşiği")
    parser.add_argument("--dataset-dir", type=Path, help="Kaynak fotoğrafların bulunduğu veri seti kökü")
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    annotation = json.loads(args.annotation.read_text(encoding="utf-8"))
    db, db_info = load_db(args.db)
    dataset_dir = args.dataset_dir or annotation_dataset_dir(annotation, args.annotation)
    check_leakage(annotation, db["image_paths"], dataset_dir)
    threshold = args.threshold if args.threshold is not None else db_info.get("threshold", {}).get("value")
    if threshold is None:
        raise SystemExit("Eşik yok: önce tune_threshold.py çalıştırın ya da --threshold verin.")
    try:
        people = ground_truth(annotation, db_info, db)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    # 1. Tespit
    detector = fm.SCRFD(input_size=args.det_size, score_threshold=args.det_threshold)
    detections = detector.detect(image)

    # 2. Tanıma
    embedder = fm.ArcFace()
    embedded = [embedder.embed(image, d["kps"]) for d in detections]
    embeddings = np.array([e for e, _ in embedded]) if embedded else np.zeros((0, 512))
    students, scores, best_ref = student_score_matrix(embeddings, db)

    # 3. Eşleştirme
    labels = assign_identities(scores, students, threshold)

    # 4. Değerlendirme
    det_to_gt, gt_to_det, overlaps = match_ground_truth(detections, people)
    results = []
    for i, d in enumerate(detections):
        person = people[det_to_gt[i]] if i in det_to_gt else None
        results.append({
            "index": i, "box": d["box"], "det_score": d["score"], "aligned": embedded[i][1],
            "scores": scores[i], "best_ref": best_ref[i], "label": labels[i],
            "top_score": float(scores[i].max()), "top_student": students[int(scores[i].argmax())],
            "iou": overlaps.get(i), "seat_id": person["seat_id"] if person else None,
            "truth": person["student_id"] if person else None,
            "session_overlap": person["session_overlap"] if person else False,
            "outcome": outcome(labels[i], person),
        })

    clean = [k for k, p in enumerate(people) if not p["session_overlap"]]
    roster = set(students)
    present = {p["student_id"] for p in people if p["is_registered"]}
    marked = {label for label in labels if label != "Unknown"}
    by_student = {r["label"]: r for r in results if r["label"] != "Unknown"}
    seat_of = {p["student_id"]: p["seat_id"] for p in people}
    roster_rows = []
    for s in students:
        system = "var" if s in marked else "yok"
        truth = "var" if s in present else "yok"
        if system == truth:
            result = "doğru"
        elif system == "var":
            result = "False Positive"
        else:
            result = "False Negative"
        r = by_student.get(s)
        roster_rows.append({"student_id": s, "system": system, "truth": truth, "result": result,
                            "score": round(r["top_score"], 3) if r else None,
                            "seat_id": seat_of.get(s)})

    report = {
        "image": args.image.as_posix(),
        "annotation": args.annotation.as_posix(),
        "reference_db": args.db,
        "threshold": threshold,
        "detector": {"input_size": args.det_size, "score_threshold": args.det_threshold},
        "metrics": {
            "detections": len(detections),
            "all_faces": face_metrics(people, gt_to_det, results),
            "clean_faces": face_metrics([people[k] for k in clean],
                                        {n: gt_to_det[k] for n, k in enumerate(clean) if k in gt_to_det}, results),
            "false_detections": sum(r["outcome"] == "false_detection" for r in results),
            "unknown_rate": round(sum(r["label"] == "Unknown" for r in results) / len(results), 4) if results else None,
            "wrong_matches": sum(r["outcome"] == "wrong_student" for r in results),
            "false_accepts": sum(r["outcome"] == "false_accept" for r in results),
        },
        "attendance": {"roster": roster_rows, "metrics": attendance_metrics(roster, present, marked)},
        "faces": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                   if k not in ("aligned", "scores", "best_ref", "box")} | {
                      "box": [round(v, 1) for v in r["box"]],
                      "scores": {s: round(float(v), 4) for s, v in zip(students, r["scores"])}}
                  for r in results],
        "not_detected": [{"seat_id": p["seat_id"], "student_id": p["student_id"]}
                         for k, p in enumerate(people) if k not in gt_to_det],
    }

    out_dir = DEBUG_DIR / args.image.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "01_detections.png"), draw_detections(image, detections))
    cv2.imwrite(str(out_dir / "02_gt_matching.png"), draw_gt_matching(image, detections, people, det_to_gt, overlaps))
    if results:
        cv2.imwrite(str(out_dir / "03_face_matches.png"), draw_face_matches(results, db, students))
        draw_similarity_matrix(results, students, threshold, out_dir / "04_similarity_matrix.png")
    cv2.imwrite(str(out_dir / "05_attendance_result.png"), draw_result(image, results, people, gt_to_det))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(markdown_report(report), encoding="utf-8")

    print(markdown_report(report))
    print(f"Çıktılar: {out_dir}")


if __name__ == "__main__":
    main()
