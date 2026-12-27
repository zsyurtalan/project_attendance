"""
Yoklama testi — 1. adım: kayıtlı öğrencilerin referans yüz veri tabanı.

Her kayıtlı öğrencinin (01–08) reference.csv'deki Gallery fotoğraflarında yüz
SCRFD ile bulunur, ArcFace ile 512 boyutlu vektöre çevrilir ve kaydedilir.

Veri sızıntısı koruması: --exclude-annotation ile verilen kompozitte kullanılan
her kaynak fotoğraf referanstan çıkarılır. Ayrıca kompozitteki fotoğrafla aynı
çekim oturumundan gelen referanslar raporlanır: farklı kareler olsalar da
benzer koşullarda çekildikleri için o kişinin skoru iyimser çıkabilir.

Kullanım:
    python scripts/build_reference_db.py --exclude-annotation outputs/annotations/class_003.json

Çıktılar:
    data/reference_db/<ad>.npz    embedding'ler, öğrenci numaraları, fotoğraf yolları, hizalanmış yüzler
    data/reference_db/<ad>.json   hangi fotoğraf kullanıldı / dışlandı / yüz bulunamadı
    outputs/attendance/<ad>/00_reference_gallery.png   hizalanmış referans yüzler
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

import face_models as fm

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "raw" / "ICFD_Samples"
SPLITS_DIR = ROOT / "data" / "splits"
DB_DIR = ROOT / "data" / "reference_db"
DEBUG_DIR = ROOT / "outputs" / "attendance"

SESSION_RE = re.compile(r"^(?P<session>[A-Za-z0-9]+)_\d+$")


def session_of(image_path):
    match = SESSION_RE.match(Path(image_path).stem)
    return match["session"] if match else None


def composite_sources(annotation_path):
    """Kompozitte kullanılan kaynak fotoğrafların dosya adları ve oturumları (öğrenciye göre)."""
    annotation = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    names, sessions = set(), defaultdict(set)
    for person in annotation["people"]:
        name = Path(person["source_image"]).name
        names.add(name)
        sessions[person["student_id"]].add(session_of(name))
    return names, sessions


def reference_rows():
    with (SPLITS_DIR / "reference.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["is_registered"] == "1"]


def gallery_sheet(student_faces, cell=80, per_row=10):
    """Her öğrenci bir satır: hizalanmış referans yüzleri."""
    rows = []
    for student_id, aligned in sorted(student_faces.items()):
        tiles = [cv2.resize(a, (cell, cell)) for a in aligned[:per_row]]
        tiles += [np.full((cell, cell, 3), 255, np.uint8)] * (per_row - len(tiles))
        label = np.full((cell, 60, 3), 255, np.uint8)
        cv2.putText(label, student_id, (8, cell // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        rows.append(np.hstack([label] + tiles))
    return np.vstack(rows)


def main():
    global DATASET_DIR, SPLITS_DIR

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exclude-annotation", type=Path, default=None,
                        help="Test edilecek kompozitin anotasyonu (opsiyonel; verilmezse tüm reference.csv kullanılır)")
    parser.add_argument("--name", help="Veri tabanı adı (varsayılan: anotasyon adı veya 'default')")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR,
                        help="Ham veri seti klasörü (varsayılan: data/ICFD_Samples)")
    parser.add_argument("--splits-dir", type=Path, default=SPLITS_DIR,
                        help="Split CSV klasörü (varsayılan: data/splits)")
    args = parser.parse_args()

    DATASET_DIR = args.dataset_dir
    SPLITS_DIR = args.splits_dir

    name = args.name or (args.exclude_annotation.stem if args.exclude_annotation else "default")
    if args.exclude_annotation is not None:
        excluded_names, composite_sessions = composite_sources(args.exclude_annotation)
    else:
        excluded_names, composite_sessions = set(), defaultdict(set)

    detector, embedder = fm.SCRFD(), fm.ArcFace()
    embeddings, labels, paths, aligned_faces = [], [], [], []
    aligned_by_student = defaultdict(list)
    manifest = defaultdict(lambda: {"used": [], "excluded_in_composite": [], "no_face": [],
                                    "same_session_as_composite": []})

    rows = reference_rows()
    "rows = reference_rows()[:50]  # hızlı test"
    print(f"Toplam {len(rows)} referans görseli işlenecek...", flush=True)

    for idx, row in enumerate(rows, start=1):
        student_id, image_path = row["student_id"], row["image_path"]
        record = manifest[student_id]
        if Path(image_path).name in excluded_names:
            record["excluded_in_composite"].append(image_path)
            continue
        image = cv2.imread(str(DATASET_DIR / image_path))
        if image is None:
            record["no_face"].append(image_path)
            continue
        face = fm.detect_single_face(detector, image)
        if face is None:
            record["no_face"].append(image_path)
            continue
        embedding, aligned = embedder.embed(image, face["kps"])
        embeddings.append(embedding)
        labels.append(student_id)
        paths.append(image_path)
        aligned_faces.append(aligned)
        aligned_by_student[student_id].append(aligned)
        record["used"].append(image_path)
        if session_of(image_path) in composite_sessions.get(student_id, set()):
            record["same_session_as_composite"].append(image_path)

        if idx % 50 == 0 or idx == len(rows):
            print(f"  [{idx}/{len(rows)}] işlendi...", flush=True)

    DB_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DB_DIR / f"{name}.npz", embeddings=np.array(embeddings, np.float32),
             student_ids=np.array(labels), image_paths=np.array(paths),
             aligned_faces=np.array(aligned_faces, np.uint8))
    info = {
        "name": name,
        "excluded_annotation": args.exclude_annotation.as_posix() if args.exclude_annotation else None,
        "models": {"detector": fm.DETECTOR_PATH.name, "embedder": fm.EMBEDDER_PATH.name},
        "students": dict(sorted(manifest.items())),
    }
    (DB_DIR / f"{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    out_dir = DEBUG_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Çok fazla kişi varsa galeri görselini ilk 20 öğrenciyle sınırla
    preview_faces = dict(sorted(aligned_by_student.items())[:20])
    if preview_faces:
        cv2.imwrite(str(out_dir / "00_reference_gallery.png"), gallery_sheet(preview_faces))

    print(f"\n{'Öğrenci':<8} {'kullanılan':>10} {'dışlanan':>9} {'yüz yok':>8} {'aynı oturum':>12}")
    for student_id, record in sorted(manifest.items()):
        print(f"{student_id:<8} {len(record['used']):>10} {len(record['excluded_in_composite']):>9} "
              f"{len(record['no_face']):>8} {len(record['same_session_as_composite']):>12}")
    print(f"\nVeri tabanı: {DB_DIR / (name + '.npz')}")
    print(f"Kontrol:     {out_dir / '00_reference_gallery.png'}")

if __name__ == "__main__":
    main()