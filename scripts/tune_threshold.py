"""
Yoklama testi — 2. adım: "Unknown" kararı için güven eşiğini seçer.

validation.csv'deki fotoğraflar referans veri tabanıyla karşılaştırılır:
  - kayıtlı öğrenci (01–08): en benzer öğrenci doğru ve skor ≥ eşik ise doğru kabul
  - kayıt dışı kişi (09–10): en yüksek skor < eşik ise doğru red
Eşik, bu iki oranın ortalamasını (dengeli doğruluk) en yüksek yapan değer
olarak seçilir ve veri tabanının JSON dosyasına yazılır.

Test kompozitinde kullanılan fotoğraflar burada da kullanılmaz.

Kullanım:
    python scripts/tune_threshold.py --db class_003 --exclude-annotation outputs/annotations/class_003.json

Çıktılar:
    data/reference_db/<ad>.json içine "threshold" bölümü
    outputs/attendance/<ad>/00_threshold.png   skor dağılımları ve oranlar
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import face_models as fm
from build_reference_db import DATASET_DIR, DB_DIR, DEBUG_DIR, SPLITS_DIR, composite_sources

THRESHOLDS = np.round(np.arange(0.05, 0.90, 0.01), 2)


def load_db(name):
    data = np.load(DB_DIR / f"{name}.npz")
    return data["embeddings"], data["student_ids"], data["image_paths"]


def student_scores(embedding, db_embeddings, db_ids):
    """Her öğrenci için skor: o öğrencinin referanslarına en yüksek kosinüs benzerliği."""
    similarities = fm.cosine_similarity(embedding[None], db_embeddings)[0]
    students = sorted(set(db_ids))
    return students, np.array([similarities[db_ids == s].max() for s in students])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, help="Referans veri tabanı adı")
    parser.add_argument("--exclude-annotation", type=Path, required=True)
    args = parser.parse_args()

    db_embeddings, db_ids, _ = load_db(args.db)
    excluded_names, _ = composite_sources(args.exclude_annotation)
    detector, embedder = fm.SCRFD(), fm.ArcFace()

    registered, unknown, skipped = [], [], {"in_composite": 0, "no_face": 0}
    with (SPLITS_DIR / "validation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if Path(row["image_path"]).name in excluded_names:
            skipped["in_composite"] += 1
            continue
        image = cv2.imread(str(DATASET_DIR / row["image_path"]))
        face = fm.detect_single_face(detector, image)
        if face is None:
            skipped["no_face"] += 1
            continue
        embedding, _ = embedder.embed(image, face["kps"])
        students, scores = student_scores(embedding, db_embeddings, db_ids)
        best = int(np.argmax(scores))
        sample = {"top1": students[best], "score": float(scores[best]), "truth": row["student_id"],
                  "source": row["source"]}
        (registered if row["is_registered"] == "1" else unknown).append(sample)

    reg_scores = np.array([s["score"] for s in registered])
    reg_top1_ok = np.array([s["top1"] == s["truth"] for s in registered])
    unk_scores = np.array([s["score"] for s in unknown])

    accept_rate = np.array([(reg_top1_ok & (reg_scores >= t)).mean() for t in THRESHOLDS])
    reject_rate = np.array([(unk_scores < t).mean() for t in THRESHOLDS])
    balanced = (accept_rate + reject_rate) / 2
    best_ids = np.flatnonzero(balanced == balanced.max())
    threshold = float(THRESHOLDS[best_ids[len(best_ids) // 2]])  # en iyi aralığın ortası
    i = int(np.flatnonzero(THRESHOLDS == threshold)[0])

    result = {
        "value": threshold,
        "method": "validation.csv üzerinde dengeli doğruluk (kayıtlı doğru kabul + kayıt dışı doğru red) / 2",
        "balanced_accuracy": round(float(balanced[i]), 4),
        "registered_correct_accept_rate": round(float(accept_rate[i]), 4),
        "unknown_reject_rate": round(float(reject_rate[i]), 4),
        "registered_top1_accuracy": round(float(reg_top1_ok.mean()), 4),
        "samples": {"registered": len(registered), "unknown": len(unknown), **skipped},
    }
    db_json = DB_DIR / f"{args.db}.json"
    info = json.loads(db_json.read_text(encoding="utf-8"))
    info["threshold"] = result
    db_json.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.linspace(-0.2, 1.0, 49)
    ax1.hist(reg_scores[reg_top1_ok], bins, alpha=0.7, label="kayıtlı, en benzer doğru öğrenci")
    ax1.hist(reg_scores[~reg_top1_ok], bins, alpha=0.7, label="kayıtlı, en benzer yanlış öğrenci")
    ax1.hist(unk_scores, bins, alpha=0.7, label="kayıt dışı (09–10)")
    ax1.axvline(threshold, color="black", linestyle="--", label=f"eşik = {threshold:.2f}")
    ax1.set_xlabel("en yüksek kosinüs benzerliği")
    ax1.set_ylabel("fotoğraf sayısı")
    ax1.set_title("Doğrulama skorları")
    ax1.legend(fontsize=8)
    ax2.plot(THRESHOLDS, accept_rate, label="kayıtlı doğru kabul oranı")
    ax2.plot(THRESHOLDS, reject_rate, label="kayıt dışı doğru red oranı")
    ax2.plot(THRESHOLDS, balanced, label="dengeli doğruluk", linewidth=2)
    ax2.axvline(threshold, color="black", linestyle="--")
    ax2.set_xlabel("eşik")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("Eşiğe göre oranlar")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    out_dir = DEBUG_DIR / args.db
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "00_threshold.png", dpi=110)

    print(f"Doğrulama: {len(registered)} kayıtlı, {len(unknown)} kayıt dışı fotoğraf "
          f"({skipped['in_composite']} kompozitte olduğu için, {skipped['no_face']} yüz bulunamadığı için atlandı)")
    print(f"Kayıtlı fotoğraflarda en benzer öğrenci doğru: %{100 * reg_top1_ok.mean():.1f}")
    print(f"Seçilen eşik: {threshold:.2f}  (doğru kabul %{100 * accept_rate[i]:.1f}, "
          f"kayıt dışı doğru red %{100 * reject_rate[i]:.1f}, dengeli %{100 * balanced[i]:.1f})")
    print(f"Kontrol: {out_dir / '00_threshold.png'}")


if __name__ == "__main__":
    main()
