"""
Kompozit aşamasına geçmeden önce yeni veri setinin SCRFD + ArcFace için
uygunluğunu (yüz tespit oranı ve sınıf içi / sınıflar arası benzerlik) ölçer.

Kullanım:
    python scripts/check_arcface_readiness.py --dataset-dir data/raw/YENI_DATASET
"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from face_models import SCRFD, ArcFace, cosine_similarity, detect_single_face

EXTS = {".jpg", ".jpeg", ".png"}


def extract_embeddings(folder: Path, detector, embedder, max_per_person=5):
    embeddings = defaultdict(list)
    total = 0
    detected = 0
    failed_files = []

    if not folder.exists():
        return embeddings, total, detected, failed_files

    person_dirs = sorted(p for p in folder.iterdir() if p.is_dir())
    for idx, person_dir in enumerate(person_dirs, start=1):
        img_paths = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in EXTS)
        if max_per_person:
            img_paths = img_paths[:max_per_person]

        print(f"  [{idx}/{len(person_dirs)}] {person_dir.name} ({len(img_paths)} görsel)...", flush=True)

        for img_path in img_paths:
            total += 1
            img = cv2.imread(str(img_path))
            if img is None:
                failed_files.append((str(img_path), "okunamadı"))
                continue

            face = detect_single_face(detector, img)
            if face is None:
                failed_files.append((str(img_path), "yüz bulunamadı"))
                continue

            emb, _ = embedder.embed(img, face["kps"])
            embeddings[person_dir.name].append(emb)
            detected += 1

    return embeddings, total, detected, failed_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Örn: data/raw/YENI_DATASET")
    args = parser.parse_args()

    detector = SCRFD()
    embedder = ArcFace()

    print("1/2: train/ embedding'leri çıkarılıyor...")
    train_emb, t_tot, t_det, t_fail = extract_embeddings(args.dataset_dir / "train", detector, embedder)
    print(f"     Tespit: {t_det}/{t_tot} (%{100 * t_det / max(t_tot, 1):.1f})")

    print("2/2: test/ embedding'leri çıkarılıyor...")
    test_emb, e_tot, e_det, e_fail = extract_embeddings(args.dataset_dir / "test", detector, embedder)
    print(f"     Tespit: {e_det}/{e_tot} (%{100 * e_det / max(e_tot, 1):.1f})")

    # Kişi bazında ortalama (normalize) referans vektörü
    ref_ids = sorted(train_emb.keys())
    ref_matrix = []
    for pid in ref_ids:
        mean_vec = np.mean(train_emb[pid], axis=0)
        mean_vec /= np.linalg.norm(mean_vec)
        ref_matrix.append(mean_vec)
    ref_matrix = np.array(ref_matrix)

    same_scores = []
    diff_scores = []

    for pid, emb_list in test_emb.items():
        if pid not in ref_ids:
            continue
        true_idx = ref_ids.index(pid)
        for emb in emb_list:
            sims = cosine_similarity(emb[None, :], ref_matrix)[0]
            same_scores.append(sims[true_idx])
            other_sims = np.delete(sims, true_idx)
            diff_scores.extend(other_sims.tolist())

    if same_scores and diff_scores:
        print("\n--- ArcFace Benzerlik Özeti (train vs test) ---")
        print(f"Aynı kişi (Genuine)  : ort={np.mean(same_scores):.3f}  min={np.min(same_scores):.3f}  max={np.max(same_scores):.3f}")
        print(f"Farklı kişi (Impostor): ort={np.mean(diff_scores):.3f}  min={np.min(diff_scores):.3f}  max={np.max(diff_scores):.3f}")
        gap = np.mean(same_scores) - np.mean(diff_scores)
        print(f"Ayrım farkı (Gap)     : {gap:.3f}")

        if gap > 0.35 and (t_det / max(t_tot, 1)) > 0.90:
            print("\nSONUÇ: Veri seti ArcFace için UYGUN. Kompozit aşamasına geçebilirsin.")
        else:
            print("\nSONUÇ: Dikkat — tespit oranı düşük veya aynı/farklı kişi skorları birbirine yakın.")

    all_fails = t_fail + e_fail
    if all_fails:
        print(f"\nBaşarısız dosyalar (ilk 15 / toplam {len(all_fails)}):")
        for path, reason in all_fails[:15]:
            print(f"  - {path} ({reason})")


if __name__ == "__main__":
    main()