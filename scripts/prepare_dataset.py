"""
Faz 1 — ICFD fotoğraflarını reference / validation / test olarak ayırır.

Fotoğraflar taşınmaz; hangi fotoğrafın hangi amaçla kullanılacağı
data/splits/ altındaki CSV dosyalarına yazılır.

Benzer karelerin farklı gruplara düşmemesi için dosya adlarındaki
oturum bilgisi kullanılır:
  Gallery: sub01_0048.jpg  -> oturum "sub01",  kare 48
           sub01t_0596.jpg -> oturum "sub01t", kare 596
  Probe:   0959_4416.jpg   -> kayıt  "0959",   kare 4416

Kullanım:
    python scripts/prepare_dataset.py
"""

import csv
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "data" / "raw" / "ICFD_Samples"
SPLITS_DIR = ROOT / "data" / "splits"

REGISTERED_IDS = [f"{i:02d}" for i in range(1, 9)]  # 01–08
UNKNOWN_IDS = ["09", "10"]

# Gallery: [referans | doğrulama | kompozit] blokları, oturum + kare sırasına göre
GALLERY_REFERENCE = 10
GALLERY_VALIDATION = 2
GALLERY_COMPOSITE = 8

# Probe: doğrulama bütün kayıt gruplarından seçilir, gerisi test
PROBE_VALIDATION = 5
PROBE_TEST = 15

FILENAME_RE = re.compile(r"^(?P<group>[A-Za-z0-9]+)_(?P<frame>\d+)\.jpg$", re.IGNORECASE)
CSV_FIELDS = [
    "student_id", "image_path", "split", "purpose",
    "source", "group_id", "frame", "is_registered",
]


def list_images(source, student_id):
    """Bir kişinin Gallery veya Probe görüntülerini (grup, kare) bilgisiyle döndürür."""
    folder = DATASET_DIR / source / student_id
    images = []
    for path in sorted(folder.glob("*.jpg")):
        match = FILENAME_RE.match(path.name)
        if match is None:
            raise ValueError(f"Beklenmeyen dosya adı: {path}")
        images.append({
            "path": path.relative_to(DATASET_DIR).as_posix(),
            "group": match["group"],
            "frame": int(match["frame"]),
        })
    return images


def split_gallery(images):
    """
    Gallery'yi referans / doğrulama / kompozit olarak böler.

    Görüntüler önce oturuma, sonra kare numarasına göre sıralanır ve ardışık
    bloklar hâlinde ayrılır. Büyük oturum başa (referansa) konduğu için
    kompozit fotoğrafları referanstan farklı bir oturumdan gelir.
    Eşitlikte "t" eki olmayan oturum referans olur.
    """
    sessions = defaultdict(list)
    for image in images:
        sessions[image["group"]].append(image)

    session_order = sorted(sessions, key=lambda s: (-len(sessions[s]), s.endswith("t"), s))
    ordered = [img for s in session_order for img in sorted(sessions[s], key=lambda i: i["frame"])]

    expected = GALLERY_REFERENCE + GALLERY_VALIDATION + GALLERY_COMPOSITE
    if len(ordered) != expected:
        raise ValueError(f"Gallery'de {expected} görüntü bekleniyordu, {len(ordered)} bulundu")

    a = GALLERY_REFERENCE
    b = a + GALLERY_VALIDATION
    return ordered[:a], ordered[a:b], ordered[b:]


def split_probe(images):
    """
    Probe'u doğrulama / test olarak böler.

    Aynı kayıt grubundaki kareler birbirine çok benzediği için doğrulama
    setine bütün gruplar seçilir: toplamı tam PROBE_VALIDATION eden grup
    kombinasyonlarından en az gruplu olanı (eşitlikte en erken kayıtlar).
    Böyle bir kombinasyon yoksa tek bir grup kare sırasına göre bölünür.
    """
    groups = defaultdict(list)
    for image in images:
        groups[image["group"]].append(image)
    for members in groups.values():
        members.sort(key=lambda i: i["frame"])
    keys = sorted(groups)

    chosen = None
    for size in range(1, len(keys) + 1):
        for combo in combinations(keys, size):  # sözlük sırası = en erken kayıtlar önce
            if sum(len(groups[k]) for k in combo) == PROBE_VALIDATION:
                chosen = combo
                break
        if chosen:
            break

    if chosen:
        validation = [img for k in chosen for img in groups[k]]
    else:
        # Tam eşleşme yok: en büyük grubun ilk karelerini al, kalanlar teste gider
        largest = max(keys, key=lambda k: len(groups[k]))
        validation = groups[largest][:PROBE_VALIDATION]
        print(f"  UYARI: {images[0]['path']} için Probe grubu '{largest}' bölündü")

    validation_paths = {img["path"] for img in validation}
    test = [img for img in images if img["path"] not in validation_paths]

    if len(validation) != PROBE_VALIDATION or len(test) != PROBE_TEST:
        raise ValueError(f"Probe bölünmesi hatalı: {len(validation)}/{len(test)}")
    return validation, test


def make_rows(images, student_id, split, purpose, source):
    return [{
        "student_id": student_id,
        "image_path": img["path"],
        "split": split,
        "purpose": purpose,
        "source": source,
        "group_id": img["group"],
        "frame": img["frame"],
        "is_registered": int(student_id in REGISTERED_IDS),
    } for img in images]


def build_splits():
    splits = {"reference": [], "validation": [], "test": []}

    for student_id in REGISTERED_IDS + UNKNOWN_IDS:
        registered = student_id in REGISTERED_IDS
        g_ref, g_val, g_comp = split_gallery(list_images("Gallery", student_id))
        p_val, p_test = split_probe(list_images("Probe", student_id))

        if registered:
            splits["reference"] += make_rows(g_ref, student_id, "reference", "reference", "Gallery")
        else:
            # Kayıt dışı kişiler referansa girmez; bu blok bilinmeyen-kişi
            # eşiğini ayarlamak için doğrulamaya eklenir.
            splits["validation"] += make_rows(g_ref, student_id, "validation", "unknown_gallery_validation", "Gallery")

        splits["validation"] += make_rows(g_val, student_id, "validation", "gallery_validation", "Gallery")
        splits["validation"] += make_rows(p_val, student_id, "validation", "probe_validation", "Probe")
        splits["test"] += make_rows(g_comp, student_id, "test", "composite", "Gallery")
        splits["test"] += make_rows(p_test, student_id, "test", "probe_test", "Probe")

    return splits


def check_splits(splits):
    """Veri sızıntısı ve sayı kontrolleri. Kesin kurallar ihlal edilirse hata verir."""
    all_rows = [row for rows in splits.values() for row in rows]

    paths = [row["image_path"] for row in all_rows]
    assert len(paths) == len(set(paths)), "Bir fotoğraf birden fazla gruba atanmış"

    total = len(list(DATASET_DIR.glob("*/*/*.jpg")))
    assert len(paths) == total, f"{total} fotoğrafın {len(paths)} tanesi atanmış"

    assert all(row["student_id"] in REGISTERED_IDS for row in splits["reference"]), \
        "Kayıt dışı kişi referansa girmiş"

    # Referans oturumu kompozit fotoğraflarıyla paylaşılmamalı
    ref_sessions = {(r["student_id"], r["group_id"]) for r in splits["reference"]}
    comp_sessions = {(r["student_id"], r["group_id"]) for r in splits["test"] if r["purpose"] == "composite"}
    assert not ref_sessions & comp_sessions, f"Referans/kompozit oturum çakışması: {ref_sessions & comp_sessions}"

    # Uyarı düzeyinde: aynı oturum/kayıt grubu farklı splitlere düşmüş mü?
    group_splits = defaultdict(set)
    for row in all_rows:
        group_splits[(row["student_id"], row["source"], row["group_id"])].add(row["split"])
    shared = {k: v for k, v in group_splits.items() if len(v) > 1}
    return shared


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(splits, shared_groups):
    print("\nÖzet")
    print("-" * 60)
    for split, rows in splits.items():
        counts = defaultdict(int)
        for row in rows:
            counts[(row["purpose"], "kayıtlı" if row["is_registered"] else "kayıt dışı")] += 1
        print(f"{split}.csv: {len(rows)} kayıt")
        for (purpose, kind), n in sorted(counts.items()):
            print(f"    {purpose:<28} {kind:<11} {n}")

    print("\nBirden fazla splitte bulunan oturum/kayıt grupları")
    print("(farklı kareler, ama aynı çekim oturumu):")
    if not shared_groups:
        print("    yok")
    for (student_id, source, group), split_names in sorted(shared_groups.items()):
        print(f"    {student_id} {source:<7} {group:<7} -> {', '.join(sorted(split_names))}")


def main():
    if not DATASET_DIR.exists():
        raise SystemExit(f"Veri seti bulunamadı: {DATASET_DIR}")

    splits = build_splits()
    shared_groups = check_splits(splits)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        write_csv(rows, SPLITS_DIR / f"{split}.csv")

    print_summary(splits, shared_groups)
    print(f"\nCSV dosyaları yazıldı: {SPLITS_DIR}")


if __name__ == "__main__":
    main()
