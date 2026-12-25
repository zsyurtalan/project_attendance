"""
WIDER FACE veri seti: indirme, çıkarma, annotation okuma ve doğrulama.

Kaynak: resmî sayfa http://shuoyang1213.me/WIDERFACE/
    Görüntüler      -> sayfanın verdiği Hugging Face bağlantıları
    Annotation      -> wider_face_split.zip  (sitenin kendisinde)
    Değerlendirme   -> eval_tools.zip        (Easy/Medium/Hard .mat listeleri)

Test görüntülerinin ground truth'u yayımlanmıyor (sonuçlar yazarlara
gönderilerek değerlendiriliyor). Bu yüzden test seti indirilmez ve ölçümde
kullanılmaz. Ayrıca SCRFD (det_10g) WIDER train ile eğitildiği için ölçüm
yalnızca val setinde yapılır; train seti yalnızca istatistik ve görsel
inceleme içindir.

Kullanım:
    python scripts/widerface_data.py download    # eksik zip'leri indirir, SHA-256 doğrular
    python scripts/widerface_data.py extract     # zip'leri açar (var olan dosyaya dokunmaz)
    python scripts/widerface_data.py verify      # görüntü/annotation kontrolü ve istatistik

Klasör yapısı (data/raw/WIDER_FACE/):
    downloads/                      indirilen zip'ler + manifest.json
    WIDER_train/images/<olay>/*.jpg
    WIDER_val/images/<olay>/*.jpg
    annotations/wider_face_split/   wider_face_{train,val}_bbx_gt.txt, test dosya listesi
    annotations/eval_tools/         resmî MATLAB değerlendirme kodu ve ground_truth/*.mat
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIDER_DIR = ROOT / "data" / "raw" / "WIDER_FACE"
DOWNLOAD_DIR = WIDER_DIR / "downloads"
ANNOTATION_DIR = WIDER_DIR / "annotations"
REPORT_DIR = ROOT / "outputs" / "widerface" / "dataset"

HF = "https://huggingface.co/datasets/wider_face/resolve/main/data"
SITE = "http://shuoyang1213.me/WIDERFACE/support"

# sha256: Hugging Face'in X-Linked-ETag başlığından (dosyanın SHA-256 özeti).
# Site üzerindeki iki dosya için özet yayımlanmıyor; boyut kontrol edilir,
# özet manifest.json'a kaydedilir.
DOWNLOADS = {
    "WIDER_train.zip": {
        "url": f"{HF}/WIDER_train.zip", "size": 1465602149,
        "sha256": "e23b76129c825cafae8be944f65310b2e1ba1c76885afe732f179c41e5ed6d59",
        "extract_to": WIDER_DIR,
    },
    "WIDER_val.zip": {
        "url": f"{HF}/WIDER_val.zip", "size": 362752168,
        "sha256": "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
        "extract_to": WIDER_DIR,
    },
    "wider_face_split.zip": {
        "url": f"{SITE}/bbx_annotation/wider_face_split.zip", "size": 3591642, "sha256": None,
        "extract_to": ANNOTATION_DIR,
    },
    "eval_tools.zip": {
        "url": f"{SITE}/eval_script/eval_tools.zip", "size": 8447003, "sha256": None,
        "extract_to": ANNOTATION_DIR,
    },
}

SPLITS = ("train", "val")

# Annotation satırındaki öznitelikler (wider_face_split/readme.txt)
ATTRIBUTES = ("blur", "expression", "illumination", "invalid", "occlusion", "pose")
ATTRIBUTE_VALUES = {
    "blur": {0: "clear", 1: "normal", 2: "heavy"},
    "expression": {0: "typical", 1: "exaggerate"},
    "illumination": {0: "normal", 1: "extreme"},
    "invalid": {0: "valid", 1: "invalid"},
    "occlusion": {0: "no", 1: "partial", 2: "heavy"},
    "pose": {0: "typical", 1: "atypical"},
}


# --------------------------------------------------------------------------
# İndirme ve çıkarma
# --------------------------------------------------------------------------

def sha256_of(path, chunk=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def check_file(path, spec):
    """(geçerli mi, sha256, açıklama)"""
    size = path.stat().st_size
    if size != spec["size"]:
        return False, None, f"boyut {size}, beklenen {spec['size']}"
    digest = sha256_of(path)
    if spec["sha256"] and digest != spec["sha256"]:
        return False, digest, "SHA-256 uyuşmuyor"
    return True, digest, "tamam"


def fetch(url, dest):
    """Önce .part dosyasına yazar, bitince yeniden adlandırır; yarım dosya kalmaz."""
    part = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "widerface-eval/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done, last, start = 0, -1, time.time()
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            percent = int(100 * done / total) if total else 0
            if percent // 10 != last:
                last = percent // 10
                speed = done / max(time.time() - start, 1e-6) / 2**20
                print(f"    {dest.name}: %{percent} ({done / 2**20:.0f} MB, {speed:.1f} MB/s)", flush=True)
    part.rename(dest)


def download(names):
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DOWNLOAD_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    failed = []
    for name in names:
        spec = DOWNLOADS[name]
        dest = DOWNLOAD_DIR / name
        if dest.exists():
            ok, digest, note = check_file(dest, spec)
            print(f"[var] {name}: {note} — yeniden indirilmedi")
            if not ok:
                failed.append((name, f"mevcut dosya geçersiz ({note}); elle silip tekrar deneyin"))
                continue
        else:
            print(f"[indiriliyor] {name}  <-  {spec['url']}")
            try:
                fetch(spec["url"], dest)
            except Exception as error:  # ağ hatası: hangi dosyanın eksik olduğunu bildir
                failed.append((name, f"indirme hatası: {error}"))
                continue
            ok, digest, note = check_file(dest, spec)
            print(f"    doğrulama: {note}")
            if not ok:
                bad = dest.with_suffix(dest.suffix + ".bad")
                dest.rename(bad)
                failed.append((name, f"{note}; dosya {bad.name} olarak ayrıldı"))
                continue
        manifest[name] = {"url": spec["url"], "size": spec["size"], "sha256": digest}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if failed:
        print("\nEKSİK / HATALI DOSYALAR:")
        for name, reason in failed:
            print(f"    {name}: {reason}")
        sys.exit(1)
    print("\nBütün dosyalar indirildi ve doğrulandı.")


def extract(names):
    """Zip'i açar. Hedefte zaten olan dosyaların üzerine yazmaz."""
    for name in names:
        archive = DOWNLOAD_DIR / name
        if not archive.exists():
            raise SystemExit(f"Zip yok: {archive} — önce 'download' çalıştırın")
        target = DOWNLOADS[name]["extract_to"].resolve()
        written = skipped = 0
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                out = (target / member.filename).resolve()
                if not out.is_relative_to(target):  # zip içinden dışarı yazma girişimi
                    raise SystemExit(f"Güvensiz zip girdisi: {member.filename}")
                if member.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                if out.exists():
                    skipped += 1
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                written += 1
        print(f"{name}: {written} dosya yazıldı, {skipped} dosya zaten vardı -> {target}")


# --------------------------------------------------------------------------
# Annotation okuma (diğer script'ler kütüphane olarak kullanır)
# --------------------------------------------------------------------------

def annotation_file(split):
    return ANNOTATION_DIR / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"


def image_dir(split):
    return WIDER_DIR / f"WIDER_{split}" / "images"


def load_annotations(split):
    """
    wider_face_<split>_bbx_gt.txt dosyasını okur.

    Biçim (her görüntü için):
        <olay>/<dosya>.jpg
        <yüz sayısı N>
        N satır: x1 y1 w h blur expression illumination invalid occlusion pose
    Yüz sayısı 0 ise ardından tamamı sıfır olan BİR yer tutucu satır gelir;
    bu satır yüz değildir ve atlanmalıdır.

    Döndürür: [{"file": "0--Parade/....jpg", "event": "0--Parade",
               "boxes": [[x1, y1, w, h], ...], "attrs": [{...}, ...]}, ...]
    """
    lines = annotation_file(split).read_text(encoding="utf-8").split("\n")
    lines = [line.strip() for line in lines]
    records, i = [], 0
    while i < len(lines):
        if not lines[i]:
            i += 1
            continue
        name = lines[i]
        if not name.endswith(".jpg"):
            raise ValueError(f"{split}: satır {i + 1} bir dosya adı olmalı: {name!r}")
        count = int(lines[i + 1])
        rows = lines[i + 2:i + 2 + max(count, 1)]
        i += 2 + max(count, 1)
        boxes, attrs = [], []
        for row in rows[:count]:
            values = [int(v) for v in row.split()]
            if len(values) != 10:
                raise ValueError(f"{split}/{name}: 10 değer bekleniyordu: {row!r}")
            boxes.append(values[:4])
            attrs.append(dict(zip(ATTRIBUTES, values[4:])))
        records.append({"file": name, "event": name.split("/")[0], "boxes": boxes, "attrs": attrs})
    return records


# --------------------------------------------------------------------------
# Doğrulama
# --------------------------------------------------------------------------

def verify(splits):
    import cv2
    import numpy as np

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"splits": {}}
    for split in splits:
        records = load_annotations(split)
        folder = image_dir(split)
        on_disk = {p.relative_to(folder).as_posix() for p in folder.rglob("*.jpg")}
        annotated = [r["file"] for r in records]

        problems = {"missing_image": [], "unreadable_image": [], "duplicate_annotation": [],
                    "box_outside_image": [], "nonpositive_size": []}
        problems["duplicate_annotation"] = sorted(f for f, c in Counter(annotated).items() if c > 1)
        not_annotated = sorted(on_disk - set(annotated))

        widths, heights, face_sizes, faces_per_image = [], [], [], []
        attr_counts = {a: {} for a in ATTRIBUTES}
        zero_face_images = 0
        for n, record in enumerate(records):
            path = folder / record["file"]
            if record["file"] not in on_disk:
                problems["missing_image"].append(record["file"])
                continue
            image = cv2.imread(str(path))  # tam çözme: bozuk JPEG burada yakalanır
            if image is None:
                problems["unreadable_image"].append(record["file"])
                continue
            h, w = image.shape[:2]
            widths.append(w)
            heights.append(h)
            faces_per_image.append(len(record["boxes"]))
            zero_face_images += not record["boxes"]
            for (x, y, bw, bh), attr in zip(record["boxes"], record["attrs"]):
                for key, value in attr.items():
                    attr_counts[key][value] = attr_counts[key].get(value, 0) + 1
                if bw <= 0 or bh <= 0:
                    problems["nonpositive_size"].append(f"{record['file']} {[x, y, bw, bh]}")
                    continue
                face_sizes.append(max(bw, bh))
                # 1 piksel tolerans: annotation'lar tam sayıya yuvarlanmış
                if x < -1 or y < -1 or x + bw > w + 1 or y + bh > h + 1:
                    problems["box_outside_image"].append(f"{record['file']} {[x, y, bw, bh]} görüntü {w}x{h}")
            if (n + 1) % 2000 == 0:
                print(f"    {split}: {n + 1}/{len(records)} görüntü okundu", flush=True)

        sizes = np.array(face_sizes)
        fpi = np.array(faces_per_image)
        size_bins = {"<10 px": int((sizes < 10).sum()), "10-19 px": int(((sizes >= 10) & (sizes < 20)).sum()),
                     "20-49 px": int(((sizes >= 20) & (sizes < 50)).sum()),
                     "50-99 px": int(((sizes >= 50) & (sizes < 100)).sum()), ">=100 px": int((sizes >= 100).sum())}
        summary = {
            "annotation_file": annotation_file(split).relative_to(ROOT).as_posix(),
            "annotated_images": len(records),
            "images_on_disk": len(on_disk),
            "readable_images": len(widths),
            "images_without_annotation": len(not_annotated),
            "events": len({r["event"] for r in records}),
            "faces": int(sum(len(r["boxes"]) for r in records)),
            "zero_face_images": zero_face_images,
            "faces_per_image": {"mean": round(float(fpi.mean()), 2), "median": float(np.median(fpi)),
                                "max": int(fpi.max())},
            "image_width": {"min": min(widths), "max": max(widths),
                            "most_common": int(np.bincount(widths).argmax())},
            "image_height": {"min": min(heights), "max": max(heights), "median": float(np.median(heights))},
            "face_size_max_side_px": {"median": float(np.median(sizes)), "bins": size_bins},
            "attributes": {a: {ATTRIBUTE_VALUES[a].get(k, str(k)): v for k, v in sorted(c.items())}
                           for a, c in attr_counts.items()},
            "problem_counts": {k: len(v) for k, v in problems.items()},
        }
        report["splits"][split] = summary
        (REPORT_DIR / f"problems_{split}.json").write_text(
            json.dumps({"images_without_annotation": not_annotated, **problems}, indent=2, ensure_ascii=False),
            encoding="utf-8")

        print(f"\n== {split} ==")
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    (REPORT_DIR / "dataset_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print(f"\nRapor: {REPORT_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "extract", "verify"])
    parser.add_argument("--files", nargs="+", choices=list(DOWNLOADS), default=list(DOWNLOADS),
                        help="download/extract için dosyalar (varsayılan: hepsi)")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS), help="verify için")
    args = parser.parse_args()

    if args.command == "download":
        download(args.files)
    elif args.command == "extract":
        extract(args.files)
    else:
        verify(args.splits)


if __name__ == "__main__":
    main()
