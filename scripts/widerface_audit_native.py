"""
Deney 1 Kol B (SCRFDNative) teknik denetimi.

Hiçbir mevcut dosyayı değiştirmez; çıktılar outputs/widerface/exp1_resolution/audit/ altına yazılır.

    python scripts/widerface_audit_native.py tensors      # giriş/çıkış tensörleri, ızgara boyutları
    python scripts/widerface_audit_native.py consistency  # Test A (640) ve Test B (512/640/1024/kaynak, öteleme)
    python scripts/widerface_audit_native.py large        # Test C: ≥450 px yüzlerin kaçırılma nedenleri + örnek görseller
    python scripts/widerface_audit_native.py sweep        # Test C ek: aynı yüzler farklı ağ boyutlarında (yalnızca fm.SCRFD)

Karşılaştırma için üç bağımsız uygulama kullanılır:
  fm.SCRFD        projedeki mevcut uygulama (yoklama sistemi; değiştirilmedi)
  SCRFDNative     Kol B uygulaması (widerface_experiment.py)
  upstream_*      resmî InsightFace scrfd.py forward() adımlarının birebir kopyası (aşağıda)
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import face_models as fm
import widerface_data as wd
from widerface_detect import EVAL_SCORE_THRESHOLD, NMS_THRESHOLD, RESULTS_DIR, read_prediction
from widerface_eval import load_ground_truth, overlap_matrix
from widerface_experiment import EXP1, PAD_MULTIPLE, SCRFDNative

OUT = RESULTS_DIR / EXP1 / "audit"
OP = 0.5            # yoklama sistemindeki skor eşiği
SEED = 2026
LARGE = 450         # incelenen büyük yüz sınırı (GT uzun kenarı, px)
STRIDES = (8, 16, 32)
GT_COLOR, A_COLOR, B_COLOR = (122, 175, 27), (214, 120, 42), (52, 104, 235)  # BGR: yeşil, mavi, turuncu


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------

def load_image(im):
    path = wd.image_dir("val") / im["file"]
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Görüntü okunamadı: {path}")
    return img


def letterbox(image, size):
    """fm.SCRFD.detect içindeki adımların aynısı."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:resized.shape[0], :resized.shape[1]] = resized
    return canvas, scale


def pad32(image):
    h, w = image.shape[:2]
    H, W = math.ceil(h / PAD_MULTIPLE) * PAD_MULTIPLE, math.ceil(w / PAD_MULTIPLE) * PAD_MULTIPLE
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[:h, :w] = image
    return canvas


def dets_array(dets, scale=1.0):
    """[{"box","score"}] -> (N,5) [x1,y1,x2,y2,score]"""
    if not dets:
        return np.zeros((0, 5))
    return np.array([[*(np.asarray(d["box"]) / scale), d["score"]] for d in dets])


def xyxy_to_xywh(b):
    return np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])


# --------------------------------------------------------------------------
# Resmî InsightFace çözümü (python-package/insightface/model_zoo/scrfd.py, forward)
# --------------------------------------------------------------------------

def distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def upstream_forward(session, canvas):
    """Bütün çapaları eşiksiz döndürür: her seviye için (skor, kutu, merkez). Girdi: dolgulu tuval."""
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    H, W = canvas.shape[:2]
    blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (W, H), (127.5, 127.5, 127.5), swapRB=True)
    net_outs = session.run(output_names, {input_name: blob})
    input_height, input_width = blob.shape[2], blob.shape[3]
    fmc, num_anchors = 3, 2
    levels = []
    for idx, stride in enumerate(STRIDES):
        scores = net_outs[idx]
        bbox_preds = net_outs[idx + fmc] * stride
        height, width = input_height // stride, input_width // stride
        anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        anchor_centers = (anchor_centers * stride).reshape((-1, 2))
        anchor_centers = np.stack([anchor_centers] * num_anchors, axis=1).reshape((-1, 2))
        if len(anchor_centers) != len(scores):
            raise AssertionError(f"stride {stride}: çapa {len(anchor_centers)} ≠ çıktı {len(scores)}")
        levels.append({"stride": stride, "grid": (height, width), "scores": scores.reshape(-1),
                       "boxes": distance2bbox(anchor_centers, bbox_preds), "centers": anchor_centers})
    return levels


def upstream_detect(session, canvas, threshold=EVAL_SCORE_THRESHOLD, nms=NMS_THRESHOLD):
    """Resmî çözüm + deneydeki NMS (cv2.dnn.NMSBoxes, 0.4). (N,5) xyxy+skor, skora göre azalan."""
    levels = upstream_forward(session, canvas)
    s = np.concatenate([lv["scores"] for lv in levels])
    b = np.concatenate([lv["boxes"] for lv in levels])
    keep = s >= threshold
    s, b = s[keep], b[keep]
    if len(s) == 0:
        return np.zeros((0, 5))
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b]
    kept = cv2.dnn.NMSBoxes(xywh, s.tolist(), threshold, nms)
    kept = sorted(np.asarray(kept).reshape(-1), key=lambda k: -s[k])
    return np.column_stack([b[kept], s[kept]]).astype(np.float64)


MAX_DIFF = {"value": 0.0}


def same(a, b, atol=1e-3):
    """Aynı tespit sayısı, aynı sıra, koordinat/skor farkı ≤ atol (float32/float64 bölme farkı için)."""
    if a.shape != b.shape:
        return False
    if a.size:
        MAX_DIFF["value"] = max(MAX_DIFF["value"], float(np.abs(a - b).max()))
    return bool(np.allclose(a, b, atol=atol, rtol=0))


# --------------------------------------------------------------------------
# 1. Tensörler
# --------------------------------------------------------------------------

def cmd_tensors(_):
    ort.set_default_logger_severity(3)
    s = ort.InferenceSession(str(fm.DETECTOR_PATH), providers=["CPUExecutionProvider"])
    res = {"model": str(fm.DETECTOR_PATH.relative_to(fm.ROOT)),
           "input": [{"name": i.name, "shape": [str(v) for v in i.shape], "type": i.type} for i in s.get_inputs()],
           "outputs_declared": [{"name": o.name, "shape": [str(v) for v in o.shape]} for o in s.get_outputs()],
           "sizes": []}
    for W, H in ((640, 640), (512, 512), (1024, 1024), (1024, 704), (1024, 768), (704, 1024),
                 (650, 650), (1000, 700)):
        out = s.run(None, {s.get_inputs()[0].name: np.zeros((1, 3, H, W), np.float32)})
        row = {"W": W, "H": H, "multiple_of_32": W % 32 == 0 and H % 32 == 0, "levels": []}
        for i, stride in enumerate(STRIDES):
            n = out[i].shape[0]
            exp_floor = (H // stride) * (W // stride) * 2
            row["levels"].append({"stride": stride, "scores": list(out[i].shape), "boxes": list(out[i + 3].shape),
                                  "kps": list(out[i + 6].shape), "expected_HW_floor": exp_floor,
                                  "match": n == exp_floor and out[i + 3].shape[0] == n and out[i + 6].shape[0] == n})
        row["all_match"] = all(lv["match"] for lv in row["levels"])
        res["sizes"].append(row)
        print(f"{W}x{H} (32 katı: {row['multiple_of_32']}): " +
              ", ".join(f"s{lv['stride']} {lv['scores'][0]} (beklenen {lv['expected_HW_floor']})" for lv in row["levels"]) +
              f" -> {'UYUMLU' if row['all_match'] else 'UYUMSUZ'}")
    write_json("tensors.json", res)


# --------------------------------------------------------------------------
# 2. Tutarlılık: Test A (640) ve Test B (değişken boyutlar, öteleme)
# --------------------------------------------------------------------------

def cmd_consistency(args):
    images = load_ground_truth()
    rng = random.Random(SEED)
    fixed = {n: fm.SCRFD(input_size=n, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
             for n in (512, 640, 1024)}
    native = SCRFDNative()
    session = native.session
    res = {}

    # Test A: 640 girişte Kol A ile Kol B (ve resmî çözüm) birebir aynı mı?
    sample = rng.sample(range(len(images)), args.n_a)
    eq_ab = eq_au = 0
    n_dets = 0
    t0 = time.time()
    for k, idx in enumerate(sample):
        img = load_image(images[idx])
        a = dets_array(fixed[640].detect(img))
        canvas, scale = letterbox(img, 640)
        b = dets_array(native.detect(canvas), scale)
        u = upstream_detect(session, canvas)
        u[:, :4] /= scale
        eq_ab += same(a, b)
        eq_au += same(a, u)
        n_dets += len(a)
        if (k + 1) % 50 == 0:
            print(f"  Test A {k + 1}/{len(sample)} ({time.time() - t0:.0f} s)")
    res["test_a_640"] = {"images": len(sample), "detections_compared": n_dets,
                         "identical_A_vs_B": eq_ab, "identical_A_vs_upstream": eq_au}
    print(f"Test A: {len(sample)} görüntü, {n_dets} tespit; Kol A = Kol B birebir: {eq_ab}/{len(sample)}; "
          f"Kol A = resmî çözüm: {eq_au}/{len(sample)}")

    # Test B: farklı girdi boyutları
    with_easy = [i for i, im in enumerate(images) if len(im["valid"]["easy"]) > 0]
    sample = rng.sample(with_easy, args.n_b)
    rows = {f"{n}x{n}": {"identical_fm_vs_native": 0, "identical_native_vs_upstream": 0, "faces": 0,
                         "found_op": 0, "ious": []} for n in (512, 640, 1024)}
    rows["kaynak (32 katı)"] = {"identical_native_vs_upstream": 0, "faces": 0, "found_op": 0, "ious": [],
                                "match_vs_fm1024": [], "shapes": set()}
    shift = {"aligned (96, 64)": {"pairs": 0, "iou>0.99": 0, "max_abs_err": 0.0},
             "unaligned (50, 30)": {"pairs": 0, "iou>0.9": 0, "ious": []}}
    t0 = time.time()
    for k, idx in enumerate(sample):
        im = images[idx]
        img = load_image(im)
        gt = im["boxes"]
        easy = im["valid"]["easy"]
        for n in (512, 640, 1024):
            r = rows[f"{n}x{n}"]
            a = dets_array(fixed[n].detect(img))
            canvas, scale = letterbox(img, n)
            b = dets_array(native.detect(canvas), scale)
            u = upstream_detect(session, canvas)
            u[:, :4] /= scale
            r["identical_fm_vs_native"] += same(a, b)
            r["identical_native_vs_upstream"] += same(b, u)
            localization(r, b, gt, easy)
        # Kaynak boyut (Kol B'nin gerçek kullanımı, kare olmayan girdi)
        r = rows["kaynak (32 katı)"]
        b = dets_array(native.detect(img))
        r["shapes"].add(native.last_input)
        u = upstream_detect(session, pad32(img))
        r["identical_native_vs_upstream"] += same(b, u)
        localization(r, b, gt, easy)
        if img.shape[1] == 1024:  # 1024 genişlikte görüntüde fm.SCRFD(1024) ölçeği 1'dir; yalnızca dolgu farklı
            f = dets_array(fixed[1024].detect(img))
            r["match_vs_fm1024"].append(match_rate(b[b[:, 4] >= OP], f[f[:, 4] >= OP]))
        # Öteleme: görüntü sağa/aşağı kaydırılınca tespitler aynı miktarda kaymalı
        base = b[b[:, 4] >= OP]
        for key, (dx, dy) in (("aligned (96, 64)", (96, 64)), ("unaligned (50, 30)", (50, 30))):
            shifted = np.zeros((img.shape[0] + dy, img.shape[1] + dx, 3), np.uint8)
            shifted[dy:, dx:] = img
            s = dets_array(native.detect(shifted))
            s = s[s[:, 4] >= EVAL_SCORE_THRESHOLD]
            s[:, [0, 2]] -= dx
            s[:, [1, 3]] -= dy
            for det in base:
                if len(s) == 0:
                    continue
                iou = iou_xyxy(det[None, :4], s[:, :4])[0]
                j = int(iou.argmax())
                shift[key]["pairs"] += 1
                if key.startswith("aligned"):
                    shift[key]["iou>0.99"] += int(iou[j] > 0.99)
                    shift[key]["max_abs_err"] = max(shift[key]["max_abs_err"], float(np.abs(det[:4] - s[j, :4]).max()))
                else:
                    shift[key]["iou>0.9"] += int(iou[j] > 0.9)
                    shift[key]["ious"].append(float(iou[j]))
        if (k + 1) % 10 == 0:
            print(f"  Test B {k + 1}/{len(sample)} ({time.time() - t0:.0f} s)")

    out = {}
    for key, r in rows.items():
        o = {"images": len(sample), "easy_faces": r["faces"],
             "easy_recall_op_iou05": r["found_op"] / max(r["faces"], 1),
             "median_iou_found": float(np.median(r["ious"])) if r["ious"] else None,
             "identical_native_vs_upstream": r["identical_native_vs_upstream"]}
        if "identical_fm_vs_native" in r:
            o["identical_fm_vs_native"] = r["identical_fm_vs_native"]
        if "match_vs_fm1024" in r:
            m = np.array(r["match_vs_fm1024"])
            o["native_vs_fm1024_same_scale"] = {"images": len(m), "detections": int(m[:, 1].sum()),
                                                "matched_iou>0.95": int(m[:, 0].sum())}
            o["input_shapes_seen"] = sorted(f"{w}x{h}" for w, h in r["shapes"])
        out[key] = o
        print(f"Test B {key}: " + json.dumps({k: v for k, v in o.items() if k != "input_shapes_seen"}, ensure_ascii=False))
    for key, v in shift.items():
        if "ious" in v:
            v["median_iou"] = float(np.median(v["ious"])) if v["ious"] else None
            del v["ious"]
        print(f"Öteleme {key}: {v}")
    res["test_b_sizes"] = out
    res["test_b_translation"] = shift
    res["max_abs_diff_between_implementations"] = MAX_DIFF["value"]
    print(f"Uygulamalar arası en büyük sayısal fark: {MAX_DIFF['value']:.2e}")
    write_json("consistency.json", res)


def iou_xyxy(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    ua = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :] - inter
    return inter / np.maximum(ua, 1e-12)


def match_rate(a, b):
    """a'daki tespitlerden b'de IoU > 0.95 eşi olanların sayısı, a'nın boyu."""
    if len(a) == 0:
        return (0, 0)
    if len(b) == 0:
        return (0, len(a))
    return (int((iou_xyxy(a[:, :4], b[:, :4]).max(axis=1) > 0.95).sum()), len(a))


def localization(r, dets, gt, valid):
    """Easy yüzleri: skor ≥ 0.5 tespitle resmî IoU ≥ 0.5 bulunuyor mu; bulunanların IoU'su."""
    if len(valid) == 0:
        return
    d = dets[dets[:, 4] >= OP]
    r["faces"] += len(valid)
    if len(d) == 0:
        return
    o = overlap_matrix(xyxy_to_xywh(d[:, :4]), gt[valid])
    best = o.max(axis=0)
    r["found_op"] += int((best >= 0.5).sum())
    r["ious"].extend(best[best >= 0.5].tolist())


# --------------------------------------------------------------------------
# 3. Test C: büyük yüzler
# --------------------------------------------------------------------------

CATEGORIES = ["bulundu", "esik_alti", "nms", "konum", "tespit_yok"]
CATEGORY_TEXT = {"bulundu": "bulundu (skor ≥ 0.5, IoU ≥ 0.5)",
                 "esik_alti": "kutu doğru, skor 0.5 altında (eşik kaybı)",
                 "nms": "NMS öncesinde doğru kutu var, NMS eledi",
                 "konum": "yakın kutu var, IoU < 0.5 (konum/ölçek hatası)",
                 "tespit_yok": "hiç aday yok (IoU ≥ 0.1, skor ≥ 0.02)"}


def arm_candidates(session, img, arm):
    """Bütün çapalar, eşiksiz: N×8 [x1,y1,x2,y2, skor, stride, çapa_cx, çapa_cy], orijinal koordinatta."""
    if arm == "A":
        canvas, scale = letterbox(img, 640)
    else:
        canvas, scale = pad32(img), 1.0
    levels = upstream_forward(session, canvas)
    cand = np.concatenate([np.column_stack([lv["boxes"] / scale, lv["scores"], np.full(len(lv["scores"]), lv["stride"]),
                                            lv["centers"] / scale]) for lv in levels])
    return cand, canvas, scale, levels


def nms_post(cand):
    c = cand[cand[:, 4] >= EVAL_SCORE_THRESHOLD]
    if len(c) == 0:
        return np.zeros((0, 6))
    xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in c[:, :4]]
    kept = cv2.dnn.NMSBoxes(xywh, c[:, 4].tolist(), EVAL_SCORE_THRESHOLD, NMS_THRESHOLD)
    kept = sorted(np.asarray(kept).reshape(-1), key=lambda k: -c[k, 4])
    return c[kept]


def classify(g_xywh, post, cand):
    info = {}
    if len(post):
        o = overlap_matrix(xyxy_to_xywh(post[:, :4]), g_xywh[None])[:, 0]
        hit = o >= 0.5
        if (hit & (post[:, 4] >= OP)).any():
            return "bulundu", info
        if hit.any():
            info["best_score_iou05"] = float(post[hit, 4].max())
            return "esik_alti", info
    c = cand[cand[:, 4] >= EVAL_SCORE_THRESHOLD]
    if len(c):
        o = overlap_matrix(xyxy_to_xywh(c[:, :4]), g_xywh[None])[:, 0]
        if (o >= 0.5).any():
            info["best_score_iou05_prenms"] = float(c[o >= 0.5, 4].max())
            return "nms", info
        if (o >= 0.1).any():
            j = int(np.argmax(np.where(o >= 0.1, c[:, 4], -1)))
            bw, bh = c[j, 2] - c[j, 0], c[j, 3] - c[j, 1]
            info.update(near_iou=float(o[j]), near_score=float(c[j, 4]),
                        near_size_ratio=float(max(bw, bh) / max(g_xywh[2], g_xywh[3])))
            return "konum", info
    return "tespit_yok", info


def cmd_large(args):
    images = load_ground_truth()
    session = fm.SCRFD(input_size=640).session
    saved = {"A": RESULTS_DIR / "scrfd10g_640_val" / "predictions",
             "B": RESULTS_DIR / EXP1 / "B_native_s100" / "predictions"}
    faces, consistency = [], {"A": [0, 0], "B": [0, 0]}
    examples = []
    targets = [(i, [g for g in im["valid"]["hard"] if max(im["boxes"][g, 2], im["boxes"][g, 3]) >= LARGE])
               for i, im in enumerate(images)]
    targets = [(i, gs) for i, gs in targets if gs]
    print(f"≥{LARGE} px Hard yüz: {sum(len(g) for _, g in targets)} ({len(targets)} görüntü)")
    t0 = time.time()
    for k, (idx, gs) in enumerate(targets):
        im = images[idx]
        img = load_image(im)
        per_arm = {}
        for arm in ("A", "B"):
            cand, canvas, scale, levels = arm_candidates(session, img, arm)
            post = nms_post(cand)
            # Yeniden üretilen tespitler deneyde kaydedilenlerle aynı mı? (dosya %.2f / %.5f yazılır)
            sv = read_prediction(saved[arm] / f"{im['event']}/{im['name']}.txt")
            mine = np.column_stack([xyxy_to_xywh(post[:, :4]), post[:, 4]]) if len(post) else np.zeros((0, 5))
            ok = sv.shape == mine.shape and np.allclose(np.sort(sv, axis=0), np.sort(mine, axis=0), atol=0.006)
            consistency[arm][0] += ok
            consistency[arm][1] += 1
            per_arm[arm] = (cand, post, scale, canvas.shape[:2])
        for g in gs:
            box = im["boxes"][g]
            row = {"image": im["file"], "gt_index": int(g), "x": box[0], "y": box[1], "w": box[2], "h": box[3],
                   "size": float(max(box[2], box[3])), "img_w": img.shape[1], "img_h": img.shape[0],
                   "touches_border": bool(box[0] <= 1 or box[1] <= 1 or box[0] + box[2] >= img.shape[1] - 2
                                          or box[1] + box[3] >= img.shape[0] - 2)}
            for arm in ("A", "B"):
                cand, post, scale, (H, W) = per_arm[arm]
                cat, info = classify(box, post, cand)
                row[f"{arm}_net_size"] = row["size"] * scale
                row[f"{arm}_input"] = f"{W}x{H}"
                row[f"{arm}_category"] = cat
                for key, v in info.items():
                    row[f"{arm}_{key}"] = v
                # Çapa merkezi GT kutusunun içinde olan çapalardaki en yüksek ham skor, seviye başına
                inside = ((cand[:, 6] >= box[0]) & (cand[:, 6] <= box[0] + box[2]) &
                          (cand[:, 7] >= box[1]) & (cand[:, 7] <= box[1] + box[3]))
                for stride in STRIDES:
                    sel = inside & (cand[:, 5] == stride)
                    row[f"{arm}_maxscore_s{stride}"] = float(cand[sel, 4].max()) if sel.any() else float("nan")
                # Yüzle en iyi örtüşen aday (eşiksiz) ve seviyesi
                o = overlap_matrix(xyxy_to_xywh(cand[:, :4]), box[None])[:, 0]
                j = int(o.argmax())
                row[f"{arm}_best_iou_any"] = float(o[j])
                row[f"{arm}_best_iou_any_score"] = float(cand[j, 4])
                row[f"{arm}_best_iou_any_stride"] = int(cand[j, 5])
            faces.append(row)
            if row["B_category"] != "bulundu":
                examples.append((idx, g, row))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(targets)} görüntü ({time.time() - t0:.0f} s)")

    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in faces for k in r))
    with open(OUT / "large_faces.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(faces)

    summary = {"faces": len(faces), "images": len(targets),
               "reproduced_saved_predictions": {arm: f"{v[0]}/{v[1]}" for arm, v in consistency.items()},
               "categories": {}, "stride_of_best_candidate": {}, "max_anchor_score_inside_face_median": {},
               "touches_border": int(sum(r["touches_border"] for r in faces)),
               "net_size_median": {arm: float(np.median([r[f"{arm}_net_size"] for r in faces])) for arm in ("A", "B")}}
    for arm in ("A", "B"):
        summary["categories"][arm] = {c: int(sum(r[f"{arm}_category"] == c for r in faces)) for c in CATEGORIES}
        summary["stride_of_best_candidate"][arm] = {str(s): int(sum(r[f"{arm}_best_iou_any_stride"] == s for r in faces))
                                                    for s in STRIDES}
        summary["max_anchor_score_inside_face_median"][arm] = {
            str(s): float(np.median([r[f"{arm}_maxscore_s{s}"] for r in faces])) for s in STRIDES}
    missed_b = [r for r in faces if r["B_category"] != "bulundu"]
    summary["B_missed_but_A_found"] = int(sum(r["A_category"] == "bulundu" for r in missed_b))
    summary["B_missed_touching_border"] = int(sum(r["touches_border"] for r in missed_b))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    write_json("large_faces_summary.json", summary)
    draw_examples(images, session, examples, args.examples)


def draw_examples(images, session, examples, limit):
    """Kol B'de kaçırılan büyük yüzler: sol Kol A, sağ Kol B; GT yeşil, tespitler (skor ≥ 0.5) kol renginde,
    Kol B'nin yüzle en iyi örtüşen adayı kesikli çizgiyle ve skoruyla."""
    out = OUT / "examples"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    chosen = rng.sample(examples, min(limit, len(examples)))
    index = []
    for idx, g, row in chosen:
        im = images[idx]
        img = load_image(im)
        panels = []
        for arm, color in (("A", A_COLOR), ("B", B_COLOR)):
            cand, _, scale, _ = arm_candidates(session, img, arm)
            post = nms_post(cand)
            p = img.copy()
            for gi in im["valid"]["hard"]:
                x, y, w, h = im["boxes"][gi]
                cv2.rectangle(p, (int(x), int(y)), (int(x + w), int(y + h)), GT_COLOR, 3 if gi == g else 1)
            for d in post[post[:, 4] >= OP]:
                cv2.rectangle(p, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), color, 3)
                cv2.putText(p, f"{d[4]:.2f}", (int(d[0]), max(int(d[1]) - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            o = overlap_matrix(xyxy_to_xywh(cand[:, :4]), im["boxes"][g][None])[:, 0]
            j = int(o.argmax())
            dashed_rect(p, cand[j, :4], color)
            label = (f"Kol {arm}: yuz {row['size']:.0f}px -> agda {row[f'{arm}_net_size']:.0f}px | "
                     f"{row[f'{arm}_category']} | en iyi aday IoU {o[j]:.2f} skor {cand[j, 4]:.3f} s{int(cand[j, 5])}")
            p = cv2.copyMakeBorder(p, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(p, label, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2)
            panels.append(p)
        sep = np.full((panels[0].shape[0], 12, 3), 255, np.uint8)
        canvas = np.hstack([panels[0], sep, panels[1]])
        scale = 1600 / canvas.shape[1]
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        name = f"{Path(im['file']).stem}_gt{g}.jpg"
        cv2.imwrite(str(out / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        index.append({"file": name, "image": im["file"], "gt_index": g, "size": row["size"],
                      "A": row["A_category"], "B": row["B_category"]})
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    print(f"{len(index)} örnek görsel: {out}")


def dashed_rect(img, b, color, dash=14):
    x1, y1, x2, y2 = [int(v) for v in b]
    for a, c in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(math.hypot(c[0] - a[0], c[1] - a[1]))
        for s in range(0, length, 2 * dash):
            e = min(s + dash, length)
            p = (int(a[0] + (c[0] - a[0]) * s / max(length, 1)), int(a[1] + (c[1] - a[1]) * s / max(length, 1)))
            q = (int(a[0] + (c[0] - a[0]) * e / max(length, 1)), int(a[1] + (c[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, p, q, color, 2)


# --------------------------------------------------------------------------
# 4. Ölçek taraması (yalnızca projedeki değiştirilmemiş fm.SCRFD)
# --------------------------------------------------------------------------

SWEEP_SIZES = (320, 480, 640, 800, 960, 1024, 1280, 1536)
SWEEP_MIN_FACE = 300
NET_BINS = (0, 100, 200, 300, 400, 450, 500, 600, 800, 10_000)


def cmd_sweep(_):
    images = load_ground_truth()
    targets = [(i, [g for g in im["valid"]["hard"] if max(im["boxes"][g, 2], im["boxes"][g, 3]) >= SWEEP_MIN_FACE])
               for i, im in enumerate(images)]
    targets = [(i, gs) for i, gs in targets if gs]
    detectors = {n: fm.SCRFD(input_size=n, score_threshold=EVAL_SCORE_THRESHOLD, nms_threshold=NMS_THRESHOLD)
                 for n in SWEEP_SIZES}
    print(f"≥{SWEEP_MIN_FACE} px Hard yüz: {sum(len(g) for _, g in targets)} ({len(targets)} görüntü) × "
          f"{len(SWEEP_SIZES)} girdi boyutu")
    rows = []
    t0 = time.time()
    for k, (idx, gs) in enumerate(targets):
        im = images[idx]
        img = load_image(im)
        for n, det in detectors.items():
            d = dets_array(det.detect(img))
            d = d[d[:, 4] >= OP]
            scale = n / max(img.shape[:2])
            o = overlap_matrix(xyxy_to_xywh(d[:, :4]), im["boxes"][gs]) if len(d) else np.zeros((0, len(gs)))
            for j, g in enumerate(gs):
                size = float(max(im["boxes"][g, 2], im["boxes"][g, 3]))
                rows.append({"image": im["file"], "gt_index": int(g), "orig_size": size, "input_size": n,
                             "net_size": size * scale, "found": int(len(d) > 0 and o[:, j].max() >= 0.5),
                             "best_iou": float(o[:, j].max()) if len(d) else 0.0})
        if (k + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {k + 1}/{len(targets)} görüntü ({el:.0f} s, kalan ≈ {el / (k + 1) * (len(targets) - k - 1) / 60:.1f} dk)")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scale_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    net = np.array([r["net_size"] for r in rows])
    found = np.array([r["found"] for r in rows])
    orig = np.array([r["orig_size"] for r in rows])
    table = []
    for group, (lo_o, hi_o) in (("300–449 px", (300, 450)), ("≥450 px", (450, 1e9)), ("hepsi", (0, 1e9))):
        for lo, hi in zip(NET_BINS[:-1], NET_BINS[1:]):
            sel = (net >= lo) & (net < hi) & (orig >= lo_o) & (orig < hi_o)
            if sel.sum() >= 10:
                table.append({"orig_group": group, "net_lo": lo, "net_hi": hi if hi < 10_000 else None,
                              "faces": int(sel.sum()), "recall_op": float(found[sel].mean())})
    # Eşleştirilmiş: aynı yüz 640 girdide bulunup 1024 girdide kaçırılıyor mu?
    by_face = {}
    for r in rows:
        by_face.setdefault((r["image"], r["gt_index"]), {})[r["input_size"]] = r
    paired = {"faces": 0, "found640_missed1024": 0, "missed640_found1024": 0, "both": 0, "neither": 0}
    for f in by_face.values():
        if f[1024]["net_size"] < LARGE:   # yalnızca 1024'te ağda ≥450 px olan yüzler
            continue
        paired["faces"] += 1
        a, b = f[640]["found"], f[1024]["found"]
        paired["both" if a and b else "neither" if not a and not b else
               "found640_missed1024" if a else "missed640_found1024"] += 1
    res = {"input_sizes": SWEEP_SIZES, "faces": len(by_face), "images": len(targets), "bins": table,
           "paired_640_vs_1024_net_ge_450": paired, "implementation": "face_models.SCRFD (değiştirilmedi)"}
    for t in table:
        print(f"  {t['orig_group']:10s} ağda {t['net_lo']}–{t['net_hi'] or '∞'} px: n={t['faces']:4d} "
              f"recall {100 * t['recall_op']:.1f}")
    print("Eşleştirilmiş 640 ↔ 1024:", paired)
    write_json("scale_sweep.json", res)
    plot_sweep(table)


def plot_sweep(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from widerface_eval import TEXT, TEXT_2, style_axes
    colors = {"300–449 px": "#2a78d6", "≥450 px": "#eb6834"}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for group, color in colors.items():
        t = [r for r in table if r["orig_group"] == group]
        x = [(r["net_lo"] + (r["net_hi"] or 1000)) / 2 for r in t]
        y = [100 * r["recall_op"] for r in t]
        ax.plot(x, y, marker="o", color=color, linewidth=2, markersize=7, label=f"orijinal yüz {group}")
    ax.axvline(512, color=TEXT_2, linewidth=1, linestyle=":")
    ax.text(525, 70, "en büyük çapa boyutu\n(512 px, stride 32;\nscrfd_10g_bnkps.py)", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Ağ girdisindeki yüz boyutu (uzun kenar, px)", color=TEXT)
    ax.set_ylabel("Recall @ skor ≥ 0.5, IoU ≥ 0.5 (%)", color=TEXT)
    ax.set_title("Aynı yüzler, farklı girdi boyutları (fm.SCRFD, 320–1536)", color=TEXT, fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "scale_sweep.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------

def write_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=lambda o: o.item()
                                       if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(f"-> {OUT / name}")


def main():
    ort.set_default_logger_severity(3)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tensors").set_defaults(fn=cmd_tensors)
    c = sub.add_parser("consistency")
    c.add_argument("--n-a", type=int, default=200)
    c.add_argument("--n-b", type=int, default=50)
    c.set_defaults(fn=cmd_consistency)
    lg = sub.add_parser("large")
    lg.add_argument("--examples", type=int, default=8)
    lg.set_defaults(fn=cmd_large)
    sub.add_parser("sweep").set_defaults(fn=cmd_sweep)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
