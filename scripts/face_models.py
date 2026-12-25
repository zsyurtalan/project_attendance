"""
Yüz tespiti (SCRFD) ve yüz tanıma (ArcFace) modelleri.

insightface'in hazır "buffalo_l" modelleri kullanılır:
    det_10g.onnx    SCRFD-10GF, WIDER FACE ile eğitilmiş yüz tespit modeli
    w600k_r50.onnx  ArcFace ResNet-50, WebFace600K ile eğitilmiş tanıma modeli

insightface paketi yerine modeller doğrudan onnxruntime + OpenCV ile
çalıştırılır: paket opencv-python getirip projedeki opencv-contrib-python ile
çakışır; ayrıca her adım (ön işleme, çıktıların çözülmesi, hizalama) burada
açıkça görülebilir.

Modeller yoksa indirin ve iki dosyayı models/buffalo_l/ altına çıkarın:
    https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
Not: insightface modelleri yalnızca ticari olmayan araştırma amaçlı kullanılabilir.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "buffalo_l"
DETECTOR_PATH = MODEL_DIR / "det_10g.onnx"
EMBEDDER_PATH = MODEL_DIR / "w600k_r50.onnx"
MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

# ArcFace'in eğitimde kullandığı 112×112 hizalama şablonu: sol göz, sağ göz,
# burun ucu, ağzın sol ve sağ köşesi (görüntüye göre sol/sağ).
ARCFACE_TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], np.float32)
ARCFACE_SIZE = 112

SINGLE_FACE_PAD = 0.8  # sıkı kırpılmış fotoğraflarda yüzün bulunabilmesi için dolgu


def _session(path):
    if not Path(path).exists():
        raise SystemExit(f"Model dosyası yok: {path}\nİndirin: {MODEL_URL}")
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


# --------------------------------------------------------------------------
# SCRFD yüz tespiti
# --------------------------------------------------------------------------

class SCRFD:
    """
    SCRFD üç ölçekte (adım 8, 16, 32) her ızgara noktası için 2 çapa üretir.
    Her çapa için: yüz skoru, kutu kenarlarına uzaklıklar ve 5 yüz noktasının
    çapa merkezine göre konumu.
    """

    STRIDES = (8, 16, 32)
    ANCHORS_PER_CELL = 2

    def __init__(self, path=DETECTOR_PATH, input_size=640, score_threshold=0.5, nms_threshold=0.4):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

    def detect(self, image):
        """
        Döndürür: skor sırasına göre yüz listesi; her yüz
        {"box": [x1, y1, x2, y2], "score": float, "kps": (5, 2)} (orijinal görüntü pikselleri).
        """
        # En-boy oranını koruyarak kare girdiye sığdır (kalan kısım siyah)
        height, width = image.shape[:2]
        scale = self.input_size / max(height, width)
        resized = cv2.resize(image, (round(width * scale), round(height * scale)))
        canvas = np.zeros((self.input_size, self.input_size, 3), np.uint8)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (self.input_size, self.input_size),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(self.output_names, {self.input_name: blob})

        scores, boxes, keypoints = [], [], []
        levels = len(self.STRIDES)
        for i, stride in enumerate(self.STRIDES):
            score = outputs[i].reshape(-1)
            distances = outputs[i + levels].reshape(-1, 4) * stride
            offsets = outputs[i + 2 * levels].reshape(-1, 5, 2) * stride

            cells = self.input_size // stride
            ys, xs = np.mgrid[0:cells, 0:cells]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, self.ANCHORS_PER_CELL, axis=0)

            keep = score >= self.score_threshold
            c = centers[keep]
            d = distances[keep]
            boxes.append(np.hstack([c - d[:, :2], c + d[:, 2:]]))
            keypoints.append(c[:, None, :] + offsets[keep])
            scores.append(score[keep])

        scores = np.concatenate(scores)
        if len(scores) == 0:
            return []
        boxes = np.concatenate(boxes) / scale
        keypoints = np.concatenate(keypoints) / scale

        xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
        kept = cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.score_threshold, self.nms_threshold)
        kept = sorted(np.asarray(kept).reshape(-1), key=lambda k: -scores[k])
        return [{"box": boxes[k].tolist(), "score": float(scores[k]), "kps": keypoints[k]} for k in kept]


def detect_single_face(detector, image):
    """
    Tek yüzlü, sıkı kırpılmış fotoğraflar (ICFD Gallery) için: görüntü siyah
    dolguyla genişletilir, en yüksek skorlu yüz döndürülür (koordinatlar
    orijinal görüntüye göre). Yüz yoksa None.
    """
    pad = int(SINGLE_FACE_PAD * max(image.shape[:2]))
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    faces = detector.detect(padded)
    if not faces:
        return None
    face = faces[0]
    x1, y1, x2, y2 = face["box"]
    return {"box": [x1 - pad, y1 - pad, x2 - pad, y2 - pad], "score": face["score"], "kps": face["kps"] - pad}


# --------------------------------------------------------------------------
# ArcFace yüz tanıma
# --------------------------------------------------------------------------

def similarity_matrix(src, dst):
    """src noktalarını dst'ye taşıyan en küçük kareler benzerlik dönüşümü (Umeyama), 2×3."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    u, s, vt = np.linalg.svd(dst_c.T @ src_c / len(src))
    d = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1, 1] = -1
    rotation = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / (src_c ** 2).sum(axis=1).mean()
    return np.hstack([scale * rotation, (mu_dst - scale * rotation @ mu_src)[:, None]])


def align_face(image, kps):
    """5 yüz noktasını ArcFace şablonuna oturtup 112×112 hizalanmış yüz üretir."""
    matrix = similarity_matrix(kps, ARCFACE_TEMPLATE)
    return cv2.warpAffine(image, matrix, (ARCFACE_SIZE, ARCFACE_SIZE), borderValue=0)


class ArcFace:
    """Hizalanmış yüzü L2-normalize edilmiş 512 boyutlu vektöre (embedding) çevirir."""

    def __init__(self, path=EMBEDDER_PATH):
        self.session = _session(path)
        self.input_name = self.session.get_inputs()[0].name

    def embed_aligned(self, aligned_faces):
        blob = cv2.dnn.blobFromImages(aligned_faces, 1 / 127.5, (ARCFACE_SIZE, ARCFACE_SIZE),
                                      (127.5, 127.5, 127.5), swapRB=True)
        features = self.session.run(None, {self.input_name: blob})[0]
        return features / np.linalg.norm(features, axis=1, keepdims=True)

    def embed(self, image, kps):
        """Döndürür: (embedding, hizalanmış yüz)."""
        aligned = align_face(image, kps)
        return self.embed_aligned([aligned])[0], aligned


def cosine_similarity(a, b):
    """Normalize vektörler için kosinüs benzerliği: a (N, 512), b (M, 512) → (N, M)."""
    return np.asarray(a) @ np.asarray(b).T
