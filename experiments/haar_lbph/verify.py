"""Read-only consistency checks for an existing experiment."""
import argparse
from collections import Counter
from math import isclose, isfinite
from PIL import Image
import cv2
import numpy as np
from pipeline import HERE, IMAGES, XML, ROOT, read, sha
from evaluate import match, metrics, score, table


def check(out):
    # Equality is accepted, and competing detections cannot reuse a GT box.
    gt = [[0,0,10,10]]
    near = {"bbox_xyxy":[0,0,4,10]}
    assert len(match(gt,[near])[0])==1
    assert not match(gt,[{"bbox_xyxy":[0,0,3,10]}])[0]
    assert match(gt,[near, {"bbox_xyxy":gt[0]}])[1]=={1}
    assert len(match(gt+gt,[near])[0])==1
    assert metrics([])["recall"] is None
    seal = read(out/"sealed.json")
    s = read(out/"summary.json")
    t = s["training"]
    assert sha(XML)==t["cascade_sha256"]
    assert sha(HERE/"pipeline.py")==seal["pipeline_sha256"]
    assert sha(out/"lbph.yml.gz")==seal["model_sha256"]==t["model_sha256"]
    assert sha(out/"predictions.json")==seal["predictions_sha256"]
    train = table(out/"train_detections.csv")
    assert len(train)==t["train_images"]
    assert [r for r in train if r["status"]!="used"]==table(out/"train_failures.csv")
    assert all(sha(ROOT/r["path"])==r["sha256"] for r in train if r["sha256"])
    used = [r for r in train if r["status"]=="used"]
    assert len(used)==t["train_used"]
    labels = read(out/"labels.json")
    assert {r["label"]:r["identity"] for r in used}==labels
    counts = Counter(r["identity"] for r in used)
    for r in table(out/"train_identities.csv"):
        assert counts[r["identity"]]==int(r["used"])==int(r["total"])-int(r["failed"])
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(str(out/"lbph.yml.gz"))
    with np.load(out/"train_crops.npz", allow_pickle=False) as db:
        faces,ids = db["faces"],db["labels"]
        assert faces.shape==(len(used),112,112) and faces.dtype==np.uint8
        assert np.array_equal(ids, model.getLabels().ravel())
        assert all(int(r["crop_index"])==i and int(r["label"])==ids[i] for i,r in enumerate(used))
        for i in (0,len(used)//2,len(used)-1):
            label, dist = model.predict(faces[i])
            assert label==ids[i] and dist<1e-5
    preds = read(out/"predictions.json")
    assert len(preds)==seal["images"]==len(s["images"])
    rows = []
    for p,ref in zip(preds,s["images"],strict=True):
        name = p["image"]
        assert name==ref["image"]
        if not p["error"]:
            assert sha(IMAGES/name)==p["sha256"]
            with Image.open(out/"visuals"/(IMAGES/name).with_suffix(".jpg").name) as im:
                im.load()
                assert im.width==p["width"] and im.height>p["height"]
        for d in p["detections"]:
            if not d["error"]:
                assert labels[str(d["label"])]==d["predicted_identity"]
                assert isfinite(d["lbph_distance"]) and d["lbph_distance"]>=0
        gt_path = IMAGES/(IMAGES/name).stem
        gt_path = gt_path.with_name(gt_path.name+"_ground_truth.json")
        assert sha(gt_path)==ref["gt_sha256"]
        part = score(p,read(gt_path),set(labels.values()))
        assert all(ref[k]==v for k,v in metrics(part).items())
        rows.extend(part)
    assert metrics(rows)==s["overall"]
    saved = table(out/"faces.csv")
    for row,r in zip(rows,saved,strict=True):
        assert all(("" if v is None else str(v))==r[k] for k,v in row.items())
    total = table(out/"summary.csv")[0]
    assert all(isclose(float(total[k]),v) for k,v in s["overall"].items() if v is not None)
    print("OK",len(used),"crops,",len(labels),"labels,",len(preds),"images,",len(rows),"rows")
    print(s["overall"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",default="results")
    check(HERE/parser.parse_args().out)
