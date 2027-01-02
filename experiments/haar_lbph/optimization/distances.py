"""Fit one OpenCV LBPH model per configuration. No GT input."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import os
import numpy as np
import cv2
from validation import BASE, IMAGES, HERE, load_gray, sha, read, write_json
from pipeline import crop

# tuple = train degradation, face size, radius, square grid
CONFIG = {
    "base": (112,112,1,8),
    "low40": (40,112,1,8), "low60": (60,112,1,8), "low80": (80,112,1,8),
    "A": (112,112,2,8), "B": (112,112,2,6), "C": (112,112,3,6),
    "D": (112,80,1,6), "E": (112,80,2,4),
}


def training():
    with np.load(BASE/"train_crops.npz",allow_pickle=False) as db:
        faces,ids = db["faces"],db["labels"]
    assert len(faces)==len(ids)==read(BASE/"training.json")["train_used"]
    assert set(np.unique(ids))==set(map(int,read(BASE/"labels.json")))
    return faces,ids


def fit(key,faces,ids):
    low,size,r,g = CONFIG[key]
    refs = list(faces)
    if low!=112:
        refs=[cv2.resize(cv2.resize(f,(low,low),interpolation=cv2.INTER_AREA),
                         (112,112),interpolation=cv2.INTER_LINEAR) for f in refs]
    if size!=112:
        refs=[cv2.resize(f,(size,size),interpolation=cv2.INTER_AREA) for f in refs]
    model=cv2.face.LBPHFaceRecognizer_create(radius=r,neighbors=8,grid_x=g,grid_y=g)
    model.train(refs,ids)
    assert np.array_equal(model.getLabels().ravel(),ids)
    return model


def inputs(out,stage):
    if stage=="validation":
        folder=out/"validation"
        records=read(folder/"boxes.json")
    else:
        folder=IMAGES
        assert sha(BASE/"predictions.json")==read(BASE/"sealed.json")["predictions_sha256"]
        records=read(BASE/"predictions.json")
    boxes,queries=[],[]
    for p in records:
        image=folder/p["image"]
        assert not p["error"] and sha(image)==p["sha256"]
        g=load_gray(image)
        box={k:p[k] for k in ("image","width","height","sha256","error")}
        box["detections"]=[]
        for d in p["detections"]:
            box["detections"].append({k:d[k] for k in ("detection_id","bbox_xyxy","neighbors")})
            queries.append(crop(g,d["bbox_xyxy"]))
        boxes.append(box)
    return boxes,queries


def compute(out,stage,keys):
    dest=out/stage/"distances"
    dest.mkdir(parents=True,exist_ok=True)
    faces,ids=training()
    boxes,queries=inputs(out,stage)
    if not (dest/"boxes.json").exists():
        write_json(dest/"boxes.json",boxes)
    assert read(dest/"boxes.json")==boxes
    for key in keys:
        path=dest/(key+".npy")
        if path.exists():
            raise FileExistsError(path)
        start=perf_counter()
        model=fit(key,faces,ids)
        size=CONFIG[key][1]
        def query(src):
            if size!=112:
                src=cv2.resize(src,(size,size),interpolation=cv2.INTER_AREA)
            collector=cv2.face.StandardCollector_create()
            model.predict_collect(src,collector)
            values=np.asarray(collector.getResults(False),np.float64)
            assert np.array_equal(values[:,0],ids)
            return values[:,1]
        with ThreadPoolExecutor(min(5,os.cpu_count() or 1)) as pool:
            matrix=np.stack(list(pool.map(query,queries)))
        assert np.isfinite(matrix).all() and matrix.min()>=0
        for i in (0,len(queries)-1):
            src=queries[i]
            if size!=112:
                src=cv2.resize(src,(size,size),interpolation=cv2.INTER_AREA)
            lab,dist=model.predict(src)
            assert lab==ids[matrix[i].argmin()] and abs(dist-matrix[i].min())<1e-8
        np.save(path,matrix)
        del model
        print(stage,key,matrix.shape,round(perf_counter()-start,2),flush=True)


if __name__=="__main__":
    compute(HERE/"results","validation",CONFIG)
