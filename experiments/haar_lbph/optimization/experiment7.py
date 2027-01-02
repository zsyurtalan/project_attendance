"""Experiment 7 only. Freeze the three earlier choices, then predict both splits before evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from runs import HERE, BASE, IMAGES, choose_ref, read, sha, write_json, write_csv
from distances import inputs, training
from evaluate import table, score, metrics, by_size
from report import render

PREV=HERE/"results"


def fit(out,faces,ids):
    refs=[cv2.resize(cv2.resize(f,(80,80),interpolation=cv2.INTER_AREA),(112,112),
                     interpolation=cv2.INTER_LINEAR) for f in faces]
    model=cv2.face.LBPHFaceRecognizer_create(radius=3,neighbors=8,grid_x=6,grid_y=6)
    model.train(refs,ids)
    file=out/"lbph7.yml.gz"
    model.write(str(file))
    del model
    saved=cv2.face.LBPHFaceRecognizer_create()
    saved.read(str(file))
    assert np.array_equal(saved.getLabels().ravel(),ids)
    assert (saved.getRadius(),saved.getNeighbors(),saved.getGridX(),saved.getGridY())==(3,8,6,6)
    return saved


def predict(out,stage,model,ids,names):
    dest=out/stage
    dest.mkdir()
    boxes,queries=inputs(PREV,stage)
    def query(face):
        collector=cv2.face.StandardCollector_create()
        model.predict_collect(face,collector)
        arr=np.asarray(collector.getResults(False),np.float64)
        assert np.array_equal(arr[:,0],ids)
        return arr[:,1]
    with ThreadPoolExecutor(5) as pool:
        matrix=np.stack(list(pool.map(query,queries)))
    assert np.isfinite(matrix).all() and matrix.min()>=0
    closest,means=choose_ref(matrix,ids,"mean3")
    # Cross-check the decision on all queries with a separate class-wise computation.
    labels=np.unique(ids)
    scores=np.stack([np.mean(np.partition(matrix[:,ids==k],min(2,(ids==k).sum()-1),axis=1)[:,:3],axis=1)
                     for k in labels],axis=1)
    assert np.allclose(means,scores.min(axis=1))
    assert np.array_equal(ids[closest],labels[scores.argmin(axis=1)])
    i=0
    for p in boxes:
        for d in p["detections"]:
            j=int(closest[i])
            label=int(ids[j])
            values=np.sort(matrix[i,ids==label])[:3]
            d.update(label=label,predicted_identity=names[str(label)],reference_index=j,
                     lbph_distance=float(values[0]),decision_score=float(means[i]),
                     winning_distances=values.tolist())
            i+=1
    assert i==len(queries)
    write_json(dest/"predictions.json",boxes)
    print(stage,i,"predictions",flush=True)
    return sha(dest/"predictions.json")


def evaluate(out,stage,names):
    dest=out/stage
    gt_dir=PREV/"validation" if stage=="validation" else IMAGES
    assert sha(dest/"predictions.json")==read(out/"sealed.json")[stage]
    rows,images=[],[]
    for p in read(dest/"predictions.json"):
        gt=read(gt_dir/(Path(p["image"]).stem+"_ground_truth.json"))
        part=score(p,gt,set(names.values()))
        values={d["detection_id"]:d["decision_score"] for d in p["detections"]}
        for r in part:
            r["decision_score"]=values.get(r["detection_id"])
        rows.extend(part)
        images.append(dict(image=p["image"],**metrics(part)))
    old=table(PREV/stage/"exp0_base/faces.csv")
    for r,b in zip(rows,old,strict=True):
        for key in ("image","seat_id","true_identity","detection_id","iou","gt_box","det_box"):
            assert ("" if r[key] is None else str(r[key]))==b[key],(r,key)
    result=metrics(rows)
    write_csv(dest/"faces.csv",rows)
    write_csv(dest/"images.csv",images)
    write_csv(dest/"summary.csv",[dict(images=len(images),**result)])
    write_json(dest/"summary.json",dict(experiment=7,stage=stage,overall=result))
    counts={r["image"]:r["gt_faces"] for r in images}
    write_csv(dest/"groups.csv",[dict(grouping=g,people=n,images=len(keys),
              **metrics([r for r in rows if r["image"] in keys])) for g,n,keys in by_size(counts)])
    print(stage,result,flush=True)
    if stage=="test":
        render(dest)


def run(out):
    out.mkdir()
    lock=read(PREV/"selection.json")
    assert [lock["selected"][e] for e in ("1","3","4")]==[["low80"],["C"],["mean3"]]
    assert sha(BASE/"train_crops.npz")==lock["train_sha256"]
    assert sha(BASE/"labels.json")==lock["labels_sha256"]
    names=read(BASE/"labels.json")
    write_json(out/"labels.json",names)
    write_json(out/"config.json",dict(experiment=7,train_resize=[112,80,112],query_size=112,
               radius=3,neighbors=8,grid=[6,6],decision="mean3",unknown_threshold=None,
               iou_threshold=0.4,prior_choices_sha256=sha(PREV/"selection.json"),
               train_sha256=lock["train_sha256"],opencv=cv2.__version__,numpy=np.__version__))
    faces,ids=training()
    model=fit(out,faces,ids)
    print("Saved and reloaded LBPH",len(ids),len(names),flush=True)
    seal={s:predict(out,s,model,ids,names) for s in ("validation","test")}
    write_json(out/"sealed.json",dict(**seal,model=sha(out/"lbph7.yml.gz"),script=sha(Path(__file__))))
    for stage in ("validation","test"):
        evaluate(out,stage,names)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="experiment_7")
    name=parser.parse_args().out
    if name in ("",".","..") or Path(name).name!=name:
        parser.error("Use a new directory name")
    run(HERE/name)
