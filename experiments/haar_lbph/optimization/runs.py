"""Select on validation only, then evaluate the frozen choices on the same test boxes."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from validation import HERE, BASE, IMAGES, prepare, read, sha, write_json, write_csv, SEED
from distances import CONFIG, training, compute
from evaluate import score, metrics, table, by_size

FAMILIES = {"0":["base"], "1":["low40","low60","low80","multi"],
            "3":list("ABCDE"),"4":["vote3","weighted5","mean3","balanced"]}
MULTI = ["base","low40","low60","low80"]


def choose_ref(matrix,ids,method):
    n = len(matrix)
    if method=="balanced":
        rng=np.random.default_rng(SEED)
        groups=[np.flatnonzero(ids==k) for k in np.unique(ids)]
        count=min(map(len,groups))
        keep=np.sort(np.concatenate([rng.choice(group,count,replace=False) for group in groups]))
        idx=keep[matrix[:,keep].argmin(axis=1)]
    elif method=="mean3":
        labels=np.unique(ids)
        avgs=[]
        for k in labels:
            values=matrix[:,ids==k]
            avgs.append(np.sort(values,axis=1)[:,:3].mean(axis=1))
        means=np.stack(avgs,axis=1)
        chosen=labels[means.argmin(axis=1)]
        idx=np.where(ids[None,:]==chosen[:,None],matrix,np.inf).argmin(axis=1)
        return idx,means.min(axis=1)
    elif method in ("vote3","weighted5"):
        k=3 if method=="vote3" else 5
        order=np.argsort(matrix,axis=1,kind="stable")[:,:k]
        idx,points=[],[]
        for row,nearest in zip(matrix,order,strict=True):
            votes=defaultdict(float)
            for j in nearest:
                votes[ids[j]] += 1 if k==3 else 1/max(row[j],1e-12)
            # The first inserted class is the nearest in case of a tied vote.
            winner=max(votes,key=votes.get)
            idx.append(next(j for j in nearest if ids[j]==winner))
            points.append(votes[winner])
        return np.array(idx),np.array(points)
    else:
        idx=matrix.argmin(axis=1)
    return idx,matrix[np.arange(n),idx]


def keys_for(method):
    if method=="multi":
        return MULTI
    return ["base" if method in FAMILIES["4"] else method]


def predict(dest,folder,method,ids,names):
    preds=read(folder/"boxes.json")
    keys=keys_for(method)
    matrices=[np.load(folder/(k+".npy"),mmap_mode="r") for k in keys]
    distances=matrices[0] if len(keys)==1 else np.concatenate(matrices,axis=1)
    idx,points=choose_ref(distances,np.tile(ids,len(keys)),method)
    cursor=0
    for p in preds:
        for d in p["detections"]:
            j=int(idx[cursor])
            label=int(ids[j%len(ids)])
            d.update(label=label,predicted_identity=names[str(label)],
                     lbph_distance=float(distances[cursor,j]),decision_score=float(points[cursor]),
                     reference_index=j%len(ids),scale=keys[j//len(ids)])
            cursor+=1
    assert cursor==len(idx)
    write_json(dest/"predictions.json",preds)
    return sha(dest/"predictions.json")


def evaluate_stage(out,stage,plan):
    folder=out/stage
    names=read(BASE/"labels.json")
    _,ids=training()
    fingerprints={}
    for experiment,methods in plan.items():
        for key in methods:
            dest=folder/("exp"+experiment+"_"+key)
            dest.mkdir()
            fingerprints[dest.name]=predict(dest,folder/"distances",key,ids,names)
    write_json(folder/"sealed.json",fingerprints)
    gt_dir=folder if stage=="validation" else IMAGES
    summary=[]
    for exp,methods in plan.items():
        for method in methods:
            dest=folder/("exp"+exp+"_"+method)
            assert sha(dest/"predictions.json")==fingerprints[dest.name]
            preds=read(dest/"predictions.json")
            rows,per_image=[],[]
            for p in preds:
                name=p["image"]
                gt=read(gt_dir/(Path(name).stem+"_ground_truth.json"))
                part=score(p,gt,set(names.values()))
                rows.extend(part)
                per_image.append(dict(image=name,**metrics(part)))
            ms=metrics(rows)
            write_csv(dest/"faces.csv",rows)
            write_csv(dest/"images.csv",per_image)
            write_csv(dest/"summary.csv",[ms])
            write_json(dest/"summary.json",dict(stage=stage,experiment=exp,method=method,overall=ms,
                      configs={k:CONFIG[k] for k in keys_for(method)},unknown_threshold=None))
            groups=by_size({r["image"]:r["gt_faces"] for r in per_image})
            write_csv(dest/"groups.csv",[dict(grouping=g,people=n,images=len(keys),
                      **metrics([r for r in rows if r["image"] in keys])) for g,n,keys in groups])
            summary.append(dict(experiment=exp,method=method,images=len(preds),**ms))
            print(stage,exp,method,ms["correct_identity"],"/",ms["gt_faces"],flush=True)
    assert len({(r["tp"],r["fn"],r["fp"]) for r in summary})==1
    write_csv(folder/"summary.csv",summary)
    return summary


def select(out):
    results=evaluate_stage(out,"validation",FAMILIES)
    # Exclude baseline from each family, even if a candidate performs worse.
    plan={}
    for e in FAMILIES:
        best=max((r for r in results if r["experiment"]==e),key=lambda r:r["correct_identity"])
        plan[e]=[best["method"]]
    write_json(out/"selection.json",dict(selected=plan,seed=SEED,configs=CONFIG,
               criterion="max validation correct_identity; ties in listed order",order=FAMILIES,
               validation_sha256=sha(out/"validation"/"summary.csv"),
               train_sha256=sha(BASE/"train_crops.npz"),labels_sha256=sha(BASE/"labels.json")))
    return plan


def test(out):
    lock=read(out/"selection.json")
    assert sha(out/"validation"/"summary.csv")==lock["validation_sha256"]
    assert sha(BASE/"train_crops.npz")==lock["train_sha256"]
    assert sha(BASE/"labels.json")==lock["labels_sha256"]
    plan=lock["selected"]
    needed=list(dict.fromkeys(k for methods in plan.values() for method in methods for k in keys_for(method)))
    compute(out,"test",needed)
    results=evaluate_stage(out,"test",plan)
    assert read(BASE/"summary.json")["overall"]=={k:results[0][k] for k in metrics([])}
    old=read(BASE/"predictions.json")
    new=read(out/"test/exp0_base/predictions.json")
    for a,b in zip(old,new,strict=True):
        assert a["image"]==b["image"]
        for x,y in zip(a["detections"],b["detections"],strict=True):
            assert x["label"]==y["label"] and abs(x["lbph_distance"]-y["lbph_distance"])<1e-4
    print("Baseline reproduced",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="replication")
    args=parser.parse_args()
    if Path(args.out).name!=args.out or args.out in (".","..",""):
        parser.error("Use a new subdirectory")
    out=HERE/args.out
    out.mkdir()
    prepare(out/"validation")
    compute(out,"validation",CONFIG)
    select(out)
    test(out)
    from models import export
    export(out)
    from report import publish
    publish(out)
