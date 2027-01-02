"""Offline evaluation. Loaded only after all predictions have been saved."""
from collections import Counter
from pathlib import Path
import csv
import json
from pipeline import ROOT, HERE, MTF, IMAGES, read, sha, write_json, write_csv

THRESHOLD = .40


def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def iou(a,b):
    w = max(0, min(a[2],b[2])-max(a[0],b[0]))
    h = max(0, min(a[3],b[3])-max(a[1],b[1]))
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    return w*h/(area(a)+area(b)-w*h)


def match(boxes, ds):
    pairs = sorted(((iou(d["bbox_xyxy"], box), j, i) for j,d in enumerate(ds)
                    for i,box in enumerate(boxes)), reverse=True)
    chosen, used = {}, set()
    for overlap,j,i in pairs:
        if overlap < THRESHOLD:
            break
        if j not in used and i not in chosen:
            chosen[i] = (ds[j], overlap)
            used.add(j)
    return chosen, used


def score(pred, truth, gallery):
    people = truth["people"]
    assert truth["image_name"] == pred["image"]
    assert truth["bbox_format"] == "xyxy; x1, y1 inclusive; x2, y2 exclusive"
    assert len(people) == truth["person_count"] == len({p["seat_id"] for p in people})
    size = truth["image_size"]
    if not pred["error"]:
        assert size == dict(width=pred["width"], height=pred["height"])
    boxes = [[p["bbox"][k] for k in ("x1","y1","x2","y2")] for p in people]
    for x,y,r,b in boxes:
        assert 0<=x<r<=size["width"] and 0<=y<b<=size["height"]
    ds = pred["detections"]
    chosen, used = match(boxes, ds)

    def row(i,d,v):
        p = people[i] if i is not None else {}
        gt = p.get("identity_id")
        name = d.get("predicted_identity")
        if i is None:
            outcome = "false_detection"
        elif not d:
            outcome = "missed"
        elif name == "Unknown":
            outcome = "unknown"
        else:
            outcome = "correct" if name==gt else "wrong"
        return dict(image=pred["image"],seat_id=p.get("seat_id"),true_identity=gt,
                    predicted_identity=name,lbph_distance=d.get("lbph_distance"),iou=v,
                    result=outcome,detection_id=d.get("detection_id"),neighbors=d.get("neighbors"),
                    gt_box=boxes[i] if p else None,det_box=d.get("bbox_xyxy"),
                    in_gallery=gt in gallery if gt else None,error=pred["error"] or d.get("error",""))

    rows = [row(i,*chosen.get(i,({},None))) for i in range(len(people))]
    rows.extend(row(None,d,None) for j,d in enumerate(ds) if j not in used)
    return rows


def metrics(rows):
    c = Counter(r["result"] for r in rows)
    good, wrong, unk = c["correct"], c["wrong"], c["unknown"]
    tp, fp, fn = good+wrong+unk, c["false_detection"], c["missed"]
    assert len(rows)==tp+fp+fn
    def ratio(a,b):
        return a/b if b else None
    return dict(gt_faces=tp+fn,detections=tp+fp,tp=tp,fp=fp,fn=fn,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
                correct_identity=good,wrong_identity=wrong,unknown=unk,
                recognition_accuracy_matched=ratio(good,tp),end_to_end_accuracy=ratio(good,tp+fn))


def compare(out, truth, ours, gallery):
    arc, old, sources = {}, {}, []
    for folder in ["experiment","experiment_1","experiment_2",
                   "lbph_experiment_classroom_10_","lbph_experiment_classroom_11"]:
        base = ROOT/"outputs"/folder
        settings = read(base/"summary.json")["settings"]
        assert settings["evaluation_iou_threshold"] == THRESHOLD
        stored = {r["image"]:r for r in table(base/"images.csv")}
        target = old if folder.startswith("lbph") else arc
        for p in read(base/"predictions.json"):
            name = p["image"]
            if name not in truth:
                continue
            assert name not in target
            p["error"] = ""
            rows = score(p,truth[name],gallery)
            m = metrics(rows)
            for key, k in [("gt_faces","gt_faces"),("tp","matched_detections"),("correct_identity","correct_identity"),
                           ("fp","false_detections"),("fn","missed_faces"),("wrong_identity","wrong_identity")]:
                if int(stored[name][k]) != m[key]:
                    raise ValueError(f"Historical metrics differ for {folder}/{name}")
            target[name] = rows
            sources.append(dict(image=name,source=folder,input_size=settings["scrfd"]["input_size"],
                                predictions_sha256=sha(base/"predictions.json"),**m))
    write_csv(out/"baseline_images.csv",sources)
    core = {s["image"] for s in sources if s["source"]=="experiment"}
    shared = set(old) & set(arc)
    comparisons = []
    for scope,keys in [("experiment",core),("lbph_common",shared),
                       ("experiment_1_2",set(arc)-core),("arc_all_mixed",set(arc))]:
        if not keys:
            continue
        for title,run in [("Haar + LBPH",ours),("SCRFD + ArcFace",arc),("SCRFD + LBPH",old)]:
            if keys.issubset(run):
                m = metrics([r for k in sorted(keys) for r in run[k]])
                comparisons.append(dict(scope=scope,system=title,images=len(keys),**m))
    write_csv(out/"comparison.csv",comparisons)
    return comparisons


def by_size(raw):
    groups = []
    for n in sorted(set(raw.values())):
        groups.append(("exact",str(n),[k for k,v in raw.items() if v==n]))
    for n in (30,40,50,60):
        groups.append(("nearest_10",str(n),[k for k,v in raw.items() if n-5<=v<n+5]))
    return groups


def evaluate(out):
    seal = read(out/"sealed.json")
    assert seal["predictions_sha256"] == sha(out/"predictions.json")
    preds = read(out/"predictions.json")
    names = [p["image"] for p in preds]
    assert names == sorted(x.name for x in IMAGES.glob("*.png"))
    assert len(names) == seal["images"]
    gallery = set(read(out/"labels.json").values())
    rows, truth, per_image, by_image, audit = [], {}, [], {}, []
    train_hashes = {r["sha256"] for r in table(out/"train_detections.csv") if r["sha256"]}
    for p in preds:
        name = p["image"]
        gt = IMAGES/(Path(name).stem+"_ground_truth.json")
        a = truth[name] = read(gt)
        if not p["error"]:
            assert p["sha256"] == sha(IMAGES/name)
        part = by_image[name] = score(p,a,gallery)
        rows.extend(part)
        per_image.append(dict(image=name,**metrics(part),error=p["error"],
                              detection_seconds=p["detection_seconds"],recognition_seconds=p["recognition_seconds"],
                              gt_sha256=sha(gt)))
        for person in a["people"]:
            path = Path(person["source_image"].replace("\\","/"))
            if "test" not in path.parts or ".." in path.parts:
                raise ValueError(str(path))
            src = MTF/"test"/path.parent.name/path.name
            digest = sha(src) if src.is_file() else None
            expected = person.get("source_sha256")
            audit.append(dict(image=name,seat_id=person["seat_id"],source=path.as_posix(),sha256=digest,
                              hash_matches=(digest==expected if expected else None),
                              train_overlap=digest in train_hashes,missing=digest is None))
    overall = metrics(rows)
    print(overall,flush=True)
    write_csv(out/"faces.csv",rows)
    write_csv(out/"summary.csv",[dict(images=len(preds),**overall)])
    write_csv(out/"images.csv",per_image)
    write_csv(out/"source_audit.csv",audit)
    names = sorted({r["true_identity"] for r in rows if r["true_identity"]})
    write_csv(out/"identities.csv",[dict(identity=k,**metrics([r for r in rows if r["true_identity"]==k])) for k in names])
    raw = {item["image"]:item["gt_faces"] for item in per_image}
    grouped = [dict(grouping=g,people=n,images=len(keys),actual_counts=" / ".join(map(str,sorted({raw[k] for k in keys}))),
                    **metrics([r for k in keys for r in by_image[k]])) for g,n,keys in by_size(raw)]
    write_csv(out/"groups.csv", grouped)
    comp = compare(out,truth,by_image,gallery)
    summary = dict(method="Haar Cascade + LBPH",overall=overall,training=read(out/"training.json"),
                   evaluation_iou_threshold=THRESHOLD,images=per_image,groups=grouped,comparison=comp,
                   audit=dict(unique_sources=len({a["sha256"] for a in audit if a["sha256"]}),
                              verified=sum(a["hash_matches"] is True for a in audit),
                              mismatches=sum(a["hash_matches"] is False for a in audit),
                              train_overlaps=sum(a["train_overlap"] for a in audit),
                              missing=sum(a["missing"] for a in audit),
                              gt_outside_gallery=sum(r["in_gallery"] is False for r in rows)),
                   prediction_errors=sum(bool(p["error"]) for p in preds)+sum(bool(d["error"]) for p in preds for d in p["detections"]))
    write_json(out/"summary.json",summary)
    from presentation import publish
    publish(out,summary,by_image)

