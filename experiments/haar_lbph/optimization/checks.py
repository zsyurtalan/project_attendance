"""Check split boundaries, boxes, disjoint counts and paired changes."""
from runs import FAMILIES,BASE,HERE,read,sha,table,write_csv,metrics
from collections import Counter


def verify(out):
    lock=read(out/"selection.json")
    val=table(out/"validation/summary.csv")
    test=table(out/"test/summary.csv")
    assert len(val)==sum(map(len,FAMILIES.values())) and len(test)==len(FAMILIES)
    for e in FAMILIES:
        best=max((r for r in val if r["experiment"]==e),key=lambda r:int(r["correct_identity"]))
        assert lock["selected"][e]==[best["method"]]
    training={r["sha256"] for r in table(BASE/"train_detections.csv")}
    used={r["sha256"] for r in table(out/"validation/split.csv") if r["status"]=="used"}
    sources={r["sha256"] for r in table(BASE/"source_audit.csv")}
    assert used.isdisjoint(training|sources)
    assert len(used)==int(val[0]["gt_faces"])
    for stage,items in [("validation",val),("test",test)]:
        folder=out/stage
        hashes=read(folder/"sealed.json")
        base=table(folder/"exp0_base/faces.csv")
        for r in items:
            d=folder/("exp"+r["experiment"]+"_"+r["method"])
            assert sha(d/"predictions.json")==hashes[d.name]
            rows=table(d/"faces.csv")
            for l,b in zip(rows,base,strict=True):
                for k in ("image","seat_id","true_identity","gt_box","det_box","iou","detection_id"):
                    assert l[k]==b[k]
                if l["detection_id"]:
                    assert float(l["lbph_distance"])>=0 and l["predicted_identity"]
            assert all(float(r[k])==v for k,v in metrics(rows).items())
            if stage=="test" and r["experiment"]=="0":
                for l,b in zip(rows,table(BASE/"faces.csv"),strict=True):
                    assert l["result"]==b["result"] and l["predicted_identity"]==b["predicted_identity"]
    print("OK",len(val),"validation runs,",len(test),"test runs")


def paired(out):
    base=table(out/"test/exp0_base/faces.csv")
    changes=[]
    for m in table(out/"test/summary.csv")[1:]:
        method=m["method"]
        exp=m["experiment"]
        compare=table(out/f"test/exp{exp}_{method}/faces.csv")
        for b,r in zip(base,compare,strict=True):
            if not b["true_identity"]:
                continue
            before=b["result"]=="correct"
            after=r["result"]=="correct"
            status="gain" if after and not before else "loss" if before and not after else "same"
            changes.append(dict(experiment=exp,method=method,image=r["image"],seat_id=r["seat_id"],
                                actual=r["true_identity"],original=b["predicted_identity"],
                                prediction=r["predicted_identity"],change=status))
    write_csv(out/"paired_faces.csv",changes)
    return {e:Counter(r["change"] for r in changes if r["experiment"]==e) for e in FAMILIES}


if __name__=="__main__":
    import sys
    verify(HERE/(sys.argv[1] if len(sys.argv)>1 else "results"))
