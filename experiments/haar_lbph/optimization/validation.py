"""Build the validation images only from raw validation portraits and manual masks."""
import sys
from pathlib import Path
import random
from collections import defaultdict
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pipeline import MTF, ROOT, IMAGES, XML, sha, read, rel, detect, load_gray, write_json, write_csv
from evaluate import table

BASE = HERE.parent/"results"
SEED = 20270102
ROOMS = [9,12,8,5,6,2,3,4,9,12,5,6]


def split(out):
    rng = random.Random(SEED)
    train = {r["sha256"] for r in table(BASE/"train_detections.csv")}
    test = {sha(p) for p in (MTF/"test").rglob("*.jpg")}
    seen, rows = set(), []
    bins = defaultdict(list)
    for path in sorted((MTF/"val").rglob("*.jpg")):
        h = sha(path)
        status = ("train_duplicate" if h in train else "test_duplicate" if h in test
                  else "val_duplicate" if h in seen else "used")
        rows.append(dict(path=rel(path),identity=path.parent.name,sha256=h,status=status))
        if status=="used":
            bins[path.parent.name].append(path)
            seen.add(h)
    write_csv(out/"split.csv",rows)
    for group in bins.values():
        rng.shuffle(group)
    for n,room in enumerate(ROOMS,1):
        mask, = (ROOT/"templates").glob(f"classroom_{room:02}*approved.json")
        meta = read(mask)
        template = mask.parent/meta["template"]
        assert meta["review_status"]=="approved"
        if "template_sha256" in meta:
            assert sha(template)==meta["template_sha256"]
        canvas = cv2.imread(str(template))
        h,w = canvas.shape[:2]
        assert [w,h]==meta["image_size"]
        count = len(meta["seats"])
        # Random assignment with no duplicate identity inside a composite.
        keys = [k for k in bins if bins[k]]
        rng.shuffle(keys)
        # Reserve enough distinct identities for the remaining rooms.
        keys.sort(key=lambda k:-len(bins[k]))
        chosen = keys[:count]
        rng.shuffle(chosen)
        people = []
        for seat,k in zip(meta["seats"],chosen,strict=True):
            path = bins[k].pop()
            photo = cv2.imread(str(path))
            poly = np.asarray(seat["face_outline"],np.int32)
            x,y,a,b = cv2.boundingRect(poly)
            assert x>=0 and y>=0 and x+a<=w and y+b<=h
            side = max(a,b)
            scaled = cv2.resize(photo,(side,side),interpolation=cv2.INTER_AREA)
            u,v = (side-a)//2,(side-b)//2
            patch = scaled[v:v+b,u:u+a]
            alpha = np.zeros((b,a),np.uint8)
            cv2.fillPoly(alpha,[(poly-(x,y)).astype(np.int32)],255)
            alpha = cv2.GaussianBlur(alpha,(0,0),max(1.,.025*side))[:,:,None]/255
            target = canvas[y:y+b,x:x+a]
            target[:] = np.rint(patch*alpha+target*(1-alpha)).astype(np.uint8)
            people.append(dict(identity_id=k,seat_id=seat["seat_id"],source_image=rel(path),
                               bbox=dict(x1=x,y1=y,x2=x+a,y2=y+b)))
        stem = f"val_{n:02}_classroom_{room:02}"
        assert cv2.imwrite(str(out/(stem+".png")),canvas)
        write_json(out/(stem+"_ground_truth.json"),dict(image_name=stem+".png",
                   image_size=dict(width=w,height=h),bbox_format="xyxy; x1, y1 inclusive; x2, y2 exclusive",
                   person_count=count,people=people,mask=rel(mask),mask_sha256=sha(mask),
                   template_sha256=sha(template)))
        print(stem,count,flush=True)
    assert not any(bins.values())


def prepare(out):
    out.mkdir()
    split(out)
    assert sha(XML)==read(BASE/"training.json")["cascade_sha256"]
    predictions = []
    for p in sorted(out.glob("*.png")):
        g = load_gray(p)
        ds = detect(g)
        for i,d in enumerate(ds,1):
            d["detection_id"] = i
        predictions.append(dict(image=p.name,sha256=sha(p),height=g.shape[0],width=g.shape[1],
                                error="",detections=ds))
        print(p.name,len(ds),flush=True)
    write_json(out/"boxes.json",predictions)


if __name__=="__main__":
    prepare(HERE/"results"/"validation")
