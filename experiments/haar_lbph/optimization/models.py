"""Export the chosen LBPH galleries and check their round trip."""
from runs import BASE,HERE,read,sha,keys_for,write_json
from distances import fit,training,CONFIG
import cv2
import numpy as np


def export(out):
    folder=out/"models"
    folder.mkdir()
    faces,ids=training()
    selection=read(out/"selection.json")["selected"]
    keys=list(dict.fromkeys(k for methods in selection.values() for m in methods for k in keys_for(m)))
    files={}
    for key in keys:
        if key=="base":
            path=BASE/"lbph.yml.gz"
        else:
            model=fit(key,faces,ids)
            path=folder/(key+".yml.gz")
            model.write(str(path))
            del model
        model=cv2.face.LBPHFaceRecognizer_create()
        model.read(str(path))
        assert np.array_equal(model.getLabels().ravel(),ids)
        _,_,radius,grid=CONFIG[key]
        assert (model.getRadius(),model.getNeighbors(),model.getGridX(),model.getGridY())==(radius,8,grid,grid)
        # Match representative predictions against the original validation matrix.
        from distances import inputs
        _,queries=inputs(out,"validation")
        distances=np.load(out/"validation/distances"/(key+".npy"),mmap_mode="r")
        for i in (0,len(queries)//2,len(queries)-1):
            size=CONFIG[key][1]
            q=queries[i]
            if size!=112:
                q=cv2.resize(q,(size,size),interpolation=cv2.INTER_AREA)
            lab,dist=model.predict(q)
            assert lab==ids[distances[i].argmin()] and abs(dist-distances[i].min())<1e-4
        del model
        files[key]=dict(file=path.relative_to(HERE.parent).as_posix(),sha256=sha(path),config=CONFIG[key])
        print("Verified",key,flush=True)
    write_json(folder/"index.json",dict(models=files,selected=selection,labels_sha256=sha(BASE/"labels.json")))
    write_json(folder/"labels.json",read(BASE/"labels.json"))


if __name__=="__main__":
    export(HERE/"results")
