import contextlib
import io
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
import numpy as np


def drape():
    """Cloth dropped on a soft mound: it must come to rest on top of it, one gap away, without passing through."""
    import cloth
    with contextlib.redirect_stdout(io.StringIO()):
        x,s,r = cloth.main(pictures=False,frames=150)
    skin = s.surface()
    top = skin[skin[:,1].argmax()]
    near = np.linalg.norm(x[:,[0,2]]-top[[0,2]],axis=1)<.02
    gap = float((x[near,1].max()-top[1])*1000)
    low = float(x[:,1].min()*1000)
    speed = float(np.median(np.linalg.norm(s.wear.v.numpy(),axis=1))*1000)
    return gap,low,speed,r['nan'],s.wear.cfg.gap*1000
