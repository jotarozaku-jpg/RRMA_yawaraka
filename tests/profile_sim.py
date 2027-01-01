import time
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from yawaraka.sim import Material, Skin, Collider, Anchor, Sim, IDENTITY, wp
from shapes import build


def model(body,E=2000.,gravity=9.80665,**kw):
    m = Material(E,nu=.5-E/900000,eta=.6*E/2.98/(6.28*3))
    return Sim(body,[m],Skin(.0015,130000.,pre=.12,eta=120.),Anchor(2e7,2e7),gravity=gravity,**kw)


def bench(name,profile=False):
    b = getattr(build,name)().soft()
    if name=='plate':
        s = model(b,colliders=[Collider('sphere',.03,4e7,.3,'ball',20.)])
        pose = IDENTITY.copy()
        pose[2] = .15
        cols = [pose]
    else:
        s = model(b)
        cols = []
    print(name,s.C,s.S,s.A,s.rates,s.dt,s.steps,flush=True)
    def run(n):
        t = time.perf_counter()
        for _ in range(n):
            s.frame(IDENTITY,IDENTITY,cols,cols)
            s.surface()
        return n/60/(time.perf_counter()-t)
    if cols:
        for z in np.linspace(.15,.115,20):
            nxt = pose.copy()
            nxt[2] = z
            s.frame(IDENTITY,IDENTITY,cols,[nxt])
            cols = [nxt]
    run(3)
    speeds = [run(24) for _ in range(3)]
    r = s.report()
    print(name,speeds,'best',max(speeds),'median',np.median(speeds),r['min_J'],r['kinetic_J'],r['contacts'])
    assert np.isfinite(r['min_J']) and not r['nan']
    if cols:
        assert np.linalg.norm(r['contacts']['ball']['force_N'])>0
    if profile:
        saved = s.save_state()
        runs = [('element',lambda i:s._solid(False)),('step',s._step)]
        if s.grid:
            runs.append(('step_without_self',s._step))
        for title,func in runs:
            if title=='step_without_self':
                s.grid,s.self_dist = None,0.
            s.load_state(saved)
            s.force.zero_()
            with wp.ScopedCapture(device=s.device,force_module_load=False) as cap:
                for i in range(s.steps):
                    func(i)
            samples = []
            for _ in range(3):
                wp.synchronize_device(s.device)
                t = time.perf_counter()
                for _ in range(6):
                    wp.capture_launch(cap.graph)
                wp.synchronize_device(s.device)
                samples.append((time.perf_counter()-t)*1000/6)
            print(title,samples,'ms median',np.median(samples))
    return speeds,s.dt,s.steps,r


if __name__=='__main__':
    for name in sys.argv[1:] or ['plate','dome','ball']:
        bench(name,True)
