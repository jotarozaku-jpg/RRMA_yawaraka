"""Press a ball into a soft mound lying on the floor and let go: forces, dent depth, volume and how well the shape returns."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'examples')]
import numpy as np
from shapes.build import plate
from yawaraka.sim import Sim, Material, Skin, Anchor, Collider, IDENTITY

E,K = 2000.,150e3                       # stiffness of the inside and resistance to volume change, Pa
RADIUS = .03
UP = np.array([0,0,0,-np.sqrt(.5),0,0,np.sqrt(.5)],np.float32)      # turns the front (+z) of the shape to the sky


def at(y):
    pose = IDENTITY.copy()
    pose[:3] = [.012,y,0]
    return [pose]


def path(t):
    """Ball height: in for 0.6 s, hold 0.6 s, out."""
    ease = lambda u: np.clip(u,0,1)**2*(3-2*np.clip(u,0,1))
    return .150-.050*(ease(t/.6)-ease((t-1.2)/.5))


def main(pictures=True):
    s = Sim(plate().soft(),[Material(E,.5-E/(6*K),eta=20.)],Skin(.0015,40e3,eta=60.),Anchor(2e7,2e7),
            [Collider('sphere',RADIUS,3e7,.3,'ball')])
    s.settle(UP,at(path(0)))
    rest = s.surface().copy()
    volume = s.report()['volume_m3']
    print('   time    force    dent   volume  min J')
    shots = []
    for i in range(1,151):
        s.frame(UP,UP,at(path((i-1)/60)),at(path(i/60)))
        if i%15==0:
            r = s.report()
            c = r['contacts']['ball']
            print(f"{i/60:6.2f} s {np.linalg.norm(c['force_N']):6.2f} N {c['max_indent_mm']:5.1f} mm {100*r['volume_m3']/volume:7.2f} % {r['min_J']:6.3f}")
        if i in (1,24,60,80,150):
            shots.append((i,s.surface().copy(),np.linalg.norm(s.report()['contacts']['ball']['force_N'])))
    print(f"largest distance from the rest shape at the end: {1000*np.linalg.norm(s.surface()-rest,axis=1).max():.2f} mm")
    if pictures:
        from draw import view, strip
        tri = s.body.surf_tri
        strip([view(x,tri,np.linalg.norm(x-rest,axis=1),.035,az=20,el=14,balls=[(at(path(i/60))[0][:3],RADIUS)],
                    width=300,height=330,span=.27,centre=(0,.065,0),
                    title=f'{i/60:.2f} s\n{f:.1f} N') for i,x,f in shots],ROOT/'out/press.png')


if __name__=='__main__':
    main('--no-pictures' not in sys.argv)
