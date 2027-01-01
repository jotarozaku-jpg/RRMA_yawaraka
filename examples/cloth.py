"""Drop a square of cloth over a soft mound: contact works both ways, so the cloth also dents the mound."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'examples')]
import numpy as np
from shapes.build import plate
from yawaraka.sim import Sim, Material, Skin, Anchor, IDENTITY
from yawaraka.cloth import Cloth

UP = np.array([0,0,0,-np.sqrt(.5),0,0,np.sqrt(.5)],np.float32)      # turns the front (+z) of the shape to the sky


def grid(half,step,height):
    """A square in the plane z = height of the base frame (horizontal once the base is turned up)."""
    a = np.arange(-half,half+step/2,step)
    n = len(a)
    x = np.stack([*np.meshgrid(a,a,indexing='ij'),np.full((n,n),height)],-1).reshape(-1,3)
    i = np.arange(n*n).reshape(n,n)
    q = np.stack([i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]],-1).reshape(-1,4)
    return x,np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])


def main(pictures=True,frames=90):
    body = plate().soft()
    x,tri = grid(.13,.0065,.135)
    floor,ftri = grid(.24,.04,.012)
    s = Sim(body,[Material(2000.,.5-2000/(6*150e3),eta=20.)],Skin(.0015,20e3,eta=60.),Anchor(2e7,2e7),
            cloth=Cloth(x,tri,floor,ftri,E=2e5,rho=300.,bend=.01,eta=6.))
    s.settle(UP)                                                    # a turned body must be placed before the first frame()
    s.wear.place(lambda p: np.c_[p[:,0],p[:,2],-p[:,1]])            # lift the cloth back up: it has come down meanwhile
    shots = []
    for i in range(1,frames+1):
        s.frame(UP,UP)
        if i in (1,7,12,frames):
            shots.append((i,s.wear.x.numpy().copy(),s.surface().copy()))
    c,v = s.wear.x.numpy(),s.wear.v.numpy()
    r = s.report()
    top = s.surface()[:,1].max()
    weight = float(s.wear.mass.numpy().sum())*s.gravity
    print(f'cloth {1000*weight/s.gravity:.1f} g ({100*r["cloth"]["mass_added"]:.0f} % added to keep the time step), top of the mound {1000*top:.1f} mm, cloth from {1000*c[:,1].min():.1f} to {1000*c[:,1].max():.1f} mm')
    print(f'fastest point {1000*np.linalg.norm(v,axis=1).max():.1f} mm/s, min J {r["min_J"]:.3f}, nan {r["nan"]}')
    if pictures:
        from draw import view, strip
        strip([view(np.vstack([b,y]),np.vstack([body.surf_tri,tri+len(b),tri[:,::-1]+len(b)]),np.r_[np.zeros(len(b)),np.ones(len(y))],1.4,az=25,el=22,
                    width=375,height=330,span=.34,centre=(0,.06,0),title=f'{i/60:.2f} s',over=2*len(tri)) for i,y,b in shots],ROOT/'out/cloth.png')
    return c,s,r


if __name__=='__main__':
    main('--no-pictures' not in sys.argv)
