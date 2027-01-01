"""A very soft bulge hanging from a turned plate, with and without the tension-only fibre net."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'examples')]
import numpy as np
from shapes.build import plate
from yawaraka.sim import Material, Skin, Anchor, Collider, IDENTITY
from yawaraka.net import NetSim

DOWN = np.array([0,0,0,np.sqrt(.5),0,0,np.sqrt(.5)],np.float32)      # the front (+z) points at the ground


def main(pictures=True):
    body = plate().soft()
    shots = []
    print('   net     hangs by   touch force at 10 mm')
    for net in (0.,4000.,16000.):
        s = NetSim(body,[Material(500.,.5-500/(6*150e3),eta=8.)],Skin(.0015,4e3,eta=30.),Anchor(2e7,2e7),
                   [Collider('sphere',.03,3e7,.3,'ball')],net=net)
        away = IDENTITY.copy()
        away[1] = -.5
        s.settle(DOWN,[away],max_time=2.5)
        x = s.surface().copy()
        drop = 1000*(-body.surf_x[:,2].max()-x[:,1].min())
        tip = x[x[:,1].argmin()]
        pose = lambda d: [np.r_[tip-[0,.0305-d,0],0,0,0,1].astype('f')]
        for i in range(60):
            s.frame(DOWN,DOWN,pose(-.01+.02*min(1,i/40)),pose(-.01+.02*min(1,(i+1)/40)))
        f = np.linalg.norm(s.report()['contacts']['ball']['force_N'])
        print(f'{net:6.0f} Pa {drop:8.1f} mm {f:14.2f} N')
        shots.append((f'net {net/1000:g} kPa\nhangs by {drop:.0f} mm',x))
    if pictures:
        from draw import view, strip
        rest = np.c_[body.surf_x[:,0],-body.surf_x[:,2],body.surf_x[:,1]]
        strip([view(x,body.surf_tri,np.linalg.norm(x-rest,axis=1),.05,az=25,el=-8,width=400,height=340,span=.30,centre=(0,-.06,0),title=t)
               for t,x in shots],ROOT/'out/fibres.png')


if __name__=='__main__':
    main('--no-pictures' not in sys.argv)
