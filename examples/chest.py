"""A soft bulge on a rigid rib cage, moved like a run: the rib cage pose goes in every frame, the bulge lags behind and settles.

This is the shape of a character set-up without a character: dome() stands in for the chest, and the rib cage pose would come
from the character's chest bone. The printed motion is in the rib cage's own frame (x = left, y = up, z = front).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'examples')]
import numpy as np
from scipy.spatial.transform import Rotation
from shapes.build import dome
from yawaraka.sim import Sim, Material, Skin, Anchor, IDENTITY

E,K = 1600.,150e3          # inside: stiffness and resistance to volume change, Pa
FPS = 60
RUN = 2.0                  # seconds of running, then standing still
STEP_HZ,BOB = 2.6,.025     # steps per second and how far the rib cage goes up and down (m, each way)


def rib_cage(t):
    """Rib cage pose at time t: [x, y, z, qx, qy, qz, qw] in metres, y up. Up and down with a little twist, like a run."""
    ease = lambda u: np.clip(u,0,1)**2*(3-2*np.clip(u,0,1))
    on = ease(t/.4)*(1-ease((t-RUN+.4)/.4))                       # starts and stops over 0.4 s
    pose = IDENTITY.copy()
    pose[1] = on*BOB*np.sin(2*np.pi*STEP_HZ*t)
    pose[3:] = Rotation.from_euler('y',on*6*np.sin(np.pi*STEP_HZ*t),degrees=True).as_quat()
    return pose


def to_rib_cage(points,pose):
    """World points -> the rib cage's own frame."""
    return Rotation.from_quat(pose[3:]).inv().apply(points-pose[:3])


def main():
    s = Sim(dome().soft(),
            [Material(E,.5-E/(6*K),rho=1000.,eta=20.,c=30.)],    # the inside; c keeps small elements from folding
            Skin(.0015,20e3,eta=60.,lock=.12,lock_k=60.),        # the skin: stretches freely up to 12 %, then stiffens
            Anchor(2e7,2e7),                                     # held to the rib cage
            fps=FPS)
    s.settle(rib_cage(0.))                                       # let it sag under gravity before the first frame
    rest = to_rib_cage(s.surface(),rib_cage(0.))
    tip = int(np.argmax(rest[:,2]))                              # the point furthest to the front
    print('  time   rib cage   tip against the rib cage (up, side, front)')
    low,high,worst,still = np.full(3,1e9),np.full(3,-1e9),1.,None
    for i in range(1,int(3.*FPS)+1):
        t0,t1 = (i-1)/FPS,i/FPS
        a,b = rib_cage(t0),rib_cage(t1)
        s.frame(a,b)
        d = 1000*(to_rib_cage(s.surface(),b)[tip]-rest[tip])[[1,0,2]]     # mm: up, side, front
        worst = min(worst,s.report()['min_J'])
        if .4<=t1<=RUN-.4:
            low,high = np.minimum(low,d),np.maximum(high,d)
        if 1.<t1<=1.4 and i%3==0:                                        # one step, every 3 frames
            print(f'{t1:5.2f} s  {1000*b[1]:+6.1f} mm   {d[0]:+6.1f} {d[1]:+6.1f} {d[2]:+6.1f} mm')
        if t1>RUN and still is None and np.abs(d).max()<.5:
            still = t1-RUN
    up,side,front = high-low
    print(f'while running: the tip moves {up:.1f} mm up and down, {side:.1f} mm to the side, {front:.1f} mm back and forth')
    print(f'after stopping: within 0.5 mm of the rest shape {still:.2f} s later.  lowest min J {worst:.3f} (above 0 = no element turned inside out)')

if __name__=='__main__':
    main()
