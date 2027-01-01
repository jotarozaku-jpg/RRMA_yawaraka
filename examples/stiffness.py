"""Squeeze the same ball between two plates with different material settings and compare the numbers."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'examples')]
import numpy as np
from shapes.build import ball
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY

CASES = [('soft','1 kPa',dict(E=1e3)),('standard','3 kPa',dict(E=3e3)),('firm','10 kPa',dict(E=1e4)),
         ('standard, weak volume control','3 kPa, K = 3 kPa',dict(E=3e3,K=3e3))]
R,SQUEEZE = .10,.35


def plates(h):
    low,high = IDENTITY.copy(),IDENTITY.copy()
    low[1],high[1] = -h,h
    high[3:] = [1,0,0,0]                # turned over, so that its free side faces down
    return [low,high]


def run(body,E,K=150e3):
    s = Sim(body,[Material(E,.5-E/(6*K),eta=E/120)],Skin(.0015,40e3,eta=60.),gravity=0.,alpha=2.,
            colliders=[Collider('plane',(),4e7,.3,'low'),Collider('plane',(),4e7,.3,'high')])
    start = s.report()['volume_m3']
    ease = lambda u: np.clip(u,0,1)**2*(3-2*np.clip(u,0,1))
    h = lambda t: R*(1.002-SQUEEZE*(ease(t/.6)-ease((t-1.)/.3)))
    low = 1.
    for i in range(1,181):
        s.frame(IDENTITY,IDENTITY,plates(h((i-1)/60)),plates(h(i/60)))
        if i%5==0:
            low = min(low,s.report()['min_J'])
        if i==60:
            r = s.report()
            x = s.surface().copy()
            held = abs(r['contacts']['high']['force_N'][1]),100*r['volume_m3']/start,100*np.ptp(x[:,0])/(2*R)
    return x,held,100*np.ptp(s.surface()[:,1])/(2*R),low


def main(pictures=True):
    body = ball(2*R).soft()
    print(f'{"case":32}{"force":>9}{"volume":>10}{"width":>9}{"height 2 s after":>19}{"min J":>8}')
    shots = []
    for name,label,k in CASES:
        x,(f,v,w),back,low = run(body,**k)
        print(f'{name:32}{f:7.2f} N{v:8.1f} %{w:7.1f} %{back:17.1f} %{low:8.3f}')
        shots.append((f'{label}\n{f:.1f} N, volume {v:.1f} %',x))
    if pictures:
        from draw import view, strip
        strip([view(x,body.surf_tri,np.linalg.norm(x-body.surf_x,axis=1),.05,az=20,el=10,width=320,height=300,span=.33,centre=(0,0,0),title=t)
               for t,x in shots],ROOT/'out/stiffness.png')


if __name__=='__main__':
    main('--no-pictures' not in sys.argv)
