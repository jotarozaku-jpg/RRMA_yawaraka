import sys
import time
import traceback
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import checks as c
import second,extra,net,drape,changes


def sequence(a,scale=1):
    return " -> ".join(f"{v*scale:.6g}" for v in a)


def evaluate(i):
    if i==1:
        a,b,_ = c.patch()
        return max(a,b)<1e-3, f"shear {a:.5g}, stretch {b:.5g}"
    if i==2:
        e = c.patch()[2]
        return e<1e-3, f"90 deg {e:.5g}"
    if i==3:
        e,nu = c.tension()
        return abs(e/c.E-1)<=.02 and abs(nu/c.nu-1)<.02, f"{e:.3f} / {c.E:.1f} Pa, nu {nu:.6f}"
    if i in (4,6):
        v,target = c.layer(0. if i==4 else 12.)
        return abs(v/target-1)<=(.02 if i==4 else .1), f"{v:.7g} / {target:.7g} "+("Hz" if i==4 else "zeta")
    if i==5:
        runs = [c.beam(n) for n in (2,4,8)]
        a = np.array([r[0] for r in runs])
        target = runs[0][1]
        err = abs(a/target-1)
        return np.all(np.diff(err)<0) and err[-1]<=.05, f"{sequence(a,1000)} / {target*1000:.5f} mm, {err[-1]:.3%}"
    if i==7:
        p,e,dt = c.conservation()
        pf,ef,dtf = c.conservation(2.e-5)
        return max(p,e,pf,ef)<=.01, (f"dt {dt*1e6:.3f} us, momentum {p:.5%}, energy {e:.5%}"
                                    f", dt {dtf*1e6:.3f} us, momentum {pf:.5%}, energy {ef:.5%}")
    if i==8:
        runs = [c.indent(n) for n in (4,8,16,32)]
        f = np.array([r[0] for r in runs])
        target = runs[0][1]
        err = abs(f/target-1)
        depth = np.array([r[6] for r in runs])
        actual = abs(f/(target*(1-depth/2)**1.5)-1)
        ok = np.all(np.diff(err)<0) and err[-1]<=.15 and np.all(np.diff(actual)<0) and actual[-1]<=.15 and not any(r[4] for r in runs)
        return ok, (f"{sequence(f)} / {target:.6f} N, error % {sequence(err,100)}"
                    f"\n                     plate 2 mm, actual mm {sequence(2-depth)}, depth mm {sequence(depth)}, height-based error % {sequence(actual,100)}")
    if i==9:
        _,_,v,j,bad,dt,d,_ = c.indent(8,.35)
        return abs(v)<.05 and j>0 and not bad, f"dV {v:.4%}, min J {j:.6f}, nan {bad}, depth {d:.4f} mm, dt {dt*1e6:.3f} us"
    if i==10:
        err = c.membrane()
        return err.max()<=.03, f"biaxial {err[:2].max():.6g}, prestress {err[2:].max():.6g}"
    if i==11:
        j,r,bad = c.invert()
        return j<0 and abs(r-1)<.01 and not bad, f"J {j:.6f} -> {r:.6f}, nan {bad}"
    if i==12:
        C,T,dt,n,r = c.speed()
        return True, f"{C} cells, {T} triangles, dt {dt*1e6:.4f} us x {n}, speed x {sequence(r)}, best {max(r):.4f}, median {np.median(r):.4f}"
    if i==13:
        err = extra.warped()
        return err<1e-3, f"warped patch {err:.6g}"
    if i==14:
        ok,msg = True,[]
        for E,p,ref,v,v0,j,converged,dt in second.balls():
            ok &= abs(p/ref-1)<=.1 and abs(v-v0)<=.005 and j>0 and converged
            msg.append(f"E {E:g} Pa, p {p:.2f}/{ref:.2f} Pa, dV {v:.4%}/{v0:.4%}, J {j:.5f}, {dt*1e6:.2f} us")
        return ok,"\n                      ".join(msg)
    if i==15:
        a,b,dt = second.dome()
        return all(r['converged'] and r['min_J']>0 for r in (a,b)), (
            f"KE {a['kinetic_J']:.4g} -> {b['kinetic_J']:.4g}, J {b['min_J']:.5f}, {dt*1e6:.3f} us")
    if i==16:
        r,T,p,dt = second.cylinder()
        b = r['band']
        t,q = b['tension_p95_N_m'],b['p95_kPa']
        return max(abs(t/T-1),abs(q/p-1))<=.10 and b['min_gap_mm']>=0 and not r['nan'], (
            f"T {t:.4f}/{T:.4f} N/m, p {q:.5f}/{p:.5f} kPa, gap {b['min_gap_mm']:.4f} mm, {dt*1e6:.3f} us")
    if i==17:
        errs = extra.legacy()
        return max(errs)<1.e-4,f"force, displacement, velocity {sequence(errs)}"
    if i==18:
        got,want = net.stretch()
        same,push = net.silent()
        left,j,bad,dt = net.hold()
        return abs(got/want-1)<1e-3 and same<2e-6 and push==0 and abs(left)<.01 and j>0 and not bad, (
            f"pull {got*1000:.5f}/{want*1000:.5f} mN, off {same:g}, compressed {push:g}, returned {left:.3%}, {dt*1e6:.2f} us")
    if i==19:
        gap,low,speed,bad,want = drape.drape()
        return .5*want<gap<2*want and low>12 and speed<20 and not bad, (
            f"cloth rests {gap:.2f} mm above the mound (set {want:.2f}), lowest {low:.1f} mm above the base, {speed:.1f} mm/s")
    if i==20:
        runs,e = changes.net_step(),changes.net_energy()
        return max(r[0] for r in runs)<1.5 and not any(r[2] for r in runs) and e<2e-3, (
            f"taut fibres (e {runs[0][1]:.2f}), largest / first kinetic energy {sequence([r[0] for r in runs])}, fibre energy against force {e:.3g}")
    if i==21:
        before,dt,force,low,bad = changes.skin_lock()
        return dt<before and abs(force-1)<1e-3 and low>0 and not bad, (
            f"dt {before*1e6:.2f} -> {dt*1e6:.2f} us, force beyond lock {force:.6f} of the formula, min J {low:.4f}, nan {bad}")
    if i==22:
        track,home,again = changes.anchors()
        pins,back,bad,extra_mass,added,broken = changes.garment()
        ok = abs(np.array([*track[1:],again])-4).max()<.1 and abs(home)<.1 and np.allclose(pins,[[6,-4]]*4,atol=.02)
        return ok and back<1e-5 and not bad and broken and added>.1 and abs(extra_mass)<1e-6, (
            f"anchors {sequence(track)} mm (to 4), home {home:.4f}, restored {again:.4f}; pins, floor {sequence(np.ravel(pins))} mm (to 6, -4)"
            f"\n                     cloth restored to {back:.2g}, broken cloth reported {broken}, mass added at a coarse step {added:.0%}")
    if i==23:
        runs = [changes.limited(*k) for k in ((.05,300.),(.005,3000.),(.002,6000.))]
        place = [r[0] for r in runs]
        ok = np.ptp(place)<.05 and all(r[1]<r[0]-5 and -.1<r[2]<1.5 and r[3]<1 for r in runs)
        return ok, (f"box sent to {runs[0][1]:.1f} mm, held by the cloth at {sequence(place)} mm, gap {sequence([r[2] for r in runs])} mm (0.8 set)"
                    f"\n                     cloth / box mass {sequence([r[4] for r in runs])}, late speed {sequence([r[3] for r in runs])} mm/s")
    if i==24:
        mu = changes.friction()
        g,alpha,done = changes.settling()
        band,rest,cloth = changes.placing()
        ok = changes.guards()
        return mu<1e-3 and g==1 and alpha==0 and done and rest and abs(band-50)<.5 and np.allclose(cloth,[-50,0,0],atol=.5) and ok, (
            f"friction error {mu:.3g}, gravity after a stop {g:g}, settles {done}, band lifted to {band:.2f} mm (50), "
            f"cloth turned to {sequence(cloth)} mm (-50, 0, 0), wrong input refused {ok}")
    extra.updates()
    return True, f"fiber, anchors, settle, graph, restore, drive, self contact, slip {c.extras():.6f} mm"


def main():
    started = time.perf_counter()
    failed = []
    print(" # | result | seconds | measured / reference",flush=True)
    for i in range(1,26):
        start = time.perf_counter()
        try:
            ok,msg = evaluate(i)
        except Exception:
            traceback.print_exc()
            ok,msg = False,"exception"
        if not ok:
            failed.append(i)
        label = ("INFO" if i==12 else "PASS") if ok else "FAIL"
        print(f"{str(i) if i!=25 else '+':>2} | {label:6} | {time.perf_counter()-start:7.2f} | {msg}",flush=True)
    print(f"total {time.perf_counter()-started:.2f} s, failed {failed}")
    return int(bool(failed))


if __name__=="__main__":
    sys.exit(main())
