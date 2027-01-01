import numpy as np
from make import block
from yawaraka.sim import Sim, Material, Band, wp


@wp.kernel
def detect_inversion(j: wp.array(dtype=float), bad: wp.array(dtype=int)):
    if not (j[wp.tid()]>0.):
        wp.atomic_max(bad,0,1)


def monitor(s):
    evaluate = s._solid
    bad = s._zeros(1,int)
    def checked(measure=True):
        evaluate(True)
        s._run(detect_inversion,s.J.size,s.J,bad)
    checked()
    s.force.zero_()
    s._solid = checked
    return bad


def cylinder():
    R,t = .08,.001
    M = 64
    angles = np.arange(2*M)*np.pi/M
    ring = np.c_[np.cos(angles),np.zeros(2*M),np.sin(angles)]
    b = block((1,1,1),.2)
    b.node_x[:] -= .1
    b.surf_x = np.vstack([ring*R+[0,h,0] for h in (-.08,.08)]).astype('f')
    a = np.arange(2*M)
    d = np.roll(a,-1)
    b.surf_tri = np.vstack([np.c_[a,a+2*M,d],np.c_[d,a+2*M,d+2*M]]).astype('i')
    b.surf_part = b.surf_cell = np.zeros(len(b.surf_x),'i')
    from make import bits
    rel = (b.surf_x/.2+.5)[:,None,:]
    b.surf_w = np.where(bits,rel,1-rel).prod(2)
    band = Band((R+t/2)*ring[1::2],.032,4,t,2.e5,0.,1.,1000.,.2,4e7)
    s = Sim(b,[Material(1.e5)],band=band,alpha=130.,gravity=0.)
    s.mask.zero_()
    for scale in np.linspace(1.,.76,15):
        assert s.set_band(scale=scale)
        s.frame()
    for _ in range(15):
        s.frame()
    r = s.report()
    saved = s.save_state()
    initial = s.band_nodes()
    s.set_band(dz=-.012)
    for _ in range(5):
        s.frame()
    assert s.band_nodes()[:,1].mean()<initial[:,1].mean()-.001
    assert s.report()['band']['slip_mm']>r['band']['slip_mm']
    s.load_state(saved)
    np.testing.assert_array_equal(initial,s.band_nodes())
    expected = t*band.E*(1/.76-1)
    return r,expected,expected/R*.001,s.dt


def balls():
    from profile_sim import model,build
    b = build.ball().soft()
    for E in (500.,1000.,2000.):
        s = model(b,E,gravity=0.)
        if not s.set_skin(E=350000.):
            s.rebuild()
        bad = monitor(s)
        v0 = s.report()['volume_m3']
        r = s.settle(max_time=1.5)
        assert not bad.numpy()[0], 'inverted quadrature point during settling'
        del s._solid
        X = s.nodes()
        J = s.J.numpy().reshape(-1,8)
        p = np.sum(X*s.internal(),dtype=float)/(3*(J*s.dv).sum())
        vol = r['volume_m3']/v0-1
        stretch = (1+vol)**(1/3)
        z = (1+s.skin.pre)*stretch
        T = s.skin.thickness*s.skin.E/(1-s.skin.nu)*(z-1)/z
        ref = 2*T/(.1*stretch)
        yield E,p,ref,vol,-ref/150000,r['min_J'],r['converged'],s.dt


def dome():
    from profile_sim import model,build
    s = model(build.dome().soft())
    a = s.settle(max_time=1.)
    b = s.settle(max_time=1.)
    return a,b,s.dt
