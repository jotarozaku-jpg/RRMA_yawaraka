"""Changing things between frames: time step answers, standing still after a move, saved states, limits, friction."""
import numpy as np
from make import block
from yawaraka.sim import Sim, Material, Skin, Anchor, Collider, IDENTITY
from yawaraka.net import NetSim
from yawaraka.cloth import Cloth


def at(*p):
    return [np.array([*p,0,0,0,1],'f')]


def raises(f):
    try:
        f()
    except ValueError:
        return True
    return False


def swing(s,pull=.35,frames=40):
    """Let a block that was pulled long swing back; returns the smallest J on the way and nan."""
    s.u.assign((s.body.node_x*[pull,-pull/3,-pull/3]).astype('f'))
    s.v.zero_()
    low = 1.
    for _ in range(frames):
        s.frame()
        r = s.report()
        low = min(low,r['min_J'])
    return low,r['nan']


def taut(eta):
    """A block held at three times its length, where the fibres are steepest (e near 1), and nudged inside:
    at the step chosen for the net the motion must not grow. Returns largest / first kinetic energy and e."""
    b = block((4,4,4),.01)
    s = NetSim(b,[Material(200.,.45,eta=eta)],net=2e4,slack=0.,gravity=0.)
    inner = ((b.node_x>.001)&(b.node_x<.039)).all(1)
    s.mask.assign(np.repeat(inner[:,None],3,1).astype('f'))
    s.u.assign((b.node_x*[1.95,0,0]).astype('f'))
    v = np.random.default_rng(5).normal(0,1e-3,b.node_x.shape)*inner[:,None]
    s.v.assign(v.astype('f'))
    first,top = s._kinetic(),0.
    for _ in range(60):
        s.frame()
        top = max(top,s._kinetic())
    return top/first,float(np.sqrt((2.95**2+2)/3)-1),s.report()['nan']


def net_step():
    """The fibres count in every answer about the time step, with and without damping."""
    b = block((3,3,3),.01)
    out = []
    for eta in (0.,2.):
        s = NetSim(b,[Material(1500.,eta=eta)],net=2e5,gravity=0.)
        plain = Sim(b,[Material(1500.,eta=eta)],gravity=0.)
        assert s.dt<=s.dt_limit<plain.dt_limit
        assert not s.set_material(0,rho=100.) and s.set_material(0,rho=1000.)
        assert not s.set_net(50.) and not s.set_net(40.) and s.set_net(0.) and s.set_net(1.)
        assert raises(lambda: s.set_net(-1.))
        assert not s.set_net(20.)
        s.rebuild()
        assert s.dt<=s.dt_limit
        out.append(taut(eta))
    return out


def net_energy():
    """Fibre energy is the integral of the fibre force: compare with a central difference, also beyond e = 1."""
    b = block((1,1,1),.02)
    s = NetSim(b,[Material(0.)],net=900.,gravity=0.)
    worst = 0.
    for lam in (1.3,2.6,4.):                     # e = 0.06, 0.66 and 1.40
        d = b.node_x*[1.,0,0]
        e = []
        for step in (-1e-3,1e-3):
            s.u.assign((d*(lam-1+step)).astype('f'))
            e.append(s.report()['elastic_J'])
        s.u.assign((d*(lam-1)).astype('f'))
        s.force.zero_()
        s._pull()
        want = -float((s.force.numpy()*d).sum())
        worst = max(worst,abs((e[1]-e[0])/2e-3/want-1))
    return worst


def skin_lock():
    """The stiffening beyond the lock strain counts in the time step, and a block that passes it stays stable."""
    b = block((3,3,3),.01)
    s = Sim(b,[Material(1500.,eta=2.)],Skin(.0015,2e4,eta=20.),gravity=0.)
    before = s.dt
    assert not s.set_skin(lock=.05,lock_k=300.)
    loose = s.dt_limit
    s.set_skin(pre=.2)
    assert s.dt_limit<=loose                     # a skin that starts beyond its lock strain is stiffer still
    s.set_skin(pre=0.)
    s.rebuild()
    u = (b.node_x*[.2,0,0]).astype('f')
    def pull(k):
        s.set_skin(lock_k=k)
        s.u.assign(u)
        s.v.zero_()
        s.force.zero_()
        s._boundary(0)
        return float(s.force.numpy()[b.node_x[:,0]==0,0].sum())
    extra = pull(300.)-pull(0.)
    want = .0015*.03*4*300*2e4*(.2-.05)         # four faces, 30 mm wide; thickness x width x lock_k E x strain beyond lock
    s.set_skin(lock_k=300.)
    low,bad = swing(s,.12)
    return before,s.dt,extra/want,low,bad


def anchors():
    """Anchors moved once stay there, also when the step count changes between the move and the frame."""
    b = block((4,2,4),.01)
    ids = b.surf_x[:,1]==0
    b.anchor_x,b.anchor_w,b.anchor_cell = b.surf_x[ids],b.surf_w[ids],b.surf_cell[ids]
    b.anchor_n = np.tile([0,1,0],(ids.sum(),1)).astype('f')
    b.anchor_area = np.full(ids.sum(),.0016/ids.sum(),'f')
    s = Sim(b,[Material(5000.,eta=20.)],anchor=Anchor(2e7,2e7),gravity=0.,alpha=60.)
    foot = b.node_x[:,1]==0
    where = lambda: float(s.u.numpy()[foot,0].mean()*1000)
    target = np.tile([.004,0,0],(s.A,1))
    s.move_anchors(target)
    s.rebuild(s.dt/2)
    track = []
    for _ in range(3):
        s.frame()
        track.append(where())
    saved = s.save_state()
    s.move_anchors(0*target)
    for _ in range(5):
        s.frame()
    home = where()
    s.load_state(saved)
    s.frame()
    for _ in range(20):
        s.frame()
    return track,home,where()


def square(half,step,y):
    a = np.arange(-half,half+step/2,step)
    n = len(a)
    x = np.stack([*np.meshgrid(a,a,indexing='ij'),np.full((n,n),y)],-1)[...,[0,2,1]].reshape(-1,3)
    i = np.arange(n*n).reshape(n,n)
    q = np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
    return x,np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])


def garment():
    """Pins and rigid body moved once stay there; a saved cloth comes back; a broken cloth is reported."""
    b = block((4,2,4),.01)
    b.node_x[:,[0,2]] -= .02
    b.surf_x[:,[0,2]] -= .02
    x,tri = square(.03,.005,.05)
    floor,ftri = square(.06,.03,-.02)
    pins = np.flatnonzero(x[:,0]<-.0299)
    s = Sim(b,[Material(5000.,eta=5.)],gravity=0.,dt=5e-5,cloth=Cloth(x,tri,floor,ftri,pins=pins,E=1e5,rho=300.))
    w = s.wear
    s.frame()
    where = lambda: (1000*(w.x.numpy()[pins,1].mean()-.05),1000*(w.bx.numpy()[s.S:,1].mean()+.02))
    w.move(floor-[0,.004,0],x[pins]+[0,.006,0])
    s.rebuild(4e-5)
    track = []
    for _ in range(3):
        s.frame()
        track.append(where())
    saved,a,v,r = s.save_state(),w.x.numpy().copy(),w.v.numpy().copy(),s.report()
    w.move(floor,x[pins])
    s.frame()
    w.x.assign(np.full_like(a,np.nan))
    s.frame()
    broken = s.report()['nan']
    s.load_state(saved)
    q = s.report()
    back = max(float(abs(w.x.numpy()-a).max()),float(abs(w.v.numpy()-v).max()),abs(q['elastic_J']/r['elastic_J']-1))
    w.set(every=3)
    s.frame()
    track.append(where())
    light = w.mass_host.sum()
    s.rebuild(2.5e-4)
    return track,back,q['nan'] or s.report()['nan'],float(w.mass_host.sum()/light/(1+w.added)-1),w.added,broken


def limited(mass,rho):
    """A box with a force limit lands flat on pinned cloth: the cloth carries it at its real place.
    A light box under heavy cloth must come to rest in the same place."""
    b = block((1,1,1),.01)
    b.node_x[:] -= [0,.5,0]
    b.surf_x[:] -= [0,.5,0]
    x,tri = square(.05,.005,0.)
    edge = np.flatnonzero(abs(x[:,[0,2]]).max(1)>.0499)
    floor,ftri = square(.05,.05,-.4)
    s = Sim(b,[Material(5000.)],gravity=0.,alpha=20.,colliders=[Collider('box',(.04,.005,.04),1e7,.3,'box',force_limit=.5,mass=mass)],
            cloth=Cloth(x,tri,floor,ftri,pins=edge,E=1e5,rho=rho,air=20.))
    a,fast = at(0,.02,0),0.
    for i in range(150):
        z = at(0,.02-.07*min(1,(i+1)/30),0)
        s.frame(IDENTITY,IDENTITY,a,z)
        a = z
        if i>90:
            fast = max(fast,float(np.linalg.norm(s.tools.vel.numpy()[0])*1000))
    real,c = s.collider_poses()[0,:3],s.wear.x.numpy()
    gap = real[1]-.005-c[abs(c[:,[0,2]]).max(1)<.04,1].max()
    return float(real[1]*1000),float(a[0][1]*1000),float(gap*1000),fast,float(s.wear.mass_host.sum()/mass)


def friction():
    """A plate slides over a held block: sideways force / pressing force = mu v / sqrt(v^2 + (5 mm/s)^2)."""
    b = block((3,3,3),.01)
    s = Sim(b,[Material(5000.)],gravity=0.,colliders=[Collider('box',(.05,.01,.05),1e7,.4,'plate')])
    s.mask.zero_()
    worst = 0.
    for v in (.002,.05,.5):
        a,z = at(.015,.0399,.015),at(.015+v/60,.0399,.015)
        s.prev_vel,s.ready = None,False
        s.frame(IDENTITY,IDENTITY,a,z)
        x,y,_ = s.report()['contacts']['plate']['force_N']
        worst = max(worst,abs(-x/y/(.4*v/np.hypot(v,.005))-1))
    return worst


def placing():
    """settle() puts the body, a band and a cloth into the starting pose together, and the band keeps its new height."""
    from yawaraka.sim import Band
    b = block((2,2,2),.02)
    for p in (b.node_x,b.surf_x):
        p -= .02
    ring = .03*np.c_[np.cos(np.arange(32)*np.pi/16),np.zeros(32),np.sin(np.arange(32)*np.pi/16)]
    up = at(0,.05,0)[0]
    s = Sim(b,[Material(5000.,eta=5.)],gravity=0.,band=Band(ring,.01,2,.001,1e5,0.,1.,1000.,.2,1e6))
    r = s.settle(up,max_time=.5)
    band = float(s.band_nodes()[:,1].mean()*1000)
    x,tri = square(.03,.005,.05)
    floor,ftri = square(.06,.03,-.03)
    s = Sim(b,[Material(5000.,eta=5.)],gravity=0.,cloth=Cloth(x,tri,floor,ftri,E=1e5))
    turned = np.array([0,0,0,0,0,np.sqrt(.5),np.sqrt(.5)],'f')           # y turns to -x
    s.settle(turned,max_time=.2)
    return band,r['converged'] and not r['nan'],s.wear.x.numpy().mean(0)*1000


def settling():
    """An interrupted settle() leaves full gravity; a collider whose limit was lifted does not keep it from ending."""
    b = block((3,3,3),.01)
    s = Sim(b,[Material(12000.)],colliders=[Collider('sphere',.01,1e7,.1,n,force_limit=5.) for n in 'ab'],gravity=0.)
    frame,count = s.frame,[0]
    def stop(*a,**k):
        count[0] += 1
        if count[0]==4:
            raise KeyboardInterrupt
        frame(*a,**k)
    a = at(.05,.5,0)+at(-.05,-.5,0)
    s.frame = stop
    try:
        s.settle(IDENTITY,a)
    except KeyboardInterrupt:
        pass
    s.frame = frame
    for _ in range(5):
        z = [a[0]-np.array([0,.02,0,0,0,0,0],'f'),a[1]]
        s.frame(IDENTITY,IDENTITY,a,z)
        a = z
    s.set_collider(0,force_limit=None)
    return s.g_scale,s.alpha,s.settle(IDENTITY,a,max_time=1.5)['converged']


def guards():
    """Wrong input is refused, and mass_floor does what it says."""
    from dataclasses import replace
    b = block((2,2,2),.01)
    s = Sim(b,[Material(5000.)],Skin(.001,1e4))
    light = Sim(replace(b,mass_floor=5e-4),[Material(5000.)])
    from shapes.build import Hexes,length
    dot = lambda p: length(p)-.004
    nan = float('nan')
    bad = [lambda: s.set_skin(pre=-1.),lambda: s.set_skin(E=nan),lambda: s.set_material(0,E=-1.),lambda: s.set_band(1.),
           lambda: Hexes(dot,dot,[-.01]*3,[.01]*3,.005),lambda: Hexes(lambda p: dot(p)-.01,lambda p: dot(p)-.01,[-.01]*3,[.01]*3,.002),
           lambda: Sim(b,[Material(1.)],near=0),lambda: Sim(b,[Material(1.)],anchor=Anchor(1.,1.,slip_k=2.)),
           lambda: Sim(b,[Material(1.)],colliders=[Collider('sphere',.01,1.,0.,'a',mass=0.)]),lambda: s.set_skin(None)]
    refused = all(raises(f) for f in bad)
    s.set_skin(E=2e4)                            # a refused change leaves nothing behind
    s.set_material(0,rho=900.)
    two = Sim(b,[Material(5000.)],colliders=[Collider('sphere',.01,1e6,0.,n) for n in 'ab'],gravity=0.)
    a = at(.1,0,0)+at(.2,0,0)
    two.frame(IDENTITY,IDENTITY,a,a)
    two.set_collider(-1,force_limit=1.)          # counts from the end, like a list
    return refused and abs(two.collider_poses()[1,0]-.2)<1e-6 and light.masses.min()>=5e-4 and light.mass_added>0
