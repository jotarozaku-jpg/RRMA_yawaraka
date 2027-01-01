import numpy as np
import warp as wp
from .solid import Vec, V, Float, Cells, Table
from .boundary import Points

wp.set_module_options({"enable_backward": False})


@wp.kernel
def linear_skin(p: Points, tri: Cells, dm: Table, props: Float, mode: int):
    i = wp.tid()
    a,b,c = tri[i,0],tri[i,1],tri[i,2]
    g,h,j = dm[i,0],dm[i,1],dm[i,2]
    x,y = p.rest[b]-p.rest[a],p.rest[c]-p.rest[a]
    u,v = g*x,h*x+j*y
    dx,dy = p.v[b]-p.v[a],p.v[c]-p.v[a]
    du,dv = g*dx,h*dx+j*dy
    e,l = wp.dot(u,du),wp.dot(v,dv)
    m = 0.5*(wp.dot(u,dv)+wp.dot(v,du))
    pre,nu = props[3],props[2]
    shear = 2.*props[4]*(1.+pre)*(1.+pre)
    bulk,tension = float(0.),float(0.)
    if mode==2:
        shear = props[1]/(1.+nu)
        bulk = shear*nu/(1.-nu)
        tension = props[1]*pre/((1.-nu)*(1.+pre))
        # the skin may pass its lock strain at any moment: always count the extra stiffness
        lock = props[8]*props[1]
        shear += lock
        tension += lock*wp.max(0.,pre-props[7])/(1.+pre)
    p1 = (shear-tension)*(e*u+m*v)+bulk*(e+l)*u+tension*du
    p2 = (shear-tension)*(m*u+l*v)+bulk*(e+l)*v+tension*dv
    vol = props[0]*dm[i,3]
    fb,fc = -vol*(g*p1+h*p2),-vol*j*p2
    wp.atomic_add(p.f,b,fb)
    wp.atomic_add(p.f,c,fc)
    wp.atomic_add(p.f,a,-fb-fc)


@wp.kernel
def springs(p: Points, x: Vec, f: Vec, k: float):
    i = wp.tid()
    dx = V()
    for j in range(8):
        dx += p.w[i,j]*x[p.nodes[i,j]]
    for j in range(8):
        wp.atomic_add(f,p.nodes[i,j],-k*p.area[i]*p.w[i,j]*dx)


@wp.kernel
def apply_mass(x: Vec, f: Vec, mass: Float, norm: Float):
    i = wp.tid()
    y = -f[i]/mass[i]
    wp.atomic_add(norm,0,mass[i]*wp.dot(y,y))
    x[i] = y
    f[i] = V()


@wp.kernel
def normalize(x: Vec, norm: Float):
    i = wp.tid()
    x[i] = x[i]/wp.sqrt(wp.max(1.e-30,norm[0]))


def iterate(s,x,f,mass,apply):
    n = len(x)
    norm = s._zeros(1,float)
    def iteration():
        norm.zero_()
        apply()
        s._run(apply_mass,n,x,f,mass,norm)
        s._run(normalize,n,x,norm)
    iteration()
    with wp.ScopedCapture(device=s.device,force_module_load=False) as cap:
        iteration()
    for _ in range(48):
        wp.capture_launch(cap.graph)
    return float(np.sqrt(norm.numpy()[0]))


def band_modes(s,belt,dm):
    c = belt.cfg
    p = Points()
    p.rest = belt.ref
    n = len(belt.x)
    p.v = s._array(np.random.default_rng(16).normal(size=(n,3)),V)
    p.f = s._zeros(n)
    props = s._array([c.thickness,c.E,c.nu,0.,c.eta,0.,0.,0.,0.])
    def mode(m):
        def apply():
            s._run(linear_skin,len(belt.tri),p,belt.tri,dm,props,m)
        return iterate(s,p.v,p.f,belt.mass,apply)
    return mode(2),mode(3) if c.eta else 0.


def power(s,mode):
    from . import boundary as b
    visc = mode==3
    tie = 0.
    if s.tied:
        a = s.anchor
        tie = a.slip_eta if visc else max(a.k_n,a.k_t,a.slip_k)
    if visc and not (tie or (s.skin and s.skin.eta) or any(m.eta for m in s.materials)):
        return 0.
    contact = sum(c.k for c in s.colliders)+(2*s.self_k if s.grid else 0.)
    if s.band:
        contact += 2*s.band.k
    x = s._array(np.random.default_rng(27).normal(size=(s.N,3)),V)
    f = s._zeros(s.N)
    def apply():
        s._element(mode,x,f)
        if s.skin:
            s._run(b.gather,s.S,s.surf,x,x)
            s._run(linear_skin,s.T,s.surf,s.tri,s.dm,s.skin_props,mode)
            s._run(b.transfer,s.S,s.surf,f)
        if tie:
            s._run(springs,s.A,s.pins,x,f,tie)
        if contact and not visc:
            s._run(springs,s.S,s.surf,x,f,contact)
    return iterate(s,x,f,s.mass,apply)


def estimate(s):
    K,D = power(s,2)+s._more_stiffness(),power(s,3)
    for c in s.colliders:
        if c.force_limit is not None:
            K += 40000+c.k*s.area.sum()/c.mass
            D = max(D,400.)
    if s.band:
        kb,db = s.belt.rates()
        K,D = max(K,kb),max(D,db)
    s.rates = K,D
    # Symplectic Euler, K dt^2 + 2 D dt < 4.
    return (1.45 if D else .8)/max(1.,np.sqrt(K+.25*D*D)+.5*D)
