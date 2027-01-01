import numpy as np
from make import block,bits
from yawaraka.sim import Sim, Material, Skin, Anchor, Collider, IDENTITY

E, nu, rho = 12000., .49, 1000.
mu = E/(2*(1+nu))
lam = mu/(1-2*nu)


def patch():
    b = block((1,1,1),.02)
    s = Sim(b,[Material(E)])
    errs = []
    for F in (np.array([[1,.15,0],[0,1,0],[0,0,1]]),np.diag([1.05,.98,1.]),
              np.array([[0,-1,0],[1,0,0],[0,0,1]])):
        s.u.assign((b.node_x@(F-np.eye(3)).T).astype('f'))
        J = np.linalg.det(F)
        P = mu*F+(lam*(J-1)-mu)*J*np.linalg.inv(F).T
        f = -(bits-.5)@P.T*b.h**2/2
        err = np.linalg.norm(s.internal()[b.cell_nodes[0]]-f)
        errs.append(err/max(np.linalg.norm(f),mu*b.h**2 if J==1 and F[0,0]==0 else 1e-12))
    return errs


def tension():
    b = block((6,2,2),.01)
    s = Sim(b,[Material(E)])
    x = b.node_x
    def stress(a):
        lo,hi = -.002,.002
        for _ in range(22):
            r = (lo+hi)/2
            s.u.assign((x*[a,r,r]).astype('f'))
            f = s.internal()
            if f[x[:,1]==0,1].sum()>0:
                hi=r
            else:
                lo=r
        return f[x[:,0]==0,0].sum()/.02**2,r
    a,p = stress(.001)
    b,q = stress(-.001)
    return (a-b)/.002,(q-p)/.002


def layer(eta=0.):
    L = .1
    b = block((1,16,1),L/16)
    s = Sim(b,[Material(E,eta=eta)],gravity=0.,fps=240)
    y = b.node_x[:,1]
    mask = np.zeros_like(b.node_x)
    mask[:,0] = y>0
    s.mask.assign(mask)
    s.u.assign(mask*(.0001*np.sin(np.pi*y[:,None]/(2*L))))
    history = []
    for _ in range(300):
        s.frame()
        history.append(s.u.numpy()[-1,0])
    from scipy.signal import find_peaks
    p = np.array(history)
    peaks = find_peaks(p)[0]
    a,b1,c = p[peaks-1],p[peaks],p[peaks+1]
    t = peaks+.5*(a-c)/(a+c-2*b1)
    f = 240/np.mean(np.diff(t))
    f0 = np.sqrt(mu/rho)/(4*L)
    z = np.mean(np.log(b1[:-1]/b1[1:]))/(2*np.pi)
    return (z/np.sqrt(1+z*z),np.pi*f0*eta/mu) if eta else (f,f0)


def indent(n,delta=.04,k=4e7):
    from make import hemi
    R = .05
    b = hemi(n,R)
    s = Sim(b,[Material(E)],colliders=[Collider("plane",(),k,0.,"plate")],
            gravity=0.,fps=100,alpha=140.)
    vol = s.report()['volume_m3']
    mask = np.ones_like(b.node_x)
    mask[b.node_x[:,1]==0,1] = 0
    s.mask.assign(mask)
    start = np.array([0,R,0,1,0,0,0])
    old = start
    for i in range(50):
        p = start.copy()
        p[1] -= R*delta*(1-np.cos(np.pi*min(1,(i+1)/20)))/2
        s.frame(IDENTITY,IDENTITY,[old],[p])
        old = p
    r = s.report()
    force = r['contacts']['plate']['force_N'][1]
    contact = r['contacts']['plate']
    y = s.surface()[:,1]
    active = y>np.float32(p[1])
    np.testing.assert_allclose(contact['max_indent_mm'],1000*(b.surf_x[active,1]-y[active]).max(),atol=1e-5)
    np.testing.assert_allclose(contact['max_depth_mm'],1000*(y.max()-np.float32(p[1])),atol=1e-5)
    target = (4/3)*E/(1-nu**2)*R**2*delta**1.5
    return force,target,r['volume_m3']/vol-1,r['min_J'],r['nan'],s.dt,r['contacts']['plate']['max_depth_mm'],r['kinetic_J']


def beam(n):
    D = .02
    L = 8*D
    area = D**2
    inertia = D**4/12
    compliance = L**3/(3*E*inertia)+L/((5/6)*mu*area)
    load = .002*L/compliance
    omega = 1.875104**2*np.sqrt(E*inertia/(rho*area))/L**2
    b = block((8*n,n,n),D/n)
    s = Sim(b,[Material(E)],gravity=0.,alpha=1.7*omega,fps=20)
    mask = np.ones_like(b.node_x)
    mask[b.node_x[:,0]==0] = 0
    s.mask.assign(mask)
    end = b.node_x[:,0]==np.float32(L)
    w = np.ones(end.sum())
    for ax in [1,2]:
        w[b.node_x[end,ax]==0] *= .5
        w[b.node_x[end,ax]==np.float32(D)] *= .5
    w /= w.sum()
    f = np.zeros_like(b.node_x)
    f[end,1] = -load*w
    s.load.assign(f)
    for i in range(round(12/omega*s.fps)):
        s.frame()
    return -w@s.u.numpy()[end,1],load*compliance,s.dt,s._kinetic()


def conservation(dt=None):
    b = block((4,4,4),.01)
    s = Sim(b,[Material(E)],gravity=0.,dt=dt)
    v = np.tile([.03,-.02,.01],(s.N,1))
    v[:,0] += .1*np.cos(np.pi*b.node_x[:,1]/.04)
    s.v.assign(v.astype('f'))
    p0 = s.masses@v
    e0 = s._kinetic()
    ep,ee = [],[]
    for _ in range(60):
        s.frame()
        r = s.report()
        ep.append(np.linalg.norm(s.masses@s.v.numpy()-p0)/np.linalg.norm(p0))
        ee.append(abs((r['kinetic_J']+r['elastic_J'])/e0-1))
    return np.max(ep),np.max(ee),s.dt


def membrane():
    b = block((1,1,1),.1)
    tri = b.surf_tri
    b.surf_tri = tri[(b.surf_x[tri,2]==0).all(1)]
    s = Sim(b,[Material(0.)],skin=Skin(.001,1.e5))
    out = []
    for pre,strain in [(0.,.03),(.2,0.)]:
        s.set_skin(pre=pre)
        s.u.assign((b.node_x*strain).astype('f'))
        s.force.zero_()
        s._boundary(0)
        f = s.force.numpy()
        target = ((1+pre)*(1+strain)-1)*1.e5/.55*.001*.1/(1+pre)
        out.extend([f[b.node_x[:,axis]==0,axis].sum()/target-1 for axis in (0,1)])
    return np.abs(out)


def invert():
    b = block((1,1,1),.025)
    s = Sim(b,[Material(E)],gravity=0.,alpha=300.,fps=200,dt=.00008)
    u = np.zeros_like(b.node_x)
    u[:,0] = -1.5*b.node_x[:,0]
    s.u.assign(u)
    r0 = s.report()
    for _ in range(30):
        s.frame()
    r = s.report()
    return r0['min_J'],r['min_J'],r['nan'] or r0['nan']


def speed():
    import warp as wp
    import time
    b = block((31,31,31),.008)
    cols = [Collider(k,z,4e7,.3,k) for k,z in [('plane',()),('sphere',.03),('capsule',(.02,.04))]]
    s = Sim(b,[Material(E)],colliders=cols,gravity=0.)
    poses = np.array([IDENTITY]*3)
    poses[:,:3] = [[0,.0001,0],[.1,.2779,.1],[.2679,.1,.1]]
    def run(n):
        for _ in range(n):
            s.frame(IDENTITY,IDENTITY,poses,poses)
        wp.synchronize_device(s.device)
    run(2)
    rates = []
    for _ in range(3):
        t = time.perf_counter()
        run(15)
        rates.append(.25/(time.perf_counter()-t))
    assert not s.report()['nan']
    return s.C,s.T,s.dt,s.steps,rates


def extras():
    b = block((2,2,2),.01)
    ids = b.surf_x[:,1]==0
    b.anchor_x = b.surf_x[ids]
    b.anchor_w = b.surf_w[ids]
    b.anchor_cell = b.surf_cell[ids]
    b.anchor_n = np.tile([0,1,0],(ids.sum(),1)).astype('f')
    b.anchor_area = np.full(ids.sum(),.0004/ids.sum(),'f')
    b.fiber_dir = np.tile([1,0,0],(8,1)).astype('f')
    s = Sim(b,[Material(E,eta=3.,fiber_k=1.e4,fiber_beta=2.)],Skin(.0005,6e4),
            Anchor(4e6,4e6,.001,1e5,50.))
    s.u.assign((b.node_x*[.1,0,0]).astype('f'))
    f = s.internal()
    s.set_material(0,fiber_k=0.)
    delta = (f-s.internal())[b.node_x[:,0]==0,0].sum()
    np.testing.assert_allclose(delta,1e4*(.1+2*.1**3)*.02**2,rtol=1e-4)
    s.u.zero_()
    r = s.settle(max_time=1.)
    assert r['converged'] and not r['nan']
    save = s.save_state()
    graph = s.graph
    s.set_skin(E=5e4)
    s.set_alpha(5.)
    s.set_material(0,E=1e4,eta=2.)
    end = IDENTITY.copy()
    end[0] = .001
    s.frame(IDENTITY,end,base_vel_from=np.zeros(3),base_vel_to=np.zeros(3))
    assert graph is s.graph and s.report()['slip_mm']>0
    s.load_state(save)
    np.testing.assert_array_equal(s.u.numpy(),save['u'])
    for kind,size in [('sphere',.01),('capsule',(.01,.01)),('box',(.01,.01,.01))]:
        c = Collider(kind,size,4e7,.3,'p',force_limit=.5,mass=.05)
        s = Sim(b,[Material(E)],colliders=[c],gravity=0.)
        s.mask.zero_()
        p = np.array([.032,.01,.01,0,0,0,1])
        end = p.copy()
        end[0] -= .006
        for i in range(40):
            s.frame(IDENTITY,IDENTITY,[p],[end])
            p = end
        q = s.report()['contacts']['p']
        assert np.isclose(q['force_N'][0],.5,atol=.02),q
        assert s.collider_poses()[0,0]>end[0]
    b = block((1,1,1),.01)
    b.surf_x = np.array([[0,0,0],[.01,0,0],[0,.01,0],[0,0,.001],[.01,0,.001],[0,.01,.001]],'f')
    b.surf_tri = np.array([[0,1,2],[3,5,4]],'i')
    b.surf_cell = np.zeros(6,'i')
    b.surf_part = np.array([0,0,0,1,1,1],'i')
    d = b.surf_x[:,None,:]/b.h
    b.surf_w = np.where(bits,d,1-d).prod(2)
    s = Sim(b,[Material(E)],gravity=0.,self_dist=.002)
    s.frame()
    assert np.linalg.norm(s.v.numpy())>0
    s.u.zero_()
    s.v.zero_()
    s.part.zero_()
    s.frame()
    assert not s.v.numpy().any()
    return r['slip_mm']

