import numpy as np
import warp as wp
from make import block
from yawaraka.sim import Sim, Material, Skin, Collider, IDENTITY


def warped():
    b = block((4,4,4),.01)
    x = b.node_x
    x += np.random.default_rng(36).uniform(-.18,.18,x.shape)*b.h
    b.surf_x = np.einsum('ij,ijk->ik',b.surf_w,x[b.cell_nodes[b.surf_cell]])
    s = Sim(b,[Material(12000.)])
    F = np.array([[.96,.1,0],[0,1.02,.07],[.05,0,1.05]])
    s.u.assign((x@(F-np.eye(3)).T).astype('f'))
    mu,lam,*_ = s.materials[0].constants()
    J = np.linalg.det(F)
    P = mu*F+(lam*(J-1)-mu)*J*np.linalg.inv(F).T
    traction = np.zeros(x.shape)
    volume = 0.
    g = (.5+np.array([-1,1])/np.sqrt(12))
    for axis in range(3):
        for side in (0,1):
            i,j = 1<<((axis+1)%3),1<<((axis+2)%3)
            face = b.cell_nodes[:,(side<<axis)+np.array([0,i,j,i+j])]
            a,c,d,e = x[face].astype(float).transpose(1,0,2)
            for u in g:
                for v in g:
                    area = np.cross((c-a)*(1-v)+(e-d)*v,(d-a)*(1-u)+(e-c)*u)*(2*side-1)/4
                    w = np.array([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v])
                    volume += (area*(w@x[face])).sum()/3
                    np.add.at(traction,face,w[None,:,None]*(area@P.T)[:,None,:])
    np.testing.assert_allclose(s.masses.sum(),1000*volume,rtol=1e-6)
    return np.linalg.norm(s.internal()+traction)/np.linalg.norm(traction)


def legacy():
    import legacy_solid as old
    b = block((5,4,3),.01)
    b.fiber_dir = np.tile([1,0,0],(len(b.cell_mat),1))
    args = dict(body=b,materials=[Material(12000.,eta=2.,fiber_k=1000.,c=0.)],gravity=0.,dt=5.e-5,fps=200)
    a,s = Sim(**args),Sim(**args)
    q = 8*a.C
    F,D,P = [a._zeros(q,wp.mat33) for _ in range(3)]
    weights = a._array(a.fill*b.h**3/8)
    def reference(measure=True):
        a._run(old.deform,q,a.cells,a.grad,a.u,a.v,F,D,a.J)
        a._run(old.stress,q,F,D,a.J,a.mat,a.ids,a.fiber,weights,P,a.energy)
        a._run(old.scatter,q,a.cells,a.grad,P,a.force)
    a._solid = reference
    rng = np.random.default_rng(29)
    u = rng.normal(0,.0002,b.node_x.shape).astype('f')
    v = rng.normal(0,.04,b.node_x.shape).astype('f')
    for sim in [a,s]:
        sim.u.assign(u)
        sim.v.assign(v)
    rel = lambda x,y: np.linalg.norm(x-y)/np.linalg.norm(x)
    f = rel(a.internal(),s.internal())
    for sim in [a,s]:
        sim.frame()
    return f,rel(a.u.numpy(),s.u.numpy()),rel(a.v.numpy(),s.v.numpy())


def updates():
    b = block((3,3,3),.01)
    s = Sim(b,[Material(12000.)],skin=Skin(.001,1e5),gravity=0.,
            colliders=[Collider('sphere',.01,4e7,0.,'tool')])
    c = [np.array([.05,.02,.02,0,0,0,1.])]
    s.frame(IDENTITY,IDENTITY,c,c)
    g = s.graph
    s.set_collider(0,size=.012,mu=.2,force_limit=2.,k=3e7)
    assert s.graph is g and np.allclose(s.tools.size.numpy()[0],[.012,0,0])
    saved = s.save_state()
    assert not s.set_skin(eta=3000.)
    assert not s.set_material(0,E=5e5)
    assert s.graph is g
    old = s.dt
    assert s.rebuild()<old and s.graph is None
    s.load_state(saved)
    s.frame(IDENTITY,IDENTITY,c,c)
    assert not s.report()['nan']
    s.set_collider(0,force_limit=None)
    return old,s.dt
