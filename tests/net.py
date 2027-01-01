import numpy as np
from make import block
from yawaraka.sim import Sim, Material
from yawaraka.net import NetSim


def stretch(net=900.,lam=1.3):
    """One cube stretched along x: the extra pull of the four diagonals against the closed form."""
    h = .02
    b = block((1,1,1),h)
    args = dict(body=b,materials=[Material(2000.,.45)],gravity=0.)
    a,s = Sim(**args),NetSim(**args,net=net)
    u = (b.node_x*[lam-1,0,0]).astype('f')
    right = b.node_x[:,0]>h/2
    for q in (a,s):
        q.u.assign(u)
        q.force.zero_()
        q._solid()
    s._pull()
    got = float((a.force.numpy()-s.force.numpy())[right,0].sum())
    length = h*np.sqrt(lam*lam+2)
    e = length/(h*np.sqrt(3))-1.045
    want = 4*(net*h**3/4/(h*np.sqrt(3)))*e*(1+min(2,2*e*e))*lam*h/length
    return got,want


def silent():
    """Scale 0 must reproduce Sim (GPU summation order leaves float32 rounding); compression must not pull."""
    b = block((3,3,3),.01)
    rng = np.random.default_rng(3)
    v = rng.normal(0,.05,b.node_x.shape).astype('f')
    args = dict(body=b,materials=[Material(3000.,eta=1.)],gravity=0.,dt=1e-4)
    a,s = Sim(**args),NetSim(**args,net=2000.)
    s.set_net(0.)
    for q in (a,s):
        q.v.assign(v)
        q.frame()
    same = float(abs(a.u.numpy()-s.u.numpy()).max()/abs(a.u.numpy()).max())
    s.set_net(1.)
    s.u.assign((b.node_x*-.1).astype('f'))
    s.force.zero_()
    s._pull()
    return same,float(abs(s.force.numpy()).max())


def hold():
    """A stretched, then released block returns and stays finite at the step size chosen for the net."""
    b = block((6,3,3),.01)
    s = NetSim(b,[Material(1500.,.49,eta=2.)],gravity=0.,net=5000.,alpha=5.)
    s.u.assign((b.node_x*[.35,-.1,-.1]).astype('f'))
    for _ in range(90):
        s.frame()
    x = s.nodes()
    r = s.report()
    return float(np.ptp(x[:,0])/.06-1),r['min_J'],r['nan'],s.dt
