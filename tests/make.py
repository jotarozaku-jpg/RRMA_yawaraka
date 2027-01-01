import numpy as np
from yawaraka.body import SoftBody

bits = ((np.arange(8)[:,None] >> np.arange(3)) & 1).astype('i')


def block(dims,h):
    dims = np.array(dims)
    x = np.indices(dims+1).reshape(3,-1).T
    lo = np.indices(dims).reshape(3,-1).T
    nodes = np.ravel_multi_index((lo[:,None]+bits).transpose(2,0,1),dims+1)
    faces = []
    for axis in range(3):
        for s in (0,1):
            a = 2**((axis+1)%3)
            b = 2**((axis+2)%3)
            idx = np.array([[0,a,a+b],[0,a+b,b]])+s*2**axis
            faces.append(nodes[lo[:,axis]==s*(dims[axis]-1)][:,idx[:,::2*s-1]].reshape(-1,3))
    ids,tri = np.unique(np.concatenate(faces),return_inverse=True)
    p = x[ids]
    c = np.minimum(p,dims-1)
    w = np.all((p-c)[:,None]==bits,axis=2)
    z = lambda *d: np.zeros(d,'f')
    return SoftBody(h,(x*h).astype('f'),nodes.astype('i'),np.ones(len(lo),'f'),np.zeros(len(lo),'i'),
                    (p*h).astype('f'),tri.reshape(-1,3).astype('i'),np.ravel_multi_index(c.T,dims).astype('i'),
                    w.astype('f'),np.zeros(len(p),'i'),z(0,3),z(0,3),z(0),np.zeros(0,'i'),z(0,8))


def hemi(n,R):
    b = block((2*n,n,2*n),R/n)
    fine = n*((64+n-1)//n)
    top = np.stack(np.meshgrid(*[np.arange(-fine,fine+1)]*2),-1).reshape(-1,2)/fine
    direction = np.tan(top*np.pi/4)
    pos = np.c_[direction[:,0],np.ones(len(top)),direction[:,1]]
    pos /= np.linalg.norm(pos,axis=1,keepdims=True)
    grid = np.arange(len(top)).reshape(2*fine+1,-1)
    a = grid[:-1,:-1].ravel()
    t = np.stack([a,a+2*fine+1,a+2*fine+2,a+1],1)
    tri = t[:,[[0,1,2],[2,3,0]]].reshape(-1,3)
    co = np.c_[(1+top[:,0])*n,np.full(len(top),n),(1+top[:,1])*n]
    base = np.minimum(co.astype(int),[2*n-1,n-1,2*n-1])
    rel = (co-base)[:,None,:]
    sc = np.ravel_multi_index(base.T,(2*n,n,2*n))
    w = np.where(bits,rel,1-rel).prod(2)
    cap = b.surf_x[:,1]==np.float32(R)
    top_ids = np.full(len(cap),-1)
    ij = np.rint((b.surf_x[cap][:,[2,0]]/R)*fine).astype(int)
    top_ids[cap] = grid[tuple(ij.T)]+len(cap)
    sides = b.surf_tri[~cap[b.surf_tri].all(1)]
    rim = cap[sides].sum(1)==2
    other = np.where(cap[sides],top_ids[sides],sides)
    faces = [tri+len(cap),other[~rim]]
    for face in other[rim]:
        a,b1,c = np.roll(face,-np.argmin(face))
        edge = np.rint(np.linspace(b1,c,fine//n+1)).astype(int)
        faces.append(np.c_[np.full(len(edge)-1,a),edge[:-1],edge[1:]])
    used,inv = np.unique(np.vstack(faces),return_inverse=True)
    b.surf_tri = inv.reshape(-1,3).astype('i')
    for pts in (b.node_x,b.surf_x):
        a = pts.astype(float)/R-[1,0,1]
        a = np.round(a*n)/n
        m = np.abs(a).max(1,keepdims=True)
        d = a/np.maximum(m,1e-12)
        direction = np.tan(np.pi/4*d)
        sphere = direction/np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-12)
        pts[:] = R*(.8*a+np.maximum(m*2-1,0)*(sphere-.8*d))
    b.surf_x = np.vstack([b.surf_x,R*pos])[used].astype('f')
    b.surf_w = np.vstack([b.surf_w,w])[used].astype('f')
    b.surf_cell = np.r_[b.surf_cell,sc][used].astype('i')
    b.surf_part = np.zeros(len(b.surf_x),'i')
    return b
