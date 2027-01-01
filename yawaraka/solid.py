import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})
V = wp.vec3
M = wp.mat33
Vec = wp.array(dtype=V)
Float = wp.array(dtype=float)
Int = wp.array(dtype=int)
Table = wp.array2d(dtype=float)
Cells = wp.array2d(dtype=int)
Matrices = wp.array(dtype=M)
I = wp.constant(M(1.,0.,0., 0.,1.,0., 0.,0.,1.))


def gradients(h):
    signs = 2*((np.arange(8)[:,None] >> np.arange(3)) & 1)-1
    a = (1+signs[:,None,:]*signs[None,:,:]/np.sqrt(3))/2
    return signs[None,:,:]*np.roll(a,1,2)*np.roll(a,-1,2)/h



def geometry(body,fill):
    h = body.h
    signs = 2*((np.arange(8)[:,None] >> np.arange(3)) & 1)-1.
    N = np.prod((1+signs[:,None]*signs[None]/np.sqrt(3))/2,axis=2)
    X = body.node_x[body.cell_nodes].astype(float)
    err = X-X[:,:1]-(signs+1)*(.5*h)
    curved = np.max(abs(err),axis=(1,2))>5e-6*h
    off = np.zeros(len(X),'i')
    off[curved] = np.arange(1,curved.sum()+1)*64
    grad = np.empty((1+curved.sum(),8,8,3))
    grad[0] = gradients(h)
    dv = np.full((len(X),8),h**3/8)
    if curved.any():
        dn = gradients(2.)
        jac = dn[None].transpose(0,1,3,2) @ X[curved,None]
        dv[curved] = np.linalg.det(jac)
        if not np.all(dv>0):
            raise ValueError(f"invalid reference cell {np.argmin(dv)//8}")
        grad[1:] = dn @ np.linalg.inv(jac).swapaxes(2,3)
    dv *= fill[:,None]
    return grad.reshape(-1,3),off,dv,dv@N


@wp.func
def cofactor(F: M):
    return wp.matrix_from_rows(wp.cross(F[1], F[2]), wp.cross(F[2], F[0]), wp.cross(F[0], F[1]))



@wp.func_native("""
    unsigned mask = 255u << (threadIdx.x & 24);
    x += __shfl_xor_sync(mask,x,1,8);
    x += __shfl_xor_sync(mask,x,2,8);
    x += __shfl_xor_sync(mask,x,4,8);
    return x;
""")
def sum8(x: float) -> float:
    ...


@wp.func_native("""
    __shared__ float buf[9][128];
    int t = threadIdx.x;
    #pragma unroll
    for(int k=0;k<9;k++) buf[k][t]=p.data[k/3][k%3];
    __syncwarp(255u << (t&24));
    auto f = grad[base];
    f[0]=f[1]=f[2]=0.f;
    #pragma unroll
    for(int r=0;r<8;r++){
        auto g=grad[base+8*r+(t&7)];
        #pragma unroll
        for(int j=0;j<3;j++)
            #pragma unroll
            for(int k=0;k<3;k++)
                f[j]+=buf[3*j+k][(t&~7)+r]*g[k];
    }
    return f;
""")
def nodal(p: M, grad: Vec, base: int) -> V:
    ...


@wp.kernel
def element(cells: Cells, grad: Vec, off: Int, u: Vec, v: Vec, mat: Table, ids: Int,
            fiber: Vec, weights: Float, invvol: Float, force: Vec, J: Float, energy: Float,
            mode: int):
    q = wp.tid()
    c = q//8
    a = cells[c,0]
    base = off[c]
    H = M()
    L = M()
    for n in range(1,8):
        i = cells[c,n]
        g = grad[base+8*(q%8)+n]
        H += wp.outer(u[i]-u[a], g)
        if mode<2:
            L += wp.outer(v[i]-v[a], g)
    m = ids[c]
    mu,lam,eta = mat[m,0],mat[m,1],mat[m,2]
    ls = mat[m,6]
    w = weights[q]
    p = M()
    if mode>=2:
        if mode==2:
            tr = wp.trace(H)
            mean = sum8(w*tr)*invvol[c]
            p = mu*(H+wp.transpose(H))+((lam-ls)*mean+(ls-mu)*tr)*I
            if mat[m,3]>0.:
                axis = fiber[c]
                p += mat[m,3]*wp.dot(axis,H*axis)*wp.outer(axis,axis)
        else:
            p = eta*(H+wp.transpose(H))
    else:
        f = I+H
        l = wp.transpose(f)*L
        j = wp.determinant(f)
        local = j-1.
        d = sum8(local*w)*invvol[c]
        p = mu*f+((lam-ls)*d+ls*local-mu)*cofactor(f)+eta*f*(l+wp.transpose(l))
        e = 0.5*mu*(wp.ddot(f,f)-3.)-mu*local+0.5*((lam-ls)*d*d+ls*local*local)
        if mat[m,3]>0.:
            axis = fiber[c]
            b = f*axis
            length = wp.length(b)
            t = length-mat[m,4]
            if t>0.:
                k = mat[m,3]
                beta = mat[m,5]
                p += k*t*(1.+beta*t*t)*wp.outer(b,axis)/length
                e += k*t*t*(0.5+0.25*beta*t*t)
        if mode==1:
            J[q] = j
            energy[q] = w*e
    result = nodal(-w*p,grad,base)
    wp.atomic_add(force,cells[c,q%8],result)


@wp.func
def integrate(i: int, u: Vec, v: Vec, ref: Vec, force: Vec, mass: Float, mask: Vec,
            load: Vec, settings: Float, dt: float, motion: wp.array2d(dtype=V), step: int):
    rel = motion[step,0]+wp.cross(motion[step,1],ref[i]+u[i]-motion[step,2])
    a = (force[i]+load[i])/mass[i]-V(0.,settings[0],0.)
    w = (v[i]+dt*(a+settings[1]*rel))/(1.+dt*settings[1])
    v[i] = wp.cw_mul(mask[i],w)
    u[i] += dt*v[i]
    force[i] = V()



@wp.kernel
def advance(u: Vec, v: Vec, ref: Vec, force: Vec, mass: Float, mask: Vec,
            load: Vec, settings: Float, dt: float, motion: wp.array2d(dtype=V), step: int):
    integrate(wp.tid(),u,v,ref,force,mass,mask,load,settings,dt,motion,step)
