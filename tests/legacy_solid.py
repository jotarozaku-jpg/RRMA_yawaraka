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


@wp.func
def cofactor(F: M):
    return wp.matrix_from_rows(wp.cross(F[1], F[2]), wp.cross(F[2], F[0]), wp.cross(F[0], F[1]))


@wp.kernel
def deform(cells: Cells, grad: Vec, u: Vec, v: Vec, F: Matrices, D: Matrices, J: Float):
    q = wp.tid()
    H = M()
    L = M()
    c = q//8
    a = cells[c,0]
    for n in range(1,8):
        i = cells[c,n]
        g = grad[8*(q%8)+n]
        H += wp.outer(u[i]-u[a], g)
        L += wp.outer(v[i]-v[a], g)
    F[q] = I+H
    D[q] = L
    J[q] = wp.determinant(I+H)


@wp.kernel
def stress(F: Matrices, D: Matrices, J: Float, mat: Table, ids: Int, fiber: Vec,
           weights: Float, P: Matrices, energy: Float):
    q = wp.tid()
    c = q//8
    m = ids[c]
    mu = mat[m,0]
    lam = mat[m,1]
    d = float(0.)
    for r in range(8):
        d += (J[8*c+r]-1.)*0.125
    f = F[q]
    l = wp.transpose(f)*D[q]
    p = mu*f+(lam*d-mu)*cofactor(f)+mat[m,2]*f*(l+wp.transpose(l))
    e = 0.5*mu*(wp.ddot(f,f)-3.)-mu*(J[q]-1.)+0.5*lam*d*d
    if mat[m,3]>0.:
        a = fiber[c]
        b = f*a
        length = wp.length(b)
        t = length-mat[m,4]
        if t>0.:
            k = mat[m,3]
            beta = mat[m,5]
            p += k*t*(1.+beta*t*t)*wp.outer(b,a)/length
            e += k*t*t*(0.5+0.25*beta*t*t)
    P[q] = -weights[c]*p
    energy[q] = weights[c]*e


@wp.kernel
def scatter(cells: Cells, grad: Vec, P: Matrices, force: Vec):
    i = wp.tid()
    c = i//8
    n = i%8
    f = V()
    for r in range(8):
        f += P[8*c+r]*grad[8*r+n]
    wp.atomic_add(force,cells[c,n],f)


@wp.kernel
def advance(u: Vec, v: Vec, ref: Vec, force: Vec, mass: Float, mask: Vec,
            load: Vec, settings: Float, dt: float, motion: wp.array2d(dtype=V), step: int):
    i = wp.tid()
    rel = motion[step,0]+wp.cross(motion[step,1],ref[i]+u[i]-motion[step,2])
    a = (force[i]+load[i])/mass[i]-V(0.,settings[0],0.)
    w = (v[i]+dt*(a+settings[1]*rel))/(1.+dt*settings[1])
    v[i] = wp.cw_mul(mask[i],w)
    u[i] += dt*v[i]
    force[i] = V()

