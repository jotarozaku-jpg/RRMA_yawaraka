from dataclasses import dataclass
import numpy as np
import warp as wp
from .boundary import Points, law
from .solid import V, Vec, Float, Cells, Table

wp.set_module_options({"enable_backward": False})


@dataclass
class Band:
    """Elastic ring around the body. It keeps its height in world coordinates (hold), so use it with an upright base."""
    ring_x: np.ndarray
    width: float
    n_width: int
    thickness: float
    E: float
    nu: float
    eta: float
    rho: float
    mu: float
    k: float
    hold: float = 2.e4


@wp.kernel
def fabric(x: Vec, v: Vec, f: Vec, tri: Cells, dm: Table, props: Float, ctrl: Float,
           energy: Float, tension: Float, area: Float):
    i = wp.tid()
    a,b,c = tri[i,0],tri[i,1],tri[i,2]
    dx,dy = x[b]-x[a],x[c]-x[a]
    g,j,h = dm[i,0]/ctrl[0],dm[i,1],dm[i,2]/ctrl[0]
    f1,f2 = g*dx+h*dy,j*dy
    vx,vy = v[b]-v[a],v[c]-v[a]
    p1,p2,e,T = law(f1,f2,g*vx+h*vy,j*vy,props[1],props[2],props[3],.05,0.,0.)
    vol = props[0]*dm[i,3]*ctrl[0]
    energy[i] = vol*e
    tension[i] = props[0]*T/wp.max(1.e-6,wp.length(f2))
    fb,fc = -vol*g*p1,-vol*(h*p1+j*p2)
    wp.atomic_add(f,b,fb)
    wp.atomic_add(f,c,fc)
    wp.atomic_add(f,a,-fb-fc)
    ar = wp.length(wp.cross(dx,dy))/6.
    wp.atomic_add(area,a,ar)
    wp.atomic_add(area,b,ar)
    wp.atomic_add(area,c,ar)


@wp.kernel
def couple(mesh: wp.uint64, surf: Points, tri: Cells, x: Vec, v: Vec, f: Vec,
           mass: Float, area: Float, ref: Vec, props: Float, ctrl: Float, settings: Float,
           dt: float, pressure: Float, slip: Float, distance: Float):
    i = wp.tid()
    m = mass[i]
    force = f[i]-V(0.,settings[0]*m+props[6]*area[i]*(x[i][1]-ref[i][1]-ctrl[1]),0.)
    q = wp.mesh_query_point_no_sign(mesh,x[i],1.e4)
    pressure[i] = 0.
    distance[i] = 1.e4
    if q.result:
        pos = wp.mesh_eval_position(mesh,q.face,q.u,q.v)
        n = wp.mesh_eval_face_normal(mesh,q.face)
        d = x[i]-pos
        gap = wp.dot(n,d)
        distance[i] = gap
        if wp.length(d)<props[7]:
            a,b,c = tri[q.face,0],tri[q.face,1],tri[q.face,2]
            w = 1.-q.u-q.v
            rel = v[i]-(q.u*surf.v[a]+q.v*surf.v[b]+w*surf.v[c])
            vn = wp.dot(rel,n)
            vt = rel-vn*n
            fn = props[5]*wp.max(0.,.5*props[0]-gap)*area[i]
            if dt>0.:
                fn = wp.max(fn,-m*(gap/dt+vn)/dt-wp.dot(force,n))
                if fn>0.:
                    slip[i] += dt*wp.length(vt)
            friction = wp.min(props[4]*fn/wp.sqrt(wp.dot(vt,vt)+.000025),m/wp.max(dt,1.e-10))
            reaction = fn*n-friction*vt
            pressure[i] = fn/wp.max(1.e-14,area[i])
            force += reaction
            wp.atomic_add(surf.f,a,-q.u*reaction)
            wp.atomic_add(surf.f,b,-q.v*reaction)
            wp.atomic_add(surf.f,c,-w*reaction)
    if dt>0.:
        v[i] = (v[i]+dt*force/m)/(1.+dt*settings[1])
        x[i] += dt*v[i]
    f[i] = V()
    area[i] = 0.


class Belt:
    def __init__(self,s,c):
        ring = np.asarray(c.ring_x,float)
        if np.array_equal(ring[0],ring[-1]):
            ring = ring[:-1]
        M,n = len(ring),c.n_width
        if M<3 or n<1 or min(c.width,c.thickness,c.rho,c.k)<=0 or not s.T:
            raise ValueError("invalid band or missing skin triangles")
        self.M,self.n,self.cfg = M,n,c
        P = ring[None,:,:]+np.linspace(-.5,.5,n+1)[:,None,None]*[0,c.width,0]
        P = P.reshape(-1,3)
        ids = np.arange(len(P)).reshape(n+1,M)
        a = ids[:-1].ravel()
        b = np.roll(ids[:-1],-1,axis=1).ravel()
        faces = np.vstack([np.c_[a,b,a+M],np.c_[b+M,a+M,b]])
        u,v,w = P[faces].transpose(1,0,2)
        dx,dy = v-u,w-u
        length = np.linalg.norm(dx[:,[0,2]],axis=1)
        if length.min()<1e-7:
            raise ValueError("zero circumferential edge")
        dy0 = c.width/n
        A = .5*length*dy0
        dm = np.c_[1/length,np.full(len(A),1/dy0),-dx[:,1]/dy[:,1]/length,A]
        self.mass_host = c.rho*c.thickness*np.bincount(faces.ravel(),np.repeat(A/3,3))
        self.mass = s._array(self.mass_host)
        self.dm = s._array(dm)
        self.tri = s._array(faces,int)
        self.ref,self.x = (s._array(P,V) for _ in range(2))
        self.v,self.f = s._zeros(len(P)),s._zeros(len(P))
        self.slip,self.pressure,self.area,self.gap = [s._zeros(len(P),float) for _ in range(4)]
        self.energy,self.tension = [s._zeros(len(faces),float) for _ in range(2)]
        self.props = s._array([c.thickness,c.E,c.nu,c.eta,c.mu,c.k,c.hold,max(2*s.body.h,2*c.thickness)])
        self.ctrl = s._array([1.,0.])
        self.scale,self.dz = 1.,0.
        self.base = np.linalg.norm(np.roll(ring,-1,0)-ring,axis=1).sum()
        s.surf.x.assign(s.surf.rest)
        self.mesh = wp.Mesh(points=s.surf.x,indices=s.tri.flatten())
        wp.load_module(module=__name__,device=s.device)
        from .stability import band_modes
        real = np.linalg.norm(dx,axis=1)
        ref_dm = np.c_[1/real,-(dx*dy).sum(1)/(real*2*A),real/(2*A),A]
        self.K,self.D = band_modes(s,self,s._array(ref_dm))

    def rates(self):
        c = self.cfg
        scale = min(.7,self.scale)
        return (self.K/scale**2+(2*c.k+c.hold)/(c.rho*c.thickness), self.D/scale**4)

    def set(self,scale=None,dz=None):
        if scale is not None:
            if scale<=0:
                raise ValueError('positive scale required')
            self.scale = float(scale)
        if dz is not None:
            self.dz = float(dz)
        self.ctrl.assign(np.array([self.scale,self.dz],'f'))

    def step(self,s,measure):
        self.mesh.refit()
        s._run(fabric,len(self.tri),self.x,self.v,self.f,self.tri,self.dm,self.props,self.ctrl,
               self.energy,self.tension,self.area)
        s._run(couple,len(self.x),self.mesh.id,s.surf,s.tri,self.x,self.v,self.f,
               self.mass,self.area,self.ref,self.props,self.ctrl,s.settings,0. if measure else s.dt,
               self.pressure,self.slip,self.gap)

    def report(self):
        X = self.x.numpy().reshape(self.n+1,self.M,3)
        L = np.linalg.norm(X-np.roll(X,1,1),axis=2).sum(1).mean()
        p = self.pressure.numpy()
        active = p>0
        return dict(scale=self.scale,circumference_ratio=float(L/self.base),
                    tension_p95_N_m=float(np.percentile(self.tension.numpy(),95)),
                    p95_kPa=float(np.percentile(p[active],95)*.001) if active.any() else 0.,
                    slip_mm=float(np.median(self.slip.numpy()[active])*1000) if active.any() else 0.,
                    min_gap_mm=float(self.gap.numpy().min()*1000))
