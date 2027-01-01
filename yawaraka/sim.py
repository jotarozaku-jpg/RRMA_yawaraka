from dataclasses import dataclass, replace, astuple
import math
import numpy as np
import warp as wp
from . import solid as k, boundary
from .interface import Interface
from .stability import estimate
from .band import Band, Belt


@dataclass
class Material:
    E: float
    nu: float = .49
    rho: float = 1000.
    eta: float = 0.
    fiber_k: float = 0.
    fiber_l0: float = 1.
    fiber_beta: float = 0.
    c: float = 5.

    def check(self):
        if not (-1<self.nu<.5 and self.rho>0 and all(a>=0 for a in (self.E,self.eta,self.c,self.fiber_k))):
            raise ValueError("invalid material")

    def constants(self):
        mu = self.E/(2*(1+self.nu))
        return mu, mu/(1-2*self.nu), self.eta, self.fiber_k, self.fiber_l0, self.fiber_beta, self.c*mu


@dataclass
class Skin:
    thickness: float
    E: float
    nu: float = .45
    pre: float = 0.
    eta: float = 0.
    comp: float = .05
    rho: float = 1100.
    lock: float = 0.       # strain (the initial one, pre, included) beyond which the skin stiffens
    lock_k: float = 0.     # extra stiffness beyond it, as a multiple of E (0 = off)

    def check(self):
        ok = all(a>=0 for a in (self.thickness,self.E,self.eta,self.comp,self.rho,self.lock,self.lock_k))
        if not (ok and -1<self.nu<1 and self.pre>-1):
            raise ValueError("invalid skin")


@dataclass
class Anchor:
    k_n: float
    k_t: float
    slip_limit: float = 0.
    slip_k: float = 0.
    slip_eta: float = 0.

    def check(self):
        if not (all(a>=0 for a in astuple(self)) and self.slip_k<=self.k_t):
            raise ValueError("invalid anchor: no negative values, and slip_k must not exceed k_t")


@dataclass
class Collider:
    """Rigid object that pushes the soft body.

    kind, size  'plane' (): solid below its local y = 0;  'box' (x, y, z): half extents;  'sphere' r;
                'capsule' (r, half length of the straight part), along its local y
    k, mu       contact pressure per depth (Pa/m) and friction coefficient; cloth is stopped hard, whatever k is
    force_limit None: follows the given path exactly. A number (N): pulled towards the path with at most this force
    mass        mass in kg, only used with a force_limit
    """
    kind: str
    size: object
    k: float
    mu: float
    name: str
    force_limit: float | None = None
    mass: float = .25

    def check(self):
        if not (self.k>=0 and self.mu>=0 and self.mass>0 and (self.force_limit is None or self.force_limit>=0)):
            raise ValueError("invalid collider")


IDENTITY = np.array([0,0,0,0,0,0,1],np.float32)      # a pose: position x, y, z, then quaternion x, y, z, w


class Sim(Interface):
    reach = 2.4      # neighbour search radius / self_dist; a wider margin keeps fast limbs off the brute-force path
    near = 32        # neighbours kept per surface point
    renew = 32       # substeps between neighbour searches

    def __init__(self, body, materials, skin=None, anchor=None, colliders=(), fps=60,
                 dt=None, alpha=0., gravity=9.80665, self_dist=0., device='cuda:0', min_fill=.2, band=None, cloth=None,
                 reach=None, near=None, renew=None):
        for name,value in (('reach',reach),('near',near),('renew',renew)):
            if value is not None:
                setattr(self,name,value)
        if not (self.reach>1 and self.near>=1 and self.renew>=1):
            raise ValueError("reach must be above 1, near and renew at least 1")
        self.band = band
        self.cloth = cloth
        if fps<=0 or (dt is not None and dt<=0):
            raise ValueError("fps and dt must be positive")
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("CUDA required")
        self.body = b = body
        self.materials = list(materials)
        self.skin, self.anchor, self.colliders = skin, anchor, list(colliders)
        for part in (*self.materials,skin,anchor,*self.colliders):
            if part is not None:
                part.check()
        self.alpha, self.gravity, self.self_dist = alpha, gravity, self_dist
        self.g_scale = 1.
        self.time = 0.
        self.fps = fps
        self.N, self.C = len(b.node_x), len(b.cell_nodes)
        self.S, self.T, self.A = len(b.surf_x), len(b.surf_tri), len(b.anchor_x)
        self.B = len(colliders)
        self.fill = np.clip(b.cell_fill,min_fill,1.)
        self.ref = self._array(b.node_x,wp.vec3)
        self.cells = self._array(b.cell_nodes,int)
        self.ids = self._array(b.cell_mat,int)
        grad,off,self.dv,self.dm_node = k.geometry(b,self.fill)
        self.grad = self._array(grad,wp.vec3)
        self.off = self._array(off,int)
        self.weights = self._array(self.dv.ravel())
        self.invvol = self._array(1/self.dv.sum(1))
        self.mat = self._zeros((len(materials),7),float)
        self.mass = self._zeros(self.N,float)
        a = np.zeros((self.C,3)) if b.fiber_dir is None else b.fiber_dir
        self.fiber = self._array(a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-20),wp.vec3)
        self.u, self.v, self.force, self.load = [self._zeros(self.N) for _ in range(4)]
        self.mask = self._array(np.ones_like(b.node_x),wp.vec3)
        self.J, self.energy = [self._zeros(8*self.C,float) for _ in range(2)]
        self.settings = self._zeros(2,float)
        self._setup()
        if self.band:
            self.belt = Belt(self,self.band)
        if self.cloth:
            from .cloth import Garment
            self.wear = Garment(self,self.cloth)
        self._refresh()
        self.rebuild(dt)

    def rebuild(self,dt=None):
        if dt is not None and dt<=0:
            raise ValueError("positive dt required")
        self.dt_limit = estimate(self)
        self.steps = max(1,math.ceil(1/(self.fps*(self.dt_limit if dt is None else dt))))
        self.dt = 1/(self.fps*self.steps)
        self._park()
        if self.cloth:
            self.wear.park()
            self.wear.refresh(self.dt)
        self.motion = self._zeros((self.steps+1,3*(1+self.B)))
        self.rot = self._zeros((self.steps+1,1+self.B),wp.quat)
        if hasattr(self,"_motion"):
            self._resize_motion(self._motion,self._rot)
        else:
            self._poses(IDENTITY,IDENTITY,[IDENTITY]*self.B,[IDENTITY]*self.B,None,None,None)
            self.ready = False
            self.prev_vel = None
        self.graph = None
        return self.dt

    def _resize_motion(self,m,r):
        if len(m)!=self.steps+1:
            m = np.repeat(m[-1:],self.steps+1,axis=0)
            r = np.repeat(r[-1:],self.steps+1,axis=0)
        self._motion,self._rot = m,r
        self.motion.assign(m)
        self.rot.assign(r)

    def _more_stiffness(self):
        """Upper bound of what a subclass adds to the largest stiffness / mass ratio; part of the time step estimate."""
        return 0.

    def _stable(self):
        self.dt_limit = estimate(self)
        return bool(self.dt<=self.dt_limit)

    def _array(self,x,dtype=float):
        return wp.array(np.ascontiguousarray(x),dtype=dtype,device=self.device)

    def _zeros(self,n,dtype=wp.vec3):
        return wp.zeros(n,dtype=dtype,device=self.device)

    def _refresh(self):
        self.self_k = max(m.E for m in self.materials)/self.body.h
        self.contact_k.assign(np.array([self.self_k],'f'))
        self.mat.assign(np.array([m.constants() for m in self.materials],np.float32))
        b = self.body
        dm = np.array([m.rho for m in self.materials])[b.cell_mat,None]*self.dm_node
        mass = np.zeros(self.N)
        np.add.at(mass,b.cell_nodes,dm)
        if self.skin:
            s = self.skin
            self.skin_props.assign(np.array(astuple(s),'f'))
            mass += self._distribute("surf",self.area*s.thickness*s.rho/(1+s.pre)**2)
        if np.any(mass<=0):
            raise ValueError("unused or zero mass nodes")
        floor = b.mass_floor                      # sliver nodes: a minimum mass keeps the time step usable
        if floor:
            self.mass_added = float(np.maximum(floor-mass,0).sum())
            mass = np.maximum(mass,floor)
        self.masses = mass
        self.mass.assign(mass.astype('f'))

    def _run(self,fn,n,*args):
        if n:
            wp.launch(fn,n,inputs=list(args),device=self.device)

    def _element(self,mode,x,force):
        wp.launch(k.element,8*self.C,inputs=[self.cells,self.grad,self.off,x,self.v,self.mat,
                  self.ids,self.fiber,self.weights,self.invvol,force,self.J,self.energy,mode],
                  device=self.device,block_dim=128)

    def _solid(self,measure=True):
        self._element(int(measure),self.u,self.force)

    def _step(self,i):
        self._solid(i==self.steps-1)
        if self._boundary(i,advance=True):
            return
        self._run(k.advance,self.N,self.u,self.v,self.ref,self.force,self.mass,self.mask,
                  self.load,self.settings,self.dt,self.motion,i)

    def frame(self,base_from=IDENTITY,base_to=IDENTITY,col_from=(),col_to=(),base_mid=None,
              base_vel_from=None,base_vel_to=None):
        """Advance 1/fps seconds while the base and every collider move from one pose to the next."""
        self._poses(base_from,base_to,col_from,col_to,base_mid,base_vel_from,base_vel_to)
        self._glide()
        if self.cloth:
            self.wear.begin()
        self.settings.assign(np.array([self.gravity*self.g_scale,self.alpha],np.float32))
        if self.graph is None:
            wp.load_module(k,device=self.device)
            wp.load_module(boundary,device=self.device)
            with wp.ScopedCapture(device=self.device,force_module_load=False) as cap:
                for i in range(self.steps):
                    self._step(i)
            self.graph = cap.graph
        wp.capture_launch(self.graph)
        self.time += 1/self.fps

    def nodes(self):
        return self.body.node_x+self.u.numpy()

    def internal(self):
        self.force.zero_()
        self._solid()
        f = self.force.numpy().copy()
        self.force.zero_()
        return f


    def set_material(self,i,**changes):
        new = replace(self.materials[i],**changes)
        new.check()
        self.materials[i] = new
        self._refresh()
        return self._stable()

    def set_skin(self,*args,**changes):
        if self.skin is None:
            raise ValueError("construct Sim with Skin to enable a membrane")
        if args and args[0] is None:
            raise ValueError("a skin cannot be removed; build a new Sim without it")
        new = args[0] if args else replace(self.skin,**changes)
        new.check()
        self.skin = new
        self._refresh()
        return self._stable()

    def set_band(self,scale=None,dz=None):
        if not self.band:
            raise ValueError("construct Sim with a Band first")
        self.belt.set(scale,dz)
        kb,db = self.belt.rates()
        return bool(self.dt<=self.dt_limit and kb<=self.rates[0] and db<=self.rates[1])

    def band_nodes(self):
        if not self.band:
            raise ValueError("construct Sim with a Band first")
        return self.belt.x.numpy().copy()

    def set_alpha(self,alpha):
        self.alpha = alpha

    def save_state(self):
        """Positions, velocities and time. Settings (materials, skin, colliders, cloth) are not part of it."""
        state = dict(u=self.u.numpy().copy(),v=self.v.numpy().copy(),time=self.time,
                     g_scale=self.g_scale,prev_vel=self.prev_vel,ready=self.ready,
                     motion=self._motion.copy(),rot=self._rot.copy(),shift=self.shift_now.copy())
        if self.B:
            state.update(pos=self.tools.pos.numpy().copy(),vel=self.tools.vel.numpy().copy())
        if self.band:
            b = self.belt
            state.update(band=(b.x.numpy().copy(),b.v.numpy().copy(),b.slip.numpy().copy(),b.scale,b.dz))
        if self.cloth:
            state.update(cloth=self.wear.state())
        return state

    def load_state(self,s):
        if self.band:
            x,v,slip,scale,dz = s['band']
            b = self.belt
            b.x.assign(x)
            b.v.assign(v)
            b.slip.assign(slip)
            b.set(scale,dz)
        self.u.assign(s['u'])
        self.v.assign(s['v'])
        self.force.zero_()
        self.time,self.g_scale,self.prev_vel,self.ready = (s[k] for k in ('time','g_scale','prev_vel','ready'))
        self._resize_motion(s['motion'],s['rot'])
        self.shift_now,self._goal = s['shift'].copy(),None
        self._park()
        if self.cloth:
            self.wear.restore(s['cloth'])
        if self.B:
            self.tools.pos.assign(s['pos'])
            self.tools.vel.assign(s['vel'])
            self.tools.force.zero_()

    def _kinetic(self):
        ke = .5*self.masses@(self.v.numpy()**2).sum(1)
        if self.band:
            ke += .5*self.belt.mass_host@(self.belt.v.numpy()**2).sum(1)
        return float(ke)

    def settle(self,base_pose=IDENTITY,collider_poses=(),max_time=2.,tol=1e-7,alpha=65.):
        """Let gravity in gradually and wait, strongly damped, until the soft body (not the cloth) is at rest.

        Called before the first frame(), it also puts the body, the band and the cloth into base_pose."""
        from scipy.spatial.transform import Rotation
        if not self.ready and self.time==0 and not self.u.numpy().any():
            place = lambda x: (Rotation.from_quat(base_pose[3:]).apply(x)+base_pose[:3]).astype('f')
            self.u.assign(place(self.body.node_x)-self.body.node_x)
            if self.band:
                for points in (self.belt.x,self.belt.ref):
                    points.assign(place(points.numpy()))
            if self.cloth:
                self.wear.place(place)
        old = self.alpha
        self.alpha = max(old,alpha)
        self.prev_vel = None
        count = 0
        ramp = max(1,round(min(.25,max_time*.4)*self.fps))
        n = int(self.fps*max_time)
        try:
            for i in range(n):
                f = min(1.,(i+1)/ramp)
                self.g_scale = f*f*(3-2*f)
                self.frame(base_pose,base_pose,collider_poses,collider_poses)
                ke = self._kinetic()
                if self.limited:
                    ke += .5*sum(c.mass*float(v@v) for c,v in zip(self.colliders,self.tools.vel.numpy()) if c.force_limit is not None)
                if not np.isfinite(ke):
                    break
                count = count+1 if f==1 and ke<tol*self.masses.sum() else 0
                if count>=5:
                    break
        finally:
            self.alpha,self.g_scale = old,1.
        return dict(self.report(),converged=count>=5)

    def report(self):
        self.force.zero_()
        if self.B:
            self.tools.force.zero_()
        self._solid()
        self._boundary(self.steps,measure=True)
        self.force.zero_()
        contacts = {}
        if self.B:
            forces = self.tools.force.numpy()
            depth = self.tools.depth.numpy()
            pressure = self.tools.pressure.numpy()
            indent = self.tools.indent.numpy()
            for j,c in enumerate(self.colliders):
                p = pressure[j][pressure[j]>0]
                contacts[c.name] = dict(force_N=forces[j].tolist(),max_depth_mm=float(depth[j].max(initial=0)*1000),
                                        max_indent_mm=float(indent[j].max(initial=0)*1000),
                                        p95_kPa=float(np.percentile(p,95)/1000) if p.size else 0.)
                contacts[c.name].update(force=forces[j].tolist(),depth_mm=contacts[c.name]['max_depth_mm'])
            self.tools.force.zero_()
        a,b,c = self.surface()[self.body.surf_tri].astype(float).transpose(1,0,2)
        volume = np.einsum('ij,ij->',a,np.cross(b,c))/6
        energy = sum(float(x.numpy().sum(dtype=float)) for x in (self.energy,self.skin_energy,self.tie_energy) if x.size)
        ke = self._kinetic()
        minj = float(self.J.numpy().min())
        bad = not np.isfinite([volume,energy,ke,minj]).all()
        if self.B:
            bad |= not (np.isfinite(forces).all() and np.isfinite(self.collider_poses()).all())
        extra = {}
        if self.band:
            extra['band'] = self.belt.report()
            energy += float(self.belt.energy.numpy().sum())
            bad |= not np.isfinite(list(extra['band'].values())+[energy]).all()
        if self.cloth:
            extra['cloth'] = self.wear.report()
            energy += extra['cloth']['stretch_J']
            ke += extra['cloth']['kinetic_J']
            bad |= not np.isfinite([energy,ke]).all() or not np.isfinite(self.wear.x.numpy()).all()
        return dict(**extra,time=self.time,kinetic_J=ke,elastic_J=energy,volume_m3=float(volume),
                    contacts=contacts,min_J=minj,nan=bool(bad),
                    slip_mm=float(np.median(self.slip.numpy())*1000) if self.tied else 0.)

    def collider_poses(self):
        if not self.B:
            return []
        x = self._motion[-1,5::3].copy()
        if self.limited:
            active = [c.force_limit is not None for c in self.colliders]
            x[active] = self.tools.pos.numpy()[active]
        return np.column_stack([x,self._rot[-1,1:]])

