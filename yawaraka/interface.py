from dataclasses import astuple
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
from . import boundary as b


def path(start,end,t,fps,v0=None,v1=None,mid=None):
    a,z = np.asarray(start,float),np.asarray(end,float)
    r0,r1 = Rotation.from_quat(a[3:]),Rotation.from_quat(z[3:])
    angle = (r1*r0.inv()).as_rotvec()
    d = z[:3]-a[:3]
    u = d if v0 is None else np.asarray(v0)[:3]/fps
    v = d if v1 is None else np.asarray(v1)[:3]/fps
    x = t[:,None]
    p = a[:3]+x*u+x*x*(3*d-2*u-v)+x**3*(u+v-2*d)
    vel = u+2*x*(3*d-2*u-v)+3*x*x*(u+v-2*d)
    omega = np.broadcast_to(angle,p.shape)
    rot = (Rotation.from_rotvec(x*angle)*r0).as_quat()
    if mid is not None:
        m = np.asarray(mid)
        diff = m[:3]-(a[:3]+.5*d+.125*(u-v))
        p += 16*(x*(1-x))**2*diff
        vel += 32*x*(1-x)*(1-2*x)*diff
        if m.size==7:
            rm = Rotation.from_quat(m[3:])
            left,right = (rm*r0.inv()).as_rotvec(),(r1*rm.inv()).as_rotvec()
            omega = 2*np.where(x<.5,left,right)
            rot = (Rotation.from_rotvec((x-.5)*omega)*rm).as_quat()
    return np.stack([vel*fps,omega*fps,p],1),rot


class Interface:
    def _points(self,x,c,w,area):
        p = b.Points()
        p.nodes = self._array(self.body.cell_nodes[c],int)
        p.w = self._array(w)
        p.rest = self._array(x,wp.vec3)
        p.area = self._array(area)
        p.current_area = self._zeros(len(x),float)
        p.x,p.v,p.f,p.normal = [self._zeros(len(x)) for _ in range(4)]
        return p

    def _setup(self):
        body = self.body
        tri = body.surf_tri
        a,c,d = body.surf_x[tri].astype(float).transpose(1,0,2)
        e,f = c-a,d-a
        length = np.maximum(np.linalg.norm(e,axis=1),1e-15)
        det = np.linalg.norm(np.cross(e,f),axis=1)
        denom = np.maximum(det,1e-20)
        self.dm = self._array(np.stack([1/length,-(e*f).sum(1)/length/denom,length/denom,det/2],1))
        self.area = np.zeros(self.S)
        np.add.at(self.area,tri,det[:,None]/6)
        self.tri = self._array(tri,int)
        self.surf = self._points(body.surf_x,body.surf_cell,body.surf_w,self.area)
        self.part = self._array(body.surf_part,int)
        self.skin_props = self._zeros(9,float)
        self.skin_energy = self._zeros(self.T,float)
        self.tied = self.A>0 and self.anchor is not None
        self.slip = self._zeros(self.A,float)
        self.tie_energy = self._zeros(self.A,float)
        self.pins = b.Points()
        self.an,self.ap,self.mobile = self._zeros(0),self._zeros(0,float),self._zeros(0,float)
        if self.tied:
            self.pins = self._points(body.anchor_x,body.anchor_cell,body.anchor_w,body.anchor_area)
            norm = np.linalg.norm(body.anchor_n,axis=1,keepdims=True)
            if np.any(norm==0):
                raise ValueError("zero anchor normal")
            self.an = self._array(body.anchor_n/norm,wp.vec3)
            self.ap = self._array(astuple(self.anchor))
            slip = getattr(body,'anchor_slip',None)
            self.mobile = self._array(np.ones(self.A) if slip is None else slip)
        self.shift,self.dshift = self._zeros(max(1,self.A)),self._zeros(max(1,self.A))
        self.shift_now = np.zeros((self.A,3),'f')
        self._goal,self._gliding = None,False
        self.grid = None
        self.cache = b.Neighbors()
        sw = body.surf_w
        select = np.argmax(sw,axis=1)
        idx = body.cell_nodes[body.surf_cell,select]
        direct = np.where((sw.max(1)==1)&(np.count_nonzero(sw,axis=1)==1),idx,-1)
        self.direct = self._array(direct,int)
        self.contact_k = self._zeros(1,float)
        self.index = None
        if self.S and np.all(direct>=0) and len(np.unique(idx))==self.S:
            reverse = np.full(self.N,-1,'i')
            reverse[idx] = np.arange(self.S)
            self.index = self._array(reverse,int)
        if self.self_dist>0 and self.S:
            n = max(8,round(self.S**(1/3))*2)
            self.grid = wp.HashGrid(n,n,n,device=self.device)
            self.grid.build(self.surf.rest,self.self_dist*self.reach)
            self.cache.initial = self._zeros(self.S)
            self.cache.count = self._zeros(self.S,int)
            self.cache.ids = self._zeros((self.S,self.near),int)
            self.cache.stale = self._zeros(1,int)
        tools = self.tools = b.Tools()
        self.limited = any(c.force_limit is not None for c in self.colliders)
        if self.B:
            if len({c.name for c in self.colliders})!=self.B:
                raise ValueError('collider names must be unique')
            sizes,params = [],[]
            for col in self.colliders:
                kind = ['plane','box','sphere','capsule'].index(col.kind)
                sz = np.zeros(3)
                n = [0,3,1,2][kind]
                if n:
                    sz[:n] = np.asarray(col.size).ravel()[:n]
                sizes.append(sz)
                params.append([kind,col.k,col.mu,-1 if col.force_limit is None else col.force_limit,col.mass])
            self.params,self.sizes = np.array(params,'f'),np.array(sizes,'f')
            tools.props = self._array(params)
            tools.size = self._array(sizes,wp.vec3)
            tools.pos,tools.vel,tools.force = [self._zeros(self.B) for _ in range(3)]
            tools.depth,tools.pressure,tools.indent = [self._zeros((self.B,self.S),float) for _ in range(3)]
        self.ready = False
        self.prev_vel = None

    def _distribute(self,which,values):
        bdy = self.body
        cells = bdy.cell_nodes[getattr(bdy,which+'_cell')]
        w = np.abs(getattr(bdy,which+'_w'))
        dst = np.zeros(self.N)
        np.add.at(dst,cells,w*values[:,None])
        return dst

    def set_collider(self,i,**changes):
        if changes.keys()-{'size','mu','force_limit','k'}:
            raise TypeError('only size, mu, force_limit and k may change')
        from dataclasses import replace
        i = range(self.B)[i]
        old = self.colliders[i]
        c = replace(old,**changes)
        c.check()
        n = [0,3,1,2][int(self.params[i,0])]
        if n:
            self.sizes[i,:n] = np.asarray(c.size).ravel()[:n]
        if (old.force_limit is None)!=(c.force_limit is None):
            # a new limit starts from where the path is now; a lifted one puts the collider back onto the path
            pos,vel = self.tools.pos.numpy().copy(),self.tools.vel.numpy().copy()
            vel[i] = 0.
            if self.ready:
                pos[i] = self._motion[-1,3*(1+i)+2]
                if c.force_limit is not None:
                    vel[i] = self._motion[-1,3*(1+i)]
            self.tools.pos.assign(pos)
            self.tools.vel.assign(vel)
        self.params[i,1:4] = c.k,c.mu,-1 if c.force_limit is None else c.force_limit
        self.tools.props.assign(self.params)
        self.tools.size.assign(self.sizes)
        self.colliders[i] = c
        self.limited = any(q.force_limit is not None for q in self.colliders)
        if old.k!=c.k or (old.force_limit is None)!=(c.force_limit is None):
            return self._stable()
        return bool(self.dt<=self.dt_limit)

    def _poses(self,start,end,cols,ends,mid,v0,v1):
        if len(cols)!=self.B or len(ends)!=self.B:
            raise ValueError("one pose per collider required")
        t = np.linspace(0,1,self.steps+1)
        if v0 is None:
            v0 = self.prev_vel
        self.prev_vel = (np.asarray(end)[:3]-np.asarray(start)[:3])*self.fps if v1 is None else np.asarray(v1)
        curves = [path(start,end,t,self.fps,v0,v1,mid)]
        for j,(a,z) in enumerate(zip(cols,ends)):
            prior = self._motion[-1,3*(j+1)] if self.ready else None
            curves.append(path(a,z,t,self.fps,prior))
        self._motion = np.concatenate([m for m,r in curves],1).astype('f')
        self._rot = np.stack([r for m,r in curves],1).astype('f')
        self.motion.assign(self._motion)
        self.rot.assign(self._rot)
        if not self.ready and self.B:
            self.tools.pos.assign(np.array(cols,'f')[:,:3].copy())
        self.ready = True

    def _boundary(self,i,measure=False,advance=False):
        active = self.S and (self.skin or self.B or self.grid or self.band or self.cloth)
        na = self.A if self.tied else 0
        refresh = self.grid and (measure or i%self.renew==0)
        self._run(b.prepare,na+(self.S if active else 0),self.surf,self.u,self.v,self.direct,self.cache,
                  0. if refresh else .5*(self.reach-1)*self.self_dist,self.pins,self.an,self.ap,self.mobile,self.motion,
                  self.rot,i,self.slip,self.tie_energy,self.force,na,self.shift,self.dshift,float(self.steps*self.fps))
        if not active:
            return False
        self._run(b.membrane,self.T,self.surf,self.tri,self.dm,self.skin_props,self.skin_energy,int(self.grid is not None))
        if refresh:
            radius = self.reach*self.self_dist
            self.grid.build(self.surf.x,radius)
            self._run(b.candidates,self.S,self.grid.id,self.surf,self.part,radius,self.cache)
        if self.band:
            self.belt.step(self,measure)
        if self.cloth:
            self.wear.step(self,i,measure)
        fused = advance and self.index is not None
        args = self.tools,self.motion,self.rot,i,self.B,self.part,self.self_dist,self.contact_k,self.cache
        if fused:
            self._run(b.finish_nodes,self.N,self.surf,self.force,self.index,*args,
                      self.u,self.v,self.ref,self.mass,self.mask,self.load,self.settings,self.dt)
        else:
            self._run(b.finish,self.S,self.surf,self.force,self.direct,*args)
        if self.B and not measure:
            self._run(b.drive,self.B,self.tools,self.motion,i,self.dt)
        return fused

    def move_anchors(self,offset):
        """Attachment points glide to rest+offset (base frame) during the next frame and then stay there."""
        offset = np.array(offset,'f')
        if offset.shape!=(self.A,3):
            raise ValueError("one offset per anchor required")
        self._goal = offset

    def _glide(self):
        """Start of a frame: the path of the anchors, or a standstill after a path."""
        if self.A and (self._goal is not None or self._gliding):
            goal = self.shift_now if self._goal is None else self._goal
            self.shift.assign(self.shift_now)
            self.dshift.assign((goal-self.shift_now)/self.steps)
            self.shift_now,self._gliding = goal,self._goal is not None
        self._goal = None

    def _park(self):
        """Anchors rest where the last frame left them (new step count, restored state)."""
        if self.A:
            self.shift.assign(self.shift_now)
        self.dshift.zero_()
        self._gliding = False

    def surface(self):
        self._run(b.gather,self.S,self.surf,self.u,self.v)
        return self.surf.x.numpy().copy()

    def surface_velocity(self):
        self._run(b.gather,self.S,self.surf,self.u,self.v)
        return self.surf.v.numpy().copy()
