"""Cloth on the body: a triangle membrane that touches the soft skin, the rigid rest of the body and the tools.

The collision mesh joins the simulated skin (two-way: the cloth pushes back) with rigid triangles that follow
the base pose (one-way). The nearest triangle is looked up every `every` steps and reused in between."""
from dataclasses import dataclass, field, fields, replace
import numpy as np
import warp as wp
from .boundary import Points, Tools, law, sdf, Path, Rot
from .solid import V, Vec, Float, Int, Cells, Table

wp.set_module_options({"enable_backward": False})


@dataclass
class Cloth:
    x: np.ndarray                      # rest shape, base frame
    tri: np.ndarray
    rigid_x: np.ndarray                # rigid part of the body, base frame
    rigid_tri: np.ndarray
    pins: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    thickness: float = .0006
    E: float = 8e5
    nu: float = .3
    eta: float = 8.
    rho: float = 330.
    mu: float = .35
    bend: float = .02                  # N/m, spring between the two vertices facing each edge
    air: float = 1.2                   # 1/s, drag towards the moving body
    sx: float = 1.                     # rest length factor, around the body / along the height
    sy: float = 1.
    gap: float = .0022
    stay: float = 0.                   # 1/s2, keeps the height on the body (elastic hem, tied string)
    every: int = 6

    def check(self):
        ok = all(a >= 0 for a in (self.E, self.eta, self.mu, self.bend, self.air, self.gap, self.stay))
        if not (ok and min(self.thickness, self.rho, self.sx, self.sy) > 0 and -1 < self.nu < 1 and self.every >= 1):
            raise ValueError('invalid cloth')


def patterns(x, tri):
    """Inverse 2D rest matrices with axis 1 around the body and axis 2 up the cloth."""
    a, b, c = x[tri].astype(float).transpose(1, 0, 2)
    d, e = b-a, c-a
    n = np.cross(d, e)
    area = np.linalg.norm(n, axis=1)
    n /= np.maximum(area, 1e-14)[:, None]
    s = np.cross([0, 1., 0], n)
    flat = np.linalg.norm(s, axis=1) < .05
    s[flat] = np.cross(n[flat], [0, 0, 1.])
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    t = np.cross(n, s)
    m = np.stack([np.stack([(d*s).sum(1), (e*s).sum(1)], 1), np.stack([(d*t).sum(1), (e*t).sum(1)], 1)], 1)
    g = np.linalg.inv(m)
    return np.c_[g[:, 0, 0], g[:, 1, 0], g[:, 0, 1], g[:, 1, 1], area/2]


def hinges(tri):
    """Vertex pairs across every inner edge."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    o = np.concatenate([tri[:, 2], tri[:, 0], tri[:, 1]])
    k = np.sort(e, 1)
    order = np.lexsort((k[:, 1], k[:, 0]))
    k, o = k[order], o[order]
    same = np.where((k[1:] == k[:-1]).all(1))[0]
    return np.c_[o[same], o[same+1]]


@wp.kernel
def follow(rest: Vec, drest: Vec, step: int, dt: float, motion: Path, rot: Rot, first: int, x: Vec, v: Vec):
    i = wp.tid()
    p = rest[i]+float(step)*drest[i]
    r = wp.quat_rotate(rot[step, 0], p)
    x[first+i] = motion[step, 2]+r
    v[first+i] = motion[step, 0]+wp.cross(motion[step, 1], r)+wp.quat_rotate(rot[step, 0], drest[i])/dt


@wp.kernel
def copy_skin(p: Points, x: Vec, v: Vec):
    i = wp.tid()
    x[i] = p.x[i]
    v[i] = p.v[i]


@wp.kernel
def nearest(mesh: wp.uint64, x: Vec, face: Int, uv: wp.array(dtype=wp.vec2), reach: float):
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh, x[i], reach)
    face[i] = -1
    if q.result:
        face[i] = q.face
        uv[i] = wp.vec2(q.u, q.v)


@wp.kernel
def stretch(x: Vec, v: Vec, f: Vec, tri: Cells, dm: Table, props: Float, ctrl: Float, energy: Float, area: Float, normal: Vec):
    i = wp.tid()
    a, b, c = tri[i, 0], tri[i, 1], tri[i, 2]
    dx, dy = x[b]-x[a], x[c]-x[a]
    g1, h1 = dm[i, 0]/ctrl[0], dm[i, 1]/ctrl[0]
    g2, h2 = dm[i, 2]/ctrl[1], dm[i, 3]/ctrl[1]
    vx, vy = v[b]-v[a], v[c]-v[a]
    p1, p2, e, T = law(g1*dx+h1*dy, g2*dx+h2*dy, g1*vx+h1*vy, g2*vx+h2*vy, props[1], props[2], props[3], .04, 0., 0.)
    vol = props[0]*dm[i, 4]*ctrl[0]*ctrl[1]
    energy[i] = vol*e
    fb, fc = -vol*(g1*p1+g2*p2), -vol*(h1*p1+h2*p2)
    wp.atomic_add(f, b, fb)
    wp.atomic_add(f, c, fc)
    wp.atomic_add(f, a, -fb-fc)


@wp.kernel
def fold(x: Vec, v: Vec, f: Vec, pair: Cells, rest: Float, k: Float):
    i = wp.tid()
    a, b = pair[i, 0], pair[i, 1]
    d = x[b]-x[a]
    l = wp.length(d)
    n = d/wp.max(l, 1.e-9)
    p = (k[i]*(l-rest[i])+.02*k[i]*wp.dot(v[b]-v[a], n)*.05)*n
    wp.atomic_add(f, a, p)
    wp.atomic_add(f, b, -p)


@wp.kernel
def touch(x: Vec, v: Vec, f: Vec, mass: Float, pinned: Int, face: Int, uv: wp.array(dtype=wp.vec2), bx: Vec, bv: Vec, btri: Cells,
          soft: int, surf: Points, tools: Tools, num: int, motion: Path, rot: Rot, step: int, props: Float, settings: Float,
          dt: float, load: Float, ref: Vec):
    i = wp.tid()
    if pinned[i] == 1:
        f[i] = V()
        return
    m = mass[i]
    force = f[i]-V(0., settings[0]*m, 0.)
    rel = motion[step, 0]+wp.cross(motion[step, 1], x[i]-motion[step, 2])-v[i]
    force += props[5]*m*rel
    if props[7] > 0.:
        up = wp.quat_rotate(rot[step, 0], V(0., 1., 0.))
        force -= props[7]*m*(wp.dot(up, x[i]-motion[step, 2])-ref[i][1])*up
    # tools first, the body has the last word
    for j in range(num):
        idx = (j+1)*3
        q = rot[step, j+1]
        centre = motion[step, idx+2]
        speed = motion[step, idx]
        part = m
        if tools.props[j, 3] >= 0.:
            # a force limit: the tool is where it got to, not where it was sent. It gives way to the cloth, so each
            # vertex takes only its share of the correction; else a light tool under heavy cloth would be overthrown
            centre = tools.pos[j]
            speed = tools.vel[j]
            part = m/(1.+props[8]/tools.props[j, 4])
        r = x[i]-centre
        d, out = sdf(int(tools.props[j, 0]), wp.quat_rotate_inv(q, r), tools.size[j])
        tg = d-.0008
        if tg < .004 and tg > -.02:
            tn = wp.quat_rotate(q, out)
            tv = v[i]-speed-wp.cross(motion[step, idx+1], r)
            tvn = wp.dot(tv, tn)
            tf = -part*(wp.max(tg/dt, -.4)+tvn)/dt-wp.dot(force, tn)
            if tf > 0.:
                ts = tv-tvn*tn
                push = tf*tn-wp.min(tools.props[j, 2]*tf/wp.sqrt(wp.dot(ts, ts)+.000025), .5*part/dt)*ts
                force += push
                wp.atomic_sub(tools.force, j, push)
    load[i] = 0.
    if face[i] >= 0:
        a, b, c = btri[face[i], 0], btri[face[i], 1], btri[face[i], 2]
        # Warp barycentrics: u, v weigh the first two corners
        u1, u2 = uv[i][0], uv[i][1]
        u3 = 1.-u1-u2
        pos = u1*bx[a]+u2*bx[b]+u3*bx[c]
        n = wp.normalize(wp.cross(bx[b]-bx[a], bx[c]-bx[a]))
        away = x[i]-pos
        gn = wp.dot(n, away)
        side = wp.length(away-gn*n)
        g = gn-props[4]
        if g < .004 and gn > -.02 and side < .006:
            dv = v[i]-(u1*bv[a]+u2*bv[b]+u3*bv[c])
            vn = wp.dot(dv, n)
            fn = -m*(wp.max(g/dt, -.5)+vn)/dt-wp.dot(force, n)
            if fn > 0.:
                vt = dv-vn*n
                ft = wp.min(props[6]*fn/wp.sqrt(wp.dot(vt, vt)+.000001), .5*m/dt)*vt
                reaction = fn*n-ft
                force += reaction
                load[i] = fn
                if a < soft:
                    wp.atomic_add(surf.f, a, -u1*reaction)
                    wp.atomic_add(surf.f, b, -u2*reaction)
                    wp.atomic_add(surf.f, c, -u3*reaction)
    v[i] += dt*force/m
    x[i] += dt*v[i]
    f[i] = V()


@wp.kernel
def hold(idx: Int, rest: Vec, drest: Vec, step: int, dt: float, motion: Path, rot: Rot, x: Vec, v: Vec):
    i = wp.tid()
    p = rest[i]+float(step)*drest[i]
    r = wp.quat_rotate(rot[step, 0], p)
    x[idx[i]] = motion[step, 2]+r
    v[idx[i]] = motion[step, 0]+wp.cross(motion[step, 1], r)+wp.quat_rotate(rot[step, 0], drest[i])/dt


class Garment:
    def __init__(self, s, c):
        c.check()
        self.s, self.cfg = s, c
        self.n, self.m = len(c.x), len(c.rigid_x)
        self.soft = s.S
        self.dm_host = patterns(c.x, c.tri)
        self.pair_host = hinges(np.asarray(c.tri))
        self.x, self.ref = s._array(c.x, V), s._array(c.x, V)
        self.v, self.f = s._zeros(self.n), s._zeros(self.n)
        self.tri = s._array(np.asarray(c.tri), int)
        self.dm = s._array(self.dm_host)
        self.pair = s._array(self.pair_host, int)
        self.rest = s._array(np.linalg.norm(c.x[self.pair_host[:, 0]]-c.x[self.pair_host[:, 1]], axis=1))
        self.energy = s._zeros(len(c.tri), float)
        self.area, self.load = s._zeros(self.n, float), s._zeros(self.n, float)
        flag = np.zeros(self.n, 'i')
        flag[c.pins] = 1
        self.pinned = s._array(flag, int)
        self.pin = s._array(np.asarray(c.pins, 'i'), int)
        self.pin_rest = s._array(c.x[c.pins].reshape(-1, 3), V)
        self.pin_step = s._zeros(len(c.pins))
        self.rig = s._array(c.rigid_x, V)
        self.rig_step = s._zeros(self.m)
        self.paths = (self.rig, self.rig_step), (self.pin_rest, self.pin_step)
        self.now = np.array(c.rigid_x, 'f').reshape(-1, 3), np.array(c.x[c.pins], 'f').reshape(-1, 3)
        self.goal, self.moving = None, False
        self.bx = s._array(np.concatenate([s.body.surf_x, c.rigid_x]), V)
        self.bv = s._zeros(self.soft+self.m)
        t = np.concatenate([s.body.surf_tri, np.asarray(c.rigid_tri)+self.soft]).astype('i')
        self.btri = s._array(t, int)
        self.mesh = wp.Mesh(points=self.bx, indices=wp.array(t.ravel(), dtype=int, device=s.device))
        self.face = s._array(np.full(self.n, -1, 'i'), int)
        self.uv = wp.zeros(self.n, dtype=wp.vec2, device=s.device)
        self.props = s._zeros(9, float)
        self.ctrl = s._zeros(2, float)
        self.stiff = s._zeros(len(self.pair_host), float)
        self.mass = s._zeros(self.n, float)
        wp.load_module(module=__name__, device=s.device)

    def refresh(self, dt):
        """Material changes. Light or thin corners get extra mass so that the body's time step stays usable.

        `added` is that mass relative to the real one: the cloth weighs 1 + added times as much as it should."""
        c = self.cfg
        g, A = self.dm_host[:, :4], self.dm_host[:, 4]
        b = np.hypot(g[:, 0], g[:, 2]), np.hypot(g[:, 1], g[:, 3])
        a = np.hypot(g[:, 0]+g[:, 1], g[:, 2]+g[:, 3])
        grad = np.stack([a, *b], 1)/min(1., c.sx, c.sy)
        m = np.bincount(c.tri.ravel(), np.repeat(A/3, 3), self.n)*c.rho*c.thickness
        k = np.bincount(c.tri.ravel(), (A[:, None]*c.thickness*grad*grad.sum(1, keepdims=True)).ravel(), self.n)
        spring = np.bincount(self.pair_host.ravel(), minlength=self.n)*4.*c.bend
        need = (max(1.15, 1.05/(1-c.nu**2))*k*c.E+spring)*dt*dt/3.2+k*2*c.eta*dt/1.6
        self.added = float(np.maximum(need-m, 0).sum()/m.sum())
        self.mass_host = np.maximum(m, need)
        self.mass.assign(self.mass_host.astype('f'))
        self.props.assign(np.array([c.thickness, c.E, c.nu, c.eta, c.gap, c.air, c.mu, c.stay, self.mass_host.sum()], 'f'))
        self.ctrl.assign(np.array([c.sx, c.sy], 'f'))
        self.stiff.assign(np.full(len(self.pair_host), c.bend, 'f'))

    def set(self, **changes):
        if changes.keys()-{f.name for f in fields(Cloth)}|changes.keys()&{'x', 'tri', 'rigid_x', 'rigid_tri', 'pins'}:
            raise TypeError('only the numbers of Cloth may change')
        new = replace(self.cfg, **{k: int(x) if k == 'every' else float(x) for k, x in changes.items()})
        new.check()
        self.cfg = new
        if 'every' in changes:
            self.s.graph = None
        self.refresh(self.s.dt)

    def move(self, rigid_x, pin_x):
        """New rest positions (base frame) of the rigid body and the pins: reached at the end of the next frame, then kept."""
        goal = np.array(rigid_x, 'f').reshape(-1, 3), np.array(pin_x, 'f').reshape(-1, 3)
        if any(a.shape != b.shape for a, b in zip(goal, self.now)):
            raise ValueError('one position per rigid vertex and per pin required')
        self.goal = goal

    def begin(self):
        """Start of a frame: the path of the rigid body and the pins, or a standstill after a path."""
        if self.goal is None and not self.moving:
            return
        goal = self.now if self.goal is None else self.goal
        for (a, d), now, new in zip(self.paths, self.now, goal):
            if len(now):
                a.assign(now)
                d.assign((new-now)/self.s.steps)
        self.now, self.moving, self.goal = goal, self.goal is not None, None

    def park(self):
        """Rigid body and pins rest where the last frame left them (new step count, restored state)."""
        for (a, d), now in zip(self.paths, self.now):
            if len(now):
                a.assign(now)
                d.zero_()
        self.moving = False

    def state(self):
        return self.x.numpy().copy(), self.v.numpy().copy(), [a.copy() for a in self.now]

    def restore(self, state):
        x, v, now = state
        self.x.assign(x)
        self.v.assign(v)
        self.f.zero_()
        self.now, self.goal = tuple(a.copy() for a in now), None
        self.park()

    def report(self):
        v = self.v.numpy()
        return dict(mass_added=self.added, kinetic_J=float(.5*self.mass_host@(v**2).sum(1)),
                    stretch_J=float(self.energy.numpy().sum(dtype=float)), max_speed_mm_s=float(np.linalg.norm(v, axis=1).max()*1000))

    def place(self, pose_fn):
        """Put the cloth, at rest, where pose_fn sends its rest shape (world coordinates)."""
        self.x.assign(np.asarray(pose_fn(self.cfg.x), 'f'))
        self.v.zero_()
        self.f.zero_()

    def step(self, s, i, measure):
        pull = [stretch, len(self.tri), self.x, self.v, self.f, self.tri, self.dm, self.props, self.ctrl, self.energy, self.area, self.f]
        if measure:                         # only the stretch energy of the present shape
            s._run(*pull)
            self.f.zero_()
            return
        if i % self.cfg.every == 0:
            s._run(copy_skin, self.soft, s.surf, self.bx, self.bv)
            s._run(follow, self.m, self.rig, self.rig_step, i, s.dt, s.motion, s.rot, self.soft, self.bx, self.bv)
            self.mesh.refit()
            s._run(nearest, self.n, self.mesh.id, self.x, self.face, self.uv, .03)
        else:
            s._run(copy_skin, self.soft, s.surf, self.bx, self.bv)
            s._run(follow, self.m, self.rig, self.rig_step, i, s.dt, s.motion, s.rot, self.soft, self.bx, self.bv)
        s._run(*pull)
        s._run(fold, len(self.pair), self.x, self.v, self.f, self.pair, self.rest, self.stiff)
        s._run(touch, self.n, self.x, self.v, self.f, self.mass, self.pinned, self.face, self.uv, self.bx, self.bv, self.btri, self.soft,
               s.surf, s.tools, s.B, s.motion, s.rot, i, self.props, s.settings, s.dt, self.load, self.ref)
        s._run(hold, len(self.pin), self.pin, self.pin_rest, self.pin_step, i+1, s.dt, s.motion, s.rot, self.x, self.v)
