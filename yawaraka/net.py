"""Crossed fibres: springs along the four diagonals of each cell that only act in tension.

They carry load once a region is stretched and stay silent in compression, which keeps a very soft body from
sagging or smearing without making it feel hard to the touch. Optional relaxation lets held stretch fade."""
import numpy as np
import warp as wp
from .sim import Sim
from .solid import Vec, Float, Cells

wp.set_module_options({"enable_backward": False})
Vec2 = wp.array(dtype=wp.vec2)


@wp.kernel
def tension(edges: Cells, rest: Vec2, x: Vec, u: Vec, force: Vec, memory: Vec2, cfg: Float):
    i = wp.tid()
    a,b = edges[i,0],edges[i,1]
    d = x[b]+u[b]-x[a]-u[a]
    e = wp.max(0.,wp.length(d)/rest[i][0]-1.-cfg[1])
    h = memory[i]
    held = wp.max(0.,e-cfg[4]*h[0]-cfg[5]*h[1])
    memory[i] = wp.vec2(h[0]+cfg[2]*(e-h[0]),h[1]+cfg[3]*(e-h[1]))
    f = cfg[0]*rest[i][1]*held*(1.+wp.min(2.,2.*held*held))*wp.normalize(d)
    wp.atomic_add(force,a,f)
    wp.atomic_sub(force,b,f)


class NetSim(Sim):
    """Sim with a fibre net.

    net: stiffness per cell in Pa (0 = no fibres in that cell); a scalar applies to every cell.
    slack: stretch below which the fibres are silent.
    relax: ((time s, share), (time s, share)), two memories that release that share of a held stretch."""

    def __init__(self, body, *args, net=0., slack=.045, relax=((0.,0.),(0.,0.)), **kw):
        k = np.broadcast_to(np.asarray(net,float),len(body.cell_nodes))
        if not ((k>=0).all() and slack>=0):
            raise ValueError("net and slack must not be negative")
        cells = np.flatnonzero(k>0)
        q = body.cell_nodes[cells]
        pairs = np.stack([q[:,[0,7]],q[:,[1,6]],q[:,[2,5]],q[:,[3,4]]],1).reshape(-1,2)
        L = np.linalg.norm(body.node_x[pairs[:,0]].astype(float)-body.node_x[pairs[:,1]],axis=1)
        self._net = cells,k[cells],pairs,L,slack,relax
        self.scale = 1.
        super().__init__(body,*args,**kw)

    def _arrays(self):
        cells,k,pairs,L,*_ = self._net
        self.stiff = np.repeat(k*self.dv.sum(1)[cells]/4,4)/L          # N per unit stretch
        self.edges = self._array(pairs.astype('i'),int)
        self.rest_net = self._array(np.c_[L,self.stiff].astype('f'),wp.vec2)
        self.memory = self._zeros(len(pairs),wp.vec2)
        self.cfg = self._zeros(6,float)
        wp.load_module(module=__name__,device=self.device)

    def rebuild(self, dt=None):
        if not hasattr(self,'edges'):
            self._arrays()
        super().rebuild(dt)
        self._configure()
        return self.dt

    def _more_stiffness(self):
        if not len(self.edges):
            return 0.
        # relative to its start the force law has the slope 1 + 6 e^2, at most 7 (just below e = 1), then 3
        _,_,pairs,L,*_ = self._net
        row = np.zeros(self.N)
        np.add.at(row,pairs.ravel(),np.repeat(7*self.scale*self.stiff/L,2))
        return 2*float((row/self.masses).max())

    def _configure(self):
        slack,relax = self._net[4:]
        blend = [float(-np.expm1(-self.dt/t)) if t>0 else 0. for t,_ in relax]
        self.cfg.assign(np.array([self.scale,slack,*blend,*(s if t>0 else 0. for t,s in relax)],'f'))

    def set_net(self, scale):
        """Scale all fibres (0 turns them off). Returns False when a smaller time step is needed: call rebuild()."""
        if not 0<=scale<np.inf:
            raise ValueError("scale must not be negative")
        self.scale = float(scale)
        self._configure()
        return self._stable()

    def _pull(self):
        self._run(tension,len(self.edges),self.edges,self.rest_net,self.ref,self.u,self.force,self.memory,self.cfg)

    def _step(self, i):
        self._pull()
        super()._step(i)

    def report(self):
        r = super().report()
        if len(self.edges):
            _,_,pairs,L,slack,relax = self._net
            x = self.nodes().astype(float)
            e = np.maximum(0.,np.linalg.norm(x[pairs[:,1]]-x[pairs[:,0]],axis=1)/L-1-slack)
            e = np.maximum(0.,e-self.memory.numpy()@[s if t>0 else 0. for t,s in relax])
            r['elastic_J'] += float(self.scale*(self.stiff*L)@np.where(e<1,.5*e**2+.5*e**4,1.5*e**2-.5))
            r['nan'] |= not np.isfinite(r['elastic_J'])
        return r

    def save_state(self):
        return dict(super().save_state(),net=self.memory.numpy().copy())

    def load_state(self, s):
        super().load_state(s)
        self.memory.assign(s['net'])
