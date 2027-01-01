import warp as wp
from .solid import integrate, V, Vec, Float, Int, Table, Cells

wp.set_module_options({"enable_backward": False})
Path = wp.array2d(dtype=V)
Rot = wp.array2d(dtype=wp.quat)


@wp.struct
class Points:
    nodes: Cells
    w: Table
    rest: Vec
    x: Vec
    v: Vec
    f: Vec
    area: Float
    current_area: Float
    normal: Vec


@wp.func
def read_point(p: Points, u: Vec, v: Vec, i: int):
    du = V()
    vel = V()
    for j in range(8):
        n = p.nodes[i,j]
        du += p.w[i,j]*u[n]
        vel += p.w[i,j]*v[n]
    p.x[i] = p.rest[i]+du
    p.v[i] = vel
    p.f[i] = V()
    p.normal[i] = V()
    p.current_area[i] = 0.


@wp.kernel
def gather(p: Points, u: Vec, v: Vec):
    read_point(p,u,v,wp.tid())


@wp.func
def scatter(p: Points, force: Vec, i: int):
    for n in range(8):
        if p.w[i,n]!=0.:
            wp.atomic_add(force,p.nodes[i,n],p.w[i,n]*p.f[i])


@wp.kernel
def transfer(p: Points, force: Vec):
    scatter(p,force,wp.tid())


@wp.func
def soften(e: float, comp: float):
    return wp.max(e,0.)+comp*wp.min(e,0.)


@wp.func
def law(f1: V, f2: V, d1: V, d2: V, E: float, nu: float, eta: float, comp: float, lock: float, lock_k: float):
    l,r,m = wp.dot(f1,f1),wp.dot(f2,f2),wp.dot(f1,f2)
    angle = 0.5*wp.atan2(2.*m,l-r)
    co,si = wp.cos(angle),wp.sin(angle)
    u,v = co*f1+si*f2,co*f2-si*f1
    e1,e2 = wp.length(u)-1.,wp.length(v)-1.
    shear = E/(1.+nu)
    bulk = shear*nu/(1.-nu)
    tr = e1+e2
    a1 = shear*soften(e1,comp)+bulk*soften(tr,comp)
    a2 = shear*soften(e2,comp)+bulk*soften(tr,comp)
    density = 0.5*(a1*e1+a2*e2)
    # skin barely stretches: beyond `lock` each principal strain meets an extra stiffness lock_k*E
    x1,x2 = wp.max(e1-lock,0.)*lock_k*E,wp.max(e2-lock,0.)*lock_k*E
    a1 += x1
    a2 += x2
    density += 0.5*(x1*wp.max(e1-lock,0.)+x2*wp.max(e2-lock,0.))
    pu,pv = a1*wp.normalize(u),a2*wp.normalize(v)
    mix = wp.dot(f1,d2)+wp.dot(f2,d1)
    p1 = co*pu-si*pv+eta*(2.*wp.dot(f1,d1)*f1+mix*f2)
    p2 = si*pu+co*pv+eta*(2.*wp.dot(f2,d2)*f2+mix*f1)
    return p1,p2,density,wp.dot(co*pu-si*pv,wp.normalize(f1))


@wp.kernel
def membrane(p: Points, tri: Cells, dm: Table, props: Float, energy: Float, normals: int):
    i = wp.tid()
    a,b,c = tri[i,0],tri[i,1],tri[i,2]
    x,y = p.x[b]-p.x[a],p.x[c]-p.x[a]
    n = wp.cross(x,y)
    area = wp.length(n)/6.
    wp.atomic_add(p.current_area,a,area)
    wp.atomic_add(p.current_area,b,area)
    wp.atomic_add(p.current_area,c,area)
    if normals==1:
        wp.atomic_add(p.normal,a,n)
        wp.atomic_add(p.normal,b,n)
        wp.atomic_add(p.normal,c,n)
    if props[0]==0. or dm[i,3]==0.:
        return
    t,E,nu = props[0],props[1],props[2]
    s,eta,comp = 1.+props[3],props[4],props[5]
    g,h,j = s*dm[i,0],s*dm[i,1],s*dm[i,2]
    vol = t*dm[i,3]/(s*s)
    f1,f2 = g*x,h*x+j*y
    vx,vy = p.v[b]-p.v[a],p.v[c]-p.v[a]
    d1,d2 = g*vx,h*vx+j*vy
    p1,p2,density,tension = law(f1,f2,d1,d2,E,nu,eta,comp,props[7],props[8])
    energy[i] = vol*density
    fb,fc = -vol*(g*p1+h*p2),-vol*j*p2
    wp.atomic_add(p.f,b,fb)
    wp.atomic_add(p.f,c,fc)
    wp.atomic_add(p.f,a,-fb-fc)


@wp.func
def tie(i: int, p: Points, normal: Vec, props: Float, mobile: Float, motion: Path, rot: Rot, step: int,
        slip: Float, energy: Float, u: Vec, v: Vec, force: Vec, off: Vec, doff: Vec, rate: float):
    # off, doff: where the attachment has moved to in the base frame (shoulders), and its change per step
    read_point(p,u,v,i)
    q = rot[step,0]
    r = wp.quat_rotate(q,p.rest[i]+off[i]+float(step)*doff[i])
    n = wp.quat_rotate(q,normal[i])
    dx = p.x[i]-motion[step,2]-r
    dv = p.v[i]-motion[step,0]-wp.cross(motion[step,1],r)-rate*wp.quat_rotate(q,doff[i])
    dn = wp.dot(n,dx)
    tan = dx-dn*n
    d = wp.length(tan)
    slip[i] = d
    kn,kt,lim,ks,eta = props[0],props[1],props[2],props[3],props[4]
    limit = lim*mobile[i]
    excess = wp.max(0.,d-limit)
    ft = ks*tan+(kt-ks)*excess*wp.normalize(tan)
    p.f[i] = -p.area[i]*(kn*dn*n+ft+eta*(dv-wp.dot(n,dv)*n))
    energy[i] = 0.5*p.area[i]*(kn*dn*dn+ks*d*d+(kt-ks)*excess*excess)
    scatter(p,force,i)


# Signed distance and normal of a plane, box, sphere or capsule; for the standard formulas see
# Inigo Quilez, https://iquilezles.org/articles/distfunctions/
@wp.func
def sdf(kind: int, y: V, size: V):
    dist = y[1]
    n = V(0.,1.,0.)
    if kind==1:
        d = wp.abs(y)-size
        out = V(wp.max(0.,d[0]),wp.max(0.,d[1]),wp.max(0.,d[2]))
        hi = wp.max(d[0],wp.max(d[1],d[2]))
        dist = wp.length(out)+wp.min(hi,0.)
        if hi>0.:
            n = wp.normalize(out)
        elif hi==d[0]:
            n = V(1.,0.,0.)
        elif hi==d[2]:
            n = V(0.,0.,1.)
        for k in range(3):
            if y[k]<0.:
                n[k] = -n[k]
    elif kind>=2:
        z = y-V(0.,wp.clamp(y[1],-size[1],size[1]),0.)
        dist = wp.length(z)-size[0]
        if wp.length(z)>0.:
            n = wp.normalize(z)
    return dist,n


@wp.struct
class Tools:
    props: Table
    size: Vec
    pos: Vec
    vel: Vec
    force: Vec
    depth: Table
    pressure: Table
    indent: Table


@wp.func
def contact(p: Points, tools: Tools, motion: Path, rot: Rot, step: int, i: int, j: int):
    q = rot[step,j+1]
    idx = (j+1)*3
    center = motion[step,idx+2]
    vel = motion[step,idx]
    if tools.props[j,3]>=0.:
        center = tools.pos[j]
        vel = tools.vel[j]
    r = p.x[i]-center
    d,a = sdf(int(tools.props[j,0]),wp.quat_rotate_inv(q,r),tools.size[j])
    depth = wp.max(-d,0.)
    pressure = depth*tools.props[j,1]
    tools.depth[j,i] = depth
    tools.pressure[j,i] = pressure
    tools.indent[j,i] = 0.
    if depth>0.:
        n = wp.quat_rotate(q,a)
        ref = motion[step,2]+wp.quat_rotate(rot[step,0],p.rest[i])
        tools.indent[j,i] = wp.max(0.,wp.dot(p.x[i]-ref,n))
        dv = p.v[i]-vel-wp.cross(motion[step,idx+1],r)
        vt = dv-wp.dot(n,dv)*n
        f = pressure*p.current_area[i]*(n-tools.props[j,2]*vt/wp.sqrt(wp.dot(vt,vt)+0.005*0.005))
        p.f[i] += f
        wp.atomic_add(tools.force,j,-f)


@wp.kernel
def drive(tools: Tools, motion: Path, step: int, dt: float):
    j = wp.tid()
    idx = (j+1)*3
    limit = tools.props[j,3]
    if limit>=0.:
        m = tools.props[j,4]
        dx = motion[step,idx+2]-tools.pos[j]
        dv = motion[step,idx]-tools.vel[j]
        spring = m*40000.*dx
        drive_f = wp.min(limit,wp.length(spring))*wp.normalize(spring)+m*400.*dv
        drive_f = wp.min(limit,wp.length(drive_f))*wp.normalize(drive_f)
        tools.vel[j] += dt*(drive_f+tools.force[j])/m
        tools.pos[j] += dt*tools.vel[j]
    tools.force[j] = V()



@wp.struct
class Neighbors:
    initial: Vec
    ids: Cells
    count: Int
    stale: Int


@wp.kernel
def candidates(grid: wp.uint64, p: Points, part: Int, r: float, cache: Neighbors):
    i = wp.tid()
    cache.initial[i] = p.x[i]
    n = int(0)
    for j in wp.hash_grid_query(grid,p.x[i],r):
        if part[i]!=part[j] and wp.length_sq(p.x[i]-p.x[j])<r*r:
            if n<cache.ids.shape[1]:
                cache.ids[i,n] = j
            n += 1
    cache.count[i] = n
    if i==0:
        cache.stale[0] = 0


@wp.kernel
def prepare(p: Points, u: Vec, v: Vec, direct: Int, cache: Neighbors, margin: float,
            pins: Points, an: Vec, ap: Float, mobile: Float, motion: Path, rot: Rot, step: int,
            slip: Float, energy: Float, force: Vec, na: int, off: Vec, doff: Vec, rate: float):
    i = wp.tid()
    if i<na:
        tie(i,pins,an,ap,mobile,motion,rot,step,slip,energy,u,v,force,off,doff,rate)
        return
    i -= na
    if direct[i]>=0:
        p.x[i] = p.rest[i]+u[direct[i]]
        p.v[i] = v[direct[i]]
        p.f[i] = V()
        p.normal[i] = V()
        p.current_area[i] = 0.
    else:
        read_point(p,u,v,i)
    if margin>0. and wp.length_sq(p.x[i]-cache.initial[i])>=margin*margin:
        wp.atomic_max(cache.stale,0,1)


@wp.func
def response(i: int, p: Points, tools: Tools, motion: Path, rot: Rot,
             step: int, num: int, part: Int, radius: float, stiffness: Float, cache: Neighbors):
    for j in range(num):
        contact(p,tools,motion,rot,step,i,j)
    if radius>0.:
        n = wp.normalize(p.normal[i])
        count = cache.count[i]
        full = cache.stale[0]!=0 or count>cache.ids.shape[1]
        if full:
            count = p.x.shape[0]
        for t in range(count):
            j = t
            if not full:
                j = cache.ids[i,t]
            if part[i]!=part[j]:
                d = p.x[j]-p.x[i]
                length = wp.length(d)
                m = wp.normalize(p.normal[j])
                if length<radius and wp.dot(n,m)<0. and wp.dot(n,d)>=0. and wp.dot(m,d)<=0.:
                    direction = wp.normalize(d)
                    if length<1.e-9:
                        direction = wp.normalize(n-m)
                    p.f[i] -= stiffness[0]*wp.min(p.current_area[i],p.current_area[j])*(radius-length)*direction


@wp.kernel
def finish(p: Points, force: Vec, direct: Int, tools: Tools, motion: Path, rot: Rot,
           step: int, num: int, part: Int, radius: float, stiffness: Float, cache: Neighbors):
    i = wp.tid()
    response(i,p,tools,motion,rot,step,num,part,radius,stiffness,cache)
    if direct[i]>=0:
        wp.atomic_add(force,direct[i],p.f[i])
    else:
        scatter(p,force,i)


@wp.kernel
def finish_nodes(p: Points, force: Vec, index: Int, tools: Tools, motion: Path, rot: Rot,
                 step: int, num: int, part: Int, radius: float, stiffness: Float, cache: Neighbors,
                 u: Vec, v: Vec, ref: Vec, mass: Float, mask: Vec, load: Vec, settings: Float, dt: float):
    n = wp.tid()
    i = index[n]
    if i>=0:
        response(i,p,tools,motion,rot,step,num,part,radius,stiffness,cache)
        force[n] += p.f[i]
    integrate(n,u,v,ref,force,mass,mask,load,settings,dt,motion,step)
