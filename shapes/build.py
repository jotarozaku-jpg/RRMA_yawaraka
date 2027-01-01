"""Simple demo shapes: signed distance functions -> hexahedral meshes for the solver.

Units are metres; x is left, y is up, z is the front.
    ball()   a free soft ball
    dome()   a soft bulge on a rigid cylinder
    plate()  a soft bulge on a flat plate
Build your own shape from distance functions with Hexes + nets + join, see dome() for the shortest example.
Distances are signed: negative inside, positive outside.
"""
import numpy as np


def vec(a):
    return np.asarray(a, np.float32)


def length(a):
    return np.sqrt((a * a).sum(axis=1))


def smin(a, b, k):
    """Smooth minimum of two distance fields; k is the width of the blend (m).

    Quadratic polynomial form described by Inigo Quilez, https://iquilezles.org/articles/smin/"""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def capsule(p, a, b, ra, rb):
    """Distance to a tapered capsule from a (radius ra) to b (radius rb)."""
    a, b = vec(a), vec(b)
    d = b - a
    t = np.clip((p - a) @ d / (d @ d), 0, 1)
    return length(p - a - t[:, None] * d) - (ra + (rb - ra) * t)


def ellipsoid(p, c, r):
    """Approximate distance to an ellipsoid with centre c and semi-axes r.

    Formula published by Inigo Quilez, https://iquilezles.org/articles/distfunctions/"""
    c, r = vec(c), vec(r)
    q = (p - c) / r
    k0 = length(q)
    k1 = np.maximum(length(q / r), 1e-06)
    return k0 * (k0 - 1) / k1


def ev(f, P, n=2_000_000):
    """Evaluate a distance function on many points, in chunks."""
    P = np.asarray(P, np.float32)
    if not len(P):
        return np.zeros(0, np.float32)
    return np.concatenate([np.asarray(f(P[i:i + n]), np.float32) for i in range(0, len(P), n)])


def grad(f, P, e=0.0005):
    """Unit normals of a distance field by central differences."""
    D = np.eye(3, dtype=np.float32) * e
    g = np.stack([ev(f, P + D[i]) - ev(f, P - D[i]) for i in range(3)], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-09)


def project(f, P, n=6, e=0.0005):
    """Move points onto the surface f = 0 with a few Newton steps."""
    P = np.array(P, np.float32)
    D = np.eye(3, dtype=np.float32) * e
    for _ in range(n):
        g = np.stack([ev(f, P + D[i]) - ev(f, P - D[i]) for i in range(3)], 1) / (2 * e)
        P -= np.clip(ev(f, P)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 0.05), -0.01, 0.01)
    return P


def nets(f, lo, hi, p, relax=25):
    """Surface nets: a smooth quad mesh of f = 0 inside the box lo..hi with cell size p."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.ceil((hi - lo) / p).astype(int)
    ax = [lo[i] + p * np.arange(n[i] + 1) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    V = ev(f, G).reshape(n + 1)
    S = V < 0
    acc = np.zeros((*n, 3))
    cnt = np.zeros(n)
    quads = []
    for d in range(3):
        o = [i for i in range(3) if i != d]
        a = np.moveaxis(V, d, 0)
        s = np.moveaxis(S, d, 0)
        hit = np.argwhere(s[:-1] != s[1:])
        k, u, v = hit.T
        va, vb = a[k, u, v], a[k + 1, u, v]
        t = va / (va - vb)
        P = np.empty((len(k), 3))
        P[:, d] = ax[d][k] + t * p
        P[:, o[0]] = ax[o[0]][u]
        P[:, o[1]] = ax[o[1]][v]
        cells = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = np.empty((len(k), 3), int)
            c[:, d] = k
            c[:, o[0]] = u + du
            c[:, o[1]] = v + dv
            ok = ((c >= 0) & (c < n)).all(1)
            np.add.at(acc, tuple(c[ok].T), P[ok])
            np.add.at(cnt, tuple(c[ok].T), 1)
            cells.append(np.where(ok, np.ravel_multi_index(np.clip(c, 0, n - 1).T, n), -1))
        q = np.stack(cells, 1)
        flip = (va > 0) ^ (d == 1)
        q[flip] = q[flip][:, ::-1]
        quads.append(q[(q >= 0).all(1)])
    Q = np.concatenate(quads)
    ids, inv = np.unique(Q, return_inverse=True)
    Q = inv.reshape(Q.shape)
    P = (acc.reshape(-1, 3)[ids] / cnt.reshape(-1)[ids][:, None]).astype(np.float32)
    E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)])
    deg = np.bincount(E.ravel(), minlength=len(P))
    for _ in range(relax):
        A = np.zeros_like(P)
        np.add.at(A, E[:, 0], P[E[:, 1]])
        np.add.at(A, E[:, 1], P[E[:, 0]])
        L = A / deg[:, None] - P
        g = grad(f, P)
        P = P + 0.5 * (L - (L * g).sum(1, keepdims=True) * g)
        P = project(f, P, 2)
    nrm = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
    if ((nrm * grad(f, P[Q].mean(1))).sum(1) < 0).mean() > 0.5:
        Q = Q[:, ::-1]
    return P, Q


def tris(P, Q):
    """Split quads along their shorter diagonal."""
    a = np.linalg.norm(P[Q[:, 0]] - P[Q[:, 2]], axis=1) <= np.linalg.norm(P[Q[:, 1]] - P[Q[:, 3]], axis=1)
    return np.concatenate([np.where(a[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]]), np.where(a[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])]).astype(np.int32)


def area_of(P, F):
    """Area belonging to each vertex."""
    a = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    A = np.zeros(len(P))
    [np.add.at(A, F[:, i], a / 3) for i in range(3)]
    return A.astype(np.float32)


# corner order of a hexahedron: i + 2j + 4k; faces are counter-clockwise seen from outside
CORN = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])


FACE = {(0, 1): [1, 3, 7, 5], (0, -1): [0, 4, 6, 2], (1, 1): [2, 6, 7, 3], (1, -1): [0, 1, 5, 4], (2, 1): [4, 5, 7, 6], (2, -1): [0, 2, 3, 1]}


def scaled_jac(X, H):
    """Shape quality of hexahedra: 1 is a cube, 0 or less is collapsed."""
    q = X[H]
    o = np.full(len(H), 9.0)
    for n in range(8):
        b = [n & 1, n >> 1 & 1, n >> 2 & 1]
        e = [(q[:, n ^ 1 << a] - q[:, n]) * (1 - 2 * b[a]) for a in range(3)]
        d = np.einsum('ij,ij->i', np.cross(e[0], e[1]), e[2]) / np.maximum(np.prod([np.linalg.norm(v, axis=1) for v in e], 0), 1e-15)
        o = np.minimum(o, d)
    return o


class Hexes:
    """Uniform cubes inside, plus one layer of hexahedra that follows the surface.

    skin: distance field of the surface; keep: field that is negative where material is simulated.
    The outer quads are the surface mesh itself, so contact acts directly on solver nodes.
    Results: X nodes, cells (order i + 2j + 4k), fill volume fraction, P/Q surface mesh, sj quality.
    """


    def __init__(s, skin, keep, lo, hi, h, wall=None, depth=0.85, it=60, sub=4):
        from scipy.ndimage import label
        s.h = h
        s.lo = np.array(lo, float)
        s.n = np.ceil((np.array(hi, float) - s.lo) / h).astype(int)
        I = np.stack(np.meshgrid(*[np.arange(k) for k in s.n], indexing='ij'), -1).reshape(-1, 3)
        c = s.lo + (I + 0.5) * h
        ds = ev(skin, c)
        o = (np.stack(np.meshgrid(*[np.arange(sub)] * 3, indexing='ij'), -1).reshape(-1, 3) + 0.5) / sub
        cand = (ds < -depth * h) & (ev(keep, c) < h)
        I, ds = I[cand], ds[cand]
        fill = (ev(keep, (s.lo + (I[:, None] + o[None]) * h).reshape(-1, 3)) < 0).reshape(len(I), -1).mean(1)
        on = fill > 0.25
        G = np.zeros(s.n, np.float32)
        G[tuple(I[on].T)] = fill[on]
        dsG = np.full(s.n, 9.0, np.float32)
        dsG[tuple(I.T)] = ds
        fG = np.zeros(s.n, np.float32)
        fG[tuple(I.T)] = np.maximum(fill, 0.26)
        edge = lambda: any(np.take(G, i, a).any() for a in range(3) for i in (0, -1))
        def usable():
            if not G.any():
                raise ValueError('too few cells hold material: check the signs (negative inside), the bounds and h')
            if edge():
                raise ValueError('the shape touches the bounds: leave at least one free cell around it (lo, hi)')
        for t_ in range(30):
            usable()
            V = G > 0
            add = np.zeros_like(V)
            for a, b in ((0, 1), (1, 2), (0, 2)):
                for t in (1, -1):
                    A1, B1 = np.roll(V, 1, a), np.roll(V, t, b)
                    diag = V & np.roll(np.roll(V, 1, a), t, b) & ~A1 & ~B1
                    q = np.argwhere(diag)
                    if len(q):
                        qa, qb = q.copy(), q.copy()
                        qa[:, a] = (qa[:, a] - 1) % s.n[a]
                        qb[:, b] = (qb[:, b] - t) % s.n[b]
                        pick = np.where((dsG[tuple(qa.T)] <= dsG[tuple(qb.T)])[:, None], qa, qb)
                        add[tuple(pick.T)] = True
            nb = sum((np.roll(V, d, a).astype(int) for a in range(3) for d in (1, -1)))
            spike = V & (nb <= 1)
            pit = ~V & (nb >= 5)
            add |= pit
            if not add.any() and (not spike.any()):
                break
            G[add] = np.maximum(fG[add], 0.3)
            G[spike] = 0
        usable()
        L, m = label(G > 0)
        G[L != np.bincount(L[L > 0]).argmax()] = 0
        s.V = V = G > 0
        s.I = np.argwhere(V)
        s.map = -np.ones(s.n, int)
        s.map[V] = np.arange(len(s.I))
        nn = s.n + 1
        gid = np.ravel_multi_index((s.I[:, None] + CORN[None]).reshape(-1, 3).T, nn)
        ids, inv = np.unique(gid, return_inverse=True)
        H = inv.reshape(-1, 8)
        X = s.lo + np.stack(np.unravel_index(ids, nn), 1) * h
        f = []
        for ((a, d), k) in FACE.items():
            q = s.I.copy()
            q[:, a] += d
            ok = ((q >= 0) & (q < s.n)).all(1)
            out = ~np.where(ok, V[tuple(np.clip(q, 0, s.n - 1).T)], False)
            cc = s.lo + (q + 0.5) * h
            sk = ev(skin, cc) >= -depth * h
            k2 = ev(keep, cc) < 0.55 * h
            f.append(H[out & (sk & k2 | (ev(keep, cc) < -0.1 * h))][:, k])
        Q0 = np.concatenate(f)
        s.nv = len(X)
        sn, inv = np.unique(Q0, return_inverse=True)
        Q = inv.reshape(Q0.shape)
        P = project(skin, X[sn].astype(np.float32), 25).astype(float)
        E = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)])
        E = np.concatenate([E, E[:, ::-1]])
        deg = np.bincount(E[:, 0], minlength=len(P))
        ue, uc = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0, return_counts=True)
        s.rim = np.unique(ue[uc == 1])
        free = np.ones(len(P), bool)
        rimw = wall is not None
        HE = np.concatenate([H[:, [i, i ^ 1 << a]] for i in range(8) for a in range(3)])
        hd = np.bincount(HE[:, 0], minlength=len(X))
        lev = np.full(len(X), 9)
        lev[sn] = 0
        for r in range(3):
            np.minimum.at(lev, HE[:, 0], lev[HE[:, 1]] + 1)
        fixed = np.zeros(len(X), bool)
        for ((a, d), k) in FACE.items():
            q = s.I.copy()
            q[:, a] += d
            ok = ((q >= 0) & (q < s.n)).all(1)
            out = ~np.where(ok, V[tuple(np.clip(q, 0, s.n - 1).T)], False)
            fixed[H[out][:, k]] = True
        fixed[sn] = False
        X0 = X.copy()
        rl = np.zeros(len(P), bool)
        rl[s.rim] = True
        for t in range(it):
            A = np.zeros_like(P)
            np.add.at(A, E[:, 0], P[E[:, 1]])
            L_ = A / deg[:, None] - P
            g = grad(skin, P.astype(np.float32))
            P2 = P + 0.5 * (L_ - (L_ * g).sum(1, keepdims=True) * g)
            P2[rl] = P[rl]
            P = project(skin, P2.astype(np.float32), 2).astype(float)
            A = np.zeros_like(X)
            np.add.at(A, HE[:, 0], X[HE[:, 1]])
            D_ = hd.astype(float).copy()
            A[sn] += 2.0 * (P - 0.9 * h * g)
            D_[sn] += 2.0
            mv = (lev <= 2) & ~fixed
            w = np.where(lev == 0, 0.5, np.where(lev == 1, 0.35, 0.2))[:, None]
            X = np.where(mv[:, None], X + w * (A / D_[:, None] - X), X)
        if wall is not None:
            for _ in range(12):
                P[rl] = project(wall, P[rl].astype(np.float32), 1)
                P[rl] = project(skin, P[rl].astype(np.float32), 1)
        s.X = np.concatenate([X, P]).astype(np.float32)
        cap = np.concatenate([Q0[:, [0, 1, 3, 2]], Q[:, [0, 1, 3, 2]] + s.nv], 1)
        s.cells = np.concatenate([H, cap]).astype(np.int32)
        sj = scaled_jac(s.X, s.cells)
        s.sj = sj
        if np.median(sj[len(H):]) < 0:
            s.cells[len(H):] = s.cells[len(H):][:, [1, 0, 3, 2, 5, 4, 7, 6]]
            s.sj = scaled_jac(s.X, s.cells)
        s.untangle(skin)
        good = s.sj[len(H):] >= 0.12
        s.dropped = int((~good).sum())
        cap, Q = s.cells[len(H):][good], Q[good]
        us, inv = np.unique(Q, return_inverse=True)
        Q = inv.reshape(Q.shape)
        re = np.zeros(len(P), int)
        re[us] = np.arange(len(us))
        cap = np.where(cap >= s.nv, re[np.maximum(cap - s.nv, 0)] + s.nv, cap)
        P = s.X[s.nv:][us].astype(float)
        s.X = np.concatenate([s.X[:s.nv], P]).astype(np.float32)
        s.cells = np.concatenate([H, cap]).astype(np.int32)
        s.sj = scaled_jac(s.X, s.cells)
        ue, uc = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0, return_counts=True)
        s.rim = np.unique(ue[uc == 1])
        s.fill = np.concatenate([G[V], np.ones(len(cap))]).astype(np.float32)
        cf = s.X[s.cells[len(H):]]
        ss = (np.stack(np.meshgrid(*[np.arange(3)] * 3, indexing='ij'), -1).reshape(-1, 3) + 0.5) / 3
        N8 = np.stack([np.prod(np.where(CORN[n], ss, 1 - ss), 1) for n in range(8)], 1)
        s.fill[len(H):] = np.maximum((ev(keep, np.einsum('gn,cna->cga', N8, cf).reshape(-1, 3)) < 0).reshape(len(cap), -1).mean(1), 0.1)
        s.P, s.Q = (P.astype(np.float32), Q)
        s.sid = np.arange(len(P)) + s.nv
        s.cell_of = np.zeros(len(P), int)
        s.cor = np.zeros(len(P), int)
        for j in range(4):
            s.cell_of[Q[:, j]] = np.arange(len(Q)) + len(H)
        for j in range(8):
            m = s.cells[s.cell_of, j] == s.sid
            s.cor[m] = j

    def untangle(s, skin, goal=0.22, tries=400):
        """Nudge the corners of collapsed cells until every cell around them improves."""
        rng = np.random.default_rng(1)
        inc = {}
        for r in range(6):
            bad = np.where(s.sj < goal)[0]
            if not len(bad):
                return
            for n in np.unique(s.cells[bad]):
                if n not in inc:
                    inc[n] = np.where((s.cells == n).any(1))[0]
                e = s.cells[inc[n]]
                best = scaled_jac(s.X.astype(float), e).min()
                if best >= goal:
                    continue
                x0 = s.X[n].copy()
                C = x0 + rng.normal(size=(tries, 3)) * s.h * rng.choice([0.05, 0.15, 0.35], (tries, 1))
                if n >= s.nv:
                    C = project(skin, C.astype(np.float32), 3)
                Y = np.repeat(s.X[e][None], tries, 0).astype(float)
                m = np.broadcast_to((e == n)[None, :, :], Y.shape[:3])
                Y[m] = np.repeat(C, (e == n).sum(), 0)
                f = Y.reshape(-1, 3)
                v = scaled_jac(f, np.arange(len(f)).reshape(-1, 8)).reshape(tries, -1).min(1)
                k = v.argmax()
                if v[k] > best:
                    s.X[n] = C[k]
            s.sj = scaled_jac(s.X, s.cells)

    def surf(s):
        w = np.zeros((len(s.P), 8), np.float32)
        w[np.arange(len(s.P)), s.cor] = 1
        return (s.cell_of.astype(np.int32), w)

    def embed(s, P, tol=0.35):
        from scipy.spatial import cKDTree
        C = s.X[s.cells].mean(1)
        d, c = cKDTree(C).query(P, k=12)
        best = -np.ones(len(P), int)
        bw = np.zeros((len(P), 8))
        be = np.full(len(P), 1000000000.0)
        for k in range(12):
            q = s.X[s.cells[c[:, k]]].astype(float)
            r = np.full((len(P), 3), 0.5)
            for _ in range(8):
                N1 = [1 - r, r]
                w = np.stack([N1[b[0]][:, 0] * N1[b[1]][:, 1] * N1[b[2]][:, 2] for b in CORN], 1)
                e = P - np.einsum('ni,nij->nj', w, q)
                J = np.stack([np.einsum('ni,nij->nj', np.stack([(2 * b[a] - 1) * np.prod([N1[b[o]][:, o] for o in range(3) if o != a], 0) for b in CORN], 1), q) for a in range(3)], 2)
                r = np.clip(r + np.linalg.solve(J + 1e-12 * np.eye(3), e[..., None])[..., 0], -1, 2)
            N1 = [1 - r, r]
            w = np.stack([N1[b[0]][:, 0] * N1[b[1]][:, 1] * N1[b[2]][:, 2] for b in CORN], 1)
            ex = np.abs(r - 0.5).max(1) - 0.5 + 50 * np.linalg.norm(P - np.einsum('ni,nij->nj', w, q), axis=1)
            t = ex < be - 1e-06
            best[t], bw[t], be[t] = (c[t, k], w[t], ex[t])
        best[be > tol] = -1
        return (best.astype(np.int32), bw.astype(np.float32), be)


class Body:
    """Arrays for the solver; call soft() to get a SoftBody."""


    def soft(s):
        from yawaraka.body import SoftBody
        b = SoftBody(**s.kw)
        for k, v in s.extra.items():
            setattr(b, k, v)
        return b


def disp(g, P, Q, mask=None):
    """Attach any finer display mesh to the hexahedra of g. Vertices with cell < 0 follow the base."""
    c, w, e = g.embed(P)
    m = ev(mask, P) > -0.2 * g.h if mask else np.zeros(len(P), bool)
    c = np.where(m, -1, c)
    return dict(P=np.asarray(P, np.float32), Q=np.asarray(Q, np.int32), cell=c.astype(np.int32), w=w)


def join(g, skin, wall, W, sticky=None, part=None, fiber=None, seam=None):
    """Pack a hexahedral mesh into the arrays of yawaraka.body.SoftBody.

    wall: distance field of the rigid side; W: its quad mesh, whose vertices become anchors.
    part: integer label per surface vertex; vertices with different labels can collide.
    fiber: fibre direction per cell.  seam: field whose zero set is pinned.
    """
    h = g.h
    ax, an, aa, asl = ([np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0)], [np.zeros(0)])
    if wall:
        w_, wq = W
        F = tris(w_, wq)
        A = area_of(w_, F)
        ok = ev(skin, w_) < -0.1 * h
        ok &= ev(seam, w_) < 0 if seam else True
        ax.append(w_[ok])
        an.append(grad(wall, w_)[ok])
        aa.append(A[ok])
        asl.append(np.ones(ok.sum()))
    X = g.P[g.rim]
    X = X[ev(seam, X) > -2.5 * h if seam else ev(wall, X) < 1.5 * h if wall else np.zeros(len(X), bool)]
    ax.append(X)
    an.append(np.tile([0, 0, 1.0], (len(X), 1)))
    aa.append(np.full(len(X), 2 * h * h))
    asl.append(np.zeros(len(X)))
    if seam is not None:
        k = np.abs(ev(seam, g.X[:g.nv])) < 0.8 * h
        X = g.X[:g.nv][k]
        ax.append(X)
        an.append(np.tile([0, 0, 1.0], (len(X), 1)))
        aa.append(np.full(len(X), h * h))
        asl.append(np.zeros(len(X)))
    ax, an, aa, asl = [np.concatenate(v).astype(np.float32) for v in (ax, an, aa, asl)]
    ac, aw, ad = g.embed(ax)
    ok = ac >= 0
    sc, sw = g.surf()
    C = g.X[g.cells].mean(1)
    B = Body()
    B.grid = g
    B.sdf = skin
    B.wall = wall
    B.kw = dict(h=h, node_x=g.X, cell_nodes=g.cells, cell_fill=g.fill, cell_mat=np.zeros(len(C), np.int32), surf_x=g.P, surf_tri=tris(g.P, g.Q), surf_cell=sc, surf_w=sw, surf_part=(part(g.P) if part else np.zeros(len(g.P))).astype(np.int32), anchor_x=ax[ok], anchor_n=an[ok], anchor_area=aa[ok], anchor_cell=ac[ok], anchor_w=aw[ok], fiber_dir=fiber(C).astype(np.float32) if fiber else None)
    B.extra = dict(anchor_slip=asl[ok])
    B.lost = int((~ok).sum())
    B.show = {}
    c, w = g.surf()
    B.full = dict(P=g.P, Q=g.Q, cell=c, w=w)
    B.show = dict(wire=B.full)
    B.volume = float((ev(lambda p: -wall(p), C) < 0 if wall else np.ones(len(C), bool)).sum()) * h ** 3
    return B


def dome(h=0.006):
    """A round soft bulge on a rigid cylinder (radius 165 mm)."""
    R = 0.165
    wall = lambda p: np.sqrt(p[:, 0] ** 2 + (p[:, 2] + R) ** 2 + 1e-12) - R
    out = lambda p: ellipsoid(p, [0, 0, 0.021], [0.06, 0.06, 0.059])
    g = Hexes(out, lambda p: -wall(p) - 0.7 * h, [-0.08, -0.08, -0.05], [0.08, 0.08, 0.1], h)
    return join(g, out, wall, nets(lambda p: np.maximum(wall(p), np.abs(p[:, 1]) - 0.075), [-0.09, -0.09, -0.06], [0.09, 0.09, 0.02], h, 4))


def sheet(a, b, h):
    """Flat quad grid of half size a x b in the plane z = 0."""
    x = np.arange(-a + h / 2, a, h)
    y = np.arange(-b + h / 2, b, h)
    X = np.stack(np.meshgrid(x, y, indexing='ij'), -1)
    P = np.concatenate([X, np.zeros((*X.shape[:2], 1))], -1).reshape(-1, 3).astype(np.float32)
    i = np.arange(len(P)).reshape(X.shape[:2])
    return (P, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4))


def plate(h=0.008, layer=0.016):
    """A soft bulge on a flat plate; the front is +z."""
    skin = lambda p: smin(p[:, 2] - layer, ellipsoid(p, [0, 0, 0.034], [0.072, 0.072, 0.078]), 0.05)
    mask = lambda p: length(p[:, :2]) - 0.125
    wall = lambda p: p[:, 2]
    lo, hi = ([-0.15, -0.15, -0.012], [0.15, 0.15, 0.13])
    g = Hexes(skin, lambda p: np.maximum(-p[:, 2] - 0.3 * h, mask(p)), lo, hi, h)
    B = join(g, skin, wall, sheet(0.13, 0.13, h), seam=mask)
    return B


def ball(d=0.2, h=None):
    """A free soft ball of diameter d."""
    h = h or d / 20
    r = d / 2
    skin = lambda p: length(p) - r
    e = r * 1.15
    g = Hexes(skin, lambda p: p[:, 0] * 0 - 1, [-e] * 3, [e] * 3, h)
    return join(g, skin, None, None)
