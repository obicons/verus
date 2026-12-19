"""Recovery regions computed from the SysML (the generic synthesis; the exact checkers of each
recovery method accept or refuse what it proposes).

Everything a region is built from is read from the model's SysML through clarity.facts and
clarity.rate_forms: the region's coordinates (the shield state, with the previous input when the SysML
limits the slew), the steady states (clarity.steady_state), the plant's linearized hold, the input
range and slew limit, the safety bounds, the start states and the target range. Margins, tolerances
and roundings are read from sysml-models/uniform/Rounding-margins.json.

Each ellipsoid {z : z'Wz <= 1}, z = (x - x*, p - u*), around a steady state (x*, u*) with the backup
u = u* + Kz comes from an LMI problem (CVXPY, Clarabel; the decay rate and the rooms are its
parameters, so one compiled problem serves every solve at a centre):
    invariance with decay rate rho   [rho^2 P, (MP + NY)'; MP + NY, P] >= 0
    input range (and slew)           [d^2, Y (- e_p'P); ..., P] >= 0
    each SysML-bounded state i       [d_i^2, e_i'P; P e_i, P] >= 0 (start and sample times of the hold)
    every required point r           [l_r, r'; r, P] >= 0, l_r below 1 by the bound on the region
                                     file's rounding (Problem.point_level)
with W = P^-1 and K = Y W; M, N the hold's linearized map (the exact flow for affine rates, the
checkers' first-order Taylor map x + h f for nonlinear ones). The objective is the largest volume
(log det P), or with a shape reference the largest a with a*conv(reference) inside (T. Hu and
Z. Lin, Control Systems with Actuator Saturation, 2001: the least g = 1/a^2 with r'P^-1 r <= g).

Affine rates (one ellipsoid, synthesize): the centre is the steady state at the middle of the SysML
target range; the required points are the SysML starts carried over the startup hold and the target
steady states; the shape reference (Problem.reference) is the SysML teacher's closed-loop states
inside the SysML safety bounds and the SysML task box. The decay rate is chosen for the reference's
coverage by a coarse grid and golden-section search; a rate whose full LMI region cannot beat the
best accepted one is skipped (branch and bound). Each candidate is checked by the method's exact
checker at the Taylor pieces where the per-piece second-order term falls below the search
tolerance; refused candidates are scaled down by bisection (to the grid's resolution), not below
the scale that keeps the required points, or re-solved with smaller rooms.

Nonlinear rates (a union along the steady-state curve, synthesize_union): the first centre at the
lower end of the SysML range (the target range and the starts); each next centre where the curve
leaves the last ellipsoid, up and down to the ends of the admissible curve (input within the SysML
range, state within the SysML bounds); then adaptive refinement (_refine): a midpoint ellipsoid
between two neighbouring centres is kept while it adds more than the search tolerance of the
union's volume. Each ellipsoid is the largest-volume LMI region, its decay
rate by a coarse grid (largest LMI region first) and golden-section search, and its size the largest
scale the exact checker accepts: one exact check at the scale that would equal the best so far ends a
rate that cannot beat it, otherwise bisection. During the search the checker's box cover stops at
boxes as small as the candidate's margin at its boundary (the linear map's decrease there); the
region file is accepted again without that limit (clarity.taylor_lookup.recovery_region --check).
"""
import itertools
import math

import numpy as np
from fastq import Q

from clarity.design import margins
from clarity.facts import facts
from clarity.rate_forms import rates
from clarity.steady_state import SteadyStates


def _mid(v):
    return float((Q(v[0])+Q(v[1]))/2)


class Problem:
    """The data of one model's recovery region, from its SysML."""
    def __init__(self, model):
        self.model = model
        f = self.f = facts(model)
        R = self.R = rates(model)
        self.m = margins(model)
        self.idx = [R.keys.index(k) for k in f['shield_state']]      # region coordinates
        self.h = Q(f['hold'])
        self.ulo, self.uhi = (Q(v) for v in f['input_range'])
        self.bounds = {R.keys.index(k): (Q(b['low']) if b['low'] is not None else None,
                                         Q(b['high']) if b['high'] is not None else None)
                       for k, b in f['bounds'].items() if k in R.keys}
        self.steady = SteadyStates(model)

    # -- the target values of the tracked state, in the state's own units ---------------------
    def targets(self):
        """The ends of the SysML target range as values of the tracked state (through the scale of
        the reading the completion condition compares with the target)."""
        f = self.f
        scale = next((Q(r['scale']) for r in f['readings'] if r['state'] == f['tracked']), Q(1))
        return [Q(v)*scale for v in f['target_range']]

    def centre(self):
        lo, hi = self.targets()
        return self.steady.at((lo+hi)/2)

    # -- the points every region must contain ---------------------------------------------------
    def starts(self):
        """The states at the first decision: the SysML start vertices, carried over the startup
        hold (the initial input held) when the readings arrive one hold late; the SysML initial
        state when the SysML gives no start groups. Affine rates: exact series maps and their
        tail bounds (clarity.continuous_hold), each point widened to its corners."""
        f, R = self.f, self.R
        groups = f['start_groups'] or [[[v, v] for v in (f['initial'][k] for k in R.keys)]]
        vertices = {tuple(Q(c) for c in v) for g in groups for v in itertools.product(*g)}
        if not f['properties']['reading_delay']:
            return sorted(vertices)
        if not R.affine():
            raise ValueError(f'{self.model}: startup hold of nonlinear rates not carried here')
        from clarity.continuous_hold import held_input_matrices
        A = tuple(tuple(R.exact(v) for v in row) for row in R.A)
        Phi, Psi, tPhi, tPsi = held_input_matrices(A, self.h)
        u0 = Q(f['initial'][f['executed_input']])
        w = [R.exact(R.B[i])*u0+R.exact(R.base[i]) for i in range(R.n)]
        out = []
        for x0 in vertices:
            y = [sum(Phi[i][j]*x0[j] for j in range(R.n))+sum(Psi[i][j]*w[j] for j in range(R.n)) for i in range(R.n)]
            e = tPhi*sum(abs(v) for v in x0)+tPsi*sum(abs(v) for v in w)
            out += [tuple(y[i]+s[i]*e for i in range(R.n)) for s in itertools.product((-1, 1), repeat=R.n)]
        return out

    def required(self, c):
        """Every point the region around the steady state c must contain, in region coordinates."""
        pts = list(self.starts())+[tuple(p['state'][i][0] for i in range(self.R.n)) for p in
                                   (self.steady.at(v) for v in self.targets())]
        out = {tuple(float(Q(p[i])-Q(_mid(c['state'][i]))) for i in self.idx) for p in pts}   # equal binary64 points once
        return [np.array(p) for p in sorted(out)]

    def reference(self, c):
        """The shape reference (T. Hu and Z. Lin, Control Systems with Actuator Saturation, 2001,
        ch. 8; simulated closed-loop states as the region to enlarge toward, U. Topcu, P. Seiler and
        A. Packard, Automatica 44 (2008)): the states at each decision of the SysML teacher's closed
        loop (clarity.initialization.sysml_teacher) in the SysML simulation, from every SysML start
        vertex to each end of the SysML target range, until the SysML completion condition or the
        SysML deadline; in region coordinates about the centre c, reduced to the vertices of their
        convex hull."""
        from clarity.initialization.sysml_teacher import Teacher
        from clarity.numpy_backend.sysml_sim import SysMLSim
        f, R = self.f, self.R
        teacher = Teacher(self.model); sim = SysMLSim(self.model)
        order = [sim.source.state_keys.index(k) for k in R.keys]
        steps = math.ceil(Q(f['deadline'])/self.h)
        groups = f['start_groups'] or [[[f['initial'][k]]*2 for k in R.keys]]
        vertices = sorted({tuple(Q(v) for v in p) for g in groups for p in itertools.product(*g)})
        centre = np.array([_mid(c['state'][i]) for i in self.idx])
        pts = []
        try:
            for x0, target in itertools.product(vertices, (Q(v) for v in f['target_range'])):
                sim.reset({**{k.split('system::', 1)[-1]: float(v) for k, v in zip(R.keys, x0)},
                           teacher.target_name: float(target)})
                previous = None
                for _ in range(steps+1):
                    s = sim.state; x = [s[j] for j in order]
                    # the teacher runs without a shield here: a state outside the SysML safety bounds
                    # belongs to no recovery region, so it is no reference point
                    if all((lo is None or Q.from_float(x[i]) >= lo) and (hi is None or Q.from_float(x[i]) <= hi)
                           for i, (lo, hi) in self.bounds.items()):
                        pts.append(np.array([x[i] for i in self.idx])-centre)
                    if sim.completed:
                        break
                    previous = teacher.command(x, float(target), previous)
                    sim.step(previous)
        finally:
            sim.close()
        # and the SysML task box (Hu and Lin's reference polytope): the tracked state over the SysML
        # target range, each other region coordinate over its SysML bounds where both are given
        # (the centre's value where not)
        f_t = R.keys.index(f['tracked']); lo_t, hi_t = self.targets()
        sides = []
        for k, i in enumerate(self.idx):
            b = (lo_t, hi_t) if i == f_t else self.bounds.get(i, (None, None))
            sides.append([float(Q(v))-centre[k] for v in b] if None not in b else [0.])
        pts += [np.array(v) for v in itertools.product(*sides)]
        pts = np.unique(np.array(pts), axis=0)
        from scipy.spatial import ConvexHull
        return [pts[i] for i in ConvexHull(pts).vertices]

    def point_level(self, r):
        """The level a required point r must keep, z'Wz <= level, so that it stays inside the region
        after W is rounded to the region file's decimals (Rounding-margins.json): rounding each
        entry by at most 10^-d/2 changes r'Wr by at most 10^-d/2 (sum |r_i|)^2."""
        d = self.m.get('decimals')
        return 1. if d is None else 1.-0.5*10.**-int(d)*float(np.sum(np.abs(r)))**2

    # -- the linearized hold at the centre ------------------------------------------------------
    def hold_map(self, c, n=1):
        """The linearized plant at the centre (A, B) and its exact flow over k/n of the hold, input
        held, for k = 1..n: [(M_k, N_k)] (the last one the whole hold)."""
        from scipy.linalg import expm
        R = self.R
        J = R.jacobian([(b[0], b[1]) for b in c['state']])
        A = np.array([[_mid(J[i][j]) for j in self.idx] for i in self.idx])
        B = np.array([_mid(R.B[i]) for i in self.idx])
        k = len(self.idx); h = float(self.h)
        L = np.zeros((k+1, k+1)); L[:k, :k] = A*h/n; L[:k, k] = B*h/n
        E = expm(L); step = E[:k, :k], E[:k, k]
        maps, M, N = [], np.eye(k), np.zeros(k)
        for _ in range(n):
            M, N = step[0]@M, step[0]@N+step[1]
            maps.append((M, N))
        return A, B, maps

    def intersample(self, c, P, K, n):
        """Each region coordinate's largest excess between two sample times (n per hold) over the
        larger of its two sample values: (h/n)^2/8 sup |x''_i| over the ellipsoid's bounding box,
        the backup's input range (exact, from the rate forms)."""
        R = self.R
        ext = np.sqrt(np.maximum(np.diag(P), 0.))
        X = [(b[0], b[1]) for b in c['state']]
        for k, i in enumerate(self.idx):
            m = Q(_mid(c['state'][i])); e = Q.from_float(float(ext[k]))
            X[i] = (m-e, m+e)
        du = Q.from_float(float(np.sqrt(max(K@P@K, 0.))))
        u = Q(_mid(c['input']))
        acc = R.acceleration(X, (u-du, u+du))
        dt = self.h/n
        return [float(dt*dt/8*max(abs(acc[i][0]), abs(acc[i][1]))) for i in self.idx]

    def rooms(self, c):
        """The distances from the centre to each SysML bound of a region coordinate."""
        out = {}
        for k, i in enumerate(self.idx):
            if i in self.bounds:
                lo, hi = self.bounds[i]; m = Q(_mid(c['state'][i]))
                out[k] = float(min(v for v in ((m-lo) if lo is not None else None, (hi-m) if hi is not None else None) if v is not None))
        return out

    def extra(self, P, Y):
        """Further LMI constraints of the region's method (none here)."""
        return []

    def within(self, last):
        """The state map at the end of the hold, before the hold's update of any non-plant
        coordinate (here the hold map itself)."""
        return last

    # -- the LMI problem ------------------------------------------------------------------------
    def solve(self, c, rho, rooms, points, n):
        """Maximum log det P: invariance at decay rho over the hold, the backup input within the
        SysML range, each bounded coordinate within its room at the start and at every sample time
        k h/n of the hold (the backup held), every required point inside."""
        import cvxpy as cp
        ref = self.__dict__.get('ref') or []
        # one compiled problem per centre, samples per hold and point set: the decay rate and the
        # rooms are its parameters (CVXPY's parametrized programs: a new value needs no recompiling)
        key = (tuple(c['state_float']), c['input_float'], tuple(sorted(rooms)),
               tuple(tuple(r) for r in points), n, len(ref))
        cache = self.__dict__.setdefault('_lmi', {})
        if key in cache:
            prob, P, Y, rho2, room2 = cache[key]
            rho2.value = rho*rho
            for j, d in rooms.items():
                room2[j].value = np.array([[d*d]])
            return self._finish(prob, P, Y)
        cache.clear()
        A, B, maps = self.hold_map(c, n)
        k = maps[-1][0].shape[0]
        P = cp.Variable((k, k), PSD=True); Y = cp.Variable((1, k)); rho2 = cp.Parameter(nonneg=True, value=rho*rho)
        room2 = {j: cp.Parameter((1, 1), nonneg=True, value=np.array([[d*d]])) for j, d in rooms.items()}
        M, N = maps[-1]
        G = M@P+N.reshape(k, 1)@Y
        u = _mid(c['input'])
        du = min(u-float(self.ulo), float(self.uhi)-u)-float(self.m.get('input_margin', 0))
        cons = [cp.bmat([[rho2*P, G.T], [G, P]]) >> 0,
                cp.bmat([[np.array([[du*du]]), Y], [Y.T, P]]) >> 0]+self.extra(P, Y)
        for j in rooms:
            e = np.zeros((1, k)); e[0, j] = 1.
            for row in [e@P]+[e@(Mk@P+Nk.reshape(k, 1)@Y) for Mk, Nk in maps[:-1]+[self.within(maps[-1])]]:
                cons.append(cp.bmat([[room2[j], row], [row.T, P]]) >> 0)
        for r in points:
            cons.append(cp.bmat([[np.array([[self.point_level(r)]]), r.reshape(1, k)], [r.reshape(k, 1), P]]) >> 0)
        if ref:
            # Hu and Lin's shape-reference objective: the largest a with a*conv(ref) inside the
            # ellipsoid, as the least g = 1/a^2 with r'P^-1 r <= g for every reference vertex r
            g = cp.Variable(nonneg=True)
            for r in ref:
                cons.append(cp.bmat([[cp.reshape(g, (1, 1)), r.reshape(1, k)], [r.reshape(k, 1), P]]) >> 0)
            prob = cp.Problem(cp.Minimize(g), cons)
        else:
            prob = cp.Problem(cp.Maximize(cp.log_det(P)), cons)
        cache[key] = (prob, P, Y, rho2, room2)
        return self._finish(prob, P, Y)

    @staticmethod
    def _finish(prob, P, Y):
        import cvxpy as cp
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            return None
        if prob.status not in ('optimal', 'optimal_inaccurate') or P.value is None:   # the exact check decides
            return None
        Pv = (P.value+P.value.T)/2
        if not (np.all(np.isfinite(Pv)) and np.all(np.isfinite(Y.value))):
            return None                                   # an inaccurate solve: no candidate
        try:
            K = (Y.value@np.linalg.inv(Pv)).ravel()
        except np.linalg.LinAlgError:
            return None
        if not (np.all(np.isfinite(K)) and np.all(np.linalg.eigvalsh(Pv) > 0)):
            return None
        return Pv, K

    def candidate(self, c, rho, points, room=1.):
        """The region at decay rate rho, each bounded coordinate's room times `room` (the room the
        exact check's refusals leave, found by bisection in synthesize). Nonlinear rates: one solve with the full rooms; the scale search after it shrinks
        the region until the exact check passes (the old shrink levels). Affine rates: the rooms
        reduced by the intersample excess until they stop decreasing, with samples per hold
        n = 1, 2, 4, ... while that excess exceeds the bounds' binary64 resolution. None when
        infeasible."""
        base = {j: room*d for j, d in self.rooms(c).items()}
        if not self.R.affine():
            r = self.solve(c, rho, base, points, 1)
            return None if r is None else (*r, 1)
        n = 1
        while True:
            rooms = dict(base); excess = None
            while True:
                r = self.solve(c, rho, rooms, points, n)
                if r is None:
                    if excess is None:
                        return None
                    break
                P, K = r
                excess = self.intersample(c, P, K, n)
                new = {j: min(rooms[j], base[j]-excess[j]) for j in rooms}
                if all(new[j] >= rooms[j] for j in rooms):
                    return P, K, n
                if any(v <= 0 for v in new.values()):
                    break
                rooms = new
            if all(excess[j] < math.ulp(base[j]) for j in base):
                return None
            n *= 2


TOLERANCE = [None]   # the search tolerance (Rounding-margins.json), set by the entry points


def _scale_resolution(v):
    """The resolution of a scale search at the scale v: the square root of the search tolerance of v,
    the decay-rate grid's own resolution (Rounding-margins.json, search_tolerance)."""
    return math.sqrt(TOLERANCE[0])*v if TOLERANCE[0] else None


def _stop(width, start):
    """The searches stop at binary64 resolution, or when the interval is the tolerance's fraction of
    its starting width (Rounding-margins.json, search_tolerance)."""
    t = TOLERANCE[0]
    return t is not None and abs(width) <= t*abs(start)


def _bisect(lo, hi, good, resolution=None):
    """The last value v in [lo, hi] with good(v), good(lo) True and good(hi) False (to the search
    tolerance, or adjacent binary64 numbers; resolution: stop once the interval is at most that)."""
    import math
    start = hi-lo
    while math.nextafter(lo, hi) != hi and not _stop(hi-lo, start) and not (resolution and hi-lo <= resolution):
        mid = (lo+hi)/2
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if good(mid) else (lo, mid)
    return lo


def _dyadic(lo, hi, good):
    """The first v with good(v) along lo, then hi - (hi - lo)/2^k for k = 1, 2, ... (each step halves
    the distance left to hi), until the binary64 resolution; None when none is good. At most about
    52 evaluations."""
    import math
    if good(lo):
        return lo
    d = hi-lo; start = d
    while True:
        d /= 2
        v = hi-d
        if v == hi or d == 0 or _stop(d, start):
            return None
        if good(v):
            return v


def _maximize(score, run, lo, hi, step, grid):
    """The decay rate of largest score: the grid (run(batch) evaluates a batch), then golden-section
    search in the bracket of one grid step either side of the best grid point, to the search
    tolerance of that bracket."""
    run(grid)
    best = max(grid, key=score)
    a, b = max(lo, best-step), min(best+step, math.nextafter(hi, lo))
    g = (math.sqrt(5)-1)/2; start = b-a
    x1, x2 = b-g*(b-a), a+g*(b-a)
    while x1 < x2 and math.nextafter(a, b) < b and not _stop(b-a, start):
        run([x1, x2])
        if score(x1) >= score(x2):
            b, x2 = x2, x1; x1 = b-g*(b-a)
        else:
            a, x1 = x1, x2; x2 = a+g*(b-a)
    return max([best, x1, x2], key=score)


def synthesize(model, check):
    """The region of one ellipsoid: check(problem, centre, W, K, gamma, pieces) is the method's
    exact acceptance (None when accepted, else the reason). Returns (centre, W, K, gamma, pieces, rho)."""
    pb = Problem(model)
    TOLERANCE[0] = None   # the smallest feasible decay rate to binary64 resolution (the motor's feasible
                          # rates lie within 3e-5 of 1); the searches after it use the search tolerance
    c = pb.centre(); pts = pb.required(c)
    pb.ref = pb.reference(c)
    feasible = lambda rho: pb.candidate(c, rho, pts) is not None
    if not feasible(1.):
        raise ValueError(f'{model}: no invariant region contains the required points')
    rho_min = _bisect(1., 0., lambda r: feasible(r)) if not feasible(0.) else 0.
    frac = Q(pb.m['checked_fraction'])
    import math

    # The Taylor pieces of the exact check: doubled from one while the checker refuses for a bound
    # that shrinks with the pieces (its Taylor remainder, its whole-hold guard), up to the count at
    # which the per-piece second-order term (h |A| / pieces)^2 / 2 falls below the square of the
    # search tolerance (Rounding-margins.json): beyond it more pieces change the bounds negligibly.
    A_lin = pb.hold_map(c)[0]
    h_norm = float(pb.h)*float(np.max(np.sum(np.abs(A_lin), axis=1)))
    tol = float(Q(pb.m['search_tolerance']))
    most = 1
    while (h_norm/most)**2/2 >= tol*tol:
        most *= 2

    def check_at(W, K, gamma):
        """The exact check at `most` Taylor pieces (one check per candidate); (W, K, gamma,
        pieces) when accepted, else None."""
        return (W, K, gamma, most) if check(pb, c, W, K, gamma, most) is None else None

    def at(rho, room=1.):
        """The candidate at decay rate rho (rooms times `room`), its checked contraction (binary64,
        rounded down: the weaker claim) and the smallest scale that still contains every required point."""
        cand = pb.candidate(c, rho, pts, room)
        if cand is None:
            return None
        P, K, n = cand; W = np.linalg.inv(P)
        gamma = Q.from_float(math.nextafter(float(frac)*(1-rho*rho), 0.))
        s_req = max(math.sqrt(float(r@W@r)/pb.point_level(r)) for r in pts) if pts else 0.
        return W, K, gamma, s_req

    def passes(rho):
        """Some scale of the region at rho, containing every required point, is accepted: the
        smallest one (scaling down keeps invariance and only shrinks the input and state ranges)."""
        a = at(rho)
        if a is None:
            return False
        W, K, gamma, s_req = a
        if not s_req > 0 or not np.all(np.isfinite(W/(s_req*s_req))):
            return False
        return check_at(W/(s_req*s_req), K, gamma) is not None

    # the decay rate whose accepted region (the largest accepted scale) covers the most of the shape
    # reference (Problem.reference; Hu and Lin's largest a with a*conv(ref) inside): a
    # coarse grid of [rho_min, 1) (spacing the square root of the search tolerance), then
    # golden-section search around the best grid point; the scale by bisection to the tolerance
    TOLERANCE[0] = float(Q(pb.m['search_tolerance']))
    best = {}

    def accepted(rho, room, top=-math.inf):
        """The accepted region at rho with rooms times `room`: the region itself when the exact check
        accepts it, else its largest accepted scale still containing the required points; None. With
        top (the best score so far) the scale search starts at the scale that would equal it."""
        a = at(rho, room)
        if a is None:
            return None
        W, K, gamma, s_req = a
        ok = lambda v: np.all(np.isfinite(W/(v*v))) and check_at(W/(v*v), K, gamma) is not None
        floor = s_req
        if top > -math.inf:   # score(W/v^2) = score(W) + gain log v
            floor = max(floor, math.exp((top-score(W))/(1 if pb.ref else W.shape[0])))
        if ok(1.):
            v = 1.
        elif floor > 0 and floor < 1 and ok(floor):
            v = _bisect(floor, 1., ok, _scale_resolution(floor))
        else:
            return None
        Wv = W/(v*v)
        return score(Wv), (Wv, K, gamma, v)

    def score(Wv):
        # with a shape reference its coverage (log of the largest a with a*conv(ref) in the
        # region), else the log volume
        if pb.ref:
            return -0.5*math.log(max(float(r@Wv@r) for r in pb.ref))
        return -0.5*np.linalg.slogdet(Wv)[1]

    def volume(rho):
        # the larger of: the region with the full rooms (shrunk by scale if the check refuses), and
        # the region re-solved with the rooms the check accepts at full scale (bisection on the room)
        if rho not in best:
            # branch and bound: the full-room LMI region bounds every option at rho (a scale or tighter
            # rooms only lower the score); a rate whose bound is no better than the best is skipped
            top = max((v[0] for v in best.values()), default=-math.inf)
            a0 = at(rho)
            if a0 is None or score(a0[0]) <= top:
                best[rho] = (-math.inf, None)
                return best[rho][0]
            full = accepted(rho, 1., top)
            options = [full] if full is not None else []
            if full is None or full[1][3] < 1.:
                whole = lambda r: (lambda x: x is not None and x[1][3] == 1.)(accepted(rho, r))
                r0 = _dyadic(1., 0., whole)
                if r0 is not None:
                    r = _bisect(r0, min(1., 2*r0), whole) if r0 < 1. else r0
                    got = accepted(rho, r)
                    if got is not None:
                        options.append(got)
            best[rho] = max(options, key=lambda o: o[0]) if options else (-math.inf, None)
        return best[rho][0]
    m = max(2, math.ceil(1/math.sqrt(TOLERANCE[0])))
    step = (1.-rho_min)/m
    grid = [rho_min+i*step for i in range(m)]

    def run(batch):
        todo = [r for r in batch if r not in best]
        for r in todo:
            volume(r)
    top = _maximize(lambda r: best.get(r, (-math.inf,))[0], run, rho_min, 1., step, grid)
    if best[top][0] == -math.inf:
        raise ValueError(f'{model}: the exact check refuses the region at every decay rate in [{rho_min}, 1)')
    rho = max(best, key=lambda v: best[v][0])
    W, K, gamma, s = best[rho][1]
    W, K, gamma, pieces = check_at(W, K, gamma)
    return dict(centre=c, W=W, K=K, gamma=gamma, pieces=pieces, rho=rho, scale=s, required=pts, problem=pb)


class UnionProblem(Problem):
    """The data of one ellipsoid of a union along the steady-state curve: the same as Problem, with
    the previous input as a further coordinate when the SysML limits the input's slew (the backup
    input u = u* + K z, z = (x - x*, p - u*); at the end of the hold p becomes u)."""
    def __init__(self, model):
        super().__init__(model)
        self.slew = self.f['slew']
        self.slew_limit = float(Q(self.slew['limit'])) if self.slew else None

    def at(self, s, guess=None):
        return self.steady.at(s, guess)

    def hold_map(self, c, n=1):
        A, B, maps = super().hold_map(c, n)
        if not self.R.affine():
            # the nonlinear checkers prove the first-order Taylor prediction x + d f(x, u) over the
            # hold: the LMI uses that map (I + d A, d B at the centre), d = k h / n
            k = len(self.idx); h = float(self.h)
            maps = [(np.eye(k)+(i+1)*h/n*A, (i+1)*h/n*B) for i in range(n)]
        if not self.slew:
            return A, B, maps
        k = len(self.idx); out = []
        for i, (Mk, Nk) in enumerate(maps):
            Ma = np.zeros((k+1, k+1)); Ma[:k, :k] = Mk
            Na = np.zeros(k+1); Na[:k] = Nk
            if i == len(maps)-1:
                Na[k] = 1.                       # the previous input becomes the held input
            else:
                Ma[k, k] = 1.                    # within the hold the previous input is unchanged
            out.append((Ma, Na))
        return A, B, out

    def within(self, last):
        if not self.slew:
            return last
        Ma, Na = last; Ma = Ma.copy(); Na = Na.copy(); k = len(self.idx)
        Ma[k, k] = 1.; Na[k] = 0.
        return Ma, Na

    def extra(self, P, Y):
        if not self.slew:
            return []
        import cvxpy as cp
        k = len(self.idx)
        e = np.zeros((1, k+1)); e[0, k] = 1.
        row = Y-e@P                              # u - p = (K - e_p) z
        return [cp.bmat([[np.array([[self.slew_limit**2]]), row], [row.T, P]]) >> 0]

    def tangent(self, c):
        """The steady-state curve's direction at c in region coordinates, per unit of the tracked
        state: f(x, u) = 0 differentiated with the tracked state as parameter (implicit-function
        theorem, the Jacobian at c from the rate forms)."""
        R, t = self.R, self.R.keys.index(self.f['tracked'])
        J = R.jacobian([(b[0], b[1]) for b in c['state']])
        unk = [j for j in range(R.n) if j != t]
        M = np.array([[_mid(J[i][j]) for j in unk]+[_mid(R.B[i])] for i in range(R.n)])
        dy = np.linalg.solve(M, -np.array([_mid(J[i][t]) for i in range(R.n)]))
        dx = np.zeros(R.n); dx[t] = 1.
        for k, j in enumerate(unk):
            dx[j] = dy[k]
        v = [dx[i] for i in self.idx]
        if self.slew:
            v.append(dy[-1])
        return np.array(v)

    def range(self):
        """The tracked state's values the union must cover: the SysML target range and the tracked
        state at the SysML starts (the initial state when there are no start groups)."""
        f, R = self.f, self.R
        t = R.keys.index(f['tracked'])
        groups = f['start_groups'] or [[[v, v] for v in (f['initial'][k] for k in R.keys)]]
        vals = [Q(v) for g in groups for v in g[t]]+self.targets()
        return min(vals), max(vals)

    def admissible(self, s, guess=None):
        """The steady state at the tracked value s exists (proven) with its input in the SysML input
        range and its state within the SysML bounds."""
        try:
            p = self.at(Q.from_float(s), guess)
        except (ValueError, ZeroDivisionError, ArithmeticError, np.linalg.LinAlgError):
            return False
        if not (self.ulo <= p['input'][0] and p['input'][1] <= self.uhi):
            return False
        return all((lo is None or p['state'][i][0] >= lo) and (hi is None or p['state'][i][1] <= hi)
                   for i, (lo, hi) in self.bounds.items())

    def admissible_range(self, lo, hi):
        """The admissible stretch of the steady-state curve around [lo, hi]: bisection outward to the
        tracked state's SysML bounds (the ends stay admissible)."""
        t = self.R.keys.index(self.f['tracked'])
        blo, bhi = self.bounds.get(t, (None, None))
        low = float(blo) if blo is not None else None
        high = float(bhi) if bhi is not None else None
        end_lo = lo if low is None else (low if self.admissible(low) else _bisect(lo, low, self.admissible))
        end_hi = hi if high is None else (high if self.admissible(high) else _bisect(hi, high, self.admissible))
        return end_lo, end_hi

    def point(self, c, x, p=None):
        """A full state (and previous input) in this ellipsoid's region coordinates."""
        z = [float(Q(x[i])-Q(_mid(c['state'][i]))) for i in self.idx]
        if self.slew:
            z.append(float(Q(p if p is not None else _mid(c['input']))-Q(_mid(c['input']))))
        return np.array(z)


def synthesize_one(pb, c, check, gamma_of, near=None):
    """One ellipsoid around the steady state c, as the fixed-centre synthesis did: for each decay rate
    the LMI's largest (log det) ellipsoid, scaled to the largest size the check accepts (dyadic steps
    down from the full ellipsoid, then bisection to the search tolerance); the decay rate maximizing
    the accepted volume (a coarse grid, then golden-section search). near: decay margins
    x = -log(1 - rho) of neighbouring ellipsoids, searched in place of the coarse grid (the golden
    section then starts one grid step either side of the best of them). Returns
    (W, K, gamma, rho, scale)."""
    feasible = lambda rho: pb.candidate(c, rho, []) is not None
    if not feasible(1.):
        raise ValueError(f'no invariant region at the steady state {c["state_float"]}')
    rho_min = 0. if feasible(0.) else _bisect(1., 0., feasible)
    cache = {}

    def accepted(W, K, floor=None):
        """The largest scale v of {z'Wz <= v^2} the check accepts: (v, W/v^2, gamma), or None.
        floor: the scale below which the ellipsoid cannot beat the best one so far; the check is tried
        there once, and a refusal ends the search (the check only weakens as the scale shrinks)."""
        done = {}

        def exact(v):
            # each scale checked once (the bisection's last accepted scale is asked for again)
            if v not in done:
                Wv = W/(v*v)
                if not np.all(np.isfinite(Wv)):
                    done[v] = None
                else:
                    g = gamma_of(c, Wv, K)
                    done[v] = (Wv, g) if g is not None and check(c, Wv, K, g) is None else None
            return done[v]
        ok = exact(1.)
        if ok is not None:
            return 1., *ok
        if floor is not None:
            if exact(floor) is None:
                return None
            v = _bisect(floor, 1., lambda x: exact(x) is not None, _scale_resolution(floor))
            return v, *exact(v)
        v = _dyadic(1., 0., lambda x: exact(x) is not None)
        if v is None:
            return None
        v = _bisect(v, 2*v, lambda x: exact(x) is not None, _scale_resolution(v))
        return v, *exact(v)

    lmi = {}

    def bound(rho):
        # the LMI ellipsoid's log volume: no scale of it the check accepts is larger
        if rho not in lmi:
            cand = pb.candidate(c, rho, [])
            lmi[rho] = (-math.inf, None) if cand is None else (0.5*np.linalg.slogdet(cand[0])[1], cand)
        return lmi[rho][0]

    def value(rho):
        # the log volume of the accepted ellipsoid at decay rate rho; a decay rate whose LMI
        # ellipsoid is no larger than the best accepted one is not checked (branch and bound)
        if rho not in cache:
            top = max((v[0] for v in cache.values()), default=-math.inf)
            if bound(rho) <= top:
                return -math.inf
            cand = lmi[rho][1]
            # the scale whose volume equals the best's (volume ~ scale^dimension)
            floor = None if top == -math.inf else math.exp((top-bound(rho))/cand[0].shape[0])
            got = None if cand is None else accepted(np.linalg.inv(cand[0]), cand[1], floor)
            if got is None:
                cache[rho] = (-math.inf, None)
            else:
                v, Wv, g = got
                cache[rho] = (-0.5*np.linalg.slogdet(Wv)[1], (Wv, cand[1], g, v))
        return cache[rho][0]
    # The decay rate is searched in its margin 1 - rho on a logarithmic scale, x = -log(1 - rho): the
    # ellipsoid's size grows like a power of 1/(1 - rho), so equal steps in x are equal relative
    # changes of the region (a grid even in rho puts every useful rate near 1 inside its last step
    # when rho_min is far from 1). x runs from the least feasible rate's margin to the search
    # tolerance's fraction of it; a coarse grid (spacing the square root of the search tolerance of
    # that range, so the solver's small bumps cannot trap the search), largest LMI ellipsoid first,
    # then the refinement (_maximize).
    tol = TOLERANCE[0] if TOLERANCE[0] else 2.**-52
    m = max(2, math.ceil(1/math.sqrt(tol)))
    x_lo = -math.log1p(-rho_min); x_hi = x_lo-math.log(tol)
    rate = lambda x: -math.expm1(-x)
    step = (x_hi-x_lo)/m
    start = [x for x in near if x_lo < x < x_hi] if near else []
    grid = sorted(start or (x_lo+(i+1)*step for i in range(m)), key=lambda x: bound(rate(x)), reverse=True)

    def run(batch):
        # branch and bound against the best accepted so far
        top = max((v[0] for v in cache.values()), default=-math.inf)
        todo = [rate(x) for x in batch if rate(x) not in cache and bound(rate(x)) > top]
        for r in todo:
            value(r)
    _maximize(lambda x: cache.get(rate(x), (-math.inf,))[0], run, x_lo, x_hi, step, grid)
    rho = max(cache, key=lambda v: cache[v][0])
    if cache[rho][1] is None:
        raise ValueError(f'the check refuses every decay rate at {c["state_float"]}')
    Wv, K, gamma, v = cache[rho][1]
    return Wv, K, gamma, rho, v


def synthesize_union(model, check, gamma_of, log=print):
    """A union of ellipsoids along the steady-state curve. It covers the SysML range (the target range
    and the starts) and extends over the whole admissible curve: the steady states whose input lies
    in the SysML input range and whose state lies within the SysML bounds (the ends found by
    bisection). The first centre is at the lower end of the SysML range; each next centre, going up
    then going down from the first, is the steady state where the curve leaves the last accepted
    ellipsoid. A direction ends at the admissible end, or when a new ellipsoid reaches along the curve
    less than the search tolerance of the admissible range (near an end where the backup input's
    room vanishes the ellipsoids shrink without limit). Then adaptive refinement (_refine). The
    union's checked contraction is the smallest of its ellipsoids' (the checkers take one for all).
    Returns [(centre, W, K)], gamma."""
    pb = UnionProblem(model)
    TOLERANCE[0] = float(Q(pb.m['search_tolerance']))
    lo, hi = (float(v) for v in pb.range())
    end_lo, end_hi = pb.admissible_range(lo, hi)
    log(f'{model}: SysML range {lo:.6g}..{hi:.6g}, admissible curve {end_lo:.6g}..{end_hi:.6g}')
    least = TOLERANCE[0]*(end_hi-end_lo)
    out, gammas, at, margin = [], [], [], {}   # at: each centre's place on the curve (the tracked value)

    def place(s, guess):
        c = pb.at(Q.from_float(s), guess)
        W, K, g, rho, v = synthesize_one(pb, c, check, gamma_of)
        out.append((c, W, K)); gammas.append(g); at.append(s); margin[s] = -math.log1p(-rho)
        log(f'{model} centre {s:.6g}: rho {rho} scale {v:.4g} gamma {float(g):.3e} half-widths '
            f'{np.sqrt(np.diag(np.linalg.inv(W))).round(4).tolist()}')
        def inside(t):
            p = pb.at(Q.from_float(t), c['unknowns'])
            z = pb.point(c, [Q.from_float(x) for x in p['state_float']], Q.from_float(p['input_float']))
            return float(z@W@z) <= 1.
        return c, inside
    first, inside0 = place(lo, None)
    for end, sign in ((end_hi, 1.), (end_lo, -1.)):
        s, c, inside = lo, first, inside0
        while not inside(end):
            t = _bisect(s, end, inside)
            if abs(t-s) < least:
                log(f'{model}: the union stops at {t:.6g} going toward {end:.6g} (reach below the search tolerance)')
                break
            s = t; c, inside = place(s, c['unknowns'])
    _refine(pb, model, check, gamma_of, out, gammas, at, margin, least, log)
    return out, min(gammas)


_REFINE = {}   # the refinement's problem and check, set before its worker processes fork


def _refine_one(task):
    """One candidate ellipsoid at a midpoint s of the curve (a worker's task), its decay rate searched
    from its two neighbours' (synthesize_one's near): (s, c, W, K, gamma, margin) or None when the
    check refuses every decay rate there."""
    s, guess, near = task
    R = _REFINE
    c = R['pb'].at(Q.from_float(s), guess)
    try:
        W, K, g, rho, v = synthesize_one(R['pb'], c, R['check'], R['gamma_of'], near)
    except ValueError:
        return None
    return s, c, W, K, g, -math.log1p(-rho)


def _refine(pb, model, check, gamma_of, out, gammas, at, margin, least, log):
    """Adaptive refinement of the union (as adaptive quadrature refines a mesh): between each two
    neighbouring centres a candidate ellipsoid at the midpoint of the curve is kept when it adds more
    than the search tolerance (Rounding-margins.json) of the union's volume, and the two halves are
    refined in turn; an interval ends when its candidate adds less, or when it is narrower than the
    walk's least reach. The walk's chain touches only along the curve, so off the curve (where the
    closed loop drives the state to change the steady state quickly) the union is thin between its
    centres; overlapping ellipsoids fill it. The added volume is a Monte Carlo estimate with a fixed
    seed (deterministic): 1/tolerance^2 uniform samples of the candidate, whose standard error is
    then below the tolerance. Candidates of one level are synthesized in parallel (clarity.workers)
    and kept in order along the curve."""
    import multiprocessing as mp
    from clarity.workers import count
    tol = TOLERANCE[0]; samples = int(math.ceil(1/(tol*tol)))
    rng = np.random.default_rng(0)
    # an ellipsoid's centre in common coordinates (the region coordinates' origin: UnionProblem.point)
    centre = lambda c: np.array([_mid(c['state'][i]) for i in pb.idx]+([_mid(c['input'])] if pb.slew else []))
    ells = [(centre(c), W) for c, W, K in out]
    vol = lambda W: math.pi**(len(W)/2)/math.gamma(len(W)/2+1)/math.sqrt(np.linalg.det(W))

    def uniform(x0, W, n):
        # n uniform points of the ellipsoid {x : (x - x0)'W(x - x0) <= 1}
        d = len(W); L = np.linalg.cholesky(np.linalg.inv(W))
        g = rng.standard_normal((n, d)); g /= np.linalg.norm(g, axis=1)[:, None]
        return x0+(g*rng.random(n)[:, None]**(1/d))@L.T

    def outside(pts, among):
        keep = np.ones(len(pts), bool)
        for x0, W in among:
            z = pts[keep]-x0
            keep[np.flatnonzero(keep)[np.einsum('ij,jk,ik->i', z, W, z) <= 1.]] = False
        return keep

    # the union's volume: each ellipsoid's part outside the ones before it
    union = sum(vol(W)*outside(uniform(x0, W, samples), ells[:i]).mean() for i, (x0, W) in enumerate(ells))
    order = sorted(range(len(at)), key=lambda i: at[i])
    guesses = {at[i]: out[i][0]['unknowns'] for i in order}
    intervals = [(at[order[k]], at[order[k+1]]) for k in range(len(order)-1)]
    _REFINE.update(pb=pb, check=check, gamma_of=gamma_of)
    level = 0
    with mp.get_context('fork').Pool(count()) as pool:
        while intervals:
            level += 1
            todo = [(a, b) for a, b in intervals if b-a >= 2*least]
            found = pool.map(_refine_one, [((a+b)/2, guesses[a], [margin[a], margin[b]]) for a, b in todo])
            intervals = []
            for (a, b), got in zip(todo, found):
                if got is None:
                    continue
                s, c, W, K, g, x = got
                x0 = centre(c)
                added = vol(W)*outside(uniform(x0, W, samples), ells).mean()
                if added <= tol*union:
                    continue
                out.append((c, W, K)); gammas.append(g); ells.append((x0, W)); at.append(s)
                guesses[s] = c['unknowns']; margin[s] = x; union += added
                intervals += [(a, s), (s, b)]
                log(f'{model} refinement level {level}: centre {s:.6g} adds {added/union:.3g} of the union, '
                    f'gamma {float(g):.3e} half-widths {np.sqrt(np.diag(np.linalg.inv(W))).round(4).tolist()}')
    log(f'{model}: {len(out)} ellipsoids after {level} refinement levels')


# -- each recovery method's exact check and region file (clarity.methods chooses the method) -------
def _decimals(pb, W, K):
    d = int(pb.m['decimals']); r = lambda v: Q(f'{float(v):.{d}f}')
    return tuple(tuple(r(v) for v in row) for row in W), tuple(r(v) for v in K)


def _region_centred(model):
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.taylor_recovery import certify, starts
    from clarity.uniform_model import model_path
    m = MotorModel(model_path(model))
    A = tuple(tuple(Q(v) for v in r) for r in m.Aq); B = tuple(Q(v) for v in m.Bq)

    def check(pb, c, W, K, gamma, pieces):
        W_, K_ = _decimals(pb, W, K)
        try:
            certify(W_, K_, gamma, pieces, A, B, Q(m.hq), Q(str(m.V)), Q(str(m.I)), starts(m)); return None
        except ValueError as e:
            return str(e)
    r = synthesize(model, check)
    W_, K_ = _decimals(r['problem'], r['W'], r['K'])
    return dict(gamma=str(r['gamma']), pieces=r['pieces'], W=[[str(v) for v in row] for row in W_], K=[str(v) for v in K_])


def _region_offset(model):
    import clarity.prepared_devices.buck_taylor_recovery as BR
    from clarity.prepared_devices.models import DeviceModel
    # the checker reads the centre duty from the region; give it the computed one (the steady state's input)
    U0 = Q(Problem(model).centre()['input'][0])
    BR._REGION = BR.Region(None, None, None, None, U0)
    src = BR.source_system(DeviceModel(model))
    BR._REGION = None

    def check(pb, c, W, K, gamma, pieces):
        W_, K_ = _decimals(pb, W, K)
        BR._REGION = BR.Region(W_, K_, gamma, pieces, Q(c['input'][0])); BR._plan.cache_clear()
        try:
            BR._certify.__wrapped__(*src); return None
        except ValueError as e:
            return str(e)
        finally:
            BR._REGION = None
    r = synthesize(model, check)
    W_, K_ = _decimals(r['problem'], r['W'], r['K'])
    return dict(gamma=str(r['gamma']), pieces=r['pieces'], centre_duty=str(r['centre']['input'][0]),
                W=[[str(v) for v in row] for row in W_], K=[str(v) for v in K_])


def _region_free_coordinate(model):
    import clarity.pendulum.recoverability as PR
    from clarity.pendulum.lipschitz_shield import hold_data, PendulumLipschitzShield
    from clarity.uniform_model import model_path
    eps = PendulumLipschitzShield.__init__.__kwdefaults__['epsilon']
    d = hold_data(model_path(model), eps)
    order = [facts(model)['shield_state'].index(k) for k in d['keys']]
    to_checker = lambda W, K: (W[np.ix_(order, order)], -K[order])   # the checker's order; its backup is u = -K z

    def check(pb, c, W, K, gamma, pieces):
        W_, K_ = _decimals(pb, *to_checker(W, K))
        try:
            PR.certify(W_, K_, gamma, pieces, d['A'], d['B'], d['h'], d['limit'], d['voltage'], d['epsilon'], d['P']); return None
        except ValueError as e:
            return str(e)
    r = synthesize(model, check)
    W_, K_ = _decimals(r['problem'], *to_checker(r['W'], r['K']))
    return dict(gamma=str(r['gamma']), pieces=r['pieces'], W=[[str(v) for v in row] for row in W_], K=[str(v) for v in K_])


def _union(model, ellipse, row_of, pd, dim, log, twin=None):
    """The union methods' common part: the exact check of one ellipsoid (global checks and the box
    cover) and the largest checked contraction proven for it (bisection on the exact slack). twin:
    the method's binary64 box cover (twin(e, resolution) -> accepted), searched with in place of the
    exact cover (a proposal, as the LMI solves are); the region file is then accepted by the exact
    checker (clarity.taylor_lookup.recovery_region --check, the table build's next step)."""
    pb = UnionProblem(model)

    def gamma_of(c, W, K):
        e = ellipse(row_of(pb, c, W, K), Q(0)); F, Wq = e.F, e.W
        FtWF = [[sum(F[a][i]*Wq[a][b]*F[b][j] for a in range(dim) for b in range(dim)) for j in range(dim)] for i in range(dim)]
        okg = lambda g: pd(tuple(tuple((1-Q.from_float(g))*Wq[i][j]-FtWF[i][j] for j in range(dim)) for i in range(dim)))
        Wf = np.array([[float(v) for v in r] for r in Wq]); Ff = np.array([[float(v) for v in r] for r in F])
        gf = 1-max(np.linalg.eigvals(np.linalg.solve(Wf, Ff.T@Wf@Ff)).real)
        if not gf > 0 or not okg(0.):
            return None
        return Q.from_float(gf if okg(gf) else _bisect(0., gf, okg))

    def exact(c, W, K, g):
        try:
            # the search's cover stops at boxes as small, relative to the ellipsoid, as its margin at the
            # boundary: the linear map's decrease there, 1 - sqrt(1 - g) in the W norm (a box's bound
            # exceeds the true value by about its width, so coarser boxes cannot show a smaller margin,
            # and finer ones only prolong a refusal). A cover found is a cover, so the exact check
            # without the limit (recovery_region --check) accepts every region found
            e = ellipse(row_of(pb, c, W, K), g); e.global_checks()
            e.cover(resolution=Q.from_float(1-math.sqrt(1-float(g)))); return None
        except ValueError as err:
            return str(err)

    def search(c, W, K, g):
        # the binary64 twin (the same global checks, exactly; the box cover in binary64)
        try:
            e = ellipse(row_of(pb, c, W, K), g); e.global_checks()
        except ValueError as err:
            return str(err)
        return None if twin(e, 1-math.sqrt(1-float(g))) else 'refused by the binary64 cover'
    if twin is None:
        ells, gamma = synthesize_union(model, exact, gamma_of, log)
    else:
        ells, gamma = synthesize_union(model, search, gamma_of, log)
    return dict(gamma=str(gamma), ellipses=[row_of(pb, c, W, K) for c, W, K in ells])


def _sig(x, n):
    return format(float(x), '.%dg' % n)


def _region_exp_inverse(model, log=print):
    import clarity.cstr.taylor_recovery as TR
    from clarity.cstr.model import ReactorModel
    from clarity.uniform_model import model_path
    src = TR.source_system(ReactorModel(model_path(model))); rate = TR.Rate(src['k0'], src['ea'])

    def row_of(pb, c, W, K):
        n, cd = pb.m['significant_digits'], pb.m['centre_digits']; x = c['state_float']
        return dict(C0=_sig(x[0], cd), T0=_sig(x[1], n), U0=_sig(c['input_float'], n),
                    W=[[_sig(W[i][j], n) for j in range(3)] for i in range(3)], K=[_sig(v, n) for v in K])
    from clarity.cstr.recovery_search import FloatCover
    return _union(model, lambda row, g: TR.Ellipse(src, rate, row, g), row_of, TR.positive_definite, 3, log,
                  twin=lambda e, resolution: FloatCover(e).cover(resolution))


def _region_concave(model, log=print):
    import clarity.prepared_devices.tanks_taylor_recovery as TR
    from clarity.prepared_devices.tanks_plant import TanksPlant
    from clarity.prepared_devices.models import DeviceModel
    P = TanksPlant(DeviceModel(model))

    def row_of(pb, c, W, K):
        n, cd = pb.m['significant_digits'], pb.m['centre_digits']; x = c['state_float']
        return dict(x0=[_sig(x[0], cd), _sig(x[1], cd)], U0=_sig(c['input_float'], n),
                    W=[[_sig(W[i][j], n) for j in range(2)] for i in range(2)], K=[_sig(v, n) for v in K])
    return _union(model, lambda row, g: TR.Ellipse(P, row, g), row_of, TR.pd2, 2, log)


REGION = {'centred': _region_centred, 'offset': _region_offset, 'free-coordinate': _region_free_coordinate,
          'exp-inverse': _region_exp_inverse, 'concave': _region_concave}


def region(model):
    """The model's recovery region, synthesized for its detected method (clarity.methods)."""
    from clarity.methods import recovery
    return REGION[recovery(model)](model)


def main():
    import argparse
    from pathlib import Path
    from clarity.taylor_lookup import recovery_region
    p = argparse.ArgumentParser(description='Synthesize a model\'s recovery region from its SysML.')
    p.add_argument('--model', required=True); p.add_argument('--output', type=Path)
    p.add_argument('--workers', type=int, help='worker processes of the union refinement (clarity.workers)')
    a = p.parse_args()
    if a.workers:
        import os
        os.environ['CLARITY_WORKERS'] = str(a.workers)
    out = recovery_region.write(a.model, region(a.model), a.output)
    print('written', out, flush=True)


if __name__ == '__main__':
    main()
