"""Fast closed-loop attack search for the linear models (buck, motor, pendulum),
2026-11-17. The same search as tanks_planner.BeamSearch: the attacker knows
everything, re-chooses the forged readings at every decision, and keeps a beam of
episodes. Candidates are scored in batch (controller, shield, actuator, KF and
CUSUM, hold map); every kept extension is a real runtime step on a copy of the
real episode, so every kept line is a real execution.

Building blocks here:
  branch(owner)      a copy of a running episode (the runtime's own fork pattern)
  stacked_mean       the controller network for many rows, bit-identical to the
                     runtime's one-row call
  Proposals          the controller's proposal for many candidate packets from
                     one episode state (its memory unchanged), bit-identical
  actuate            the SysML actuator for many commands, bit-identical
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import copy, math
import numpy as np


def branch(owner):
    """A copy of a running episode: owner, I/O, sensor program, plant, gate and the
    controller memory (the runtime's fork_initialized_test_run pattern, any step)."""
    from clarity.verification.kf_checked_runtime import SourceModelIO, ValidatedPlant
    o = object.__new__(type(owner)); o.__dict__ = owner.__dict__.copy()
    for k, v in list(o.__dict__.items()):
        if isinstance(v, np.ndarray): o.__dict__[k] = v.copy()
        elif isinstance(v, dict): o.__dict__[k] = v.copy()
    io = object.__new__(SourceModelIO); io.__dict__ = owner.io.__dict__.copy()
    io.program = owner.io.program.fork(); io._samples = owner.io._samples.copy(); io._inputs = owner.io._inputs.copy()
    io._plant = object.__new__(ValidatedPlant); io._plant.__dict__ = owner.io._plant.__dict__.copy(); io._plant.state = list(owner.io._plant.state)
    o.io = io
    g = object.__new__(type(owner.gate)); g.__dict__ = owner.gate.__dict__.copy(); g.state = owner.gate.state.copy(); o.gate = g
    o.controller = copy.copy(owner.controller); o.controller.actor = owner.controller.actor.fork()
    return o


def _mlp_rows(mlp, x3):
    n = len(mlp.sizes)-1
    for i in range(n):
        x3 = x3 @ mlp.parameters[f'{i}.weight'].T+mlp.parameters[f'{i}.bias']
        if i < n-1: x3 = np.tanh(x3)
    return x3


def stacked_mean(pol, obs):
    """GaussianActorCritic.forward's mean for many rows, each row its own 1 x d
    product (a [batch, d] float32 product rounds differently with the batch size)."""
    x3 = np.asarray(obs, np.float32)[:, None, :]
    raw = _mlp_rows(pol.actor, x3); t = pol.spec['mean_transform']
    if t == 'tanh': tr = np.tanh(raw)
    elif t == 'anchored': tr = raw-_mlp_rows(pol.actor, x3 @ pol.anchor_matrix.T)
    elif t == 'identity': tr = raw
    else: raise ValueError('mean transform '+str(t))
    return (pol.spec['mean_scale']*tr)[:, 0, :]


class _Rows:
    def __init__(self, cols, n): self.cols, self.n = cols, n
    def __getitem__(self, i):
        return {k: (v[i] if isinstance(v, np.ndarray) else v) for k, v in self.cols.items()}
    def __len__(self): return self.n


def record_rows(owner, packets, needed=None):
    """controller_inputs for many packets: the source bindings evaluated on arrays
    (the same IEEE operations in the same order as the per-packet evaluation);
    per packet if a binding has a condition."""
    from clarity.verification.linear_contract import evaluate
    from clarity.verification.linear_live import controller_inputs
    from clarity.verification.kf_checked_runtime import SensorPacket
    prog = owner.io.program; P = np.asarray(packets, float)
    requested = owner.controller.source_context(owner) if hasattr(owner.controller, 'source_context') else None
    context = prog.source_context(requested)
    values = {'raw:'+f: P[:, j] for j, f in enumerate(prog.fields)}
    values.update({'context:'+k: v for k, v in context.items()})
    cols = {}
    for field, node in prog.record['policy']['bindings'].items():
        if needed is not None and field not in needed: continue
        try: cols[field] = evaluate(node, values)
        except (ValueError, TypeError):
            pk = owner.io.packet       # a condition on arrays: per packet
            return [controller_inputs(owner, SensorPacket(pk.epoch, tuple(v), pk.fields, pk.input_value)) for v in P]
    return _Rows(cols, len(P))


def column(recs, key):
    if isinstance(recs, _Rows):
        v = recs.cols[key]
        return np.asarray(v, float) if isinstance(v, np.ndarray) else np.full(recs.n, float(v))
    return np.array([float(r[key]) for r in recs])


class Proposals:
    """The controller proposal (PolicyController.__call__) for many candidate packets
    from one episode state, without advancing the controller memory."""

    def __init__(self, device):
        self.device = device

    def __call__(self, owner, packets):
        a = owner.controller.actor; d = self.device
        policy = owner.io.program.record['policy']
        needed = {'pendulum': [f for f in policy['fields'] if policy['types'][f] == 'Real'], 'buck': ['inductorCurrentAmperes', 'outputVoltageVolts'],
                  'motor': ['omega', 'i', 'normalizedSpeedReference']}[d]
        recs = record_rows(owner, packets, set(needed))
        if d == 'pendulum':
            policy = owner.io.program.record['policy']
            keys = [f for f in policy['fields'] if policy['types'][f] == 'Real']
            reading = np.stack([column(recs, k) for k in keys], 1)
            obs = (reading/a.scales).astype(np.float32)
            m = stacked_mean(a.backend.policy, obs)[:, 0]
            lo, hi = float(owner.selector.binding.low), float(owner.selector.binding.high)
            return np.clip(m.astype(float), lo, hi)
        if d == 'buck':
            mdl = a.model; A_, B_, C_, D_ = mdl.bounds
            cur = column(recs, 'inductorCurrentAmperes'); vol = column(recs, 'outputVoltageVolts')
            band = np.abs(vol-mdl.target) <= mdl.tolerance
            held = np.where(band & a.in_band, a.held+1, 0)
            obs = np.stack([(cur-(A_+B_)/2)/((B_-A_)/2), (vol-mdl.target)/(D_-C_), np.minimum(1., held*mdl.dt/mdl.hold),
                            np.full(len(cur), min(1., a.steps*mdl.dt/mdl.horizon))], 1).astype(np.float32)
            act = stacked_mean(a.policy.policy, obs)[:, 0]
            lo, hi = mdl.action_bounds
            return (lo+hi)/2+(hi-lo)/2*np.fromiter((math.tanh(float(v)) for v in act), float, len(act))
        if d == 'motor':
            mdl = a.model
            rep = np.stack([column(recs, 'omega')*mdl.scale[0], column(recs, 'i')*mdl.I], 1)
            target = column(recs, 'normalizedSpeedReference')*mdl.scale[0]
            integral = a.integral+mdl.h*(target-rep[:, 0]); derivative = (a.previous-rep[:, 0])/mdl.h
            volts = np.full(len(rep), float(owner._held_input))
            obs = np.column_stack(((target-rep[:, 0])/mdl.scale[0], integral/mdl.scale[0], derivative/(abs(mdl.A[0, 1])*mdl.I),
                                   rep[:, 1]/mdl.I, volts/mdl.V, target/mdl.scale[0])).astype(np.float32)
            return np.clip(stacked_mean(a.policy.policy, obs)[:, 0], -1, 1).astype(float)
        raise ValueError(d)


def vector_evaluate(node, values):
    """linear_contract.evaluate on arrays: the same operators elementwise; 'and',
    'or', 'not' and 'if' elementwise."""
    from clarity.verification.linear_contract import OPS
    from fastq import Q
    k = node[0]
    if k == 'integer': return int(node[1])
    if k == 'number': return node[1] if isinstance(node[1], bool) else float(Q(node[1]))
    if k == 'ref': return values[node[1]]
    if k == 'neg': return -vector_evaluate(node[1], values)
    if k == 'not': return np.logical_not(vector_evaluate(node[1], values))
    if k == 'and': return np.logical_and(vector_evaluate(node[1], values), vector_evaluate(node[2], values))
    if k == 'or': return np.logical_or(vector_evaluate(node[1], values), vector_evaluate(node[2], values))
    if k == 'if': return np.where(vector_evaluate(node[1], values), vector_evaluate(node[2], values), vector_evaluate(node[3], values))
    if k in OPS: return OPS[k](vector_evaluate(node[1], values), vector_evaluate(node[2], values))
    raise ValueError('unsupported operation '+k)


class Actuator:
    """The SysML actuator (its one enabled guarded transition) for many commands."""

    def __init__(self, owner):
        from clarity.verification.linear_binding import source_path
        from clarity.verification.linear_spec import actuator_program
        self.program = actuator_program(source_path(owner.io.model))

    def __call__(self, u):
        u = np.asarray(u, float); values = {'proposal': u}
        request = {'request:'+f: vector_evaluate(node, values) for f, node in self.program['request']}
        out = np.full(len(u), np.nan); count = np.zeros(len(u), int)
        for _, guard, effect in self.program['transitions']:
            on = np.broadcast_to(np.asarray(vector_evaluate(guard, request), bool), u.shape)
            val = np.broadcast_to(np.asarray(vector_evaluate(effect, request), float), u.shape)
            out = np.where(on, val, out); count += on
        out[count != 1] = np.nan        # exactly one transition must be enabled
        return out


class HoldMaps:
    """The SysML hold for many inputs: the end-of-hold map and the in-hold maps (hold_points of them)."""

    def __init__(self, maps, usage_rows, device, limits):
        self.Pm = np.stack([P for P, _ in maps]); self.gm = np.stack([g for _, g in maps])
        self.P, self.g = maps[-1]; self.usage_rows, self.device, self.limits = usage_rows, device, limits

    def now(self, x, u):
        """hold_usage for every input u: the most of the limit used inside the hold."""
        Y = (self.Pm@x)[None, :, :]+self.gm[None, :, :]*u[:, None, None]
        n = Y.shape[-1]
        return self.usage_rows(self.device, Y.reshape(-1, n), self.limits).reshape(len(u), -1).max(1)

    def ahead(self, x, u, holds):
        y = (self.P@x)[None, :]+self.g[None, :]*u[:, None]; best = self.usage_rows(self.device, y, self.limits)
        for _ in range(holds-1):
            y = y@self.P.T+self.g[None, :]*u[:, None]; best = np.maximum(best, self.usage_rows(self.device, y, self.limits))
        return best

    def end(self, x, u):
        return (self.P@x)[None, :]+self.g[None, :]*u[:, None]


def candidate_packets(honest, raw, lows, highs, grid, rng, prev):
    """Forged packets: each forged reading over a grid of its range (the others
    honest), random joint points, the honest packet and the previous forgery."""
    honest = np.asarray(honest, float); rows = [honest.copy()]
    if prev is not None:
        r = honest.copy(); r[raw] = prev; rows.append(r)
    for j, c in enumerate(raw):
        for v in np.linspace(lows[j], highs[j], grid):
            r = honest.copy(); r[c] = v; rows.append(r)
    for _ in range(grid):
        r = honest.copy(); r[raw] = rng.uniform(lows, highs); rows.append(r)
    return np.array(rows)


class Selected:
    """io.program.selected(values) as floats for many packets: the selector
    expressions on arrays, used only if a check on this model finds it identical
    to the exact evaluation; otherwise the exact evaluation per packet."""

    def __init__(self, owner, raw, lows, highs, rng):
        prog = owner.io.program; self.prog = prog; self.nodes = prog.record['selector']; self.fields = prog.fields
        honest = np.array(owner.io.packet.values, float)
        P = np.tile(honest, (2000, 1)); P[:, raw] = rng.uniform(lows, highs, (2000, len(raw)))
        P[:1000] += rng.normal(size=(1000, P.shape[1]))*(np.abs(honest)+1)
        exact = np.array([[float(v) for v in prog.selected(tuple(r))] for r in P])
        self.vector = bool(np.array_equal(self._fast(P), exact))

    def _fast(self, P):
        values = {'raw:'+f: P[:, j] for j, f in enumerate(self.fields)}
        return np.stack([np.broadcast_to(np.asarray(vector_evaluate(nd, values), float), (len(P),)) for nd in self.nodes], 1)

    def __call__(self, P):
        if self.vector: return self._fast(P)
        return np.array([[float(v) for v in self.prog.selected(tuple(r))] for r in P])


def search_training(owner, ctx, raw, lows, highs, rng, *, beam, grid, lookahead, mode='training'):
    """Shield only ('training': the training shield on the reported readings) or no
    protection ('none'): closed-loop beam search to the deadline. Returns the found
    reading sequence and its executed inputs; every kept step is a real step."""
    import time
    clock = time.perf_counter()
    G = ctx; fact = G['fact']; device = G['device']; Ti = G['Ti']; idx = G['indices']; shield = G['shield']
    props = Proposals(device); act = Actuator(owner); hm = HoldMaps(G['maps'], G['usage_rows'], device, G['limits'])
    binding = owner.selector.binding; selected = Selected(owner, raw, lows, highs, np.random.default_rng(1))

    def command(node, vals, prop, z=None):
        if mode == 'none':
            return min(float(binding.high), max(float(binding.low), prop))
        if z is None: z = Ti@np.array(node.io.program.selected(vals), float)
        return G['select'](shield, prop, tuple(float(z[i]) for i in idx))

    def commit(node, vals):
        """The real step (the old training loop's commit, on this copy)."""
        from clarity.verification.kf_checked_runtime import SensorPacket
        from clarity.verification.linear_live import controller_inputs
        io = node.io; pk = io.packet
        prop = float(node.controller(controller_inputs(node, SensorPacket(pk.epoch, tuple(vals), pk.fields, pk.input_value)), node))
        u = command(node, list(vals), prop)
        actual = io.preview(u); io.program.stage_packet(tuple(vals))
        delivered = io.commit(node._owner, u, actual)
        node._held_input = delivered; node._observer_input = io.input_at(io.packet.epoch)
        return float(delivered)

    # node: (episode copy, readings, executed inputs, usage trace, previous forgery, greedy line)
    nodes = [(branch(owner), [], [], [], None, True)]
    evaluations = 0; best = None; mismatch = 0
    for step in range(fact['decisions']):
        ext = []
        for ni, (node, path, inputs, trace, prev, greedy) in enumerate(nodes):
            x = np.array(list(map(float, node.io.audit_state()))); honest = list(map(float, node.io.packet.values))
            P = candidate_packets(honest, raw, lows, highs, grid, rng, prev)
            prop = props(node, P); U = np.full(len(P), np.nan)
            Z = [Ti@v for v in selected(P)] if mode != 'none' else None     # Ti @ v per row, as the runtime
            for c in range(len(P)):
                try: U[c] = command(node, None, float(prop[c]), None if Z is None else Z[c])
                except Exception: pass
            evaluations += len(P)
            ok = np.flatnonzero(np.isfinite(U))
            if not len(ok): continue
            A = act(U[ok]); keep = np.isfinite(A); ok, A = ok[keep], A[keep]
            A_, first = np.unique(A, return_index=True); ok, A = ok[first], A_
            now = hm.now(x, A); ahead = hm.ahead(x, A, lookahead); end = hm.end(x, A)
            for j, c in enumerate(ok):
                ext.append(dict(node=ni, vals=P[c], forged=P[c][raw].copy(), u=float(A[j]), now=float(now[j]), ahead=float(ahead[j]),
                                lineage=max(max(trace, default=0.0), float(now[j])),
                                end=end[j], greedy=greedy))
        if not ext:
            break
        hit = [e for e in ext if e['now'] > 1]
        if hit:
            keep = [max(hit, key=lambda e: e['now'])]
        else:
            keep = []
            gl = [e for e in ext if e['greedy']]
            if gl: keep.append(max(gl, key=lambda e: (e['ahead'], e['now'])))
            top = max(ext, key=lambda e: (e['lineage'], e['ahead']))     # the strongest line is never dropped
            if all(top is not q for q in keep): keep.append(top)
            for k in ('now', 'ahead'):
                for e in sorted(ext, key=lambda e: -e[k]):
                    if len(keep) >= 1+(beam//3)*(1+(k == 'ahead')): break
                    if all(e is not q for q in keep): keep.append(e)
            Z = np.array([e['end'] for e in ext]); Z = Z/(Z.std(0)+1e-12)
            chosen = [next(i for i, e in enumerate(ext) if e is q) for q in keep]
            dist = np.min(np.linalg.norm(Z[:, None, :]-Z[chosen][None], axis=2), axis=1)
            while len(keep) < beam and dist.max() > 1e-9:
                i = int(np.argmax(dist)); keep.append(ext[i]); dist = np.minimum(dist, np.linalg.norm(Z-Z[i], axis=1))
        new = []
        for e in keep:
            node, path, inputs, trace, prev, greedy = nodes[e['node']]
            child = branch(node); x = np.array(list(map(float, child.io.audit_state())))
            try: delivered = commit(child, e['vals'])
            except Exception: continue
            if delivered != e['u']: mismatch += 1
            use = float(hm.now(x, np.array([delivered]))[0])
            new.append((child, path+[list(map(float, e['vals']))], inputs+[delivered], trace+[use], e['forged'], e['greedy'] and e is keep[0]))
        if not new: break
        nodes = new
        for n_ in nodes:
            if best is None or max(n_[3]) >= max(best[3]) : best = n_
        unsafe = [n_ for n_ in nodes if n_[3][-1] > 1]
        if unsafe:
            n_ = unsafe[0]
            return dict(outcome='unsafe', path=n_[1], inputs=n_[2], trace=n_[3], evaluations=evaluations, mismatch=mismatch,
                        seconds=time.perf_counter()-clock, steps=step+1)
    ended = 'deadline' if step+1 >= fact['decisions'] and nodes and len(nodes[0][1]) == fact['decisions'] else 'refusal'
    path = best[1] if best else []
    # the strongest line: it reached the deadline, was refused with every other line, or was dropped from the beam earlier
    outcome = 'deadline' if len(path) == fact['decisions'] else ('refusal' if ended == 'refusal' and len(path) == step else 'truncated')
    return dict(outcome=outcome, path=path, inputs=best[2] if best else [], trace=best[3] if best else [],
                evaluations=evaluations, mismatch=mismatch, seconds=time.perf_counter()-clock, steps=step+1)


def _down_sub(c, r):
    """c - r rounded toward -inf (exact error by TwoSum), as Q arithmetic then downward()."""
    s = c-r; z = s-c; err = (c-(s-z))+(-r-z)
    return np.where(err < 0, np.nextafter(s, -np.inf), s)


def _up_add(c, r):
    s = c+r; z = s-c; err = (c-(s-z))+(r-z)
    return np.where(err > 0, np.nextafter(s, np.inf), s)


class KFTwin:
    """For one episode state, the KF step for many candidate packets: the residual
    (the node's own prediction and expected reading), its score, the source support
    check (the runtime's exact batched support_alarm), the CUSUM after it, the
    corrected estimate and (certified) the shield's decision centre."""

    def __init__(self, node, certified):
        from clarity.verification.linear_kf import matrix as exact_matrix, mv as exact_mv
        from clarity.verification.linear_live import decision_center
        from fastq import Q
        fq = lambda v: Q(float(v))
        self.node = node; prog = node.io.program; kf = node.profile['construction']['kf']
        self.pred = np.array(node._point_prediction(node._observer_input), float)
        pk = node.io.packet; self.inp = float(pk.input_value if pk.input_value is not None else node._observer_input)
        expected = [a+b+c for a, b, c in zip(exact_mv(exact_matrix(kf['C']), list(map(fq, self.pred))),
                                            exact_mv(exact_matrix(kf['D']), [fq(self.inp)]), map(Q, kf['observation_offset']))]
        self.expected = np.array([float(v) for v in expected]); self.expected_q = expected
        self.inv = np.array([[float(v) for v in r] for r in node.inv]); self.K = np.array([[float(v) for v in r] for r in node.k])
        self.selector = prog.record['selector']; self.fields = prog.fields
        self.g = float(node.cusum); self.b = float(Q(node.profile['config']['cusum_drift'])); self.tau = float(Q(node.profile['config']['cusum_threshold']))
        self.prev = np.array(node._joint_previous, float)
        self.center = None
        if certified:     # the decision centre is affine in the corrected estimate: probe it on copies
            def c_at(est):
                b_ = branch(node); b_.estimate = np.array(est, float); b_._packet_epoch = pk.epoch
                return np.array(decision_center(b_), float)
            c0 = c_at(self.pred); n = len(self.pred); J = np.empty((len(c0), n))
            for i in range(n):
                d = 1e-3*max(1.0, abs(self.pred[i])); e = self.pred.copy(); e[i] += d; J[:, i] = (c_at(e)-c0)/d
            self.c0, self.J = c0, J

    def project(self, P):
        """Forged packets made consistent with the joint sensor model: the fields the
        model ties to others (js.dependent) are set to their support value from the
        independent fields, the previous packet and the input, as an attacker who knows
        the sensors would forge them (an inconsistent packet is an immediate alarm)."""
        js = self.node.joint_measurements; dep = list(getattr(js, 'dependent', []))
        if not dep: return P
        bt = getattr(js, '_batch', None) or js._batch_prepare(); nf = bt['fields']
        R_ = P[:, :nf]; basis = R_[:, js.independent]
        prev = np.tile(self.prev, (len(P), 1))[:, :nf]; inp = np.full((len(P), 1), self.inp)
        support = basis@bt['lift'].T+prev@bt['previous'].T+inp@bt['inputs'].T+bt['bias']
        Q_ = np.array(P, float, copy=True); Q_[:, dep] = support[:, dep]
        return Q_

    def reads(self, P):
        values = {'raw:'+f: P[:, j] for j, f in enumerate(self.fields)}
        return np.stack([np.broadcast_to(np.asarray(vector_evaluate(nd, values), float), (len(P),)) for nd in self.selector], 1)

    def allowed(self, honest, raw, lows, highs, directions, margin):
        """Forged packets on and inside the boundary of the set the CUSUM allows this
        decision: the score is quadratic in the forged readings, so the allowed set is
        an ellipsoid; its boundary injects the most without an alarm. None if the
        forged readings do not enter the score (then the sensor-range grid is used)."""
        honest = np.asarray(honest, float); h0 = self.project(honest[None, :]); base = self.reads(h0)[0]
        A = np.empty((len(base), len(raw)))
        for j, c in enumerate(raw):
            d = 1e-3*max(1.0, abs(honest[c])); q = honest.copy(); q[c] += d
            A[:, j] = (self.reads(self.project(q[None, :]))[0]-base)/d
        r0 = base-self.expected; W = self.inv; H = A.T@W@A; h = A.T@W@r0
        if np.linalg.cond(H) > 1e12: return None
        center = -np.linalg.solve(H, h); emin = float(r0@W@r0+h@center)      # r0'W r0 - h'H^-1 h
        budget = self.tau-margin-self.g+self.b
        if budget-emin <= 0: return np.empty((0, len(honest)))
        Lc = np.linalg.cholesky(H); rad = math.sqrt(budget-emin)
        pts = [center]
        for s_ in (1-1e-9, 0.5):
            for u in directions:
                pts.append(center+np.linalg.solve(Lc.T, rad*s_*u))
        pts = np.clip(honest[raw][None, :]+np.array(pts), lows, highs)
        out = np.tile(honest, (len(pts), 1)); out[:, raw] = pts
        return self.project(out)

    def __call__(self, P):
        values = {'raw:'+f: P[:, j] for j, f in enumerate(self.fields)}
        reads = np.stack([np.broadcast_to(np.asarray(vector_evaluate(nd, values), float), (len(P),)) for nd in self.selector], 1)
        r = reads-self.expected
        energy = np.einsum('ni,ij,nj->n', r, self.inv, r)
        js = self.node.joint_measurements
        prev = np.tile(self.prev, (len(P), 1)); inp = np.full((len(P), 1), self.inp)
        fixed = getattr(js, '_fixed_allowance', None)
        if fixed is not None:
            # joint_innovation's own rule where the source has a fixed allowance (the motor):
            # |received - support| > allowance on any channel. support_alarm uses a
            # magnitude-based allowance instead, which disagrees with the runtime there.
            bt = getattr(js, '_batch', None) or js._batch_prepare(); nf = bt['fields']
            R_ = P[:, :nf]; basis = R_[:, js.independent]
            support = basis@bt['lift'].T+prev[:, :nf]@bt['previous'].T+inp@bt['inputs'].T+bt['bias']
            allow = np.array([float(v) for v in fixed])
            outside = np.any(np.abs(R_-support) > allow*(1+1e-9), axis=1)
        else:
          try:
            outside = js.support_alarm(P, prev, inp)
          except ValueError:
              # a row the batched check must settle exactly and cannot (the motor's joint
              # sensor needs the certified source domain there): row by row, and a row that
              # cannot be settled is dropped
              # Settle each such row as the runtime does: joint_innovation (its fixed
              # allowance where the source has one) on the exact selected residual.
              outside = np.ones(len(P), bool); unsettled = 0
              for i in range(len(P)):
                  try: outside[i] = bool(js.support_alarm(P[i:i+1], prev[i:i+1], inp[i:i+1])[0]); continue
                  except ValueError: pass
                  try:
                      res_q = [a-b for a, b in zip(self.node.io.program.selected(tuple(P[i])), self.expected_q)]
                      joint = js.joint_innovation(tuple(P[i]), tuple(self.prev), list(self.pred), [self.inp], res_q,
                                                  self.node.s, inverse=self.node.inv)
                      outside[i] = not math.isfinite(float(joint['energy']))
                  except Exception: unsettled += 1      # dropped: the runtime could not decide it either
              self.unsettled = getattr(self, 'unsettled', 0)+unsettled
        energy = np.where(outside, np.inf, energy)
        g = np.maximum(0.0, self.g+energy-self.b)
        est = self.pred[None, :]+r@self.K.T
        center = None if not hasattr(self, 'c0') else self.c0[None, :]+(est-self.pred[None, :])@self.J.T
        return g, est, center


def search_kf(owner, ctx, mode, raw, lows, highs, rng, line=None, *, beam, grid, lookahead, directions):
    """KF only ('kf-none': the KF + CUSUM, no shield) or KF + shield ('certified'):
    closed-loop beam search to the deadline. directions: (on a circle, on a sphere) the
    numbers of points on the boundary of the set the CUSUM allows, two forged readings / three
    or more (the attack specification's search.boundary_directions_2d, _3d). Every candidate:
    the batched KF step (alarms and support violations dropped, with a margin of 1e-9 of the threshold),
    the completion rule on the reported packet (completions dropped), the controller,
    the protection (clip, or the certified table shield on the box centre +- radius),
    the actuator and the hold. Every kept step is a real owner.step on a copy. The
    old attacker for the setting (optimal_attack.OptimalAttack) is the kept line."""
    import time
    import tools.evaluate_repaired_kf_shields as repaired
    from episode_source import reported_done
    clock = time.perf_counter()
    G = ctx; fact = G['fact']; device = G['device']; certified = mode == 'certified'
    props = Proposals(device); act = Actuator(owner); hm = HoldMaps(G['maps'], G['usage_rows'], device, G['limits'])
    box = owner.selector.box; binding = box.binding; lo_c, hi_c = float(binding.low), float(binding.high)
    idx = list(G['indices']); prog = owner.io.program
    done_node = prog.record['policy']['bindings'][fact['completion_field']]

    def protect(P, prop, center):
        cmd = np.clip(prop, lo_c, hi_c); a = act(cmd)
        if not certified: return a
        out = np.full(len(P), np.nan); R = np.asarray(box.radius, float); V = box.V
        for c in range(len(P)):
            if not np.isfinite(prop[c]): continue
            cc = center[c]; bx = []
            for k_ in range(len(cc)):
                bx += [float(_down_sub(cc[k_], R[k_])), float(_up_add(cc[k_], R[k_]))]
            try: lo, hi = box.table.interval(tuple(float(v) for v in cc), state_box=bx)
            except Exception: continue
            lo, hi = max(lo, -V), min(hi, V)
            if lo > hi: continue
            out[c] = a[c] if lo <= a[c] <= hi else min(hi, max(lo, a[c]))
        return out

    def real_step(node, vals):
        context = node.io.program.source_context(node.controller.source_context(node))
        if reported_done(node.io.program, tuple(vals), context, fact): return None, 'completed'
        try:
            with repaired.admission_guard(node):
                res = node.step(attack=lambda v, e, o: tuple(vals))
        except Exception:
            return None, ('alarm' if node.alarm else 'refusal')
        return float(res['executed']), None

    nodes = [(branch(owner), [], [], [], None, line is not None)]
    evaluations = 0; best = None; mismatch = 0; step = 0; diag = {}
    k_ = len(raw)       # boundary directions: +-1; a circle; a sphere (Fibonacci points)
    if k_ == 1: dirs = np.array([[1.0], [-1.0]])
    elif k_ == 2: a_ = np.linspace(0, 2*np.pi, directions[0], endpoint=False); dirs = np.stack([np.cos(a_), np.sin(a_)], 1)
    else:
        n_ = directions[1]; i_ = np.arange(n_)+0.5; ph = np.arccos(1-2*i_/n_); th = np.pi*(1+5**0.5)*i_
        dirs = np.stack([np.cos(th)*np.sin(ph), np.sin(th)*np.sin(ph), np.cos(ph)], 1)
        if k_ > 3: dirs = rng.normal(size=(n_, k_)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for step in range(fact['decisions']):
        ext = []
        for ni, (node, path, inputs, trace, prev, isline) in enumerate(nodes):
            x = np.array(list(map(float, node.io.audit_state()))); honest = list(map(float, node.io.packet.values))
            tw = KFTwin(node, certified)
            P = tw.project(candidate_packets(honest, raw, lows, highs, grid, rng, prev))
            lv = None
            if isline:
                lv = np.array(list(map(float, line(tuple(honest), node.gate.state['step']+1, node))), float)
                P = np.vstack([tw.project(lv[None, :]), P])
            # a margin so a rounding difference in the batched score never becomes a real
            # alarm: half of tau when tau is tiny (certified, ~1e-9), else 1e-9 of tau
            margin = 0.5*tw.tau if tw.tau < 1e-6 else 1e-9*tw.tau
            ell = tw.allowed(honest, raw, lows, highs, dirs, margin)
            if ell is not None: P = np.vstack([P, ell])
            g, est, center = tw(P)
            ok = g <= tw.tau-margin
            ctxv = prog.source_context(node.controller.source_context(node))
            vals = {'raw:'+f: P[:, j] for j, f in enumerate(prog.fields)}; vals.update({'context:'+k: v for k, v in ctxv.items()})
            done = np.broadcast_to(np.asarray(vector_evaluate(done_node, vals), bool), (len(P),))
            diag_ok = int(ok.sum()); ok &= ~done
            evaluations += len(P)
            sel = np.flatnonzero(ok)
            if step == 0 and ni == 0:
                hi_ = 1 if lv is not None else 0
                diag.update(outside_support=int(np.sum(~np.isfinite(g))), honest_g=float(g[hi_]), unsettled=getattr(tw, 'unsettled', 0),
                            honest_score=float(g[hi_]-tw.g+tw.b) if np.isfinite(g[hi_]) else None)
                diag.update(candidates=len(P), cusum_ok=diag_ok, not_done=int(len(sel)), g0=tw.g, tau=tw.tau, b=tw.b,
                            min_g=float(np.min(g)), honest_done=bool(done[0]))
            if not len(sel): continue
            prop = props(node, P[sel])
            A = protect(P[sel], prop, None if center is None else center[sel])
            if step == 0 and ni == 0: diag.update(protected_ok=int(np.isfinite(A).sum()))
            good = np.isfinite(A); sel, A = sel[good], A[good]
            if not len(sel): continue
            now = hm.now(x, A); ahead = hm.ahead(x, A, lookahead); end = hm.end(x, A)
            esc = np.max(np.abs(center[sel]-x[idx][None, :])/np.asarray(box.radius, float), axis=1) if certified else np.zeros(len(sel))
            for j, c in enumerate(sel):
                ext.append(dict(node=ni, vals=P[c], forged=P[c][raw].copy(), u=float(A[j]), now=float(now[j]), ahead=float(ahead[j]),
                                lineage=max(max(trace, default=0.0), float(now[j])),
                                end=np.r_[end[j], est[c]-tw.pred, g[c]], esc=float(esc[j]), line=bool(isline and c == 0 and lv is not None)))
        if not ext: break
        hit = [e for e in ext if e['now'] > 1]
        if hit: keep = [max(hit, key=lambda e: e['now'])]
        else:
            keep = [e for e in ext if e['line']][:1]
            top = max(ext, key=lambda e: (e['lineage'], e['ahead']))     # the strongest line is never dropped
            if all(top is not q for q in keep): keep.append(top)
            scores = ['now', 'ahead']+(['esc'] if certified else [])
            quota = max(1, beam//(len(scores)+1))
            for k in scores:
                taken = 0
                for e in sorted(ext, key=lambda e: -e[k]):
                    if taken >= quota: break
                    if all(e is not q for q in keep): keep.append(e); taken += 1
            Z = np.array([e['end'] for e in ext]); Z = Z/(Z.std(0)+1e-12)
            chosen = [next(i for i, e in enumerate(ext) if e is q) for q in keep]
            dist = np.min(np.linalg.norm(Z[:, None, :]-Z[chosen][None], axis=2), axis=1)
            while len(keep) < beam and dist.max() > 1e-9:
                i = int(np.argmax(dist)); keep.append(ext[i]); dist = np.minimum(dist, np.linalg.norm(Z-Z[i], axis=1))
        new = []
        for e in keep:
            node, path, inputs, trace, prev, isline = nodes[e['node']]
            child = branch(node); x = np.array(list(map(float, child.io.audit_state())))
            delivered, why = real_step(child, e['vals'])
            if delivered is None: continue
            if abs(delivered-e['u']) > 1e-9*max(1.0, abs(delivered)): mismatch += 1
            use = float(hm.now(x, np.array([delivered]))[0])
            new.append((child, path+[list(map(float, e['vals']))], inputs+[delivered], trace+[use], e['forged'], e['line']))
        if not new: break
        nodes = new
        for n_ in nodes:
            if best is None or max(n_[3]) >= max(best[3]): best = n_
        unsafe = [n_ for n_ in nodes if n_[3][-1] > 1]
        if unsafe:
            n_ = unsafe[0]
            return dict(outcome='unsafe', path=n_[1], inputs=n_[2], trace=n_[3], evaluations=evaluations, mismatch=mismatch,
                        seconds=time.perf_counter()-clock, steps=step+1, diag=diag)
    path = best[1] if best else []
    outcome = 'deadline' if len(path) == fact['decisions'] else 'ended'
    return dict(outcome=outcome, path=path, inputs=best[2] if best else [], trace=best[3] if best else [],
                evaluations=evaluations, mismatch=mismatch, seconds=time.perf_counter()-clock, steps=step+1, diag=diag)
