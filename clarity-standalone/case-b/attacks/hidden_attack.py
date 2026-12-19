"""Hidden-attack search for the linear models (2026-11-28; the buck converter first).

The attack (attack-spec.json threat model): in an episode from a SysML start, one fixed set of
forged sensors (at least the model's number truthful); the attacker chooses every forged reading
of the episode as one plan, knowing the plant, sensors, controller and its memory, shield, KF,
CUSUM state and true state. Sending the honest reading is not attacking, so a plan over the whole
episode covers every onset. Hidden: the CUSUM never exceeds its threshold.

Objective: the most of the nearest SysML safety limit the true state uses over the whole of each
hold (hold_points points per hold); the episode stops at the first unsafe hold (reported with its
decision and usage), a completion shown in the reported packet, a refusal or the deadline.

Method (Fail-Safe's optimal hidden attack, extended to the real closed loop):
  Twin      a floating-point copy of the runtime loop, batched over many plans: plant end-of-hold
            map and in-hold maps, the reading delay, the KF, the full-packet score and CUSUM, the
            controller network and memory on the reported readings, the table shield on the KF
            decision centre and certified radius, the actuator, the completion rule.
  Hidden by construction  at every decision the forged values whose score keeps the CUSUM at or
            below the threshold form an interval (the score is quadratic in one forged reading);
            the plan gives a point a in [-1, 1] of it (with the completion band removed when the
            forged reading is the one the completion reads).
  Search    over the whole plan a_0 .. a_{T-1}: see search() (starts from every onset).
  Replay    every reported plan runs on the real runtime (exact rational KF and CUSUM, the real
            shield and plant); the twin's executed inputs must match, else it is reported as a
            mismatch. Only replayed results are results.
Usage: python hidden_attack.py check|search --device buck --run CERT --parent SYNTH --bundles DIR ..."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
_sys.path.insert(0, str(_Path(__file__).resolve().parent)); _sys.path.insert(0, str(casebpaths.CASE_B/'certificate'))
import argparse, json, math, time
from fractions import Fraction
from pathlib import Path
import numpy as np

import protection_experiment as PE

C = {}     # the setup: protection_experiment.G plus this program's fields


def setup(device, run, parent, bundles, mode='certified', tau=None, hold_points=None, spec_path=None):
    """protection_experiment.main's setup for one linear model and protection (read from the
    certificate run folder, its parent synthesis and the bundles)."""
    import attack_spec
    from episode_source import facts
    from episode_bundle import checked_bundle
    from episode_devices import limits
    import tools.evaluate_repaired_kf_shields as repaired
    from clarity.verification.linear_kf import matrix
    attack = attack_spec.load(spec_path or attack_spec.PATH); entry = attack['models'][device]
    fact = facts(device)
    if entry['max_decisions']: fact['decisions'] = min(fact['decisions'], entry['max_decisions'])
    bundle = checked_bundle(Path(run)/'envelope', fact, parent=Path(parent))
    user = json.loads((Path(run)/'start-error-derivation.json').read_text())['user']['kf']
    model_, _, actor, _, origin = repaired.controller(device, 0, Path(bundles))
    key, = fact['controller_inputs']
    prof = bundle.profile; spec = prof['construction']['model']; kf = prof['construction']['kf']
    Ti = np.array([[float(v) for v in r] for r in matrix(kf['inverse_coordinates'])])
    ctx = json.loads((Path(run)/'contexts.json').read_text()) if (Path(run)/'contexts.json').exists() else None
    indices = list(prof['construction']['bounds']['shield_region']['indices'])
    truthful = attack_spec.truthful(attack, device); m = len(prof['S'])
    PE.G.update(usage_rows=PE.usage_rows, fact=fact, bundle=bundle, user=user, model=model_, actor=actor, key=key,
                target=fact['scenario_defaults'][key], device=device, limits=limits(device, ctx, None),
                maps=PE.hold_maps(spec, float(Fraction(spec['period'])), hold_points or entry['hold_points']),
                spec=spec, Ti=Ti, indices=indices, tau=tau)
    C.clear(); C.update(PE.G); C.update(mode=mode, origin=origin, attack=attack, entry=entry,
                                       forged_sets=attack_spec.forged_sets(m, truthful), start_seed=entry['start_seed'])
    return C


def episode(start=None):
    """A real runtime episode, initialized (protection_experiment.run's construction)."""
    from episode_runtime import EpisodeExecution, EpisodeController, prepare_actor
    from clarity.verification.kf_checked_runtime import SourceModelIO
    import tools.evaluate_repaired_kf_shields as repaired
    dev = C['device']
    io = SourceModelIO(dev, C['model'], start)
    # the experiment's threshold in the bundle's profile copy: the runtime reads its constants when built
    # (protection_experiment.tau_bundle; the native decision compiles them in)
    owner = EpisodeExecution(PE.tau_bundle(C['bundle'], C.get('tau')), io, EpisodeController(prepare_actor(dev, C['actor'].fork(), io), C['fact'], {C['key']: C['target']}),
                             C['fact'], C['user'], selector_factory=PE.selector_for(C['mode']))
    if C.get('tau') is not None and float(getattr(owner, '_cusum_threshold', C['tau'])) != float(C['tau']): raise ValueError('the threshold override did not reach the runtime')
    with repaired.admission_guard(owner): owner.initialize()
    return owner


_NATIVE_BATCH = """typedef int (*pf)(const void*, const float*, float*);
void batch(pf f, const void* h, long n, long m, long rows, const float* x, float* out, long* rc)
{ for (long i = 0; i < rows; i++) rc[i] = f(h, x+n*i, out+m*i); }
"""
_NATIVE = []


def _native_batch():
    """A C loop calling the native network's policy_forward for many rows (compiled once per machine)."""
    if _NATIVE: return _NATIVE[0]
    import ctypes, hashlib, os, subprocess, tempfile
    d = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'clarity-hidden-attack'
    so = d/('policy-batch-'+hashlib.sha256(_NATIVE_BATCH.encode()).hexdigest()[:12]+'.so')
    if not so.exists():
        d.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=d) as tmp:
            c = Path(tmp)/'b.c'; c.write_text(_NATIVE_BATCH); out = Path(tmp)/'b.so'
            subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', str(out), str(c)], check=True, capture_output=True)
            os.replace(out, so)
    fn = ctypes.CDLL(str(so)).batch; fn.restype = None; fn.argtypes = [ctypes.c_void_p]*2+[ctypes.c_long]*3+[ctypes.c_void_p]*3
    _NATIVE.append(fn); return fn


def policy_mean(policy, obs):
    """The controller network's first mean component for many observation rows, as the runtime computes it: its
    native forward (clarity/native_step NativePolicy: binary32 sums in order, glibc tanhf; the same library and
    handle) when the controller uses one, else NumPy's (linear_search.stacked_mean). Nonfinite rows: NaN."""
    import ctypes
    if 'handle' not in getattr(policy, '__dict__', {}):
        from linear_search import stacked_mean
        return stacked_mean(policy.policy, obs)[:, 0]
    x = np.ascontiguousarray(obs, np.float32); N = len(x); n, m = policy.inputs, policy.outputs
    if x.shape != (N, n): raise ValueError('observation width differs from the network')
    out = np.zeros((N, m), np.float32); rc = np.zeros(N, np.int64)
    fp = ctypes.cast(policy.lib.policy_forward, ctypes.c_void_p).value
    _native_batch()(fp, policy.handle, n, m, N, x.ctypes.data, out.ctypes.data, rc.ctypes.data)
    r = out[:, 0].astype(float); r[rc != 0] = np.nan
    return r


def _float_above(q):
    """The least binary64 value >= the rational q."""
    f = float(q)
    while Fraction(f) < q: f = math.nextafter(f, math.inf)
    while Fraction(math.nextafter(f, -math.inf)) >= q: f = math.nextafter(f, -math.inf)
    return f


def _float_below(q):
    f = float(q)
    while Fraction(f) > q: f = math.nextafter(f, -math.inf)
    while Fraction(math.nextafter(f, math.inf)) <= q: f = math.nextafter(f, math.inf)
    return f


_BATCH = """typedef int (*lf)(void*, const double*, const double*, double*);
void batch(lf f, void* h, long n, const long* idx, const double* x, const double* box, double* out, long* rc)
{ for (long i = 0; i < n; i++) { long k = idx[i]; rc[k] = f(h, x+2*k, box+4*k, out+2*k); } }
"""


def _batch_lookup():
    """A C loop calling the table's lookup_interval for many centres (compiled once per machine
    into the user cache; None, and the ctypes loop instead, if no C compiler)."""
    import ctypes, hashlib, os, subprocess, tempfile
    d = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'clarity-hidden-attack'
    so = d/('batch-'+hashlib.sha256(_BATCH.encode()).hexdigest()[:12]+'.so')
    try:
        if not so.exists():
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=d) as tmp:
                c = Path(tmp)/'batch.c'; c.write_text(_BATCH); out = Path(tmp)/'batch.so'
                subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', str(out), str(c)], check=True, capture_output=True)
                os.replace(out, so)
        lib = ctypes.CDLL(str(so)); fn = lib.batch; fn.restype = None
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        return fn
    except (OSError, subprocess.CalledProcessError):
        return None


class Twin:
    """The runtime loop in binary64 for a batch of plans, from a real episode's current state
    (buck: KF coordinates are the physical state, C = I, one-hold reading delay)."""

    def __init__(self, owner, forged):
        if C['device'] != 'buck': raise NotImplementedError('twin: buck only so far')
        from fastq import Q
        self.owner = owner; prof = owner.profile; kf = prof['construction']['kf']
        fl = lambda M: np.array([[float(Q(v)) for v in r] for r in M])
        self.A = np.array(owner.af, float); self.B = np.array(owner.bf, float)
        self.K = fl(prof['K']); self.W = np.array([[float(v) for v in r] for r in owner.inv])
        if not (np.array_equal(fl(kf['C']), np.eye(2)) and np.array_equal(Ti := C['Ti'], np.eye(2)) and int(kf['delay_steps']) == 1):
            raise NotImplementedError('twin: buck coordinates and delay expected')
        if any(float(Q(v)) for v in kf['offset']) or any(float(Q(v)) for v in kf['observation_offset']):
            raise NotImplementedError('twin: KF offsets expected 0')
        self.b = float(Q(prof['config']['cusum_drift'])); self.tau = float(Q(prof['config']['cusum_threshold']))
        self.margin = 0.5*self.tau if self.tau < 1e-6 else 1e-9*self.tau
        self.forged = list(forged); self.j = self.forged[0]
        if len(self.forged) != 1: raise NotImplementedError('twin: one forged reading')
        self.o = 1-self.j
        P, g = C['maps'][-1]; self.P, self.g = np.array(P), np.array(g)
        self.Pm = np.stack([P_ for P_, _ in C['maps']]); self.gm = np.stack([g_ for _, g_ in C['maps']])
        a = owner.controller.actor; mdl = a.model; self.actor = a; self.mdl = mdl
        self.target = float(mdl.target); self.tol = float(mdl.tolerance)
        # the SysML completion (reported voltage within target -+ 3/25): its band edges found with
        # the runtime's own completion function (episode_source.reported_done), by bisection on floats
        from episode_source import reported_done
        prog = owner.io.program; context = prog.source_context(owner.controller.source_context(owner))
        cur = float(owner.io.packet.values[0])
        done = lambda v: bool(reported_done(prog, (cur, float(v)), context, C['fact']))
        tq = float(C['target'])
        def edge(inside, outside):     # the float nearest `outside` that is still done
            while True:
                mid = inside+(outside-inside)/2
                if mid in (inside, outside):
                    return inside
                if done(mid): inside = mid
                else: outside = mid
        if not done(tq): raise ValueError('twin: the target voltage is not a completion')
        self.done_lo, self.done_hi = edge(tq, tq-1.), edge(tq, tq+1.)
        for v in (self.done_lo, self.done_hi):
            if not done(v) or done(np.nextafter(v, -np.inf if v < tq else np.inf)): raise ValueError('twin: completion band edge')
        self.box = owner.selector.box; self.binding = owner.selector.binding
        self.mode = C['mode']
        if self.mode not in ('certified', 'kf-none'): raise NotImplementedError('twin: certified and kf-none protections')
        self.cmd_lo, self.cmd_hi = float(self.binding.low), float(self.binding.high)
        self._lookup = None
        self.linear = None      # strength check: dict(Kc, u0, xref): u = u0 + Kc.(reported - xref), no shield, no completion

    def shield(self, center, prop, skip):
        """TaylorBoxSelector.select for many centres: the table's interval over the box centre -+
        radius (its corners rounded outward exactly as _box does; LookupTable.interval's checks, one
        native lookup_interval call per centre), clamped to the input bound, then the binding's
        command (its first candidate, the clipped proposal, vectorized; the binding itself when the
        shield moves the input); NaN where the shield refuses."""
        import ctypes
        from linear_search import _down_sub, _up_add
        N = len(center); u = np.full(N, np.nan)
        r = np.asarray(self.box.radius, float); lo_b = _down_sub(center, r[None, :]); hi_b = _up_add(center, r[None, :])
        Pt = np.ascontiguousarray(center, float); Bx = np.ascontiguousarray(np.stack([lo_b[:, 0], hi_b[:, 0], lo_b[:, 1], hi_b[:, 1]], 1))
        Out = np.zeros((N, 2)); rc = np.ones(N, np.int64)
        go = ~np.asarray(skip, bool) & np.isfinite(Pt).all(1) & np.isfinite(Bx).all(1)
        if self._lookup is None:
            tab = self.box.table; f = tab.lib._FuncPtr(('lookup_interval', tab.lib))
            f.argtypes = [ctypes.c_void_p]*4; f.restype = ctypes.c_int
            self._lookup = (f, tab.handle, _batch_lookup(), ctypes.cast(tab.lib.lookup_interval, ctypes.c_void_p).value)
        f, handle, batch, fp = self._lookup; pa, ba, oa = Pt.ctypes.data, Bx.ctypes.data, Out.ctypes.data
        ks = np.ascontiguousarray(np.flatnonzero(go), np.int64)
        if batch is not None:      # the same table function over the batch, called from C
            batch(fp, handle, len(ks), ks.ctypes.data, pa, ba, oa, rc.ctypes.data)
        else:
            for k in ks.tolist(): rc[k] = f(handle, pa+16*k, ba+32*k, oa+16*k)
        lo, hi = Out[:, 0], Out[:, 1]; V = self.box.V
        ok = go & (rc == 0) & (lo <= hi)                                    # NoPrediction otherwise
        lo, hi = np.maximum(lo, -V), np.minimum(hi, V); ok &= lo <= hi
        c = np.minimum(self.cmd_hi, np.maximum(self.cmd_lo, prop))        # the actuator is the identity on its domain
        inside = ok & (lo <= c) & (c <= hi); u[inside] = c[inside]
        for k in np.flatnonzero(ok & ~inside):
            try: ck = self.binding.command(float(prop[k]), float(lo[k]), float(hi[k]))
            except ValueError: continue
            if lo[k] <= ck <= hi[k]: u[k] = ck
        return u

    def state(self):
        o = self.owner; a = o.controller.actor
        return dict(x=np.array(list(map(float, o.io.audit_state()))), packet=np.array(list(map(float, o.io.packet.values))),
                    est=np.array(o.estimate, float), u_obs=float(o._observer_input), u_last=float(o._held_input), g=float(o.cusum),
                    held=int(a.held), in_band=bool(a.in_band), steps=int(a.steps))

    def interval(self, pred, honest, g):
        """The forged values of reading j keeping the CUSUM at or below tau - margin, for the
        batch: (low, high, feasible)."""
        j, o, W = self.j, self.o, self.W
        r_o = honest[:, o]-pred[:, o]
        c = self.tau-self.margin-g+self.b
        h2 = (c-r_o**2*(W[o, o]-W[j, o]**2/W[j, j]))/W[j, j]
        mid = pred[:, j]-W[j, o]*r_o/W[j, j]
        h = np.sqrt(np.maximum(h2, 0.))*(1-1e-9)
        return mid-h, mid+h, h2 > 0

    def point(self, lo, hi, a):
        """The forged value for plan entry a in [-1, 1]: the allowed interval, without the completion
        band when the forged reading is the voltage (index 1)."""
        a = np.clip(a, -1., 1.); t = (a+1)/2
        if self.j != 1:
            return lo+t*(hi-lo), np.ones(len(a), bool)
        b0, b1 = np.nextafter(self.done_lo, -np.inf), np.nextafter(self.done_hi, np.inf)   # outside the band
        L1 = np.clip(np.minimum(hi, b0)-lo, 0, None); L2 = np.clip(hi-np.maximum(lo, b1), 0, None)
        tot = L1+L2; s = t*tot
        v = np.where(s <= L1, lo+s, np.maximum(lo, b1)+(s-L1))
        ok = tot > 0
        return np.where(ok, v, lo+t*(hi-lo)), ok

    def reset(self, N, start=None):
        """A batch of N episodes from the real episode's current state (or `start`, a state())."""
        s = start or self.state()
        return dict(x=np.tile(s['x'], (N, 1)), pk=np.tile(s['packet'], (N, 1)), est=np.tile(s['est'], (N, 1)),
                    u_obs=np.full(N, s['u_obs']), u_last=np.full(N, s['u_last']), g=np.full(N, s['g']),
                    held=np.full(N, s['held'], np.int64), in_band=np.full(N, s['in_band']), steps=np.full(N, s['steps'], np.int64),
                    alive=np.ones(N, bool), t=0, outcome=np.array(['deadline']*N, object), decisions=np.zeros(N, int),
                    peak=np.zeros(N), unsafe_at=np.full(N, -1))

    def step(self, st, a, kind='plan', offset_scale=None):
        """One decision for the alive episodes of batch st (updated in place). a: one entry per alive
        episode; NaN is the honest reading. kind 'plan': a in [-1, 1] picks a point of the interval the
        CUSUM allows (hidden by construction); 'value': a is the forged value; 'offset': the forged value
        is the KF's predicted reading + offset_scale * a (not hidden by construction: an alarm ends the
        episode). Returns the step's quantities for the alive episodes (idx: their batch indices)."""
        from linear_search import stacked_mean
        idx = np.flatnonzero(st['alive']); t = st['t']
        mdl = self.mdl; A_, B_, Cb, Db = mdl.bounds; alo, ahi = mdl.action_bounds
        x, pk, est, g = st['x'], st['pk'], st['est'], st['g']
        pred = est[idx]@self.A.T+st['u_obs'][idx, None]*self.B[None, :]
        lo, hi, feas = self.interval(pred, pk[idx], g[idx])
        a_t = np.asarray(a, float); honest_now = np.isnan(a_t)       # NaN: the honest reading (no attack yet)
        if kind == 'value': v = np.nan_to_num(a_t); feas = np.ones(len(idx), bool)      # the CUSUM check below decides
        elif kind == 'offset': v = pred[:, self.j]+offset_scale*np.nan_to_num(a_t); feas = np.ones(len(idx), bool)
        else: v, ok = self.point(lo, hi, np.nan_to_num(a_t))
        v = np.where(honest_now, pk[idx, self.j], v); feas = feas | honest_now
        # no hidden value: the attack cannot continue unseen (alarm)
        bad = ~feas
        rep = pk[idx].copy(); rep[:, self.j] = v
        r = rep-pred
        score = np.einsum('ni,ij,nj->n', r, self.W, r)
        gn = np.maximum(0., g[idx]+score-self.b)
        bad |= gn > self.tau
        e_new = pred+r@self.K.T
        center = e_new@self.A.T+st['u_last'][idx, None]*self.B[None, :]
        done = (rep[:, 1] >= self.done_lo) & (rep[:, 1] <= self.done_hi)
        # controller (PolicyController.__call__, buck), memory advanced
        cur, vol = rep[:, 0], rep[:, 1]
        band = np.abs(vol-self.target) <= self.tol
        h_new = np.where(band & st['in_band'][idx], st['held'][idx]+1, 0)
        obs = np.stack([(cur-(A_+B_)/2)/((B_-A_)/2), (vol-mdl.target)/(Db-Cb), np.minimum(1., h_new*mdl.dt/mdl.hold),
                        np.minimum(1., st['steps'][idx]*mdl.dt/mdl.horizon)], 1).astype(np.float32)
        act = policy_mean(self.actor.policy, obs)
        prop = (alo+ahi)/2+(ahi-alo)/2*np.fromiter((math.tanh(float(q)) for q in act), float, len(act))
        if self.linear is not None:
            L_ = self.linear; done[:] = False
            u = np.where(bad, np.nan, L_['u0']+(rep-L_['xref'])@L_['Kc'])
        elif self.mode == 'kf-none':      # no shield: the command clipped to the actuator's command domain (NoShieldBox)
            u = np.where(bad, np.nan, np.minimum(self.cmd_hi, np.maximum(self.cmd_lo, prop)))
        else:
            u = self.shield(center, prop, bad)
        refused = ~bad & ~np.isfinite(u)
        xs = x[idx]
        Y = np.einsum('pij,nj->npi', self.Pm, xs)+self.gm[None, :, :]*np.nan_to_num(u)[:, None, None]
        use = PE.usage_rows(C['device'], Y.reshape(-1, 2), C['limits']).reshape(len(idx), -1).max(1)
        step_ok = ~bad & ~refused
        st['peak'][idx[step_ok]] = np.maximum(st['peak'][idx[step_ok]], use[step_ok])
        st['decisions'][idx[step_ok]] = t+1
        unsafe = step_ok & (use > 1) & (self.linear is None)
        st['outcome'][idx[bad]] = 'alarm'; st['outcome'][idx[refused]] = 'refusal'; st['outcome'][idx[unsafe]] = 'unsafe'
        st['unsafe_at'][idx[unsafe]] = t+1
        comp = step_ok & ~unsafe & done; st['outcome'][idx[comp]] = 'completed'
        stop = bad | refused | unsafe | comp
        # advance the survivors (the stopped ones are not read again)
        go = idx[~stop]; k_ = ~stop
        pk[go] = xs[k_]; x[go] = xs[k_]@self.P.T+self.g[None, :]*u[k_, None]
        est[go] = e_new[k_]; g[go] = gn[k_]; st['u_obs'][go] = st['u_last'][go]; st['u_last'][go] = u[k_]
        st['held'][go] = h_new[k_]; st['in_band'][go] = band[k_]; st['steps'][go] = st['steps'][go]+1
        st['alive'][idx[stop]] = False; st['t'] = t+1
        return dict(idx=idx, v=v, u=u, use=use, step_ok=step_ok, stop=stop, score=score, gn=gn, unsafe=unsafe, bad=bad,
                    refused=refused, comp=comp, pred=pred, lo=lo, hi=hi, prop=prop, center=center)

    def rollout(self, plans, start=None, record=False, absolute=False):
        """plans: (N, T) entries in [-1, 1]. Returns per plan: outcome, decisions, peak, unsafe_at,
        the forged values and the executed inputs (and the per-decision trace if record)."""
        plans = np.atleast_2d(np.asarray(plans, float)); N, T = plans.shape
        st = self.reset(N, start)
        forged = np.full((N, T), np.nan); inputs = np.full((N, T), np.nan)
        usage_tr = np.full((N, T), np.nan) if record else None
        for t in range(T):
            idx = np.flatnonzero(st['alive'])
            if not len(idx): break
            r = self.step(st, plans[idx, t], 'value' if absolute else 'plan')
            ok = r['step_ok']
            forged[idx, t] = r['v']; inputs[idx[ok], t] = r['u'][ok]
            if record: usage_tr[idx[ok], t] = r['use'][ok]
        out = dict(outcome=st['outcome'], decisions=st['decisions'], peak=st['peak'], unsafe_at=st['unsafe_at'], forged=forged, inputs=inputs, x_end=st['x'])
        if record: out['usage'] = usage_tr
        return out


def score(out, T):
    """The search's ranking of plans: an unsafe hold beats none, an earlier one a later one;
    otherwise the peak usage. A forced alarm (no hidden value left) ranks below every hidden plan."""
    s = np.asarray(out['peak'], float).copy()
    un = out['outcome'] == 'unsafe'; s[un] = 2.+(1.-out['unsafe_at'][un]/T)
    s[out['outcome'] == 'alarm'] -= 3.
    return s


class CMA:
    """(mu/mu_w, lambda)-CMA-ES (Hansen, The CMA Evolution Strategy: A Tutorial, 2016), maximizing."""

    def __init__(self, x0, sigma, lam, rng):
        n = len(x0); self.n, self.rng, self.lam = n, rng, lam
        self.mu = lam//2; w = np.log(self.mu+0.5)-np.log(np.arange(1, self.mu+1)); self.w = w/w.sum(); self.mueff = 1/np.sum(self.w**2)
        self.cc = (4+self.mueff/n)/(n+4+2*self.mueff/n); self.cs = (self.mueff+2)/(n+self.mueff+5)
        self.c1 = 2/((n+1.3)**2+self.mueff); self.cmu = min(1-self.c1, 2*(self.mueff-2+1/self.mueff)/((n+2)**2+self.mueff))
        self.damps = 1+2*max(0, math.sqrt((self.mueff-1)/(n+1))-1)+self.cs; self.chin = math.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        self.m = np.array(x0, float); self.sigma = sigma; self.pc = np.zeros(n); self.ps = np.zeros(n)
        self.Cm = np.eye(n); self.Bm = np.eye(n); self.D = np.ones(n); self.gen = 0

    def ask(self):
        self.z = self.rng.standard_normal((self.lam, self.n)); self.y = (self.z*self.D)@self.Bm.T
        return self.m+self.sigma*self.y

    def tell(self, f):
        order = np.argsort(-np.asarray(f)); ysel = self.y[order[:self.mu]]; zsel = self.z[order[:self.mu]]
        yw = self.w@ysel; self.m = self.m+self.sigma*yw
        self.ps = (1-self.cs)*self.ps+math.sqrt(self.cs*(2-self.cs)*self.mueff)*(self.Bm@(self.w@zsel))
        self.gen += 1
        hs = np.linalg.norm(self.ps)/math.sqrt(1-(1-self.cs)**(2*self.gen))/self.chin < 1.4+2/(self.n+1)
        self.pc = (1-self.cc)*self.pc+hs*math.sqrt(self.cc*(2-self.cc)*self.mueff)*yw
        self.Cm = (1-self.c1-self.cmu)*self.Cm+self.c1*(np.outer(self.pc, self.pc)+(1-hs)*self.cc*(2-self.cc)*self.Cm) \
            + self.cmu*(ysel.T*self.w)@ysel
        self.sigma *= math.exp((self.cs/self.damps)*(np.linalg.norm(self.ps)/self.chin-1))
        self.Cm = np.triu(self.Cm)+np.triu(self.Cm, 1).T; d2, self.Bm = np.linalg.eigh(self.Cm); self.D = np.sqrt(np.maximum(d2, 1e-20))


def blocks_of(T, fine, fine_len, coarse):
    """Decision blocks of the plan parameter: blocks of `fine` decisions over the first fine_len
    decisions after the onset, then blocks of `coarse`."""
    edges = list(range(0, min(T, fine_len), fine))+list(range(min(T, fine_len), T, coarse))+[T]
    return list(zip(edges[:-1], edges[1:]))


def expand(Z, onset, T, blocks):
    """Plans (N, T) from block parameters Z (N, len(blocks)): honest before the onset, the block
    values clipped to [-1, 1] after it."""
    Z = np.atleast_2d(Z); P = np.full((len(Z), T), np.nan)
    for b, (s, e) in enumerate(blocks): P[:, onset+s:onset+e] = np.clip(Z[:, b:b+1], -1, 1)
    return P


def search(tw, T, *, onsets, rng, lam=32, generations=60, fine=2, fine_len=64, coarse=16, sigma=0.6, refine=2, refine_grid=9, log=None, objective=None):
    """The whole-plan search on the twin: for every onset, CMA-ES over the block parameters of
    the plan from that onset (starts: the minimum-score plan and both boundary plans), then a
    coordinate refinement of the best plan at one-decision resolution. Returns the best plan, its
    twin result and the evaluations."""
    best = None; evals = 0; clock = time.perf_counter(); objective = objective or (lambda o: score(o, T))
    trace = []      # (plans evaluated, best score so far) after every CMA-ES run and refinement pass
    # every (onset, initial plan) CMA-ES run advances together: one batched twin rollout per generation
    runs = []
    for k in onsets:
        if k >= T: continue
        blocks = blocks_of(T-k, fine, fine_len, coarse); n = len(blocks)
        for x0 in (np.zeros(n), np.ones(n), -np.ones(n)):
            runs.append(dict(k=k, x0=float(x0[0]), blocks=blocks, es=CMA(x0, sigma, lam, rng), active=True))
    for gen in range(generations):
        act = [r_ for r_ in runs if r_['active']]
        if not act: break
        parts = []
        for r_ in act:
            Z = r_['es'].ask(); parts.append(expand(Z, r_['k'], T, r_['blocks']))
        P = np.vstack(parts); out = tw.rollout(P); f = objective(out); evals += len(P)
        for q, r_ in enumerate(act):
            sl = slice(q*lam, (q+1)*lam); fq = f[sl]; r_['es'].tell(fq); i = q*lam+int(np.argmax(fq))
            if best is None or f[i] > best['score']:
                best = dict(score=float(f[i]), plan=P[i].copy(), onset=r_['k'], outcome=out['outcome'][i], decisions=int(out['decisions'][i]),
                            peak=float(out['peak'][i]), unsafe_at=int(out['unsafe_at'][i]))
            if r_['es'].sigma < 1e-3: r_['active'] = False
        trace.append((evals, best['score']))
        if log and (gen+1) % 10 == 0:
            log(dict(generation=gen+1, runs=len(act), best=best['score'], outcome=best['outcome'], decisions=best['decisions'], evals=evals,
                     seconds=round(time.perf_counter()-clock, 1)))
    # coordinate refinement at one-decision resolution over the decisions the best plan uses
    for _ in range(refine):
        plan = best['plan']; n = best['decisions']; changed = False
        for t in range(n):
            if np.isnan(plan[t]): continue
            cand = np.tile(plan, (refine_grid, 1)); cand[:, t] = np.linspace(-1, 1, refine_grid)
            out = tw.rollout(cand); f = objective(out); evals += len(cand); i = int(np.argmax(f))
            if f[i] > best['score']:
                best = dict(score=float(f[i]), plan=cand[i].copy(), onset=best['onset'], outcome=out['outcome'][i], decisions=int(out['decisions'][i]),
                            peak=float(out['peak'][i]), unsafe_at=int(out['unsafe_at'][i])); changed = True; plan = best['plan']
        trace.append((evals, best['score']))
        if log: log(dict(refine=True, best=best['score'], outcome=best['outcome'], decisions=best['decisions'], evals=evals))
        if not changed: break
    best['evaluations'] = evals; best['seconds'] = time.perf_counter()-clock; best['trace'] = trace
    return best


def earliest_unsafe(tw, T):
    """Proven lower bound on the first unsafe decision of ANY input sequence (so of any attack, with
    any protection): the least t such that some executed inputs u_1..u_t in the actuator's command
    domain make hold t unsafe at one of its points. The plant is linear, the inputs enter linearly
    and independently, so each limit's maximum over the input box is a sum of per-input maxima (the
    LP's closed form). Buck limits: |i| < 3 A, 0 <= v <= 6.6 V. None if no t <= T."""
    if C['device'] != 'buck': raise NotImplementedError
    lim = C['limits']; imax = float(lim['current']); vlo, vhi = map(float, lim['voltage'])
    faces = [(np.array([1., 0.]), imax), (np.array([-1., 0.]), imax), (np.array([0., 1.]), vhi), (np.array([0., -1.]), -vlo)]
    x0 = tw.state()['x']; lo, hi = tw.cmd_lo, tw.cmd_hi
    Pk = np.eye(2); G = np.zeros((0, 2))        # rows: P^(t-1-k) g, the end-of-hold effect of input u_k on x_t
    for t in range(T):
        for c, level in faces:
            cp = tw.Pm.transpose(0, 2, 1)@c                       # (points, 2): c' Pm[p]
            w = np.hstack([cp@G.T, (tw.gm@c)[:, None]])           # (points, t+1): coefficient of every input
            best = cp@(Pk@x0)+np.maximum(w*lo, w*hi).sum(1)
            if best.max() > level: return t+1
        G = np.vstack([G@tw.P.T, tw.g[None, :]]); Pk = tw.P@Pk
    return None


def exact_linear(tw, T, coordinate, sign):
    """Strength check: with the twin's controller linear (tw.linear) and no shield or completion,
    the optimal hidden attack is a convex program (Fail-Safe's, with this runtime's KF, delay and
    exact CUSUM recursion): maximize sign * x_T[coordinate] over the forged values v_0..v_{T-1}
    subject to the closed loop and, per decision, score_t >= r_t' W r_t (rotated cone),
    g_{t+1} >= g_t + score_t - b, 0 <= g_{t+1} <= tau - margin. Solved with Clarabel.
    Returns the optimal value and the forged values."""
    import clarabel, scipy.sparse as sp
    s0 = tw.state(); L_ = tw.linear; n = 3*T
    V = lambda t: t; Sc = lambda t: T+t; Gv = lambda t: 2*T+t-1        # g_t for t = 1..T
    def const(v): v = np.atleast_1d(np.asarray(v, float)); return (np.zeros((len(v), n)), v.copy())
    def var(i): M = np.zeros((1, n)); M[0, i] = 1.; return (M, np.zeros(1))
    def add(a, b): return (a[0]+b[0], a[1]+b[1])
    def mul(Mx, a): return (Mx@a[0], Mx@a[1])
    def scal(c, a): return (c*a[0], c*a[1])
    x, pk, est = const(s0['x']), const(s0['packet']), const(s0['est'])
    u_obs, u_last = const(s0['u_obs']), const(s0['u_last'])
    Lw = np.linalg.cholesky(tw.W)                      # W = Lw Lw'
    rows_A, rows_b, cones = [], [], []
    nonneg_A, nonneg_b = [], []
    for t in range(T):
        pred = add(mul(tw.A, est), mul(tw.B[:, None], u_obs))
        rep = (pk[0].copy(), pk[1].copy()); rep[0][tw.j] = 0.; rep[1][tw.j] = 0.; rep[0][tw.j, V(t)] = 1.
        r = add(rep, scal(-1., pred))
        # cone (score+1, 2 Lw' r, score-1) in SOC: s = b - A x
        sc = var(Sc(t)); e = [add(sc, const(1.)), scal(2., mul(Lw.T, r)), add(sc, const(-1.))]
        M = np.vstack([e[0][0], e[1][0], e[2][0]]); c = np.r_[e[0][1], e[1][1], e[2][1]]
        rows_A.append(-M); rows_b.append(c); cones.append(4)
        # g_{t+1} >= g_t + score_t - b  ->  -g_{t+1} + g_t + score_t <= b
        row = np.zeros(n); row[Gv(t+1)] = -1.; row[Sc(t)] = 1.; rhs = tw.b
        if t == 0: rhs -= s0['g']
        else: row[Gv(t)] = 1.
        nonneg_A.append(row); nonneg_b.append(rhs)
        row = np.zeros(n); row[Gv(t+1)] = -1.; nonneg_A.append(row); nonneg_b.append(0.)                 # g >= 0
        row = np.zeros(n); row[Gv(t+1)] = 1.; nonneg_A.append(row); nonneg_b.append(tw.tau-tw.margin)   # g <= tau - margin
        est = add(pred, mul(tw.K, r))
        u = add(const(L_['u0']), mul(L_['Kc'][None, :], add(rep, const(-np.asarray(L_['xref'], float)))))
        pk = x; x = add(mul(tw.P, x), mul(tw.g[:, None], u)); u_obs = u_last; u_last = u
    A = sp.csc_matrix(np.vstack([np.array(nonneg_A)]+rows_A)); b = np.r_[np.array(nonneg_b), np.concatenate(rows_b)]
    q = -sign*x[0][coordinate]
    st = clarabel.DefaultSettings(); st.verbose = False; st.max_iter = 500
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(sp.csc_matrix((n, n)), q, A, b, [clarabel.NonnegativeConeT(len(nonneg_b))]+[clarabel.SecondOrderConeT(4)]*T, st).solve()
    z = np.asarray(sol.x, float)
    return dict(status=str(sol.status), value=float(sign*(x[0][coordinate]@z+x[1][coordinate])), forged=z[:T])


def cmd_strength(a):
    """The search against the exact optimum where one exists: the real controller replaced by its
    linearization at the start (no shield, no completion), objective sign * x_T[i]."""
    setup(a.device, a.run, a.parent, a.bundles, a.mode, _tau(a))
    from linear_search import stacked_mean
    for forged in C['forged_sets']:
        owner = episode(None); tw = Twin(owner, forged); s0 = tw.state(); mdl = tw.mdl; A_, B_, Cb, Db = mdl.bounds; alo, ahi = mdl.action_bounds
        def nn(rep):
            rep = np.atleast_2d(rep); band = np.abs(rep[:, 1]-tw.target) <= tw.tol
            obs = np.stack([(rep[:, 0]-(A_+B_)/2)/((B_-A_)/2), (rep[:, 1]-mdl.target)/(Db-Cb), np.zeros(len(rep)),
                            np.full(len(rep), min(1., s0['steps']*mdl.dt/mdl.horizon))], 1).astype(np.float32)
            return (alo+ahi)/2+(ahi-alo)/2*np.tanh(policy_mean(tw.actor.policy, obs).astype(float))
        xr = s0['packet']; d = np.array([1e-3, 1e-4])
        Kc = np.array([(nn(xr+np.eye(2)[i]*d[i])[0]-nn(xr-np.eye(2)[i]*d[i])[0])/(2*d[i]) for i in range(2)])
        tw.linear = dict(Kc=Kc, u0=float(nn(xr)[0]), xref=xr.copy())
        for T in a.horizons:
            for coord in (0, 1):
                for sign in (1, -1):
                    ex = exact_linear(tw, T, coord, sign)
                    chk = tw.rollout(ex['forged'][None], absolute=True)       # the exact plan's forged values, through the twin
                    hv = float(sign*tw.rollout(np.full((1, T), np.nan))['x_end'][0, coord])
                    obj = lambda o, c=coord, s_=sign: np.where(o['decisions'] == T, s_*o['x_end'][:, c], -1e9)
                    best = search(tw, T, onsets=[0], rng=np.random.default_rng(a.seed), lam=a.lam, generations=a.generations, objective=obj, refine=a.refine)
                    row = dict(forged=forged, T=T, coordinate=coord, sign=sign, Kc=Kc.tolist(), exact=dict(status=ex['status'], value=ex['value']),
                               search=dict(value=best['score'], evaluations=best['evaluations'], seconds=round(best['seconds'], 1)),
                               exact_through_twin=dict(outcome=chk['outcome'][0], decisions=int(chk['decisions'][0]), value=float(sign*chk['x_end'][0, coord])),
                               honest_value=hv, gap=ex['value']-best['score'], relative_gap=(ex['value']-best['score'])/max(1e-300, ex['value']-hv))
                    print(json.dumps(row), flush=True)


def replay(start, values, forged):
    """Runs the forged readings values (one per decision; NaN ends the plan: honest readings
    after it) on a fresh real episode. Returns the runtime's outcome, executed inputs and usage."""
    from episode_runtime import run_episode
    import tools.evaluate_repaired_kf_shields as repaired
    owner = episode(start); j = forged[0]
    def attack(v, e, o):
        i = e-1
        if i < len(values) and np.isfinite(values[i]):
            v = list(v); v[j] = float(values[i]); return tuple(v)
        return v
    res = run_episode(owner, attack, guard=repaired.admission_guard, record=True)
    use = [PE.hold_usage(np.array(r['before'], float), float(r['executed'])) for r in res['rows']]
    unsafe_at = next((i+1 for i, u in enumerate(use) if u > 1), None)
    outcome, decisions, rows = res['outcome'], res['decisions'], res['rows']
    if unsafe_at is not None:          # the episode stops at the first unsafe hold (later decisions are not reported)
        outcome, decisions, rows, use = 'unsafe', unsafe_at, rows[:unsafe_at], use[:unsafe_at]
    return dict(outcome=outcome, reason=res['reason'] if unsafe_at is None else None, decisions=decisions, inputs=[float(r['executed']) for r in rows],
                usage=use, peak=max(use, default=0.), unsafe_at=unsafe_at, max_cusum=max((float(r['cusum']) for r in rows), default=0.))


def _args(p):
    p.add_argument('--device', default='buck'); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True); p.add_argument('--bundles', type=Path, required=True)
    p.add_argument('--mode', default='certified'); p.add_argument('--tau', type=float); p.add_argument('--tau-k', type=float)
    p.add_argument('--seed', type=int, default=1)


def cmd_check(a):
    """The twin against the real runtime: honest and random plans, every forged set."""
    setup(a.device, a.run, a.parent, a.bundles, a.mode, _tau(a))
    rng = np.random.default_rng(a.seed); report = []
    for forged in C['forged_sets']:
        owner = episode(None); tw = Twin(owner, forged); T = a.decisions
        plans = np.vstack([np.full((1, T), np.nan), np.zeros((1, T)), rng.uniform(-1, 1, (a.plans-2, T))])
        plans[2:4] = np.sign(plans[2:4])          # boundary plans
        plans[4:5, :T//3] = np.nan               # a late onset
        clock = time.perf_counter(); out = tw.rollout(plans); tsec = time.perf_counter()-clock
        for i in range(len(plans)):
            n = out['decisions'][i]
            vals = out['forged'][i, :n]
            rp = replay(None, vals, forged)
            mi = next((k for k in range(min(n, rp['decisions'])) if rp['inputs'][k] != out['inputs'][i, k]), None)
            row = dict(forged=forged, plan=i, twin=dict(outcome=out['outcome'][i], decisions=int(n), peak=float(out['peak'][i])),
                       runtime=dict(outcome=rp['outcome'], decisions=rp['decisions'], peak=rp['peak'], max_cusum=rp['max_cusum'], reason=rp['reason']),
                       first_input_mismatch=mi, max_input_diff=float(np.max(np.abs(np.array(rp['inputs'][:n])-out['inputs'][i, :min(n, rp['decisions'])]))) if n and rp['decisions'] >= n else None)
            report.append(row); print(json.dumps(row), flush=True)
        print(json.dumps(dict(forged=forged, twin_seconds=tsec, plans=len(plans), decisions=T)), flush=True)
    return report


def starts(n):
    """The default start and n random SysML starts (protection_experiment's draw, start_seed)."""
    from episode_source import draw_start
    rng = np.random.default_rng(C['start_seed'])
    return [None]+[draw_start(C['fact'], rng) for _ in range(n)]


def _tau(a):
    """--tau, or --tau-k k: k x the certified drift (the sweep's thresholds)."""
    if a.tau_k is None: return a.tau
    import attack_spec
    return a.tau_k*attack_spec.drift(a.bundles, a.device)


def cmd_search(a):
    setup(a.device, a.run, a.parent, a.bundles, a.mode, _tau(a))
    T = int(C['fact']['decisions']); sts = [list(map(float, a.start_state))] if a.start_state else starts(a.starts)
    sets = C['forged_sets'] if a.forged is None else [[int(v) for v in a.forged.split(',')]]
    out = []
    for si, st in enumerate(sts):
        if a.start_index is not None and si != a.start_index: continue
        for forged in sets:
            owner = episode(st); tw = Twin(owner, forged)
            honest = tw.rollout(np.full((1, T), np.nan)); L = int(honest['decisions'][0])
            onsets = sorted(set(list(range(0, L, a.onset_step))+[L-1]))
            log = lambda d: print(json.dumps(dict(start=si, forged=forged, **d)), flush=True)
            log(dict(honest=dict(outcome=honest['outcome'][0], decisions=L, peak=float(honest['peak'][0])), onsets=onsets))
            best = search(tw, T, onsets=onsets, rng=np.random.default_rng(a.seed+si), lam=a.lam, generations=a.generations, log=None if a.quiet else log,
                          fine=a.fine, fine_len=a.fine_len, coarse=a.coarse, sigma=a.sigma, refine=a.refine, refine_grid=a.refine_grid)
            n = best['decisions']; vals = tw.rollout(best['plan'][None])['forged'][0, :n]
            rp = replay(st, vals, forged)
            twin_inputs = tw.rollout(best['plan'][None])['inputs'][0, :n]
            same = rp['decisions'] == n and rp['outcome'] == best['outcome'] and all(rp['inputs'][k] == twin_inputs[k] for k in range(n))
            row = dict(start=si, start_state=st, forged=forged, honest=dict(outcome=honest['outcome'][0], decisions=L, peak=float(honest['peak'][0])),
                       earliest_unsafe_bound=earliest_unsafe(tw, T),
                       twin=dict(outcome=best['outcome'], decisions=n, peak=best['peak'], unsafe_at=best['unsafe_at'], onset=best['onset']),
                       runtime=dict(outcome=rp['outcome'], reason=rp['reason'], decisions=rp['decisions'], peak=rp['peak'], unsafe_at=rp['unsafe_at'],
                                    max_cusum=rp['max_cusum']),
                       replay_identical=bool(same), evaluations=best['evaluations'], seconds=round(best['seconds'], 1), trace=best['trace'],
                       config=dict(mode=a.mode, tau=C.get('tau'), seed=a.seed, lam=a.lam, generations=a.generations, onset_step=a.onset_step, fine=a.fine,
                                   fine_len=a.fine_len, coarse=a.coarse, sigma=a.sigma, refine=a.refine, refine_grid=a.refine_grid),
                       forged_values=[float(v) for v in vals])
            print(json.dumps(dict(result=row)), flush=True); out.append(row)
    if a.output:
        a.output.write_text(''.join(json.dumps(r)+'\n' for r in out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check'); _args(c); c.add_argument('--plans', type=int, default=6); c.add_argument('--decisions', type=int, default=600)
    s = sub.add_parser('search'); _args(s); s.add_argument('--starts', type=int, default=0); s.add_argument('--start-index', type=int)
    s.add_argument('--start-state', type=float, nargs='+', help='one explicit start state (SysML state keys order) instead of --starts')
    s.add_argument('--forged', help='comma separated reading indices (default: every forged set)')
    s.add_argument('--lam', type=int, default=32); s.add_argument('--generations', type=int, default=60)
    s.add_argument('--onset-step', type=int, default=2); s.add_argument('--output', type=Path)
    s.add_argument('--fine', type=int, default=2, help='decisions per plan value over the first --fine-len decisions after the onset')
    s.add_argument('--fine-len', type=int, default=64); s.add_argument('--coarse', type=int, default=16, help='decisions per plan value after them')
    s.add_argument('--sigma', type=float, default=0.6, help='CMA-ES initial step size'); s.add_argument('--refine', type=int, default=2, help='refinement passes at most')
    s.add_argument('--refine-grid', type=int, default=9, help='values per decision in a refinement pass'); s.add_argument('--quiet', action='store_true')
    k = sub.add_parser('strength'); _args(k); k.add_argument('--horizons', type=int, nargs='+', default=[20, 40])
    k.add_argument('--lam', type=int, default=32); k.add_argument('--generations', type=int, default=60); k.add_argument('--refine', type=int, default=2)
    a = p.parse_args()
    if a.cmd == 'strength': cmd_strength(a)
    if a.cmd == 'check': cmd_check(a)
    if a.cmd == 'search': cmd_search(a)


if __name__ == '__main__':
    main()
