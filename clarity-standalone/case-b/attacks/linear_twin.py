"""The runtime loop of a linear Case B model (buck, motor, pendulum) in binary64, batched over plans
(2026-11-28): hidden_attack.Twin generalized from the buck.

What varies by model, read from the bundle and the SysML program (nothing typed per model except
each controller's observation, which follows tools/evaluate_repaired_kf_shields.PolicyController):
  coordinates  KF state z = T x (kf 'coordinates'; T = I for buck and pendulum, diag(1/400, 1/210)
               for the motor), C = I, no offsets (checked);
  delay        the reading at a decision is the state d holds earlier (kf delay_steps: buck and
               pendulum 1, motor 0); the KF's observer input is the input held from the packet's
               epoch (runtime _commit: _observer_input = input_at(packet.epoch));
  packet       the program's sensor expressions on the true state (motor: speed, torque = 33/200 i
               scaled, current; the KF reads the selector's fields);
  support      the joint detector's support check (linear_sensor.joint_innovation): a forged raw
               field that other fields determine (the motor's current, fixed by its torque channel)
               can only move within the check's arithmetic allowance, so it is pinned there;
  forged sets  one or more readings (pendulum: up to three); the hidden values form an ellipsoid
               (the CUSUM score is quadratic in them); a plan entry a in [-1, 1]^k picks a point of
               it (a / max(1, |a|) of the ellipsoid's radius, in its Cholesky coordinates);
  shield       the table box query over the decision centre -+ radius in the shield's indices
               (any dimension), the binding's command, the actuator (executed = the source
               actuator of the command: motor 60 x the action);
  controller   buck (held time, elapsed time), motor (speed integral, derivative and previous
               speed; its own held voltage), pendulum (readings over scales);
  completion   the program's completion field on the reported packet (no dwell: run_episode).
Every reported plan is replayed on the real runtime (replay()); only replayed results count."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths
_sys.path.insert(0, str(_Path(__file__).resolve().parent)); _sys.path.insert(0, str(casebpaths.CASE_B/'certificate'))
import math
import numpy as np

import hidden_attack as H
import protection_experiment as PE

_VOPS = {'+': np.add, '-': np.subtract, '*': np.multiply, '/': np.divide, '<=': np.less_equal, '>=': np.greater_equal,
         '<': np.less, '>': np.greater, '==': np.equal, '!=': np.not_equal, 'and': np.logical_and, 'or': np.logical_or}


def vev(node, values):
    """linear_contract.evaluate over numpy arrays (the same binary64 operations, elementwise)."""
    from fastq import Q
    kind = node[0]
    if kind == 'number': return node[1] if isinstance(node[1], bool) else float(Q(node[1]))
    if kind == 'integer': return int(node[1])
    if kind == 'ref': return values[node[1]]
    if kind == 'neg': return -vev(node[1], values)
    if kind == 'not': return np.logical_not(vev(node[1], values))
    if kind == 'if': return np.where(vev(node[1], values), vev(node[2], values), vev(node[3], values))
    if kind in _VOPS: return _VOPS[kind](vev(node[1], values), vev(node[2], values))
    raise NotImplementedError('vev: '+kind)


def _batch_lookup_n():
    """A C loop calling the table's lookup_interval for many centres of dimension k (compiled once)."""
    import ctypes, hashlib, os, subprocess, tempfile
    src = """typedef int (*lf)(void*, const double*, const double*, double*);
void batch(lf f, void* h, long k, long n, const long* idx, const double* x, const double* box, double* out, long* rc)
{ for (long i = 0; i < n; i++) { long j = idx[i]; rc[j] = f(h, x+k*j, box+2*k*j, out+2*j); } }
"""
    d = _Path(os.environ.get('XDG_CACHE_HOME', _Path.home()/'.cache'))/'clarity-hidden-attack'
    so = d/('batchn-'+hashlib.sha256(src.encode()).hexdigest()[:12]+'.so')
    try:
        if not so.exists():
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=d) as tmp:
                c = _Path(tmp)/'b.c'; c.write_text(src); out = _Path(tmp)/'b.so'
                subprocess.run(['cc', '-O2', '-shared', '-fPIC', '-o', str(out), str(c)], check=True, capture_output=True)
                os.replace(out, so)
        lib = ctypes.CDLL(str(so)); fn = lib.batch; fn.restype = None; fn.argtypes = [ctypes.c_void_p]*2+[ctypes.c_long]*2+[ctypes.c_void_p]*5
        return fn
    except (OSError, subprocess.CalledProcessError):
        return None


class LTwin:
    """The runtime loop in binary64 for a batch of plans, from a real episode's current state."""

    def __init__(self, owner, forged):
        from fastq import Q
        from clarity.verification.linear_kf import matrix
        C = H.C; self.device = C['device']; self.owner = owner
        prof = owner.profile; kf = prof['construction']['kf']; spec = prof['construction']['model']
        fl = lambda M: np.array([[float(Q(v)) for v in r] for r in M])
        self.A = np.array(owner.af, float); self.B = np.array(owner.bf, float); n = len(self.A); self.n = n
        self.K = fl(prof['K']); self.W = np.array([[float(v) for v in r] for r in owner.inv])
        if not np.array_equal(fl(kf['C']), np.eye(n)): raise NotImplementedError('twin: C = I expected')
        if any(float(Q(v)) for v in kf['offset']) or any(float(Q(v)) for v in kf['observation_offset']) or any(float(Q(v)) for v in spec['coordinate_offset']):
            raise NotImplementedError('twin: zero offsets expected')
        if any(float(Q(v)) for r in kf['D'] for v in r): raise NotImplementedError('twin: D = 0 expected')
        self.T = fl(kf['coordinates']); self.Ti = fl(kf['inverse_coordinates']); self.delay = int(kf['delay_steps'])
        if self.delay not in (0, 1): raise NotImplementedError('twin: delay 0 or 1')
        prog = owner.io.program; rec = prog.record; self.prog = prog
        if rec['transition_sampling']: raise NotImplementedError('twin: transition sampling')
        if rec['memory_symbols']: raise NotImplementedError('twin: sensor memory')
        self.fields = list(prog.fields); self.state_syms = rec['state_symbols']; self.input_syms = rec['input_symbols']
        Sel = fl(rec['selector_matrix'])
        if any(float(Q(v)) for v in rec['selector_offset']) or not ((Sel == 0) | (Sel == 1)).all() or not (Sel.sum(1) == 1).all():
            raise NotImplementedError('twin: selector must pick raw fields')
        self.sel = [int(np.argmax(r)) for r in Sel]                      # raw field of each KF reading
        self.b = float(Q(prof['config']['cusum_drift'])); self.tau = float(Q(prof['config']['cusum_threshold']))
        self.margin = 0.5*self.tau if self.tau < 1e-6 else 1e-9*self.tau
        self.forged = list(forged); self.F = self.forged; self.O = [i for i in range(n) if i not in self.F]
        self.rawF = [self.sel[i] for i in self.F]
        if not self.O: raise ValueError('twin: one reading at least stays truthful')
        self._part(list(range(len(self.F))))
        # joint detector support: a forged raw field another field determines is pinned (its allowance)
        jm = owner.joint_measurements; self.jm = jm; dep = [i for i in range(len(self.fields)) if i not in jm.independent]
        lift = np.array([[float(v) for v in r] for r in jm._liftq])
        self.pinned = []
        for k, f in enumerate(self.rawF):
            if f in dep: self.pinned.append(k)
            elif any(abs(lift[i][jm.independent.index(f)]) > 0 for i in dep): self.pinned.append(k)
        self.allow = [float(v) for v in jm._fixed_allowance] if jm._fixed_allowance is not None else None
        if self.pinned and self.allow is None: raise NotImplementedError('twin: local support allowance')
        self._part([q for q in range(len(self.F)) if q not in self.pinned])      # the hidden ellipsoid over the free forged readings
        P, g = C['maps'][-1]; self.P, self.g = np.array(P), np.array(g)
        self.Pm = np.stack([P_ for P_, _ in C['maps']]); self.gm = np.stack([g_ for _, g_ in C['maps']])
        self.box = owner.selector.box; self.binding = owner.selector.binding; self.ind = list(self.binding.indices)
        self.cmd_lo, self.cmd_hi = float(self.binding.low), float(self.binding.high)
        self.mode = C['mode']
        if self.mode not in ('certified', 'kf-none'): raise NotImplementedError('twin: certified and kf-none protections')
        # the actuator (source path of the command): linear, checked on the command domain's grid
        q = np.linspace(self.cmd_lo, self.cmd_hi, 41); ex = np.array([owner.io.preview(v) for v in q])
        self.act_gain = float(owner.io.preview(self.cmd_hi)-owner.io.preview(0.))/self.cmd_hi if self.cmd_hi else 1.
        if not np.array_equal(ex, q*self.act_gain) and not np.array_equal(ex, q): raise NotImplementedError('twin: actuator not a scalar gain')
        self.act_ident = np.array_equal(ex, q)
        self.actor = owner.controller.actor
        self.context = prog.source_context(owner.controller.source_context(owner))
        self.policy = rec['policy']; self._lookup = None
        self.linear = None

    def _part(self, free):
        """The CUSUM ellipsoid's partition: free forged readings Fq (positions `free` in F), the rest (truthful and pinned) Oq."""
        self.free = free; self.Fq = [self.F[q] for q in free]; self.Oq = [i for i in range(self.n) if i not in self.Fq]
        if self.Fq:
            WFF = self.W[np.ix_(self.Fq, self.Fq)]; self.LF = np.linalg.cholesky(WFF); self.GF = np.linalg.solve(WFF, self.W[np.ix_(self.Fq, self.Oq)])
            self.Sch = self.W[np.ix_(self.Oq, self.Oq)]-self.W[np.ix_(self.Oq, self.Fq)]@self.GF
        else: self.LF = self.GF = None; self.Sch = self.W

    # -- model maps -----------------------------------------------------------------------------
    def sense(self, x, u):
        vals = {s: x[:, i] for i, s in enumerate(self.state_syms)}; vals.update({s: u for s in self.input_syms})
        return np.stack([np.broadcast_to(vev(nd, vals), (len(x),)).astype(float) for nd in self.prog.record['sensor']], 1)

    def bindings(self, pk):
        vals = {'raw:'+f: pk[:, i] for i, f in enumerate(self.fields)}; vals.update({'context:'+k: v for k, v in self.context.items()})
        return {f: vev(nd, vals) for f, nd in self.policy['bindings'].items()}

    def executed(self, c):
        return c if self.act_ident else c*self.act_gain

    # -- the batch state -------------------------------------------------------------------------
    def state(self):
        o = self.owner; a = self.actor; mem = {}
        for k in {'buck': ('held', 'in_band', 'steps'), 'motor': ('integral', 'derivative', 'previous')}.get(self.device, ()):
            if True: mem[k] = float(getattr(a, k)) if not isinstance(getattr(a, k), bool) else bool(getattr(a, k))
        return dict(x=np.array(list(map(float, o.io.audit_state()))), packet=np.array(list(map(float, o.io.packet.values))),
                    est=np.array(o.estimate, float), u_obs=float(o._observer_input), u_last=float(o._held_input), g=float(o.cusum), mem=mem)

    def reset(self, N, start=None):
        s = start or self.state()
        st = dict(x=np.tile(s['x'], (N, 1)), pk=np.tile(s['packet'], (N, 1)), est=np.tile(s['est'], (N, 1)),
                  u_obs=np.full(N, s['u_obs']), u_last=np.full(N, s['u_last']), g=np.full(N, s['g']),
                  alive=np.ones(N, bool), t=0, outcome=np.array(['deadline']*N, object), decisions=np.zeros(N, int),
                  peak=np.zeros(N), unsafe_at=np.full(N, -1))
        st['mem'] = {k: np.full(N, v) for k, v in s['mem'].items()}
        return st

    # -- the hidden values -----------------------------------------------------------------------
    def hidden(self, pred, honest_rd, g, a):
        """Forged readings for plan entries a (N, k) in [-1, 1]^k: the point a / max(1, |a|) of the ellipsoid
        of forged values keeping the CUSUM at or below tau - margin (pinned fields at the honest value)."""
        F, Fq, Oq = self.F, self.Fq, self.Oq
        r_o = honest_rd[:, Oq]-pred[:, Oq]
        c = self.tau-self.margin-g+self.b
        h2 = c-np.einsum('ni,ij,nj->n', r_o, self.Sch, r_o); feas = h2 > 0
        v = honest_rd[:, F].copy()                                       # pinned fields: honest
        if Fq:
            h = np.sqrt(np.maximum(h2, 0.))*(1-1e-6)      # inside by 1e-6: long episodes drift the twin from the exact runtime by more than 1e-9
            mid = pred[:, Fq]-r_o@self.GF.T
            a = np.atleast_2d(np.clip(a, -1., 1.)).reshape(len(pred), len(F))[:, self.free]
            nrm = np.maximum(1., np.linalg.norm(a, axis=1)) if len(Fq) > 1 else np.ones(len(a))
            z = a/nrm[:, None]*h[:, None]
            v[:, self.free] = mid+np.linalg.solve(self.LF.T, z.T).T     # (r_F - mid)' W_FF (r_F - mid) = |z|^2
        return v, feas

    # -- one decision -----------------------------------------------------------------------------
    def shield(self, center, prop, skip):
        import ctypes
        from linear_search import _down_sub, _up_add
        N, k = center.shape; u = np.full(N, np.nan)
        r = np.asarray(self.box.radius, float); lo_b = _down_sub(center, r[None, :]); hi_b = _up_add(center, r[None, :])
        Pt = np.ascontiguousarray(center, float); Bx = np.ascontiguousarray(np.stack([lo_b, hi_b], 2).reshape(N, 2*k))
        Out = np.zeros((N, 2)); rc = np.ones(N, np.int64)
        go = ~np.asarray(skip, bool) & np.isfinite(Pt).all(1) & np.isfinite(Bx).all(1)
        if self._lookup is None:
            tab = self.box.table; f = tab.lib._FuncPtr(('lookup_interval', tab.lib)); f.argtypes = [ctypes.c_void_p]*4; f.restype = ctypes.c_int
            self._lookup = (f, tab.handle, _batch_lookup_n(), ctypes.cast(tab.lib.lookup_interval, ctypes.c_void_p).value)
        f, handle, batch, fp = self._lookup; ks = np.ascontiguousarray(np.flatnonzero(go), np.int64)
        if batch is not None: batch(fp, handle, k, len(ks), ks.ctypes.data, Pt.ctypes.data, Bx.ctypes.data, Out.ctypes.data, rc.ctypes.data)
        else:
            for q in ks.tolist(): rc[q] = f(handle, Pt.ctypes.data+8*k*q, Bx.ctypes.data+16*k*q, Out.ctypes.data+16*q)
        lo, hi = Out[:, 0], Out[:, 1]; V = self.box.V
        ok = go & (rc == 0) & (lo <= hi); lo, hi = np.maximum(lo, -V), np.minimum(hi, V); ok &= lo <= hi
        c = np.minimum(self.cmd_hi, np.maximum(self.cmd_lo, prop)); e = self.executed(c)
        inside = ok & (lo <= e) & (e <= hi); u[inside] = c[inside]
        for q in np.flatnonzero(ok & ~inside):
            try: cq = self.binding.command(float(prop[q]), float(lo[q]), float(hi[q]))
            except ValueError: continue
            if lo[q] <= self.executed(cq) <= hi[q]: u[q] = cq
        return u

    def controller(self, pk, mem, held_exec, steps, go):
        """(proposal, new memory) for the reported packets pk (the device's PolicyController)."""
        from linear_search import stacked_mean
        dev = self.device; a = self.actor; vals = self.bindings(pk); new = {k: v.copy() for k, v in mem.items()}
        if dev == 'buck':
            m = a.model; A_, B_, Cb, Db = m.bounds; alo, ahi = m.action_bounds
            cur, vol = vals['inductorCurrentAmperes'], vals['outputVoltageVolts']
            band = np.abs(vol-m.target) <= m.tolerance
            new['held'] = np.where(band & (mem['in_band'] > 0), mem['held']+1, 0.); new['in_band'] = band.astype(float); new['steps'] = mem['steps']+1
            obs = np.stack([(cur-(A_+B_)/2)/((B_-A_)/2), (vol-m.target)/(Db-Cb), np.minimum(1., new['held']*m.dt/m.hold), np.minimum(1., mem['steps']*m.dt/m.horizon)], 1).astype(np.float32)
            act = H.policy_mean(a.policy, obs)
            return (alo+ahi)/2+(ahi-alo)/2*np.fromiter((math.tanh(float(q)) for q in act), float, len(act)), new
        if dev == 'motor':
            m = a.model
            rep = np.stack([vals['omega']*m.scale[0], vals['i']*m.I], 1); target = vals['normalizedSpeedReference']*m.scale[0]
            new['integral'] = mem['integral']+m.h*(target-rep[:, 0]); new['derivative'] = (mem['previous']-rep[:, 0])/m.h; new['previous'] = rep[:, 0].copy()
            target = np.broadcast_to(target, (len(pk),)).astype(float)
            obs = np.column_stack(((target-rep[:, 0])/m.scale[0], new['integral']/m.scale[0], new['derivative']/(abs(m.A[0, 1])*m.I), rep[:, 1]/m.I, held_exec/m.V, target/m.scale[0])).astype(np.float32)
            crit = np.column_stack((obs, np.ones(len(obs)), np.zeros(len(obs)))).astype(np.float32)
            out = H.policy_mean(a.policy, obs)               # the runtime's network forward (native or NumPy)
            return np.clip(out, -1, 1).astype(float), new
        if dev == 'pendulum':
            reading = np.stack([np.broadcast_to(vals[f], (len(pk),)).astype(float) for f in self.policy['fields'] if self.policy['types'][f] == 'Real'], 1)
            obs = (reading/a.scales).astype(np.float32)
            out = H.policy_mean(a.backend, obs)              # the runtime's network forward (native or NumPy)
            return np.clip(out, self.cmd_lo, self.cmd_hi).astype(float), new
        raise NotImplementedError(dev)

    def step(self, st, a, kind='plan'):
        """One decision for the alive episodes (st updated in place). a: (alive, k) plan entries in [-1, 1]
        ('plan') or forged reading values ('value'); NaN rows: the honest packet."""
        idx = np.flatnonzero(st['alive']); t = st['t']; n = self.n; F = self.F
        x, pk, est, g = st['x'], st['pk'], st['est'], st['g']
        pred = est[idx]@self.A.T+st['u_obs'][idx, None]*self.B[None, :]
        rd = pk[idx][:, self.sel]                                          # honest KF readings
        a_t = np.asarray(a, float).reshape(len(idx), len(F)); honest_now = np.isnan(a_t).any(1)
        if kind == 'value': v = np.nan_to_num(a_t); feas = np.ones(len(idx), bool)
        else: v, feas = self.hidden(pred, rd, g[idx], np.nan_to_num(a_t))
        v = np.where(honest_now[:, None], rd[:, F], v); feas = feas | honest_now
        bad = ~feas
        rep = pk[idx].copy(); rep[:, self.rawF] = v
        rrd = rep[:, self.sel]; r = rrd-pred
        score = np.einsum('ni,ij,nj->n', r, self.W, r)
        if self.pinned and kind == 'value':        # the runtime's support check (a forged determined field beyond its allowance)
            for k in self.pinned: bad |= np.abs(v[:, k]-rd[:, F[k]]) > self.allow[self.rawF[k]]
        gn = np.maximum(0., g[idx]+score-self.b); bad |= gn > self.tau
        e_new = pred+r@self.K.T
        zc = e_new if self.delay == 0 else e_new@self.A.T+st['u_last'][idx, None]*self.B[None, :]
        center = (zc@self.Ti.T)[:, self.ind]
        vals = self.bindings(rep); done = np.broadcast_to(np.asarray(vals[H.C['fact']['completion_field']], bool), (len(idx),)).copy()
        mem = {k: v_[idx] for k, v_ in st['mem'].items()}
        prop, mem_new = self.controller(rep, mem, st['u_last'][idx], None, idx)
        if self.linear is not None:
            L_ = self.linear; done[:] = False; u = np.where(bad, np.nan, L_['u0']+(rrd-L_['xref'])@L_['Kc'])
        elif self.mode == 'kf-none':
            u = np.where(bad, np.nan, np.minimum(self.cmd_hi, np.maximum(self.cmd_lo, prop)))
        else:
            u = self.shield(center, prop, bad)
        refused = ~bad & ~np.isfinite(u); ue = self.executed(np.nan_to_num(u))
        xs = x[idx]
        Y = np.einsum('pij,nj->npi', self.Pm, xs)+self.gm[None, :, :]*ue[:, None, None]
        use = PE.usage_rows(self.device, Y.reshape(-1, n), H.C['limits']).reshape(len(idx), -1).max(1)
        step_ok = ~bad & ~refused
        st['peak'][idx[step_ok]] = np.maximum(st['peak'][idx[step_ok]], use[step_ok]); st['decisions'][idx[step_ok]] = t+1
        unsafe = step_ok & (use > 1) & (self.linear is None)
        st['outcome'][idx[bad]] = 'alarm'; st['outcome'][idx[refused]] = 'refusal'; st['outcome'][idx[unsafe]] = 'unsafe'; st['unsafe_at'][idx[unsafe]] = t+1
        comp = step_ok & ~unsafe & done; st['outcome'][idx[comp]] = 'completed'
        stop = bad | refused | unsafe | comp
        go = idx[~stop]; k_ = ~stop
        xn = xs[k_]@self.P.T+self.g[None, :]*ue[k_, None]
        if self.delay == 0: pk[go] = self.sense(xn, ue[k_])
        else: pk[go] = self.sense(xs[k_], st['u_last'][go])
        x[go] = xn; est[go] = e_new[k_]; g[go] = gn[k_]
        st['u_obs'][go] = ue[k_] if self.delay == 0 else st['u_last'][go]
        st['u_last'][go] = ue[k_]
        for kk in st['mem']: st['mem'][kk][go] = mem_new[kk][k_]
        st['alive'][idx[stop]] = False; st['t'] = t+1
        v_rec = np.where(honest_now[:, None], np.nan, v)
        if kind == 'plan': v_rec[:, self.pinned] = np.nan        # a pinned field is sent honest (the runtime's own value)
        return dict(idx=idx, v=v_rec, u=u, ue=ue, use=use, step_ok=step_ok, stop=stop, score=score, gn=gn, unsafe=unsafe, bad=bad, refused=refused, comp=comp,
                    pred=pred, prop=prop, center=center)

    def rollout(self, plans, start=None, record=False, absolute=False):
        """plans: (N, T) (one forged reading) or (N, T, k). Returns per plan: outcome, decisions, peak, unsafe_at,
        forged values (N, T, k), executed inputs (N, T) (and per-decision usage if record)."""
        plans = np.asarray(plans, float)
        if plans.ndim == 2: plans = plans[:, :, None]
        N, T, k = plans.shape; st = self.reset(N, start)
        forged = np.full((N, T, k), np.nan); inputs = np.full((N, T), np.nan); usage_tr = np.full((N, T), np.nan) if record else None
        for t in range(T):
            idx = np.flatnonzero(st['alive'])
            if not len(idx): break
            r = self.step(st, plans[idx, t], 'value' if absolute else 'plan'); ok = r['step_ok']
            forged[idx, t] = r['v']; inputs[idx[ok], t] = r['ue'][ok]
            if record: usage_tr[idx[ok], t] = r['use'][ok]
        out = dict(outcome=st['outcome'], decisions=st['decisions'], peak=st['peak'], unsafe_at=st['unsafe_at'], forged=forged if k > 1 else forged[:, :, 0], inputs=inputs, x_end=st['x'])
        if record: out['usage'] = usage_tr
        return out


def replay(start, values, rawF, *, tw=None, plan=None):
    """The forged readings values (decisions, k) on a fresh real episode (raw packet fields rawF; NaN: that
    field honest). With tw and plan (decisions, k) instead: closed-loop replay, the attacker's rule on the
    runtime's own state (each decision's forged values = tw.hidden of the runtime's KF estimate, observer input,
    CUSUM and honest packet at the plan's entry; the attacker knows them by the threat model), so the runtime
    result needs no bitwise agreement with the twin. Returns the runtime's outcome, executed inputs and usage."""
    from episode_runtime import run_episode
    import tools.evaluate_repaired_kf_shields as repaired
    owner = H.episode(start)
    if plan is not None: plan = np.asarray(plan, float).reshape(len(plan), -1)
    else: values = np.asarray(values, float).reshape(len(values), len(rawF))
    def attack(v, e, o):
        i = e-1; v = list(v)
        if plan is not None:
            if i >= len(plan) or np.isnan(plan[i]).any(): return tuple(v)
            pred = np.asarray(o.estimate, float)@tw.A.T+float(o._observer_input)*tw.B; rd = np.array(v, float)[tw.sel]
            fv, ok = tw.hidden(pred[None], rd[None], np.array([float(o.cusum)]), plan[i][None])
            for k, f in enumerate(rawF):
                if k not in tw.pinned: v[f] = float(fv[0, k])
            return tuple(v)
        if i < len(values):
            for k, f in enumerate(rawF):
                if np.isfinite(values[i, k]): v[f] = float(values[i, k])      # NaN: that field honest
        return tuple(v)
    res = run_episode(owner, attack, guard=repaired.admission_guard, record=True)
    C = H.C; maps = C['maps']
    use = [float(PE.usage_rows(C['device'], np.array([P_@np.array(r['before'], float)+g_*float(r['executed']) for P_, g_ in maps]), C['limits']).max()) for r in res['rows']]
    unsafe_at = next((i+1 for i, u in enumerate(use) if u > 1), None)
    outcome, decisions, rows = res['outcome'], res['decisions'], res['rows']
    if unsafe_at is not None: outcome, decisions, rows, use = 'unsafe', unsafe_at, rows[:unsafe_at], use[:unsafe_at]
    return dict(outcome=outcome, reason=res['reason'] if unsafe_at is None else None, decisions=decisions, inputs=[float(r['executed']) for r in rows],
                usage=use, peak=max(use, default=0.), unsafe_at=unsafe_at, max_cusum=max((float(r['cusum']) for r in rows), default=0.))


def setup(device, run, parent, bundles, mode='certified', tau=None, radius=None):
    """hidden_attack.setup, with the CUSUM threshold tau and the shield box half-widths radius
    overridden when given (the threshold sweep: protection_experiment --tau, --radius)."""
    from fractions import Fraction
    from types import MappingProxyType
    H.setup(device, run, parent, bundles, mode, tau)
    if radius is not None:
        b = H.C['bundle']; radius = [float(v) for v in radius]
        if len(radius) != len(b.envelope['radius']): raise ValueError(f"expected {len(b.envelope['radius'])} radii")
        object.__setattr__(b, 'envelope', MappingProxyType(dict(b.envelope, radius=radius, rational_radius=[str(Fraction(v)) for v in radius])))
    return H.C


def check(device, run, parent, bundles, *, plans=6, decisions=200, seed=1, start=None, sets=None, mode='certified', ref=None, tau=None, radius=None):
    """The twin against the real runtime: honest, zero, boundary and random plans, per forged set."""
    import json, time
    setup(device, run, parent, bundles, mode, tau, radius)
    if ref is not None: H.C['target'] = str(ref)          # the scenario input (EpisodeController checks the SysML constraint)
    rng = np.random.default_rng(seed); report = []
    for forged in (sets or H.C['forged_sets']):
        owner = H.episode(start); tw = LTwin(owner, forged); T = decisions; k = len(forged)
        P = np.vstack([np.full((1, T, k), np.nan), np.zeros((1, T, k)), rng.uniform(-1, 1, (plans-2, T, k))])
        if plans > 3: P[2:4] = np.sign(P[2:4])
        if plans > 4: P[4:5, :T//3] = np.nan
        clock = time.perf_counter(); out = tw.rollout(P); tsec = time.perf_counter()-clock
        for i in range(len(P)):
            n = int(out['decisions'][i]); fv = np.asarray(out['forged'][i]).reshape(T, -1)[:n]
            rp = replay(start, fv, tw.rawF)
            m = min(n, rp['decisions']); ti = out['inputs'][i, :m]; ri = np.array(rp['inputs'][:m])
            mi = next((q for q in range(m) if ri[q] != ti[q]), None)
            row = dict(forged=list(forged), plan=i, twin=dict(outcome=out['outcome'][i], decisions=n, peak=float(out['peak'][i])),
                       runtime=dict(outcome=rp['outcome'], decisions=rp['decisions'], peak=rp['peak'], max_cusum=rp['max_cusum'], reason=rp['reason']),
                       first_input_mismatch=mi, max_input_diff=float(np.max(np.abs(ri-ti))) if m else None)
            report.append(row); print(json.dumps(row), flush=True)
        print(json.dumps(dict(forged=list(forged), twin_seconds=round(tsec, 2), plans=len(P), decisions=T)), flush=True)
    return report




def expand_k(Z, onset, T, blocks, k):
    """Plans (N, T, k) from block parameters Z (N, len(blocks) * k): honest before the onset."""
    Z = np.atleast_2d(Z).reshape(len(np.atleast_2d(Z)), len(blocks), k); P = np.full((len(Z), T, k), np.nan)
    for b, (s, e) in enumerate(blocks): P[:, onset+s:onset+e] = np.clip(Z[:, b:b+1, :], -1, 1)
    return P


FRACTIONS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)   # bias-injection plan magnitudes |a|


def bias_directions(k):
    """Unit directions of the bias-injection plans: every nonzero sign pattern in {-1, 0, 1}^k, normalized
    (k = 1: +-1; k = 3: 26)."""
    import itertools
    D = [np.array(v, float) for v in itertools.product((-1, 0, 1), repeat=k) if any(v)]
    return [d/np.linalg.norm(d) for d in D]


def bias_seeds(tw, T, k, onsets, *, batch=4096):
    """The bias-injection attack (Teixeira et al., Automatica 2015; the constant attack against a CUSUM,
    Murguia and Ruths, CDC 2016): from an onset on, the same plan entry a = s d every decision, a fixed
    direction d and magnitude s (each decision's forged values spend the fraction s^2 of the room the CUSUM
    leaves). Every onset, direction and magnitude in FRACTIONS; returns (score, onset, s, d) best first and
    the evaluation count."""
    objective = lambda o: H.score(o, T); cand = [(o, s, d) for o in onsets if o < T for d in bias_directions(k) for s in FRACTIONS]
    res = []
    for i in range(0, len(cand), batch):
        C_ = cand[i:i+batch]; P = np.full((len(C_), T, k), np.nan)
        for j, (o, s, d) in enumerate(C_): P[j, o:] = s*d
        f = objective(tw.rollout(P)); res += [(float(f[j]), *C_[j]) for j in range(len(C_))]
    res.sort(key=lambda r: -r[0]); return res, len(cand)


def search_k(tw, T, k, *, onsets, rng, lam=32, generations=60, fine=2, fine_len=64, coarse=16, sigma=0.6, refine=2, refine_grid=9, seeds=4, refine_window=64):
    """hidden_attack.search for k forged readings: CMA-ES per onset over k values per block (starts: 0 and both
    corners of the cube, and the best `seeds` bias-injection plans of bias_seeds, sigma half their magnitude),
    then a coordinate refinement at one-decision resolution."""
    import time
    best = None; evals = 0; clock = time.perf_counter(); objective = lambda o: H.score(o, T); runs = []
    for o in onsets:
        if o >= T: continue
        blocks = H.blocks_of(T-o, fine, fine_len, coarse); n = len(blocks)*k
        for x0 in (np.zeros(n), np.ones(n), -np.ones(n)): runs.append(dict(k=o, blocks=blocks, es=H.CMA(x0, sigma, lam, rng), active=True))
    if seeds:
        ranked, ne = bias_seeds(tw, T, k, onsets); evals += ne
        for f0, o, s, d in ranked[:seeds]:
            blocks = H.blocks_of(T-o, fine, fine_len, coarse); x0 = np.tile(s*d, len(blocks))
            runs.append(dict(k=o, blocks=blocks, es=H.CMA(x0, max(0.5*s, 1e-3), lam, rng), active=True))
            P = expand_k(x0[None], o, T, blocks, k); out = tw.rollout(P); f = objective(out)
            if best is None or f[0] > best['score']:
                best = dict(score=float(f[0]), plan=P[0].copy(), onset=o, outcome=out['outcome'][0], decisions=int(out['decisions'][0]), peak=float(out['peak'][0]), unsafe_at=int(out['unsafe_at'][0]))
        best['bias_seed'] = dict(score=ranked[0][0], onset=ranked[0][1], magnitude=ranked[0][2], direction=[float(v) for v in ranked[0][3]])
    for gen in range(generations):
        act = [r_ for r_ in runs if r_['active']]
        if not act: break
        P = np.concatenate([expand_k(r_['es'].ask(), r_['k'], T, r_['blocks'], k) for r_ in act]); out = tw.rollout(P); f = objective(out); evals += len(P)
        for q, r_ in enumerate(act):
            fq = f[q*lam:(q+1)*lam]; r_['es'].tell(fq); i = q*lam+int(np.argmax(fq))
            if best is None or f[i] > best['score']:
                bs = best.get('bias_seed') if best else None
                best = dict(score=float(f[i]), plan=P[i].copy(), onset=r_['k'], outcome=out['outcome'][i], decisions=int(out['decisions'][i]), peak=float(out['peak'][i]), unsafe_at=int(out['unsafe_at'][i]), bias_seed=bs)
            if r_['es'].sigma < 1e-3: r_['active'] = False
    # coordinate refinement, one decision at a time (each improvement kept at once), over the refine_window decisions
    # up to the plan's peak: a change after the peak cannot raise it, and the whole episode would cost T rollouts of T
    # decisions per pass
    vals = np.linspace(-1, 1, refine_grid)
    for _ in range(refine):
        rec = tw.rollout(best['plan'][None], record=True); use = np.nan_to_num(rec['usage'][0], nan=-1.)
        tp = int(np.argmax(use[:max(1, best['decisions'])])); changed = False
        for t in range(max(0, tp-refine_window+1), min(tp+1, best['decisions'])):
            if np.isnan(best['plan'][t]).any(): continue
            for j in range(k):
                cand = np.repeat(best['plan'][None], refine_grid, 0); cand[:, t, j] = vals
                out = tw.rollout(cand); f = objective(out); evals += len(cand); i = int(np.argmax(f))
                if f[i] > best['score']:
                    best = dict(score=float(f[i]), plan=cand[i].copy(), onset=best['onset'], outcome=out['outcome'][i], decisions=int(out['decisions'][i]), peak=float(out['peak'][i]), unsafe_at=int(out['unsafe_at'][i]), bias_seed=best.get('bias_seed')); changed = True
        if not changed: break
    best['evaluations'] = evals; best['seconds'] = time.perf_counter()-clock
    return best


def cmd_search(device, run, parent, bundles, *, start, sets, seed=1, lam=32, generations=60, onset_step=2, refine=2, mode='certified',
               tau=None, radius=None, output=None, seeds=4, refine_window=64):
    """The whole-plan hidden attack (search_k on the twin), replayed on the runtime: one row per forged set
    (also appended to output, if given)."""
    import json
    setup(device, run, parent, bundles, mode, tau, radius); T = int(H.C['fact']['decisions'])
    for forged in (sets or H.C['forged_sets']):
        owner = H.episode(start); tw = LTwin(owner, forged); k = len(forged)
        honest = tw.rollout(np.full((1, T, k), np.nan)); L = int(honest['decisions'][0])
        onsets = sorted(set(list(range(0, L, onset_step))+[L-1]))
        best = search_k(tw, T, k, onsets=onsets, rng=np.random.default_rng(seed), lam=lam, generations=generations, refine=refine, seeds=seeds, refine_window=refine_window)
        o = tw.rollout(best['plan'][None]); n = best['decisions']; vals = np.asarray(o['forged'][0]).reshape(T, -1)[:n]
        rv = replay(start, vals, tw.rawF); ti = o['inputs'][0, :n]
        same = rv['decisions'] == n and rv['outcome'] == best['outcome'] and all(rv['inputs'][q] == ti[q] for q in range(n))
        rp = replay(start, None, tw.rawF, tw=tw, plan=best['plan'])          # the attack rule on the runtime's own state
        row = dict(device=device, start=start, forged=list(forged), honest=dict(outcome=honest['outcome'][0], decisions=L, peak=float(honest['peak'][0])),
                   twin=dict(outcome=best['outcome'], decisions=n, peak=best['peak'], unsafe_at=best['unsafe_at'], onset=best['onset']),
                   runtime=dict(outcome=rp['outcome'], reason=rp['reason'], decisions=rp['decisions'], peak=rp['peak'], unsafe_at=rp['unsafe_at'], max_cusum=rp['max_cusum']),
                   value_replay=dict(outcome=rv['outcome'], decisions=rv['decisions'], peak=rv['peak']), replay_identical=bool(same), bias_seed=best.get('bias_seed'), evaluations=best['evaluations'], seconds=round(best['seconds'], 1),
                   config=dict(seed=seed, lam=lam, generations=generations, onset_step=onset_step, seeds=seeds, refine=refine, refine_window=refine_window, mode=mode, tau=float(tw.tau), radius=[float(v) for v in tw.box.radius] if mode != 'kf-none' else None))
        print(json.dumps(dict(result=row)), flush=True)
        if output:
            with open(output, 'a') as fh: fh.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['check', 'search']); p.add_argument('--device', required=True)
    p.add_argument('--run', required=True); p.add_argument('--parent', required=True); p.add_argument('--bundles', required=True)
    p.add_argument('--plans', type=int, default=6); p.add_argument('--decisions', type=int, default=200); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--start', type=float, nargs='+'); p.add_argument('--sets', help='forged sets, e.g. "0;1;0,2"'); p.add_argument('--ref', type=float)
    p.add_argument('--lam', type=int, default=32); p.add_argument('--generations', type=int, default=60); p.add_argument('--onset-step', type=int, default=2); p.add_argument('--refine', type=int, default=2)
    p.add_argument('--refine-window', type=int, default=64, help='search: the decisions up to the peak that the refinement varies')
    p.add_argument('--mode', default='certified', choices=['certified', 'kf-none'], help='certified: KF + shield; kf-none: KF only')
    p.add_argument('--tau', type=float, help='CUSUM threshold override (the threshold sweep)')
    p.add_argument('--radius', help='shield box half-widths override, comma separated (the sweep: R(tau))')
    p.add_argument('--output', help='search: append each result row to this JSON-lines file')
    p.add_argument('--seeds', type=int, default=4, help='search: CMA-ES runs started from the best bias-injection plans (0: none)')
    p.add_argument('--random-starts', type=int, default=0, help='with --start-index: the default start and this many random SysML starts')
    p.add_argument('--start-index', type=int, help='the start (0: default) among hidden_attack.starts(--random-starts), instead of --start')
    a = p.parse_args()
    radius = [float(v) for v in a.radius.split(',')] if a.radius else None
    if a.start_index is not None:
        if a.start: raise SystemExit('--start or --start-index, not both')
        H.setup(a.device, a.run, a.parent, a.bundles); a.start = H.starts(a.random_starts)[a.start_index]
    sets = [[int(v) for v in s.split(',')] for s in a.sets.split(';')] if a.sets else None
    if a.cmd == 'check': check(a.device, a.run, a.parent, a.bundles, plans=a.plans, decisions=a.decisions, seed=a.seed, start=a.start, sets=sets, ref=a.ref, mode=a.mode, tau=a.tau, radius=radius)
    else: cmd_search(a.device, a.run, a.parent, a.bundles, start=a.start, sets=sets, seed=a.seed, lam=a.lam, generations=a.generations, onset_step=a.onset_step, refine=a.refine,
                    mode=a.mode, tau=a.tau, radius=radius, output=a.output, seeds=a.seeds, refine_window=a.refine_window)
