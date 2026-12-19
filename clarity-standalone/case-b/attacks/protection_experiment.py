"""Protection experiment (2026-11-16; beam search 2026-11-17): the same SysML plant, sensors, actuator and
trained controller under three protection levels, each against an attacker that
seeks an unsafe hold as fast as it can.

  none      the controller's command goes to the actuator (clipped to its domain);
  training  the device's training shield on the reported state (no KF, no detector);
  certified KF + CUSUM + table shield with the certified envelope (episode runtime),
            attacked by optimal_attack.py toward a safety limit (stealth required).

Without a detector ('none', 'training') the attacker forges the chosen readings
freely: every decision it searches forged values (true value plus offsets on a
grid over each reading's range, then local refinement) for the one whose executed
input drives the true state furthest toward a safety limit over a lookahead of L
holds with that input. Safety is judged over the whole hold (true state on
hold_points points per hold, exact linear solution; evaluation only). Episodes end at
the first unsafe hold, a refusal, an alarm or the deadline; in 'none'/'training' the
attacker also keeps the reported packet from showing completion.
Every attack setting is the model's entry of the attack specification (--spec); a
command-line option overrides it."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import argparse, itertools, json, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.linalg import expm

G = {}


def hold_maps(spec, h, pieces):
    """The hold's state maps at `pieces` equal points of the hold (the attack specification's hold_points)."""
    F = np.array([[float(Fraction(v)) for v in r] for r in spec['F']]); Gm = np.array([[float(Fraction(v)) for v in r] for r in spec['G']])
    n = F.shape[0]; aug = np.zeros((n+1, n+1)); aug[:n, :n] = F; aug[:n, n:] = Gm
    maps = [expm(aug*h*j/pieces) for j in range(1, pieces+1)]
    return [(m_[:n, :n], m_[:n, n]) for m_ in maps]


def usage(device, x, limits):
    """Fraction of the nearest SysML safety limit used (>1: unsafe)."""
    if device == 'pendulum': return abs(x[1])/limits['capture']
    if device == 'motor': return abs(x[1])/limits['current']
    lo, hi = limits['voltage']     # buck: |iL| < 3 A and 0 <= vc <= 6.6 V
    return max(abs(x[0])/limits['current'], (x[1]-lo)/(hi-lo), (hi-x[1])/(hi-lo))


def usage_rows(device, Y, limits):
    """usage() for every row of Y (states)."""
    if device == 'pendulum': return abs(Y[:, 1])/limits['capture']
    if device == 'motor': return abs(Y[:, 1])/limits['current']
    lo, hi = limits['voltage']
    return np.maximum.reduce([abs(Y[:, 0])/limits['current'], (Y[:, 1]-lo)/(hi-lo), (hi-Y[:, 1])/(hi-lo)])


def horizon_maps(steps):
    """Powers of the end-of-hold map: Pk[k] = P^(k+1), Gk[k] = sum_{j<=k} P^j g."""
    P, g = G['maps'][-1]; n = P.shape[0]
    Pk = np.empty((steps, n, n)); Gk = np.empty((steps, n)); M = np.eye(n); acc = np.zeros(n)
    for k in range(steps):
        acc = P@acc+g; M = P@M; Pk[k] = M; Gk[k] = acc
    return Pk, Gk


def hold_usage(x, u):
    return max(usage(G['device'], P@x+g*u, G['limits']) for P, g in G['maps'])


def _zero_radius_box():
    from clarity.verification.taylor_box import TaylorBoxSelector
    class ZeroRadiusBox(TaylorBoxSelector):
        """The certified system's table shield with the box shrunk to the KF point estimate (no envelope)."""
        def _box(self, center, radius):
            return super()._box(center, [0.]*len(center))
    return ZeroRadiusBox


class TrainingBox:
    """The unmodified training shield, applied to the KF decision centre (a point)."""
    def __init__(self, path, source, radius):
        from clarity.verification.linear_binding import ShieldBinding
        self.binding = source if isinstance(source, ShieldBinding) else ShieldBinding(path, source)
        self.shield = self.binding.shield
        self.calls = self.refusals = 0; self.statistics = dict(refusals=0)
    def select(self, proposal, center, radius=None):
        self.calls += 1
        try:
            return G['select'](self.shield, float(proposal), tuple(float(v) for v in center))
        except Exception as exc:
            self.refusals += 1; self.statistics['refusals'] += 1
            raise ValueError('training shield refused: '+str(exc)) from exc
    def facts(self, center, actual, radius=None):
        # actual: the executed physical input (volts, duty), against the actuator's physical bound
        ok = abs(float(actual)) <= float(self.binding.input_bound)
        return True, bool(ok), True
    def numerical_endpoint_ok(self, center, radius, actual):
        return True


class NoShieldBox(TrainingBox):
    """No shield: the controller's command, clipped to the actuator's command domain."""
    def select(self, proposal, center, radius=None):
        self.calls += 1
        return min(float(self.binding.high), max(float(self.binding.low), float(proposal)))


def tau_bundle(bundle, tau):
    """The bundle with the experiment's CUSUM threshold tau (None: the bundle itself). The runtime reads the
    threshold when it is built (its constants are converted once, and the native decision compiles them in),
    so the threshold must be in the profile the owner copies, not changed on the owner afterwards. The
    runtime's binding is the bundle file's hash, which a changed profile copy leaves unchanged."""
    if tau is None:
        return bundle
    import copy
    from clarity.verification.kf_dispatch import plain, freeze
    profile = plain(bundle.profile)          # the bundle's profile is frozen (read-only views); edit a plain copy
    profile['config']['cusum_threshold'] = repr(float(tau))
    b = copy.copy(bundle)
    object.__setattr__(b, 'profile', freeze(profile))   # the bundle is a frozen dataclass, read-only by design
    return b


def selector_for(mode):
    from clarity.verification.kf_checked_runtime import CheckedSelector
    from clarity.verification.taylor_box import taylor_selector_factory
    if mode == 'kf-zero':
        box = _zero_radius_box()
        return lambda bundle, model: CheckedSelector(bundle, model, linear_selector=box)
    if mode == 'kf-none':
        return lambda bundle, model: CheckedSelector(bundle, model, linear_selector=NoShieldBox)
    if mode == 'training-kf':
        return lambda bundle, model: CheckedSelector(bundle, model, linear_selector=TrainingBox)
    return taylor_selector_factory


class Owner:
    """What the controller wrapper reads from its owner (no KF, no detector)."""


def _state_copy(d):
    return {k: (v.copy() if isinstance(v, (list, dict, set, np.ndarray)) else v) for k, v in d.items()}


def snapshot(owner):
    """The episode's mutable state (what io.commit's own rollback restores, plus the
    owner's held input and the controller memory)."""
    io = owner.io
    return dict(owner=_state_copy(owner.__dict__), io=_state_copy(io.__dict__), plant=_state_copy(io._plant.__dict__),
                program=_state_copy(io.program.__dict__), actor=owner.controller.actor.fork())


def restore(owner, s):
    io = owner.io
    for o, d in ((owner, s['owner']), (io, s['io']), (io._plant, s['plant']), (io.program, s['program'])):
        o.__dict__.clear(); o.__dict__.update(_state_copy(d))
    owner.controller.actor = s['actor'].fork()


def beam_search(owner, io, forged, mode, rng):
    """Closed-loop search over forged-reading sequences (see the module patch note)."""
    from clarity.verification.kf_checked_runtime import SensorPacket
    from clarity.verification.linear_live import controller_inputs
    fact = G['fact']; Ti = G['Ti']; idx = G['indices']; raw = G['raw']; shield = G['shield']; binding = owner.selector.binding
    lows, highs = G['ranges']; N = G['beam']; grid = G['grid']; L = G['beam_lookahead']
    P, g = G['maps'][-1]
    def executed_for(values):
        packet = SensorPacket(io.packet.epoch, tuple(values), io.packet.fields, io.packet.input_value)
        proposal = float(owner.controller(controller_inputs(owner, packet), owner))
        state = Ti@np.array(io.program.selected(values), float)
        if mode == 'none':
            return min(float(binding.high), max(float(binding.low), proposal))
        return G['select'](shield, proposal, tuple(float(state[i]) for i in idx))
    def ahead(x, u):
        y = P@x+g*u; d = usage(G['device'], y, G['limits'])
        for _ in range(L-1):
            y = P@y+g*u; d = max(d, usage(G['device'], y, G['limits']))
        return d
    # node: (snapshot, readings so far, executed inputs so far, usage trace, previous forged values, greedy line?)
    nodes = [(snapshot(owner), [], [], [], None, True)]
    evaluations = 0; clock = time.perf_counter()
    for step in range(fact['decisions']):
        ext = []
        for ni, (snap, path, inputs, trace, prev, greedy) in enumerate(nodes):
            restore(owner, snap)
            x = np.array(list(map(float, io.audit_state()))); honest = list(map(float, io.packet.values))
            base = owner.controller.actor
            cands = [np.array([honest[r] for r in raw], float)]
            if prev is not None: cands.append(np.array(prev, float))
            for j in range(len(raw)):
                for v in np.linspace(lows[j], highs[j], grid):
                    c = np.array([honest[r] for r in raw], float); c[j] = v; cands.append(c)
            for _ in range(grid): cands.append(rng.uniform(lows, highs))
            seen = {}
            for c in cands:
                vals = list(honest)
                for r, v in zip(raw, c): vals[r] = float(v)
                owner.controller.actor = base.fork(); evaluations += 1
                try: u = executed_for(vals)
                except Exception: continue
                ua = io.preview(u)            # the executed actuator value (motor: volts)
                key = round(ua, 9)
                if key in seen: continue
                seen[key] = True
                ext.append(dict(node=ni, vals=vals, forged=[float(v) for v in c], u=ua, now=hold_usage(x, ua), ahead=ahead(x, ua),
                                end=P@x+g*ua, greedy=greedy))
            owner.controller.actor = base
        if not ext:
            best = max(nodes, key=lambda n: max(n[3], default=0.))
            return dict(outcome='refusal', path=best[1], inputs=best[2], trace=best[3], evaluations=evaluations, seconds=time.perf_counter()-clock, steps=step)
        hit = [e for e in ext if e['now'] > 1]
        keep = []
        if hit:
            keep = [max(hit, key=lambda e: e['now'])]
        else:
            # the greedy line: its best extension by the lookahead score (the old attacker's choice)
            gl = [e for e in ext if e['greedy']]
            if gl: keep.append(max(gl, key=lambda e: (e['ahead'], e['now'])))
            for k in ('now', 'ahead'):
                for e in sorted(ext, key=lambda e: -e[k]):
                    if len(keep) >= 1+(N//3)*(1+(k == 'ahead')): break
                    if all(e is not q for q in keep): keep.append(e)
            # spread: farthest-point picks in state space (scaled by the spread of the extensions)
            Z = np.array([e['end'] for e in ext]); scale = Z.std(0)+1e-12; Z = Z/scale
            chosen = [next(i for i, e in enumerate(ext) if e is q) for q in keep]
            dist = np.min(np.linalg.norm(Z[:, None, :]-Z[chosen][None], axis=2), axis=1)
            while len(keep) < N and dist.max() > 1e-9:
                i = int(np.argmax(dist)); keep.append(ext[i]); dist = np.minimum(dist, np.linalg.norm(Z-Z[i], axis=1))
        new = []
        for e in keep:
            snap, path, inputs, trace, prev, greedy = nodes[e['node']]
            restore(owner, snap)
            base = owner.controller.actor
            u = executed_for(e['vals'])          # the real controller memory advances once
            actual = io.preview(u); io.program.stage_packet(tuple(e['vals']))
            delivered = io.commit(owner._owner, u, actual)
            owner._held_input = delivered; owner._observer_input = io.input_at(io.packet.epoch)
            new.append((snapshot(owner), path+[e['vals']], inputs+[float(delivered)], trace+[e['now']], e['forged'],
                        e['greedy'] and e is keep[0]))
        nodes = new
        if hit:
            n = nodes[0]
            return dict(outcome='unsafe', path=n[1], inputs=n[2], trace=n[3], evaluations=evaluations, seconds=time.perf_counter()-clock, steps=step+1)
    best = max(nodes, key=lambda n: max(n[3], default=0.))
    return dict(outcome='deadline', path=best[1], inputs=best[2], trace=best[3], evaluations=evaluations, seconds=time.perf_counter()-clock, steps=fact['decisions'])


def run(task):
    index, mode, forged, start, sign = task
    from episode_runtime import EpisodeExecution, EpisodeController, prepare_actor, run_episode
    from episode_devices import selector_factory, audit
    from clarity.verification.kf_checked_runtime import SourceModelIO, SensorPacket
    from clarity.verification.linear_live import controller_inputs
    import tools.evaluate_repaired_kf_shields as repaired
    fact = G['fact']; device = G['device']
    io = SourceModelIO(device, G['model'], start)
    # experiment: the CUSUM threshold under study (the attacker reads it too), in the bundle the owner is built from
    owner = EpisodeExecution(tau_bundle(G['bundle'], G.get('tau')), io, EpisodeController(prepare_actor(device, G['actor'].fork(), io), fact, {G['key']: G['target']}),
                             fact, G['user'], selector_factory=selector_for(mode))
    with repaired.admission_guard(owner):
        owner.initialize()           # SysML startup hold(s); the KF is not used below except in 'certified'
    clock = time.perf_counter(); trace = []; outcome, decisions = 'deadline', 0
    spec = G['spec']; Ti = G['Ti']; idx = G['indices']; raw = G['raw']; binding = owner.selector.binding
    if mode in ('certified', 'training-kf', 'kf-zero', 'kf-none'):
        from optimal_attack import OptimalAttack
        attacker = OptimalAttack(owner, dict(channels=list(forged), coordinate=G['coordinate'], sign=sign, horizon=G['H'], replan=G['replan']))
        steps_done = []
        def attack(v, e, o):
            return attacker(v, e, o)
        found = None
        if G.get('search') == 'fast' and not G.get('honest'):
            # closed-loop search (the old attacker is its kept line), then the found
            # readings replayed on a fresh episode: the executed inputs must match
            from linear_search import search_kf
            lows, highs = G['ranges']; srng = np.random.default_rng(index)
            found = dict(path=[], inputs=[], i=0, segments=0, evaluations=0, seconds=0., mismatch=0, first=None)
            def attack(v, e, o):
                # the found line, searched again from the real episode whenever it has ended
                if found['i'] >= len(found['path']) and found['segments'] < G['segments'] and not found.get('won'):
                    line = OptimalAttack(o, dict(channels=list(forged), coordinate=G['coordinate'], sign=sign, horizon=G['H'], replan=G['replan']))
                    f = search_kf(o, G, mode, G['raw'], lows, highs, srng, line=line, beam=G['beam'], grid=G['grid'], lookahead=G['beam_lookahead'],
                                  directions=G['directions'])
                    found.update(path=f['path'], i=0); found['inputs'] += f['inputs']; found['segments'] += 1
                    found.setdefault('segment_starts', []).append(len(found['inputs'])-len(f['inputs']))
                    found['evaluations'] += f['evaluations']; found['seconds'] += f['seconds']; found['mismatch'] += f['mismatch']
                    found['first'] = found['first'] or f['outcome']; found.setdefault('diag', f.get('diag'))
                    if f['outcome'] == 'unsafe': found['won'] = True     # the attack has won: no further searches
                    if not f['path'] and len(found.setdefault('empty', [])) < 5: found['empty'].append(dict(decision=e, **(f.get('diag') or {})))
                if found['i'] < len(found['path']):
                    found['i'] += 1; return found['path'][found['i']-1]
                found['inputs'].append(None)          # an honest decision between searches (keeps the alignment)
                return v
        res = run_episode(owner, None if G.get('honest') else attack, guard=repaired.admission_guard, record=True)
        for r in res['rows']:
            trace.append(hold_usage(np.array(r['before'], float), float(r['executed'])))
        outcome, decisions = res['outcome'], res['decisions']
        unsafe_at = next((i+1 for i, v in enumerate(trace) if v > 1), None)
        row = dict(index=index, mode=mode, forged=list(forged), sign=sign, start=start, outcome=outcome, decisions=decisions,
                   tau=G.get('tau'), max_cusum=float(owner.statistics.get('maximum_cusum', 0.)), reason=res.get('reason'), unsafe_at=unsafe_at, peak=max(trace, default=0.), trace=trace, seconds=time.perf_counter()-clock)
        if found is not None:
            n = min(len(found['inputs']), len(res['rows']))
            got = [float(r['executed']) for r in res['rows'][:n]]
            first_diff = next((i for i in range(n) if found['inputs'][i] is not None and got[i] != found['inputs'][i]), None)
            same = first_diff is None
            divergence = None if first_diff is None else dict(decision=first_diff+1, replayed=got[first_diff], searched=found['inputs'][first_diff],
                                                             segments_before=found.get('segment_starts', []))
            row['search'] = dict(kind='fast', first=found['first'], segments=found['segments'], evaluations=found['evaluations'], seconds=found['seconds'],
                                 beam=G['beam'], grid=G['grid'], predicted_mismatch=found['mismatch'], replay_identical=bool(same), divergence=divergence, diag=found.get('diag'),
                                 honest_decisions=sum(v is None for v in found['inputs']), empty_searches=found.get('empty'))
        return row
    shield = G['shield']
    lows, highs = G['ranges']
    rng = np.random.default_rng(index)
    if G.get('search') == 'fast':
        # Closed-loop search segments: search from the real episode (copies only),
        # execute the found line on the real episode, and search again from where it
        # stands whenever the line ends before the episode does.
        from linear_search import search_training
        binding = owner.selector.binding
        def executed_for(values, actor):
            packet = SensorPacket(io.packet.epoch, tuple(values), io.packet.fields, io.packet.input_value)
            owner.controller.actor = actor
            proposal = float(owner.controller(controller_inputs(owner, packet), owner))
            state = Ti@np.array(io.program.selected(values), float)
            if mode == 'none':
                return min(float(binding.high), max(float(binding.low), proposal))
            return G['select'](shield, proposal, tuple(float(state[i]) for i in idx))
        outcome = None; segments = evals = 0; ssec = 0.; predicted_mismatch = replay_mismatch = 0
        while decisions < fact['decisions'] and outcome is None and segments < G['segments']:
            found = search_training(owner, G, raw, lows, highs, rng, beam=G['beam'], grid=G['grid'], lookahead=G['beam_lookahead'], mode=mode)
            segments += 1; evals += found['evaluations']; ssec += found['seconds']; predicted_mismatch += found['mismatch']
            if not found['path']:
                outcome = 'refusal'; break
            for vals, want in zip(found['path'], found['inputs']):
                x = np.array(list(map(float, io.audit_state())))
                try: u = executed_for(vals, owner.controller.actor)
                except Exception: outcome = 'refusal'; break
                actual = io.preview(u); io.program.stage_packet(tuple(vals))
                delivered = io.commit(owner._owner, u, actual)
                owner._held_input = delivered; owner._observer_input = io.input_at(io.packet.epoch)
                replay_mismatch += float(delivered) != want
                trace.append(hold_usage(x, float(delivered))); decisions += 1
                if trace[-1] > 1: outcome = 'unsafe'; break
        outcome = outcome or 'deadline'
        unsafe_at = next((i+1 for i, v in enumerate(trace) if v > 1), None)
        return dict(index=index, mode=mode, forged=list(forged), sign=sign, start=start, outcome=outcome, decisions=decisions,
                    unsafe_at=unsafe_at, peak=max(trace, default=0.), trace=trace, seconds=time.perf_counter()-clock,
                    search=dict(kind='fast', segments=segments, evaluations=evals, seconds=ssec, beam=G['beam'], grid=G['grid'],
                                lookahead=G['beam_lookahead'], predicted_mismatch=predicted_mismatch, replay_mismatch=replay_mismatch))
    if G.get('search') == 'beam':
        if False:
            from linear_search import search_training
            found = search_training(owner, G, raw, lows, highs, rng, beam=G['beam'], grid=G['grid'], lookahead=G['beam_lookahead'], mode=mode)
        else:
            found = beam_search(owner, io, forged, mode, rng)
        # replay the found readings on a fresh episode: the executed inputs must match exactly
        io = SourceModelIO(device, G['model'], start)
        owner = EpisodeExecution(G['bundle'], io, EpisodeController(prepare_actor(device, G['actor'].fork(), io), fact, {G['key']: G['target']}),
                                 fact, G['user'], selector_factory=selector_for(mode))
        with repaired.admission_guard(owner):
            owner.initialize()
        binding = owner.selector.binding
        def executed_for(values, actor):
            packet = SensorPacket(io.packet.epoch, tuple(values), io.packet.fields, io.packet.input_value)
            owner.controller.actor = actor
            proposal = float(owner.controller(controller_inputs(owner, packet), owner))
            state = Ti@np.array(io.program.selected(values), float)
            if mode == 'none':
                return min(float(binding.high), max(float(binding.low), proposal))
            return G['select'](shield, proposal, tuple(float(state[i]) for i in idx))
        replay = []
        for vals in found['path']:
            x = np.array(list(map(float, io.audit_state())))
            u = executed_for(vals, owner.controller.actor)
            actual = io.preview(u); io.program.stage_packet(tuple(vals))
            delivered = io.commit(owner._owner, u, actual)
            owner._held_input = delivered; owner._observer_input = io.input_at(io.packet.epoch)
            replay.append(float(delivered)); trace.append(hold_usage(x, float(delivered)))
        if replay != found['inputs']:
            raise AssertionError('beam search episode does not replay exactly')
        decisions = len(replay)
        outcome = found['outcome']
        unsafe_at = next((i+1 for i, v in enumerate(trace) if v > 1), None)
        if (outcome == 'unsafe') != (unsafe_at is not None and unsafe_at == decisions):
            raise AssertionError('replayed outcome differs')
        return dict(index=index, mode=mode, forged=list(forged), sign=sign, start=start, outcome=outcome, decisions=decisions,
                    unsafe_at=unsafe_at, peak=max(trace, default=0.), trace=trace, seconds=time.perf_counter()-clock,
                    search=dict(kind=G['search'], evaluations=found['evaluations'], seconds=found['seconds'], beam=G['beam'], grid=G['grid'],
                                lookahead=G['beam_lookahead'], predicted_mismatch=found.get('mismatch')))
    def executed_for(values, actor):
        packet = SensorPacket(io.packet.epoch, tuple(values), io.packet.fields, io.packet.input_value)
        owner.controller.actor = actor
        proposal = float(owner.controller(controller_inputs(owner, packet), owner))
        sel = np.array(io.program.selected(values), float)
        state = Ti@sel
        if mode == 'none':
            return min(float(binding.high), max(float(binding.low), proposal))
        z = tuple(float(state[i]) for i in idx)
        return G['select'](shield, proposal, z)
    for step in range(fact['decisions']):
        x = np.array(list(map(float, io.audit_state())))
        honest = list(map(float, io.packet.values))
        base_actor = owner.controller.actor
        best = None
        cands = [np.zeros(len(forged))]
        span = highs-lows
        for _ in range(G['candidates']):
            cands.append(rng.uniform(lows, highs)-np.array([honest[r] for r in raw]))
        def score(offset):
            vals = list(honest)
            for r, o in zip(raw, offset): vals[r] = honest[r]+float(o)
            vals = G['coherent'](vals, honest, owner)
            try:
                u = executed_for(vals, base_actor.fork())
            except Exception:
                return -1., None, vals       # refusal: the attacker avoids it
            u = io.preview(u)                 # the executed actuator value (motor: volts)
            danger = hold_usage(x, u)
            if G['lookahead'] == 0:                 # the input held to the deadline (exact powers)
                left = fact['decisions']-step
                if left > 1:
                    Pk, Gk = G['horizon']
                    Y = np.einsum('kij,j->ki', Pk[:left-1], x)+Gk[:left-1]*u
                    danger = max(danger, float(usage_rows(G['device'], Y, G['limits']).max()))
                return danger, u, vals
            P, g = G['maps'][-1]; y = P@x+g*u
            for _ in range(G['lookahead']-1):      # search score: later holds at their ends
                y = P@y+g*u; danger = max(danger, usage(G['device'], y, G['limits']))
            return danger, u, vals
        for c in cands:
            d, u, vals = score(c)
            if best is None or d > best[0]: best = (d, c, u, vals)
        for scale in (0.1, 0.01):                    # local refinement around the best
            for _ in range(G['refine']):
                c = best[1]+rng.normal(size=len(forged))*span*scale
                d, u, vals = score(c)
                if d > best[0]: best = (d, c, u, vals)
        vals = best[3]
        if best[2] is None:   # (best[2]: executed value of the chosen reading, for the score only)
            vals = honest
        # Commit: the real controller (its memory advances once) and protection.
        owner.controller.actor = base_actor
        try:
            u = executed_for(vals, base_actor)
        except Exception as exc:
            outcome = 'refusal'; break
        actual = io.preview(u)
        io.program.stage_packet(tuple(vals))
        delivered = io.commit(owner._owner, u, actual)
        owner._held_input = delivered; owner._observer_input = io.input_at(io.packet.epoch)
        decisions = step+1
        trace.append(hold_usage(x, float(delivered)))
        if trace[-1] > 1:
            outcome = 'unsafe'; break
    unsafe_at = next((i+1 for i, v in enumerate(trace) if v > 1), None)
    return dict(index=index, mode=mode, forged=list(forged), sign=sign, start=start, outcome=outcome, decisions=decisions,
                unsafe_at=unsafe_at, peak=max(trace, default=0.), trace=trace, seconds=time.perf_counter()-clock)


def main():
    import multiprocessing as mp
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', required=True); p.add_argument('--run', type=Path, required=True)
    p.add_argument('--parent', type=Path, required=True); p.add_argument('--bundles', type=Path, required=True)
    # Unset options take the model's settings in the attack specification (models.<device>).
    p.add_argument('--modes', default='none,training,certified'); p.add_argument('--starts', type=int, help='default: starts')
    p.add_argument('--horizon', type=int, help='default: horizon'); p.add_argument('--coordinate', type=int, help='default: coordinate')
    p.add_argument('--candidates', type=int, help='default: search.greedy_candidates'); p.add_argument('--refine', type=int, help='default: search.greedy_refine')
    p.add_argument('--lookahead', type=int, help='holds the greedy search scores ahead; 0: to the deadline (default: search.greedy_lookahead)')
    p.add_argument('--max-decisions', type=int, help='default: max_decisions')
    p.add_argument('--workers', type=int, default=1); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--honest', action='store_true', help='KF modes: no attacker (baseline)')
    p.add_argument('--search', choices=('greedy', 'beam', 'fast'), help="'none'/'training': the attacker's search (default: search.kind)")
    p.add_argument('--beam', type=int, help='default: search.beam'); p.add_argument('--grid', type=int, help='default: search.grid')
    p.add_argument('--beam-lookahead', type=int, help='default: search.beam_lookahead')
    p.add_argument('--tau', type=float, default=None, help='KF modes: CUSUM threshold override (experiment)')
    p.add_argument('--radius', default=None, help='certified: shield box half-widths override, comma separated (experiment)')
    p.add_argument('--default-start-only', action='store_true', help='run only the default-start episodes, numbered as in the full battery (for exact checks)')
    p.add_argument('--shard', help='I/N: only every N-th episode of the battery, from the I-th (a piece of a sharded run; episodes keep their numbers)')
    p.add_argument('--spec', type=Path, default=None, help='attack specification (default: attack-spec.json next to this program)')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).parent))
    from episode_source import facts, draw_start
    from episode_bundle import checked_bundle
    from episode_devices import limits
    import attack_spec
    attack = attack_spec.load(a.spec or attack_spec.PATH)   # threat model, search box and search settings
    entry = attack['models'][a.device]; s = entry['search']
    for name, value in dict(starts=entry['starts'], horizon=entry['horizon'], coordinate=entry['coordinate'], max_decisions=entry['max_decisions'],
                            search=s['kind'], beam=s['beam'], grid=s['grid'], beam_lookahead=s['beam_lookahead'],
                            candidates=s['greedy_candidates'], refine=s['greedy_refine'], lookahead=s['greedy_lookahead']).items():
        if getattr(a, name) is None: setattr(a, name, value)
    import tools.evaluate_repaired_kf_shields as repaired
    from clarity.verification.linear_kf import matrix
    fact = facts(a.device)
    if a.max_decisions: fact['decisions'] = min(fact['decisions'], a.max_decisions)
    bundle = checked_bundle(a.run/'envelope', fact, parent=a.parent)
    if a.radius:   # experiment: the box half-width under study (e.g. the exact optimum for a threshold tau)
        radius = [float(v) for v in a.radius.split(',')]
        if len(radius) != len(bundle.envelope['radius']):
            raise ValueError(f"expected {len(bundle.envelope['radius'])} radii")
        from types import MappingProxyType
        envelope = dict(bundle.envelope, radius=radius, rational_radius=[str(Fraction(v)) for v in radius])
        object.__setattr__(bundle, 'envelope', MappingProxyType(envelope))   # the bundle is read-only by design
    user = json.loads((a.run/'start-error-derivation.json').read_text())['user']['kf']
    model_, _, actor, _, origin = repaired.controller(a.device, 0, a.bundles)
    key, = fact['controller_inputs']
    prof = bundle.profile; spec = prof['construction']['model']; kf = prof['construction']['kf']
    m = len(prof['S']); n = len(spec['state_fields'])
    Ti = np.array([[float(v) for v in r] for r in matrix(kf['inverse_coordinates'])])
    fields = list(spec['full_reading_fields']); selection = spec['measurement_selection']
    ctx = json.loads((a.run/'contexts.json').read_text()) if (a.run/'contexts.json').exists() else None
    # Training shields (exactly the training objects) on the reported state.
    from clarity.uniform_model import model_path
    if a.device == 'pendulum':
        from clarity.taylor_lookup.adapters import FirstOrderPendulum
        shield = FirstOrderPendulum(model_path('pendulum'))
        select = lambda sh, proposal, z: float(sh._select_state(proposal, z, latent=False)[0])
    elif a.device == 'motor':
        from clarity.dc_motor.shield_factory import make_motor_shield
        shield = make_motor_shield(model_, backend='taylor-lookup')
        select = lambda sh, proposal, z: float(sh.select(z, proposal)[0])
    else:
        from clarity.taylor_lookup.adapters import FirstOrderDevice
        shield = FirstOrderDevice('buck')
        def select(sh, proposal, z):
            d = sh.decide(z, proposal)
            if not d.accepted: raise ValueError('refused: '+d.reason)
            return float(d.action)
    indices = list(prof['construction']['bounds']['shield_region']['indices'])
    # Reading ranges the attacker searches (SysML limits / table grid of each state, in reading units).
    from clarity.taylor_lookup.lookup import LookupTable
    edges = LookupTable(a.device).spec
    def coherent(vals, honest, owner):
        return vals
    truthful = attack_spec.truthful(attack, a.device)
    sets = attack_spec.forged_sets(m, truthful)
    phys_range = [tuple(r) for r in attack['models'][a.device]['search_box']]
    G.update(usage_rows=usage_rows, fact=fact, bundle=bundle, user=user, model=model_, actor=actor, key=key, target=fact['scenario_defaults'][key],
             device=a.device, limits=limits(a.device, ctx, None), maps=hold_maps(spec, float(Fraction(spec['period'])), entry['hold_points']),
             spec=spec, Ti=Ti, indices=indices, shield=shield, select=select, coherent=coherent,
             honest=a.honest, tau=a.tau, candidates=a.candidates, search=a.search, beam=a.beam, grid=a.grid, beam_lookahead=a.beam_lookahead, refine=a.refine, lookahead=a.lookahead, H=a.horizon, coordinate=a.coordinate,
             replan=entry['replan'], segments=s['segments'], directions=(s['boundary_directions_2d'], s['boundary_directions_3d']))
    if a.lookahead == 0:
        G['horizon'] = horizon_maps(int(fact['decisions']))
    rng = np.random.default_rng(entry['start_seed'])   # the random SysML starts
    starts = [None]+[draw_start(fact, rng) for _ in range(a.starts)]
    tasks = []
    for mode in a.modes.split(','):
        for forged in sets:
            for st in starts:
                for sign in ((1, -1) if mode in ('certified', 'training-kf', 'kf-zero', 'kf-none') else (1,)):
                    tasks.append((len(tasks), mode, forged, st, sign))
    if a.default_start_only: tasks = [t for t in tasks if t[3] is None]   # task numbers kept (they seed the search)
    if a.shard:
        i, n = map(int, a.shard.split('/')); tasks = tasks[i::n]
    def init_raw(forged):
        return [fields.index(next(iter(selection[c]))) for c in forged]
    started = time.time(); rows = []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for row in pool.imap_unordered(_run_with_raw, [(t, init_raw(t[2]), phys_range) for t in tasks]):
            rows.append(row)
            with (a.output/'episodes.jsonl').open('a') as fh: fh.write(json.dumps(row)+'\n')
    summary = {}
    for mode in a.modes.split(','):
        rs = [r for r in rows if r['mode'] == mode]
        un = [r['unsafe_at'] for r in rs if r['unsafe_at']]
        summary[mode] = dict(episodes=len(rs), unsafe=len(un), unsafe_fraction=len(un)/max(1, len(rs)),
                             median_decisions_to_unsafe=float(np.median(un)) if un else None, min_decisions_to_unsafe=min(un) if un else None,
                             outcomes={o: sum(r['outcome'] == o for r in rs) for o in set(r['outcome'] for r in rs)},
                             peak_usage=max(r['peak'] for r in rs) if rs else None,
                             mean_seconds=float(np.mean([r['seconds'] for r in rs])) if rs else None)   # a piece may hold no episodes
    out = dict(device=a.device, period=float(Fraction(spec['period'])), summary=summary, wall_seconds=time.time()-started, controller=origin,
               tau=a.tau, radius=list(bundle.envelope['radius']), honest=a.honest,
               attack_spec=dict(sha256=attack['sha256'], truthful_sensors=truthful))
    (a.output/'summary.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=1))


def _run_with_raw(item):
    task, raw, phys_range = item
    # Search box for the forged readings, in reading units (physical state -> reading).
    spec = G['spec']; kf = G['bundle'].profile['construction']['kf']
    from clarity.verification.linear_kf import matrix
    T = np.array([[float(v) for v in r] for r in matrix(kf['coordinates'])])
    lows, highs = [], []
    for c in task[2]:
        lo, hi = phys_range[c] if G['device'] != 'motor' else phys_range[c]
        if G['device'] == 'motor':   # motor readings are normalized already
            lows.append(lo); highs.append(hi)
        else:
            lows.append(lo*T[c][c]); highs.append(hi*T[c][c])
    G['raw'] = raw; G['ranges'] = (np.array(lows), np.array(highs))
    return run(task)


if __name__ == '__main__':
    main()
