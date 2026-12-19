"""Native protected decision of the linear models.

CLARITY_NATIVE_STEP=0 selects the Python reference path (kf_checked_runtime.ProtectedExecution);
otherwise an owner whose records the native path covers is adopted (adopt): its class becomes
the owner's class with NativeExecution in front, and its protected state lives in core.h's State,
in a NumPy array in the owner's __dict__. One decision is two native calls, step_begin (packet
checks, input history, filter, CUSUM detector, gate observe, decision centre) and step_finish
(shield, actuator, facts, gate certify, execute authorization), around the controller proposal;
the source commit (the plant) follows. The fields other code reads (cusum, alarm, estimate,
gate.state, statistics, _held_input, _observer_input, _joint_previous, _packet_epoch,
innovation_energy) are properties over that State. The native path raises the exceptions the
Python reference path raises, with the same messages."""
import ctypes as C
import math
import os
import struct
import numpy as np
from fastq import Q
from clarity.verification.kf_protocol import DispatchGate, STATE_TYPES, action_token
from clarity.verification.kf_checked_runtime import Rejected

_LIBS = {}
_CLASSES = {}
HR = 64                      # core.h's input-history ring
STATISTICS = ('dispatches', 'interventions', 'refusals', 'maximum_cusum', 'numerical_checks')
GATE_FIELDS = ('phase', 'step', 'verified', 'estimate_epoch', 'checked_epoch', 'checked_action')


def enabled(flag=None):
    if flag is not None:
        return bool(flag)
    return os.environ.get('CLARITY_NATIVE_STEP', '1') != '0'


def _errors():
    refuse = 'table shield refuses the uncertainty box: '
    return {
        'E_STALE': (Rejected, 'stale or skipped source packet'), 'E_INVALID': (Rejected, 'invalid source packet'),
        'E_POINT': (ValueError, 'nonfinite generated point operation'),
        'E_PREDICTION': (Rejected, 'prediction arithmetic enclosure exceeded'), 'E_ALARM': (Rejected, 'CUSUM alarm'),
        'E_CORRECTION': (Rejected, 'correction arithmetic enclosure exceeded'),
        'E_ACCEPT': (Rejected, 'accepted observation rejected'),
        'E_HISTORY': (Rejected, 'source input history does not contain the measurement epoch'),
        'E_OVERFLOW': (OverflowError, 'binary64 conversion overflow'),
        'E_CENTER': (ValueError, 'source decision coordinate conversion exceeded calculated arithmetic budget'),
        'E_STATE': (ValueError, refuse+'invalid physical state'), 'E_BOX': (ValueError, refuse+'invalid activation box'),
        'E_NOACTION': (ValueError, refuse+'no prepared first-order action at this state'),
        'E_DOMAIN': (ValueError, refuse+'outside prepared lookup domain'),
        'E_EMPTYLOOKUP': (ValueError, refuse+'empty lookup/allowed-control intersection'),
        'E_EMPTY': (ValueError, 'table shield: empty interval for the uncertainty box'),
        'E_REALIZE': (ValueError, 'source actuator cannot realize certified input interval'),
        'E_NOCOMMAND': (ValueError, 'no source command found inside the certified physical-input interval'),
        'E_PROPOSAL': (ValueError, 'finite proposal required'),
        'E_OUTSIDE': (ValueError, 'executed voltage outside the table interval'),
        'E_ACTION': (Rejected, 'finite action required'),
        'E_FACTS': (Rejected, 'source endpoint, actuator or whole-interval check failed'),
        'E_CERTIFY': (Rejected, 'source evidence rejected'), 'E_AUTHORIZE': (Rejected, 'commit authorization failed'),
        'E_ACTUATOR': (ValueError, None), 'E_ZERODIV': (ZeroDivisionError, 'float division by zero')}


def _library(owner):
    """(library, description) of owner's generated decision; one build per generated source."""
    from .generate import generate, build
    source, meta = generate(owner)
    hit = _LIBS.get(source)
    if hit is None:
        lib = C.CDLL(str(build(source)))
        P, D = C.c_void_p, C.c_double
        lib.step_begin.argtypes = [P]; lib.step_begin.restype = C.c_int
        lib.step_finish.argtypes = [P, D]; lib.step_finish.restype = C.c_int
        lib.step_halt.argtypes = [P]; lib.step_halt.restype = None
        lib.step_fold.argtypes = [P]; lib.step_fold.restype = None
        lib.step_fields.argtypes = []; lib.step_fields.restype = C.c_char_p
        lib.step_layout.argtypes = [P]; lib.step_layout.restype = C.c_int64
        lib.step_actuator.argtypes = [D, P]; lib.step_actuator.restype = C.c_int
        # The decision's own calls keep the GIL (no release and reacquire per call).
        held = C.PyDLL(lib._name)
        for name in ('step_begin', 'step_finish', 'step_halt', 'step_fold'):
            f = getattr(held, name); g = getattr(lib, name); f.argtypes, f.restype = g.argtypes, g.restype
        lib.held = held
        hit = _LIBS[source] = (lib, meta)
    return hit


class NativeStep:
    """The library, the State layout and the rejections of one owner's native decision (shared,
    unchanged, by the owner's copies)."""

    def __init__(self, owner):
        from .generate import CODES
        self.lib, self.meta = _library(owner)
        lib, m = self.lib, self.meta
        names = lib.step_fields().decode().split()
        offsets = (C.c_int64*len(names))()
        self.size = int(lib.step_layout(C.addressof(offsets)))
        at = dict(zip(names, map(int, offsets)))
        self.at = at
        self.n, self.f, self.sd, self.phases = m['n'], m['f'], m['sd'], list(m['phases'])
        self.horizon = int(owner.gate.horizon)
        self.gate_fields = tuple(STATE_TYPES)
        if self.gate_fields != GATE_FIELDS or [STATE_TYPES[k] for k in ('step', 'verified', 'estimate_epoch', 'checked_epoch', 'checked_action')] != \
                ['integer', 'boolean', 'integer', 'integer', 'integer']:
            raise ValueError('the native gate views are the kf_protocol state '+str(GATE_FIELDS))
        if at['after']-at['gate'] != len(self.gate_fields) or self.size != 8*(at['after']+len(self.gate_fields)):
            raise ValueError('native gate layout differs from kf_protocol.STATE_TYPES')
        if not at['est'] < at['jprev'] < at['observer_input'] < at['held_input'] < at['cusum'] < at['energy'] < at['max_cusum'] < at['center']:
            raise ValueError('native result layout changed')
        for name, value in at.items():
            setattr(self, 'o_'+name, value)
        self.idle = self.phases.index('idle')
        self.packet = struct.Struct(f'<qqqd{self.f}d')       # in_epoch, in_count, in_has_u, in_u, in_values
        self.header = struct.Struct('<qqqd')
        self.in_offset = 8*at['in_epoch']
        self.lookup = C.cast(owner.selector.box.table.lib.lookup_interval, C.c_void_p).value
        held = lib.held
        self.begin, self.finish, self.halt, self.fold = held.step_begin, held.step_finish, held.step_halt, held.step_fold
        # The decision's result, one read: est .. center (core.h State order).
        self.result = struct.Struct(f'<{at["center"]+self.sd-at["est"]}d')
        self.r_cusum, self.r_center = at['cusum']-at['est'], at['center']-at['est']
        errors = _errors(); self.errors = {}
        for i, name in enumerate(CODES):
            kind, message = errors[name]
            if message is None:
                from clarity.verification.linear_spec import actuator_program
                from clarity.verification.linear_binding import source_path
                message = actuator_program(source_path(owner.io.model))['context']+': exactly one actuator transition must be enabled'
            self.errors[i+1] = (kind, message, name)

    def fail(self, rc):
        kind, message, _ = self.errors[rc]
        return kind(message)


class _Bound:
    """Views of one State array (rebuilt when the owner's array is another one: a copy)."""
    __slots__ = ('state', 'ptr', 'd', 'q', 'u', 'b', 'table')


_UNBOUND = _Bound(); _UNBOUND.state = None


class _GateState(dict):
    """owner.gate.state: a dict whose item writes go to the native gate."""
    __slots__ = ('owner',)

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        self.owner._native_gate_load(self)


class NativeGate(DispatchGate):
    """owner.gate on the native path: the DispatchGate methods over the native gate state."""

    def __init__(self, owner):
        self.__dict__['owner'] = owner

    horizon = property(lambda self: self.owner._gate.horizon)
    binding = property(lambda self: self.owner._gate.binding)

    @property
    def state(self):
        return self.owner._native_gate_state()

    @state.setter
    def state(self, value):
        self.owner._native_gate_load(value)


class _Statistics(dict):
    """owner.statistics: the native counters, then the owner's other entries; writes go through."""
    __slots__ = ('owner',)

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        self.owner._native_statistic(key, value)

    def __delitem__(self, key):
        if key in STATISTICS: raise KeyError('native statistic '+key+' cannot be removed')
        dict.__delitem__(self, key); del self.owner.__dict__['_statistics_extra'][key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return dict.__getitem__(self, key)


def native_class(cls):
    """cls with NativeExecution in front (the same name), made once per class."""
    if issubclass(cls, NativeExecution): return cls
    hit = _CLASSES.get(cls)
    if hit is None:
        hit = _CLASSES[cls] = type(cls.__name__, (NativeExecution, cls),
                                   {'__module__': cls.__module__, '__qualname__': cls.__qualname__, '__doc__': cls.__doc__})
    return hit


def adopt(owner):
    """Move owner's protected state into a native State and put NativeExecution in front of its
    class (raises generate.Unsupported, before any change, when the records are not covered)."""
    native = NativeStep(owner)
    d = owner.__dict__
    held = {k: d.pop(k) for k in ('cusum', 'alarm', 'estimate', '_packet_epoch', '_observer_input', '_held_input',
                                  'statistics', 'innovation_energy', '_joint_previous') if k in d}
    d['_native'] = native; d['_gate'] = d.pop('gate')
    d['_native_state'] = np.zeros(native.size//8); d['_native_bound'] = _UNBOUND; d['_statistics_extra'] = {}
    owner.__class__ = native_class(type(owner))
    owner._native_rebind()
    owner._native_gate_load(d['_gate'].state)
    for key, value in held.items():
        setattr(owner, key, value)
    owner._native_history(owner._bound())
    return owner


class NativeExecution:
    """ProtectedExecution's decision on core.h (see the module docstring); ProtectedExecution's
    Python methods stay the reference path."""

    # -- the State views ------------------------------------------------------------------------
    def _bound(self):
        d = self.__dict__; b = d['_native_bound']
        if b.state is d['_native_state']: return b
        return self._native_rebind()

    def _native_rebind(self):
        d = self.__dict__; native = d['_native']; state = d['_native_state']
        b = _Bound(); b.state = state; b.ptr = state.ctypes.data
        view = memoryview(state); raw = view.cast('B')
        b.d, b.b, b.q, b.u = view, raw, raw.cast('q'), raw.cast('Q')
        b.table = self.selector.box.table           # kept alive with the pointer below
        b.u[native.o_lookup] = native.lookup; b.u[native.o_table] = b.table.handle
        b.q[native.o_binding_ok] = int(self.binding == d['_gate'].binding)
        d['_native_bound'] = b
        return b

    def _native_history(self, b):
        """The source input history (SourceModelIO._inputs: consecutive epochs up to its commits)."""
        n = self._native; n.fold(b.ptr)
        inputs = self.io._inputs; lo, hi = min(inputs), self.io.commits
        if sorted(inputs) != list(range(lo, hi+1)) or hi-lo+2 > HR:
            raise Rejected('source input history does not contain the measurement epoch')
        for epoch in range(lo, hi+1):
            b.d[n.o_hist+(epoch & (HR-1))] = float(inputs[epoch])
        b.q[n.o_hist_lo] = lo; b.q[n.o_commits] = hi

    # -- the decision ---------------------------------------------------------------------------
    def step(self, proposal=None, *, attack=None):
        b = self._bound(); native = self._native; q = b.q
        try:
            if not self.initialized:raise Rejected('initialization is required')
            gate = native.o_after if q[native.o_pending] else native.o_gate
            if q[gate] != native.idle:raise Rejected('protected execution is stopped')
            io = self.io; packet = io.packet
            values = packet.values if attack is None else tuple(map(float, attack(packet.values, q[gate+1]+1, self)))
            if io.commits != q[native.o_commits]+q[native.o_pending]:self._native_history(b)
            u = packet.input_value
            if len(values) == native.f:native.packet.pack_into(b.b, native.in_offset, packet.epoch, native.f, u is not None, 0. if u is None else u, *values)
            else:native.header.pack_into(b.b, native.in_offset, packet.epoch, len(values), u is not None, 0. if u is None else u)
            rc = native.begin(b.ptr)
            if rc:raise native.fail(rc)
            proposal = self._native_proposal(values) if proposal is None else float(proposal)
            rc = native.finish(b.ptr, proposal)
            if rc:raise native.fail(rc)
            d = b.d; action = d[native.o_action]; actual = d[native.o_actual]
            io.program.stage_packet(values)
            delivered = io.commit(self._owner, action, actual)
            if delivered is not actual and action_token(delivered) != action_token(actual):raise Rejected('executed input identity failed')
            q[native.o_pending] = 1
            r = native.result.unpack_from(b.b, 8*native.o_est)
            return dict(epoch=q[native.o_epoch], action=action, executed=delivered, estimate=r[:native.n],
                        center=r[native.r_center:], cusum=r[native.r_cusum] if q[native.o_cusum_set] else 0.)
        except Exception:
            native.halt(b.ptr)
            raise

    def _native_proposal(self, values):
        """_proposal with the source controller context remembered: SourceProgram.source_context is
        a function of the request, the scenario and the context, so a repeated triple returns (and
        stores) the same scenario and context without solving the scenario system again."""
        if self.controller is None:return 0.
        program = self.io.program
        requested = self.controller.source_context(self) if hasattr(self.controller, 'source_context') else None
        key = (tuple(requested.items()) if requested else None, tuple(program.context.items()), tuple(program.scenario.items()))
        memo = self.__dict__.setdefault('_context_memo', {})
        hit = memo.get(key)
        if hit is None:
            context = program.source_context(requested)
            if len(memo) < 64:memo[key] = (program.scenario.copy(), program.context.copy())
        else:
            program.scenario = hit[0].copy(); program.context = hit[1].copy(); context = hit[1].copy()
        return float(self.controller(program.controller_inputs(values, context), self))

    def _initialize(self):
        """ProtectedExecution._initialize on the native State, then its input history; then one
        decision on a copy of the State (discarded), so the first decision finds the code and the
        table rows of the start in the caches."""
        super()._initialize()
        b = self._bound(); self._native_history(b)
        native = self._native; packet = self.io.packet
        if len(packet.values) == native.f:
            # the reported packet is written again by the first decision
            native.packet.pack_into(b.b, native.in_offset, packet.epoch, native.f, packet.input_value is not None,
                                    packet.input_value or 0., *packet.values)
            spare = b.state.copy()
            if not native.begin(spare.ctypes.data):native.finish(spare.ctypes.data, 0.)
            native.result.unpack_from(memoryview(spare).cast('B'), 8*native.o_est)
            self.gate.state; self.statistics
        return self

    def fork_initialized_test_run(self):
        other = super().fork_initialized_test_run()
        other._native_rebind()
        return other

    # -- the fields other code reads ------------------------------------------------------------
    def _write(self):
        b = self._bound(); self._native.fold(b.ptr)
        return b

    @property
    def cusum(self):
        b = self._bound(); n = self._native
        return b.d[n.o_cusum] if b.q[n.o_cusum_set] else Q(0)

    @cusum.setter
    def cusum(self, value):
        from .generate import upper
        b = self._write(); n = self._native
        if isinstance(value, float):
            b.d[n.o_cusum] = value; b.q[n.o_cusum_set] = 1
        else:
            b.d[n.o_cusum] = upper(Q(value)); b.q[n.o_cusum_set] = int(Q(value) != 0)

    @property
    def alarm(self):
        b = self._bound(); return b.q[self._native.o_alarm] != 0

    @alarm.setter
    def alarm(self, value):
        b = self._write(); b.q[self._native.o_alarm] = int(bool(value))

    @property
    def estimate(self):
        b = self._bound(); n = self._native
        return np.array(b.d[n.o_est:n.o_est+n.n]) if b.q[n.o_est_set] else None

    @estimate.setter
    def estimate(self, value):
        b = self._write(); n = self._native
        if value is None:
            b.q[n.o_est_set] = 0; return
        value = np.asarray(value, float)
        if value.shape != (n.n,): raise ValueError('estimate dimension differs from the filter')
        b.state[n.o_est:n.o_est+n.n] = value; b.q[n.o_est_set] = 1

    @property
    def _packet_epoch(self):
        b = self._bound(); return b.q[self._native.o_packet_epoch]

    @_packet_epoch.setter
    def _packet_epoch(self, value):
        b = self._write(); b.q[self._native.o_packet_epoch] = int(value)

    @property
    def _observer_input(self):
        b = self._bound(); n = self._native
        if b.q[n.o_pending] or b.q[n.o_obs_pending]:
            return self.io.input_at(self.io.packet.epoch)      # the value _commit stores, read where it reads it
        return b.d[n.o_observer_input]

    @_observer_input.setter
    def _observer_input(self, value):
        b = self._write(); n = self._native
        b.d[n.o_observer_input] = float(value); b.q[n.o_obs_pending] = 0

    @property
    def _held_input(self):
        b = self._bound(); n = self._native
        return b.d[n.o_actual] if b.q[n.o_pending] else b.d[n.o_held_input]

    @_held_input.setter
    def _held_input(self, value):
        b = self._write(); b.d[self._native.o_held_input] = float(value)

    @property
    def _joint_previous(self):
        b = self._bound(); n = self._native
        if not b.q[n.o_jprev_set]: raise AttributeError('_joint_previous')
        return tuple(b.d[n.o_jprev:n.o_jprev+n.f])

    @_joint_previous.setter
    def _joint_previous(self, value):
        b = self._write(); n = self._native
        value = tuple(map(float, value))
        if len(value) != n.f: raise ValueError('previous packet dimension differs from the source fields')
        b.state[n.o_jprev:n.o_jprev+n.f] = value; b.q[n.o_jprev_set] = 1

    @property
    def innovation_energy(self):
        b = self._bound(); n = self._native
        if not b.q[n.o_energy_set]: raise AttributeError('innovation_energy')
        return b.d[n.o_energy]

    @innovation_energy.setter
    def innovation_energy(self, value):
        b = self._write(); n = self._native
        b.d[n.o_energy] = float(value); b.q[n.o_energy_set] = 1

    @property
    def gate(self):
        g = self.__dict__.get('_native_gate')
        if g is None or g.owner is not self:
            g = self.__dict__['_native_gate'] = NativeGate(self)
        return g

    @gate.setter
    def gate(self, value):
        if not isinstance(value, NativeGate):
            if int(value.horizon) != self._native.horizon: raise ValueError('the native gate horizon is the generated one')
            self.__dict__['_gate'] = value
            b = self._bound(); b.q[self._native.o_binding_ok] = int(self.binding == value.binding)
        self._native_gate_load(value.state)

    def _native_gate_state(self):
        b = self._bound(); n = self._native; q = b.q
        g = n.o_after if q[n.o_pending] else n.o_gate
        out = _GateState(zip(GATE_FIELDS, (n.phases[q[g]], q[g+1], q[g+2] != 0, q[g+3], q[g+4], b.u[g+5])))
        out.owner = self
        return out

    def _native_gate_load(self, state):
        phase, step, verified, estimate_epoch, checked_epoch, checked_action = (state[k] for k in GATE_FIELDS)
        b = self._write(); n = self._native; g = n.o_gate; q = b.q
        q[g] = n.phases.index(phase); q[g+1] = int(step); q[g+2] = int(bool(verified)); q[g+3] = int(estimate_epoch)
        q[g+4] = int(checked_epoch); b.u[g+5] = int(checked_action)

    @property
    def statistics(self):
        b = self._bound(); n = self._native; q = b.q; pending = q[n.o_pending]
        out = _Statistics(); out.owner = self
        for key, value in (('dispatches', q[n.o_dispatches]+pending),
                           ('interventions', q[n.o_interventions]+(q[n.o_intv_delta] if pending else 0)),
                           ('refusals', q[n.o_refusals]), ('maximum_cusum', b.d[n.o_max_cusum]),
                           ('numerical_checks', q[n.o_checks])):
            dict.__setitem__(out, key, value)
        for key, value in self.__dict__['_statistics_extra'].items():
            dict.__setitem__(out, key, value)
        return out

    @statistics.setter
    def statistics(self, value):
        self.__dict__['_statistics_extra'] = {}
        for key, item in dict(value).items():
            self._native_statistic(key, item)

    def _native_statistic(self, key, value):
        if key not in STATISTICS:
            self.__dict__['_statistics_extra'][key] = value; return
        b = self._write(); n = self._native
        if key == 'maximum_cusum': b.d[n.o_max_cusum] = float(value)
        else: b.q[{'dispatches': n.o_dispatches, 'interventions': n.o_interventions, 'refusals': n.o_refusals,
                   'numerical_checks': n.o_checks}[key]] = int(value)


def native_policy(backend):
    """A FaithfulPPO whose deterministic forward (the mean) runs natively; anything else is the
    original object's. None when the policy is not a binary32 feedforward actor."""
    try:
        return NativePolicy(backend)
    except (AttributeError, ValueError, KeyError):
        return None


class NativePolicy:
    def __init__(self, backend):
        from .generate import HERE
        p = backend.policy
        if p.dtype != np.float32: raise ValueError('binary32 policy required')
        transform = {'identity': 0, 'tanh': 1, 'anchored': 2}[p.spec['mean_transform']]
        sizes = list(p.actor.sizes)
        self._w = [np.ascontiguousarray(p.actor.parameters[f'{i}.weight'], np.float32) for i in range(len(sizes)-1)]
        self._b = [np.ascontiguousarray(p.actor.parameters[f'{i}.bias'], np.float32) for i in range(len(sizes)-1)]
        self._anchor = None if p.anchor_matrix is None else np.ascontiguousarray(p.anchor_matrix, np.float32)
        lib = _policy_library()
        W = (C.c_void_p*len(self._w))(*[w.ctypes.data for w in self._w]); B = (C.c_void_p*len(self._b))(*[b.ctypes.data for b in self._b])
        S = (C.c_int*len(sizes))(*sizes)
        self.lib = lib
        self.handle = lib.policy_create(len(sizes), S, W, B, transform, C.c_float(np.float32(p.spec['mean_scale'])),
                                        None if self._anchor is None else self._anchor.ctypes.data)
        self.backend = backend; self.inputs = sizes[0]; self.outputs = sizes[-1]
        self._out = np.zeros((1, self.outputs), np.float32); self._outp = self._out.ctypes.data
        self._x = np.zeros((1, self.inputs), np.float32); self._xp = self._x.ctypes.data

    def __getattr__(self, name):
        return getattr(self.__dict__['backend'], name)

    def mean(self, observation):
        """The first mean component for one observation (binary64 values narrowed to binary32,
        as NumPy's astype(float32))."""
        x = self._x; x[0, :] = observation
        if self.lib.policy_forward(self.handle, self._xp, self._outp): raise ValueError('observations must be finite')
        return float(self._out[0, 0])

    def forward(self, observations, critic_observations=None):
        x = np.ascontiguousarray(observations, np.float32)
        if x.shape != (1, self.inputs): return self.backend.forward(observations, critic_observations)
        if critic_observations is not None and not np.isfinite(critic_observations).all():
            raise ValueError('critic_observations must be finite')
        if self.lib.policy_forward(self.handle, x.ctypes.data, self._outp): raise ValueError('observations must be finite')
        return self._out.copy(), None, None


_POLICY = []


def _policy_library():
    """The network forward needs no model constants: core.h with an empty model preamble is not
    compilable, so the policy functions are loaded from any built step library or a policy-only
    build of core.h's network section."""
    if _POLICY: return _POLICY[0]
    from .generate import build_policy
    lib = C.CDLL(str(build_policy()))
    lib.policy_create.argtypes = [C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_float, C.c_void_p]; lib.policy_create.restype = C.c_void_p
    lib.policy_forward.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]; lib.policy_forward.restype = C.c_int
    _POLICY.append(lib)
    return lib
