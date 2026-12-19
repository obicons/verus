"""Native fast path of the base pipeline's shield (the shield of training and evaluation) (README.md in this folder).

CLARITY_NATIVE_SHIELD=0 selects the Python reference path; otherwise the native path is used when
the records are covered and the library builds. A native decision returns what the Python
reference returns (the same doubles), or raises its exception with the same message; where the
native error bound does not prove a rounding (FALLBACK), that decision runs on the reference path.
"""
import ctypes as C
import os
import time

_LIBS = {}


def enabled(flag=None):
    if flag is not None:
        return bool(flag)
    return os.environ.get('CLARITY_NATIVE_SHIELD', '1') != '0'


def _library(kind, **records):
    from .generate import generate, build
    source, meta = generate(kind, **records)
    lib = _LIBS.get(source)
    if lib is None:
        lib = C.CDLL(str(build(source)))
        P, D = C.c_void_p, C.c_double
        lib.shield_create.argtypes = [P, P]; lib.shield_create.restype = P
        for name in ('pendulum_decide', 'motor_decide', 'device_decide', 'tanks_decide'):
            if hasattr(lib, name):
                f = getattr(lib, name); f.argtypes = [P, P, D, D, P]; f.restype = C.c_int
        if hasattr(lib, 'shield_pieces'):
            lib.shield_pieces.argtypes = [P, P, C.c_int64, P, C.c_int64, P, P]
        if hasattr(lib, 'shield_box'):
            lib.shield_box.argtypes = [P, D, P]; lib.shield_box.restype = C.c_int
        _LIBS[source] = lib
    return lib, meta


MESSAGES = {'E_NOACTION': 'no prepared first-order action at this state', 'E_DOMAIN': 'outside prepared lookup domain',
            'E_EMPTYLOOKUP': 'empty lookup/allowed-control intersection', 'E_EMPTY': 'empty table interval',
            'E_BRIDGE': 'empty interval after original bridge conversion allowance'}


class _Affine:
    """The native box and decision of an affine model; y and out are reused buffers."""
    def __init__(self, kind, table, **records):
        from .generate import CODES
        self.lib, self.meta = _library(kind, **records)
        self.ctx = self.lib.shield_create(C.cast(table.lib.lookup_interval, C.c_void_p).value, table.handle)
        self._table = table
        self.keys = list(self.meta['read_keys'])
        self.y = (C.c_double*len(self.keys))(); self.out = (C.c_double*8)()
        self.yp, self.outp = C.addressof(self.y), C.addressof(self.out)
        self._call = getattr(self.lib, kind+'_decide')
        self.codes = {i+1: name for i, name in enumerate(CODES)}
        self.fallbacks = self.decisions = 0

    def run(self, state, executed, proposal):
        """rc of the native decision from the engine state dict (the SysML sensor readings)."""
        y = self.y
        for i, k in enumerate(self.keys):
            y[i] = state[k]
        self.decisions += 1
        return self._call(self.ctx, self.yp, executed, proposal, self.outp)

    def box(self, state, executed):
        """The native box alone (None when its rounding is not proven)."""
        y = self.y
        for i, k in enumerate(self.keys):
            y[i] = state[k]
        out = (C.c_double*self.meta['nout'])()
        rc = self.lib.shield_box(self.yp, executed, C.addressof(out))
        return None if rc else tuple(out)


class NativePendulum(_Affine):
    """FirstOrderPendulum.select_for_env on the sensor box (adapter._sensor_box), natively."""
    def __init__(self, adapter):
        self.adapter = adapter; self.shield = s = adapter.shield
        super().__init__('pendulum', s.prediction, sensors=adapter._sensors, order=s.state_keys, voltage=float(s.voltage))
        from clarity.pendulum.lipschitz_shield import NoCertifiedAction
        self.error = NoCertifiedAction

    def select_for_env(self, proposal, env):
        s = self.shield
        if getattr(env, '_pendulum_guard_owner', None) is not s:
            raise ValueError('configure environment before selecting')
        s._tokens.pop(id(env), None)
        z, identity = s._snapshot(env)
        state = env._twin.engine.state
        rc = self.run(state, state[s.executed_key], proposal)
        if rc == 1:
            self.fallbacks += 1
            return s.select_for_env(proposal, env, state_box=self.adapter._sensor_box(env))
        started = time.perf_counter(); s.calls += 1
        try:
            if rc:
                reason = MESSAGES[self.codes[rc]]
                s.refusals += 1; s.last = dict(proposal=float(proposal), outcome='NO_CERTIFIED_ACTION', reason=reason)
                raise self.error(reason)
            o = self.out; selected = o[0]; proposal = float(proposal)
            intervened = selected != proposal; s.interventions += int(intervened)
            s.last = dict(proposal=proposal, action=selected, lower=o[1], upper=o[2])
            result = (selected, intervened, abs(selected-proposal))
        finally:
            s.elapsed_seconds += time.perf_counter()-started
        s._tokens[id(env)] = (identity, selected, dict(s.last))
        return result


class NativeMotor(_Affine):
    """FirstOrderMotor.select on the sensor box (MotorAdapter._sensor_select), natively."""
    def __init__(self, adapter):
        s = adapter.shield; t = s.taylor
        super().__init__('motor', t.prepared, sensors=adapter._sensors, V=float(s.model.V), budget=t.budget, limit=t.limit)
        from clarity.dc_motor.shield import NoSafeAction
        self.error = NoSafeAction; self.adapter = adapter
        self.input_key = adapter._sensors.u.input_key

    def select(self, sim, action):
        state = sim.env._twin.engine.state
        rc = self.run(state, state[self.input_key], action)
        if rc == 1:
            self.fallbacks += 1
            return self.adapter._reference_select(sim, action)
        if rc:
            raise self.error(MESSAGES[self.codes[rc]])
        return self.out[0], bool(self.out[1])


class NativeDevice(_Affine):
    """FirstOrderDevice.decide on the sensor box (DeviceAdapter._sensor_decide), natively: the buck's
    affine box, or the tanks' Picard box (shield.h, the double-double section) and recovery pieces."""
    def __init__(self, adapter):
        s = adapter.shield
        from clarity.methods import shield as method
        if method(adapter.name) == 'concave':
            import numpy as np
            super().__init__('tanks', s.prediction, sensors=adapter._sensors, plant=adapter._sensors.tanks)
            rec = s._tanks_recovery()
            e0, e1 = (np.ascontiguousarray(e, dtype=np.float64) for e in rec.edges)
            offsets = np.ascontiguousarray(rec.offsets, dtype=np.int64); pieces = np.ascontiguousarray(rec.pieces, dtype=np.float64)
            if pieces.ndim != 2 or pieces.shape[1] != 2 or len(offsets) != (len(e0)-1)*(len(e1)-1)+1:
                raise ValueError('tanks recovery pieces have an unexpected layout')
            self._arrays = (e0, e1, offsets, pieces)    # kept alive for the library
            self.lib.shield_pieces(self.ctx, e0.ctypes.data, len(e0), e1.ctypes.data, len(e1), offsets.ctypes.data, pieces.ctypes.data)
        else:
            super().__init__('device', s.prediction, sensors=adapter._sensors)
        from clarity.prepared_devices.shield import Decision
        self.Decision = Decision; self.adapter = adapter
        self.input_key = adapter._sensors.u.input_key

    def decide(self, env, command):
        state = env.env._twin.engine.state
        rc = self.run(state, state[self.input_key], command)
        if rc == 1:
            self.fallbacks += 1
            return self.adapter._reference_decide(env, command)
        if rc:
            return self.Decision(False, reason='no_certified_action')
        o = self.out; u = o[0]; projected = u != command
        return self.Decision(True, u, (o[1], o[2]), None, projected, 'projected' if projected else 'pass')


def attach(adapter):
    """The adapter's native shield (None: the Python reference path)."""
    if not enabled():
        return None
    from clarity.methods import shield as method
    native = {'free-coordinate': NativePendulum, 'centred': NativeMotor, 'offset': NativeDevice, 'concave': NativeDevice}
    cls = native.get(method(adapter.name))
    return cls(adapter) if cls else None
