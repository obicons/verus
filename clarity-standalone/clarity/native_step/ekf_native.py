"""The native protected decision of the EKF models (the coupled tanks, the exothermic reactor).

clarity/verification/ekf_runtime.ProtectedExecution constructs NativeProtectedExecution (below)
unless CLARITY_NATIVE_STEP=0 (or native=False), or the records use a construct the generator does
not cover (ekf_generate.Unsupported); ProtectedExecution itself stays the Python reference path.
One step is two native calls split around the controller proposal: ekf_observe (packet checks,
filter, CUSUM, correction, band, gate observe, the shield's admitted inputs) and ekf_decide
(selection, actuator preview, facts, gate certify, execute authorization, the post-commit updates).
The fields other code reads (estimate, cusum, alarm, gate state, statistics, held input, the band)
are views of the native state, read on access. Every failure raises the exception the reference
path raises, with the same message."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
import ctypes as C
import math
import os
from collections.abc import Mapping

import numpy as np
from fastq import Q

_LIBS = {}       # generated source -> (library, meta)
_CELLS = {}      # table sha256 -> the table's edges and per-cell intervals (ekf_cells), or None
_PREPARED = {}   # record key -> (library, meta) or the Unsupported reason


def enabled(flag=None):
    if flag is not None:
        return bool(flag)
    return os.environ.get('CLARITY_NATIVE_STEP', '1') != '0'


def _captured(f):
    try:
        f()
    except Exception as exc:
        return type(exc), exc.args
    raise AssertionError('no exception')


def _errors():
    """rc -> (exception type, args): the reference path's exceptions. The arithmetic ones are
    captured from Python itself (their messages depend on the Python version)."""
    from clarity.verification.ekf_runtime import Rejected
    from clarity.cstr.shield import NoSafeAction as ReactorNoAction
    from .ekf_generate import CODES
    import math as _m
    r = lambda m: (Rejected, (m,))
    table = dict(
        E_STOPPED=r('protected execution is stopped'), E_STALE=r('stale or skipped source packet'), E_INVALID=r('invalid source packet'),
        E_POWZERO=_captured(lambda: 0.0**-1), E_POWOVER=_captured(lambda: 1e300**2), E_EXPOVER=_captured(lambda: _m.exp(1000.0)),
        E_PREDICTION=r('prediction arithmetic enclosure exceeded'), E_ALARM=r('CUSUM alarm'),
        E_NONFINITE=_captured(lambda: Q(float('inf'))), E_CORRECTION=r('correction arithmetic enclosure exceeded'),
        E_ACCEPT=r('accepted observation rejected'), E_NONFINITEPREV=(ValueError, ('nonfinite previous coolant',)),
        E_DOMAINPREV=(ReactorNoAction, ('previous coolant outside actuator domain',)),
        E_STATE=(ValueError, ('invalid physical state',)), E_BOXV=(ValueError, ('invalid activation box',)),
        E_NOINPUT=r('the table admits no input for the box'), E_ACTION=r('finite action required'),
        E_RANGE=r('command outside the SysML input range or slew limit'),
        E_FACTS=r('source endpoint, actuator or whole-interval check failed'), E_CERTIFY=r('source evidence rejected'),
        E_AUTHORIZE=r('commit authorization failed'), E_INIT=r('verified initialization rejected'))
    return {i+1: table[name]+(name,) for i, name in enumerate(CODES)}


def _key(bundle, io):
    f = bundle.filter
    return (bundle.device, f.u.source_hash, f.pieces, f.hp, tuple(map(float, bundle.box_radius)), np.asarray(bundle.K, float).tobytes(),
            np.asarray(bundle.Sinv, float).tobytes(), float(bundle.drift), float(bundle.threshold), int(bundle.horizon),
            repr(sorted(io.bounds.items())), tuple(map(float, io.initial_state)) if _method(bundle.device) == 'exp-inverse' else None)


def prepare(bundle, io):
    """(library, meta) for bundle's model, generated, built and checked once per process; raises
    ekf_generate.Unsupported where the records are not covered."""
    from .ekf_generate import generate, build, Unsupported
    key = _key(bundle, io)
    hit = _PREPARED.get(key)
    if hit is None:
        try:
            source, meta = generate(bundle, io)
        except Unsupported as exc:
            _PREPARED[key] = exc; raise
        lib = _LIBS.get(source)
        if lib is None:
            lib = C.CDLL(str(build(source)))
            P, D, I64 = C.c_void_p, C.c_double, C.c_int64
            lib.ekf_create.argtypes = [P, P, P, I64, P, I64, P, P]; lib.ekf_create.restype = P
            lib.ekf_destroy.argtypes = [P]
            lib.ekf_load.argtypes = [P, P, D, P]
            lib.ekf_initialize.argtypes = [P, P, P, D]; lib.ekf_initialize.restype = C.c_int
            lib.ekf_observe_v.argtypes = [P, I64]+[D]*meta['m']; lib.ekf_observe_v.restype = C.c_int
            lib.ekf_decide.argtypes = [P, D]; lib.ekf_decide.restype = C.c_int
            lib.ekf_halt.argtypes = [P]
            lib.ekf_kr.argtypes = [P, P]; lib.ekf_predict.argtypes = [P, D, P]; lib.ekf_predict.restype = C.c_int
            lib.ekf_layout.argtypes = [P, P]
            lib.ekf_recovery.argtypes = [P, P, C.c_int, P, C.c_int]; lib.ekf_recovery.restype = C.c_int
            lib.ekf_warm.argtypes = [P, I64, P, D]
            lib.ekf_rows.argtypes = [P, P, I64, I64, C.c_int, P, P, P]; lib.ekf_set_rows.argtypes = [P, C.c_int, P, P, P]
            lib.ekf_table_box.argtypes = [P, P, P, P]; lib.ekf_table_box.restype = C.c_int
            lib.ekf_cells.argtypes = [P, P, P, I64, P, I64, P, P, P]; lib.ekf_set_cells.argtypes = [P, P, I64, P, I64, P, P, P]
            _check(lib, bundle, meta)
            _LIBS[source] = lib
        hit = _PREPARED[key] = (lib, meta)
    if isinstance(hit, Exception):
        raise hit
    return hit


def _check(lib, bundle, meta):
    """Construction checks of the generated code against the Python arithmetic it mirrors: K r
    equals NumPy's K @ r (the BLAS order) on random residuals, and the point prediction equals
    ekf_model.EKFModel.predict at states around the start. A mismatch is an equivalence failure,
    not a soundness one (the native checks bound the native values), but the native path must
    give the reference's decisions, so it is refused."""
    from .ekf_generate import Unsupported
    n, m = meta['n'], meta['m']; K = np.asarray(bundle.K, float)
    rng = np.random.default_rng(20261129); out = np.zeros(n)
    for _ in range(256):
        r = rng.normal(size=m)*float(10.0**int(rng.integers(-8, 2)))
        lib.ekf_kr(r.ctypes.data, out.ctypes.data)
        if (K@r).tobytes() != out.tobytes():
            raise Unsupported('K r differs from NumPy\'s order')
    f = bundle.filter; x0 = np.array([float(f.u.initial(k)) for k in f.keys]); u0 = float(f.u.initial(f.u.executed_input_key))
    res = np.zeros(2*n)
    for _ in range(16):
        x = x0*(1+0.05*rng.normal(size=n)); u = u0*(1+0.05*float(rng.normal()))
        try:
            p = f.predict(x, u)
        except (ArithmeticError, ValueError):
            continue
        lib.ekf_predict(x.ctypes.data, u, res.ctypes.data)
        if np.asarray(p, float).tobytes() != res[:n].tobytes():
            raise RuntimeError('native EKF prediction differs from ekf_model.EKFModel.predict')


class _Statistics(Mapping):
    """ProtectedExecution.statistics as a view of the native counters."""
    __slots__ = ('_vd', '_vi', '_V', '_I')
    KEYS = ('dispatches', 'interventions', 'refusals', 'maximum_cusum', 'numerical_checks')

    def __init__(self, vd, vi, V, I):
        self._vd, self._vi, self._V, self._I = vd, vi, V, I

    def __getitem__(self, key):
        I = self._I
        if key == 'dispatches': return self._vi[I['DISPATCH']]
        if key == 'interventions': return self._vi[I['INTERV']]
        if key == 'refusals': return self._vi[I['REFUSE']]
        if key == 'numerical_checks': return self._vi[I['CHECKS']]
        if key == 'maximum_cusum': return min(self._vd[self._V['MAXC']], float.fromhex('0x1.fffffffffffffp+1023'))
        raise KeyError(key)

    def __iter__(self):
        return iter(self.KEYS)

    def __len__(self):
        return len(self.KEYS)

    def copy(self):
        return dict(self)


class _GateView:
    """DispatchGate's state as a view of the native gate."""
    def __init__(self, owner, horizon, binding):
        self._o = owner; self.horizon = horizon; self.binding = binding

    @property
    def state(self):
        o = self._o; g = o._vi
        return dict(phase=o._phases[g[0]], step=g[1], verified=g[2] != 0, estimate_epoch=g[3], checked_epoch=g[4],
                    checked_action=g[5] & 0xffffffffffffffff)


def _cells(lib, table):
    """The table's edges (its payload header, lookup.cpp's Table layout) and every whole cell's
    interval and refusal through lookup_interval, once per process; None for a table table_box does
    not decompose (not two-dimensional, or global rows)."""
    key = table.spec['sha256']
    if key in _CELLS:
        return _CELLS[key]
    path = table.directory/(table.name+'.bin')
    with open(path, 'rb') as f:
        h = np.frombuffer(f.read(72), np.uint64)
        if int(h[0]) != 0x434c415249545933 or int(h[1]) != 2 or int(h[2]) & 256:
            _CELLS[key] = None; return None
        ne = [int(v) for v in h[6:9]]
        edges = [np.frombuffer(f.read(8*n), np.float64).copy() for n in ne[:2]]
    n = (len(edges[0])-1)*(len(edges[1])-1)
    lo, hi, rc = np.zeros(n), np.zeros(n), np.zeros(n, np.uint8)
    lib.ekf_cells(C.cast(table.lib.lookup_interval, C.c_void_p).value, table.handle, edges[0].ctypes.data, len(edges[0]),
                  edges[1].ctypes.data, len(edges[1]), lo.ctypes.data, hi.ctypes.data, rc.ctypes.data)
    _CELLS[key] = (edges[0], edges[1], lo, hi, rc)
    return _CELLS[key]


_ROWS = {}


def _rows(lib, rec_arrays):
    """ekf_rows' structures for the recovery payload, once per process."""
    e0, e1, off, pcs = rec_arrays
    key = (off.tobytes().__hash__(), pcs.tobytes().__hash__(), len(e0), len(e1))
    if key not in _ROWS:
        r0, r1 = len(e0)-1, len(e1)-1; levels = max(1, int(r1).bit_length())
        nsp = np.zeros(r0*(r1+1), np.int32); sa = np.zeros(levels*r0*r1); sb = np.zeros(levels*r0*r1)
        lib.ekf_rows(off.ctypes.data, pcs.ctypes.data, len(e0), len(e1), levels, nsp.ctypes.data, sa.ctypes.data, sb.ctypes.data)
        _ROWS[key] = (levels, nsp, sa, sb)
    return _ROWS[key]


_CHECKED = set()


def _check_rows(lib, h, edges, radius):
    """Once per process: the row range path of recovery() against its sequential intersection on
    random boxes of the shield's radius (the same pieces, bit for bit, or both empty)."""
    key = ('rows', edges[0].tobytes(), edges[1].tobytes(), radius.tobytes())
    if key in _CHECKED:
        return
    rng = np.random.default_rng(11); o1, o2 = np.zeros(512), np.zeros(512)
    e0, e1 = edges
    for _ in range(2000):
        c = np.array([rng.uniform(e0[0], e0[-1]), rng.uniform(e1[0], e1[-1])]); r = radius*rng.uniform(0.2, 1.2, 2)
        b = np.array([c[0]-r[0], c[0]+r[0], c[1]-r[1], c[1]+r[1]])
        n1 = lib.ekf_recovery(h, b.ctypes.data, 1, o1.ctypes.data, 256); n2 = lib.ekf_recovery(h, b.ctypes.data, 0, o2.ctypes.data, 256)
        if n1 != n2 or (n1 > 0 and o1[:2*n1].tobytes() != o2[:2*n2].tobytes()):
            raise RuntimeError('recovery row ranges differ from the sequential intersection')
    _CHECKED.add(key)


def _check_cells(lib, h, table, cells, radius):
    """Once per process and table: table_box against the whole-box lookup_interval on random boxes of
    the shield's radius over the table's domain (the same refusals and the same interval bits)."""
    key = (table.spec['sha256'], radius.tobytes())
    if key in _CHECKED:
        return
    e0, e1 = cells[0], cells[1]; rng = np.random.default_rng(7); o1, o2 = np.zeros(2), np.zeros(2)
    for _ in range(1000):
        c = np.array([rng.uniform(e0[0], e0[-1]), rng.uniform(e1[0], e1[-1])]); r = radius*rng.uniform(0.2, 1.2, 2)
        b = np.array([c[0]-r[0], c[0]+r[0], c[1]-r[1], c[1]+r[1]]); x = np.array([(b[0]+b[1])/2, (b[2]+b[3])/2])
        a = lib.ekf_table_box(h, x.ctypes.data, b.ctypes.data, o1.ctypes.data)
        z = table.lib.lookup_interval(table.handle, x.ctypes.data_as(C.POINTER(C.c_double)), b.ctypes.data_as(C.POINTER(C.c_double)), o2.ctypes.data_as(C.POINTER(C.c_double)))
        if (a != 0) != (z != 0) or (a == 0 and o1.tobytes() != o2.tobytes()):
            raise RuntimeError('table_box differs from the whole-box table lookup')
    _CHECKED.add(key)


def native_class(bundle, io, native):
    """The class ProtectedExecution(bundle, io) constructs: the native one when enabled and covered."""
    if not enabled(native):
        return None
    from .ekf_generate import Unsupported
    try:
        prepare(bundle, io)
    except Unsupported:
        if native:
            raise
        return None
    return _native_type()


_TYPE = []


def _native_type():
    if _TYPE:
        return _TYPE[0]
    from clarity.verification.ekf_runtime import ProtectedExecution, CheckedSelector, SourceModelIO, Rejected
    from clarity.verification.kf_protocol import action_token

    class NativeSelector(CheckedSelector):
        """CheckedSelector whose band is the native decision's band."""
        _owner = None

        @property
        def band(self):
            o = self._owner
            if o is None or not o._vi[o._I['BANDOK']]:
                return None
            vd = o._vd
            return (Q.from_float(vd[o._V['BLO']]), Q.from_float(vd[o._V['BHI']]), o._meta['lam'])

        @band.setter
        def band(self, value):
            pass   # the band is the native observation's

    class NativeProtectedExecution(ProtectedExecution):
        """ProtectedExecution on the native decision (module docstring)."""
        def __init__(self, bundle, io, controller=None, *, native=None):
            if type(io) is not SourceModelIO or io.device != bundle.device:
                raise ValueError('bound source I/O required')
            self.bundle = bundle; self.io = io; self.device = bundle.device; self.filter = bundle.filter
            self._owner = object(); io.bind(self._owner)
            self.binding = bundle.binding
            self.selector = NativeSelector(bundle, io.model); self.selector._owner = self; self.controller = controller
            if _method(self.device) == 'exp-inverse':
                from clarity.design import load as _design
                self._band_start = (io.initial_state, _design(self.device)['case_b']['initial_error_bound'])
            self.initialized = False
            self.k = bundle.K; self.drift = Q.from_float(float(bundle.drift)); self.threshold = Q.from_float(float(bundle.threshold))
            lib, meta = prepare(bundle, io)
            self._lib, self._meta = lib, meta; self._phases = meta['phases']; n = self._n = meta['n']; self._m = meta['m']
            # the table and the recovery pieces: pointers into the shield's arrays, kept alive here
            shield = self.selector.shield
            table = shield.prediction
            rec = shield.recovery if _method(self.device) == 'exp-inverse' else shield._tanks_recovery()
            self._arrays = [np.ascontiguousarray(rec.edges[0], np.float64), np.ascontiguousarray(rec.edges[1], np.float64),
                            np.ascontiguousarray(rec.offsets, np.int64), np.ascontiguousarray(rec.pieces, np.float64), table]
            e0, e1, off, pcs, _ = self._arrays
            if pcs.ndim != 2 or pcs.shape[1] != 2 or off[-1] != len(pcs) or len(off) != (len(e0)-1)*(len(e1)-1)+1:
                raise ValueError('recovery payload shape')
            self._h = lib.ekf_create(C.cast(table.lib.lookup_interval, C.c_void_p).value, table.handle,
                                     e0.ctypes.data, len(e0), e1.ctypes.data, len(e1), off.ctypes.data, pcs.ctypes.data)
            if _method(self.device) != 'exp-inverse':   # the band filters the reactor's cells: its recovery is sequential
                rows = _rows(lib, (e0, e1, off, pcs)); self._arrays.append(rows)
                lib.ekf_set_rows(self._h, rows[0], rows[1].ctypes.data, rows[2].ctypes.data, rows[3].ctypes.data)
                _check_rows(lib, self._h, (e0, e1), np.asarray(bundle.box_radius, float))
            cells = _cells(lib, table)
            if cells is not None:
                self._arrays.append(cells); te0, te1, clo, chi, crc = cells
                lib.ekf_set_cells(self._h, te0.ctypes.data, len(te0), te1.ctypes.data, len(te1), clo.ctypes.data, chi.ctypes.data, crc.ctypes.data)
                _check_cells(lib, self._h, table, cells, np.asarray(bundle.box_radius, float))
            lay = np.zeros(4, np.int64); lib.ekf_layout(self._h, lay.ctypes.data); VD, VI, voff = int(lay[0]), int(lay[1]), int(lay[2])
            self._vd = (C.c_double*VD).from_address(self._h); self._vi = (C.c_int64*VI).from_address(self._h+voff)
            self._V = dict(CUSUM=n, ENERGY=n+1, HELD=n+2, OBS=n+3, MAXC=n+4, ACTION=n+5, BLO=n+6, BHI=n+7, PROP=n+8, CEN=n+9)
            self._I = dict(PHASE=0, STEP=1, VERIFIED=2, EEPOCH=3, CEPOCH=4, CACTION=5, PEPOCH=6, ALARM=7, DISPATCH=8, INTERV=9,
                           REFUSE=10, CHECKS=11, BANDOK=12, EPOCH=13, PENDING=14, SHIELD=15)
            init = meta['initial']
            gate = np.array([self._phases.index(init['phase']), init['step'], int(init['verified']), init['estimate_epoch'],
                             init['checked_epoch'], init['checked_action']], np.int64)
            est = np.array(io.initial_state, float)
            lib.ekf_load(self._h, est.ctypes.data, float(io.previous_input), gate.ctypes.data)
            self.gate = _GateView(self, bundle.horizon, self.binding)
            self.statistics = _Statistics(self._vd, self._vi, self._V, self._I)
            self._errors = _errors()
            self._observe = lib.ekf_observe_v; self._decide = lib.ekf_decide; self._halt = lib.ekf_halt
            self._iphase, self._ipend, self._iepoch = 0, self._I['PENDING'], self._I['EPOCH']
            self._idle = self._phases.index('idle'); self._vaction = self._V['ACTION']

        def __del__(self):
            try:
                self._lib.ekf_destroy(self._h)
            except Exception:
                pass

        # -- views ----------------------------------------------------------------------------
        @property
        def estimate(self):
            return np.array(self._vd[0:self._n])

        @property
        def cusum(self):
            c = self._vd[self._V['CUSUM']]
            return Q.from_float(c) if c < math.inf else math.inf

        @property
        def innovation_energy(self):
            e = self._vd[self._V['ENERGY']]
            return Q.from_float(e) if e < math.inf else math.inf

        @property
        def alarm(self):
            return self._vi[self._I['ALARM']] != 0

        @property
        def _held_input(self):
            return self._vd[self._V['HELD']]

        @property
        def _observer_input(self):
            return self._vd[self._V['OBS']]

        @property
        def _packet_epoch(self):
            return self._vi[self._I['PEPOCH']]

        def _native_proposal(self, values):
            """ProtectedExecution._proposal on the (possibly forged) packet values."""
            if self.controller is None:
                return float(self._vd[self._V['HELD']])
            return float(self.controller(values, self))

        def fail(self, rc):
            kind, args, _ = self._errors[rc]
            return kind(*args)

        # -- the protected execution ----------------------------------------------------------
        def initialize(self):
            """ProtectedExecution.initialize: the SysML reset hold, the band's observers over it,
            the gate's initialize."""
            if self.initialized or self.io.commits or self._vi[0] != self._phases.index('uninitialized'):
                raise Rejected('fresh trusted source reset required')
            held = self.io.previous_input
            self.io.commit(self._owner, held, self.io.preview(held))
            z0 = np.zeros(2); box = np.zeros(4)
            if _method(self.device) == 'exp-inverse':
                from clarity.verification.ekf_runtime import fq
                from .ekf_generate import down, upper
                start, eps = self._band_start; lam = self._meta['lam']
                eps = Q(str(eps)); c0, t0 = (Q.from_float(float(v)) for v in start)
                z0[:] = (down(t0-eps+lam*(c0-eps)), upper(t0+eps+lam*(c0+eps)))
                box[:] = (down(c0-eps), upper(c0+eps), down(t0-eps), upper(t0+eps))
            rc = self._lib.ekf_initialize(self._h, z0.ctypes.data, box.ctypes.data, float(held))
            if rc:
                raise self.fail(rc)
            v = np.array(self.io._packet.values, float)
            if len(v) == self._m and np.isfinite(v).all():
                self._lib.ekf_warm(self._h, self.io._packet.epoch, v.ctypes.data, float(self._vd[self._V['HELD']]))
            self.initialized = True
            return self

        def step(self, proposal=None, *, attack=None):
            vd, vi = self._vd, self._vi
            try:
                if not self.initialized:
                    raise Rejected('initialization is required')
                if vi[0] != self._idle:
                    raise Rejected('protected execution is stopped')
                packet = self.io._packet; values = packet.values
                if attack is not None:
                    values = tuple(map(float, attack(values, vi[1]+1, self)))
                if len(values) != self._m:
                    raise Rejected('stale or skipped source packet' if packet.epoch != vi[6]+1 else 'invalid source packet')
                rc = self._observe(self._h, packet.epoch, *values)
                if rc:
                    raise self.fail(rc)
                proposal = self._native_proposal(values) if proposal is None else float(proposal)
                rc = self._decide(self._h, proposal)
                if rc:
                    raise self.fail(rc)
                action = vd[self._vaction]
                delivered = self.io.commit(self._owner, action, action)
                if delivered is not action and action_token(delivered) != action_token(action):
                    raise Rejected('executed input identity failed')
                vi[self._ipend] = 0
                estimate = tuple(vd[0:self._n]); c = self._V['CEN']
                return dict(epoch=vi[self._iepoch], action=action, executed=delivered, estimate=estimate, center=tuple(vd[c:c+self._n]),
                            cusum=vd[self._n])
            except Exception:
                self._halt(self._h)
                raise

    _TYPE.append(NativeProtectedExecution)
    return NativeProtectedExecution
