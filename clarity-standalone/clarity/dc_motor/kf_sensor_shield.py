"""Two-channel motor KF and source-shield uncertainty-box intersection."""
from dataclasses import dataclass, asdict
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import itertools, math
import numpy as np
from clarity.pendulum.kf_envelope import rational, eye, mm, norm, ceilq, sqrtq, upperfloat
from clarity.dc_motor.shield import NoSafeAction


@dataclass(frozen=True)
class MotorKFConfig:
    # The KF weights themselves are in kf_config (from the SysML
    # sensor precision; process weight 1e-6 by the convergence cap); these three
    # fields are recorded but unused by the synthesis.
    measurement_std: float = .0005
    process_std: float = .000001
    initial_std: float = .1
    # Derived detector: drift = the worst-case honest score per step under the
    # sensor precision (14.24, rounded up); threshold 0 in the design (1e-9).
    cusum_threshold: float = 1e-9
    cusum_drift: float = 14.25
    # Truthful-channel reading error bound in KF coordinates (precision/scale),
    # per channel (speed, current); proposals only.
    truthful_quantum: tuple = ()


def normalized_dynamics(model):
    from clarity.verification.linear_kf import matrix
    kf=model.generated_kf
    inverse=matrix(kf['inverse_coordinates'])
    if any(value for i,row in enumerate(inverse) for j,value in enumerate(row) if i!=j):
        raise ValueError('the existing motor proof requires diagonal source coordinates')
    return np.array(matrix(kf['A']),float),np.array(matrix(kf['B']),float)[:,0],np.array([float(row[i]) for i,row in enumerate(inverse)])


def schedule(a, config, steps):
    from clarity.dc_motor.model import MotorModel
    from clarity.verification.linear_kf import gain_schedule,matrix
    kf=MotorModel().generated_kf
    if not np.array_equal(a,np.array(matrix(kf['A']),float)):
        raise ValueError('motor schedule dynamics differ from the extracted source')
    return gain_schedule(kf,steps)


def convergence(model, config, onset=1000, window=128):
    a, b, scale = normalized_dynamics(model)
    ks, ss = schedule(a, config, onset+128)
    k, s = ks[onset-1], ss[onset-1]
    kc = max(float(np.max(np.abs(v-k))) for v in ks[onset-window:onset])
    sc = max(float(np.max(np.abs(v-s))) for v in ss[onset-window:onset])
    if kc > 1e-12*float(np.max(np.abs(k))) or sc > 1e-12*float(np.max(np.abs(s))):
        raise ValueError('motor KF convergence gate failed')
    aq = rational(a)
    # In the ideal exact model, truthful full-state readings initialize both
    # normalized coordinates exactly. Runtime encoding/arithmetic are separate.
    radius = [Q(0)] * len(model.initial_state)
    # Error after the last truthful update, immediately before attack onset.
    for base in range(0, onset-1, 24):
        product = eye(2)
        for j in range(base, min(base+24, onset-1)):
            kq = rational(ks[j])
            f = mm([[Q(i == l)-kq[i][l] for l in range(2)] for i in range(2)], aq)
            product = mm(f, product)
        radius = [ceilq(sum(abs(x)*v for x,v in zip(row,radius)), 40) for row in product]
    if max(radius) > Q(1, 10**9):
        raise ValueError('motor deterministic initial error has not converged')
    return dict(onset=onset, window=window, gain_change=kc, normalization_change=sc,
        initial_radius=list(map(str,radius)), gain=k.tolist(), normalization=s.tolist(),
        initial_radius_scope='ideal exact-model propagation; the repaired runtime separately includes flow, encoding and arithmetic errors',
        transition=a.tolist(), control=b.tolist(), state_scale=scale.tolist(),
        measurement_timing='current state at the motor decision; no encoder hold delay',
        trusted_history='CUSUM retained; gains explicitly frozen at onset')


def coarse(a, k, s, config, initial, honest):
    from scipy.signal import place_poles
    # F = A - L (H A). Pole placement only proposes L; the block check proves it.
    l = place_poles(a.T, a[honest, :, None], [.5, .6]).gain_matrix.T[:, 0]
    aq, kq, sq = rational(a), rational(k), rational(s)
    lq = list(map(lambda v:Q(float(v)),l))
    f = [[aq[i][j]-lq[i]*aq[honest][j] for j in range(2)] for i in range(2)]
    g = [[lq[i]*Q(j == honest)-kq[i][j] for j in range(2)] for i in range(2)]
    power, powers = eye(2), []
    for block in range(1, 401):
        powers.append(power); power = mm(power,f)
        if norm(power) < Q(1,2):
            break
    else:
        raise ValueError('motor comparison contraction failed')
    contraction = norm(power)
    rho = sqrtq((Q(config.cusum_threshold)+Q(config.cusum_drift))*max(sq[0][0],sq[1][1]))
    tail_gain = sum(norm(mm(p,g)) for p in powers)/(1-contraction)
    transient = max(norm(p) for p in powers)*max(initial)
    power, bounds = eye(2), [Q(0),Q(0)]
    for _ in range(96):
        impulse = mm(power,g)
        bounds = [v+rho*sum(map(abs,row)) for v,row in zip(bounds,impulse)]
        power = mm(power,f)
    bounds = [ceilq(v+rho*sum(map(abs,row))*tail_gain+transient,20) for v,row in zip(bounds,power)]
    return dict(honest=honest, comparison_gain=l.tolist(), block=block,
        contraction=str(ceilq(contraction,16)), bounds=list(map(str,bounds)),
        observability_determinant=str(aq[0][1] if honest == 0 else -aq[1][0]))


class MotorBoxShield:
    """Four source-certified vertices cover the linear flow of the whole box."""
    def __init__(self, source, radius):
        self.source = source
        self.radius = np.asarray(radius,float)
        if self.radius.shape != (2,) or np.any(self.radius < 0):
            raise ValueError('two nonnegative physical state radii required')
        self.signs = tuple(itertools.product((-1,1),repeat=2))
        self.last = None

    def select(self, state, proposed_action):
        lows, highs, vertices = [], [], []
        for signs in self.signs:
            vertex = []
            for c,b,sign in zip(state,self.radius,signs):
                exact = Q(float(c))+sign*Q(float(b))
                value = upperfloat(exact) if sign > 0 else -upperfloat(-exact)
                vertex.append(value)
            vertex = np.array(vertex)
            lo,hi = self.source.interval(vertex)
            lows.append(lo); highs.append(hi); vertices.append(vertex)
        lo,hi = max(lows),min(highs)
        if lo > hi:
            raise NoSafeAction('no common motor voltage for the error box')
        voltage = min(hi,max(lo,float(proposed_action)*self.source.model.V))
        inset = min(1e-7,(hi-lo)/4)
        voltage = min(hi-inset,max(lo+inset,voltage))
        selected = voltage/self.source.model.V
        # Source bridge conversion is replayed at every vertex, as in select().
        for vertex in vertices:
            endpoint, actual = self.source.model.transition(vertex,selected)
            if (not self.source.in_region(endpoint) or
                    not self.source.taylor.accepts(vertex,actual) or
                    not lo <= actual <= hi):
                raise NoSafeAction('motor box endpoint/whole-hold replay failed')
        self.last = dict(lower=lo,upper=hi,width=hi-lo,selected=selected)
        return float(selected), bool(abs(selected-proposed_action)>1e-8)
