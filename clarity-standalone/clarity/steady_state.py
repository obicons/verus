"""Steady states of a continuous model, computed from its SysML rates (clarity.rate_forms).

A steady state is a plant state x and a constant input u with every rate zero, f(x, u) = 0. With
the tracked state (the SysML completion condition's state) fixed at a value s, the unknowns are the
other plant states and the input: n equations in n unknowns.

  affine rates     one exact rational linear solve (the steady state is exact);
  nonlinear rates  Newton's method in binary64 from a guess, then the Krawczyk test in exact rational
                   interval arithmetic: an interval box Y with K(Y) inside the interior of Y holds
                   exactly one steady state (Krawczyk's operator with Rump's epsilon-inflation,
                   S. M. Rump, Verification methods, Acta Numerica 19 (2010)).

The first guess is the SysML initial state and initial input; along a curve of values each solve
starts from the previous steady state (steady_curve).
"""
from fastq import Q

from clarity.rate_forms import rates, _add, _mul

# Rump's epsilon-inflation (Acta Numerica 2010): the box is widened on each side by a quarter of its
# radius and by the smallest positive binary64 number. Any positive factor gives the same guarantee;
# a power of two keeps the native shield's double-double emulation of the enclosures exact.
INFLATION = Q(1, 4)
TINY = Q(1, 2**1074)


def _point(v):
    v = Q(v)
    return (v, v)


def _mid(v):
    return (Q(v[0])+Q(v[1]))/2


class SteadyStates:
    """The steady states of one model (by folder name or UniformModel)."""
    def __init__(self, model):
        from clarity.facts import facts
        self.R = R = rates(model)
        f = facts(model)
        self.keys, self.n = R.keys, R.n
        self.tracked = R.keys.index(f['tracked'])
        self.unknown = [j for j in range(self.n) if j != self.tracked]   # then the input, last
        init = f['initial']
        self.guess_state = [Q(init[k]) for k in R.keys]
        self.guess_input = Q(init[f['executed_input']])

    # -- the equations in the unknowns y = (states other than the tracked one, input) ---------
    def _full(self, s, y):
        x = [None]*self.n; x[self.tracked] = s
        for j, v in zip(self.unknown, y[:-1]):
            x[j] = v
        return x, y[-1]

    def _f_box(self, s, Y):
        """Exact enclosures of f over the unknowns' box Y (the tracked state at the point s)."""
        X, U = self._full(_point(s), Y)
        return self.R.box(X, U)

    def _jac_box(self, s, Y):
        """Exact enclosures of df/dy over Y: the state Jacobian's columns of the unknown states,
        then the input column B."""
        X, _ = self._full(_point(s), Y)
        J = self.R.jacobian(X)
        return [[J[i][j] for j in self.unknown]+[self.R.B[i]] for i in range(self.n)]

    # -- affine rates: exact solve -------------------------------------------------------------
    def _exact(self, s):
        R = self.R
        M = [[R.exact(R.A[i][j]) for j in self.unknown]+[R.exact(R.B[i])] for i in range(self.n)]
        b = [-(R.exact(R.base[i])+R.exact(R.A[i][self.tracked])*Q(s)) for i in range(self.n)]
        return _solve(M, b)

    # -- nonlinear rates: Newton, then Krawczyk ------------------------------------------------
    def _newton(self, s, y):
        import numpy as np
        s_f = float(s); y = np.array([float(v) for v in y])
        previous = None
        while True:
            x, u = self._full(s_f, list(y))
            F = np.array(self.R.float_rates(x, u))
            J = np.array([[float(_mid(v)) for v in row] for row in self._jac_box(s, [_point(Q.from_float(float(v))) for v in y])])
            step = np.linalg.solve(J, F)
            size = float(np.max(np.abs(step)))
            y = y-step
            if previous is not None and size >= previous:   # no further decrease: binary64 resolution
                return y
            previous = size

    def _krawczyk(self, s, ym):
        """A box holding exactly one steady state, proven by the Krawczyk test; ValueError when
        the test does not succeed."""
        import numpy as np
        n = self.n
        ym = [Q.from_float(float(v)) for v in ym]
        Jm = np.array([[float(_mid(v)) for v in row] for row in self._jac_box(s, [_point(v) for v in ym])])
        Ci = np.linalg.inv(Jm)
        C = [[Q.from_float(float(Ci[i][j])) for j in range(n)] for i in range(n)]
        F0 = self._f_box(s, [_point(v) for v in ym])
        CF = [_sum(_mul(_point(C[i][j]), F0[j]) for j in range(n)) for i in range(n)]
        Y = [(m-max(abs(c[0]), abs(c[1])), m+max(abs(c[0]), abs(c[1]))) for m, c in zip(ym, CF)]
        width = None
        while True:
            r = [(b[1]-b[0])/2 for b in Y]
            Yi = [(b[0]-INFLATION*ri-TINY, b[1]+INFLATION*ri+TINY) for b, ri in zip(Y, r)]
            J = self._jac_box(s, Yi)
            K = []
            for i in range(n):
                acc = (ym[i]-CF[i][1], ym[i]-CF[i][0])
                for j in range(n):
                    cj = _sum(_mul(_point(C[i][k]), J[k][j]) for k in range(n))
                    m = (Q(i == j)-cj[1], Q(i == j)-cj[0])
                    acc = _add(acc, _mul(m, (Yi[j][0]-ym[j], Yi[j][1]-ym[j])))
                K.append(acc)
            if all(y[0] < k[0] and k[1] < y[1] for k, y in zip(K, Yi)):
                return K
            w = max(k[1]-k[0] for k in K)
            if width is not None and w >= width:
                raise ValueError(f'Krawczyk test failed at tracked value {float(s)}')
            width, Y = w, K

    def at(self, s, guess=None):
        """The steady state with the tracked state at s: dict(state, input) of exact rational
        intervals (points for affine rates), and the binary64 point (state_float, input_float)."""
        s = Q(s)
        if self.R.affine():
            y = self._exact(s); box = [_point(v) for v in y]
        else:
            if guess is None:
                guess = [self.guess_state[j] for j in self.unknown]+[self.guess_input]
            box = self._krawczyk(s, self._newton(s, guess))
        X, U = self._full(_point(s), box)
        mid = lambda b: float(_mid(b))
        return dict(value=s, state=X, input=U, state_float=[mid(b) for b in X], input_float=mid(U),
                    unknowns=[_mid(b) for b in box], proof='exact' if self.R.affine() else 'krawczyk')

    def curve(self, values):
        """Steady states at the values in order, each Newton solve starting from the previous one."""
        out, guess = [], None
        for v in values:
            p = self.at(v, guess); out.append(p); guess = p['unknowns']
        return out


def _sum(items):
    acc = (Q(0), Q(0))
    for v in items:
        acc = _add(acc, v)
    return acc


def _solve(M, b):
    """Exact Gaussian elimination: M y = b (square, rationals); ValueError when singular."""
    n = len(M); A = [list(r)+[v] for r, v in zip(M, b)]
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            raise ValueError('the steady-state equations have no unique solution')
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c and A[r][c] != 0:
                k = A[r][c]/A[c][c]
                A[r] = [a-k*bb for a, bb in zip(A[r], A[c])]
    return [A[i][n]/A[i][i] for i in range(n)]
