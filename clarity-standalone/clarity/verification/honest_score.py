"""Proven upper bounds on the CUSUM score r' S^-1 r of honest residuals (every reading truthful),
for the drift rule (drift = drift_margin x the bound). Nothing here is estimated: every number is
an exact rational, an Arb ball, or a binary64 value with a rigorous rounding bound.

The KF models (kf_honest_bound): the certificate's error model (clarity/verification/kf_repair.py,
linear_bound) with every reading truthful:
    e-_k = A e+_(k-1) + d_k,   |d_k| <= w   (flow defect and prediction rounding)
    r_k  = C e-_k + v_k,       |v_k| <= m   (reading error), C = I[:m]
    e+_k = e-_k - K r_k + g_k, |g_k| <= c   (correction rounding),  |e+_0| <= e0 (initial error:
    the converged start, ASSUMPTIONS.md 4.9, at the algebraic epoch -1; kf_synthesis.start_error).
So r_k = C d_k + v_k + sum_(t>=0) C A N^t [(I - K C) d - K v + g]_(k-1-t) + C A N^(k-1) e+_0 with
N = (I - K C) A: a zonotope whose generators (the columns of these blocks, scaled by the bounds)
are iterated at 200 bits up to a lag T (re-centred each step: the rounding is bounded through a
proven contraction, not carried as intervals) and whose tail after T is bounded through the same
contraction, plus the initial error's single term, bounded over every k by
sup_t sum_i ||L' C A N^t e0_i||_2. The contraction: P with rho^2 P - N'PN and P - mu_lo I,
mu_hi I - P positive definite (Sylvester's criterion in exact rationals), so
||N^i x||_2 <= kappa rho^i ||x||_2 with kappa = sqrt(mu_hi / mu_lo). In z = L' r (S^-1 = L L'), the score is |z|^2 and |z| <= max over unit
directions d of h(d) = sum over generators |d.g|. The maximum over all unit directions is at most
the maximum over a grid on the faces of the cube [-1, 1]^m (the faces x_i = +1; h(-d) = h(d)),
divided by the cosine of the grid's covering angle: a unit u, scaled to the face, is within
(1/K) sqrt(m-1) of a grid point with spacing 2/K, so cos^2 theta >= 1 - (m-1)/K^2. Each grid
direction is evaluated in binary64 with the standard rounding bound (gamma_n = n u / (1 - n u)).

The EKF models: ekf_radius.py (the honest windows) gives the residual box; box_score_bound
takes the exact maximum of the quadratic form over it (at a vertex)."""
import math
from fractions import Fraction
from itertools import product

import numpy as np

U = 2.0**-53


def gamma(k):
    return k*U/(1-k*U)


def _q(v):
    return Fraction(str(v))


def _arb(x):
    from flint import arb, fmpq
    x = Fraction(x); return arb(fmpq(x.numerator, x.denominator))


def _upper(a):
    """A rational upper bound of an Arb ball: its upper end rounded up to binary64."""
    if a.upper() == 0:
        return Fraction(0)
    v = math.nextafter(float(a.upper()), math.inf)
    if not math.isfinite(v):
        raise ValueError('a bound is not finite')
    return Fraction(v)


def invert(M):
    n = len(M); A = [list(row)+[Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0); A[c], A[p] = A[p], A[c]
        piv = A[c][c]; A[c] = [v/piv for v in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]; A[r] = [a-f*b for a, b in zip(A[r], A[c])]
    return [row[n:] for row in A]


def cholesky_transpose(Sinv):
    """L' (upper triangular, Arb) with Sinv = L L' (Sinv an exact rational positive definite matrix)."""
    from flint import arb
    m = len(Sinv); L = [[arb(0)]*m for _ in range(m)]
    for j in range(m):
        s = _arb(Sinv[j][j])-sum((L[j][k]*L[j][k] for k in range(j)), arb(0))
        if not s > 0:
            raise ValueError('S^-1 is not positive definite (or not provably)')
        L[j][j] = s.sqrt()
        for i in range(j+1, m):
            L[i][j] = (_arb(Sinv[i][j])-sum((L[i][k]*L[j][k] for k in range(j)), arb(0)))/L[j][j]
    return [[L[j][i] for j in range(m)] for i in range(m)]


def positive_definite(M):
    """Sylvester's criterion in exact rationals: every leading principal minor positive."""
    n = len(M)
    for k in range(1, n+1):
        A = [row[:k] for row in M[:k]]; det = Fraction(1)
        for c in range(k):   # exact Gaussian elimination
            p = next((r for r in range(c, k) if A[r][c] != 0), None)
            if p is None:
                return False
            if p != c:
                A[c], A[p] = A[p], A[c]; det = -det
            det *= A[c][c]
            for r in range(c+1, k):
                f = A[r][c]/A[c][c]; A[r] = [a-f*b for a, b in zip(A[r], A[c])]
        if det <= 0:
            return False
    return True


def contraction(N):
    """(kappa, rho), exact rationals, with ||N^i x||_2 <= kappa rho^i ||x||_2 for every i and x:
    P from the discrete Lyapunov equation (binary64, then rational), rho^2 P - N'PN, P - mu_lo I and
    mu_hi I - P checked positive definite exactly."""
    import scipy.linalg as sl
    n = len(N); Nf = np.array([[float(v) for v in row] for row in N])
    Pf = sl.solve_discrete_lyapunov(Nf.T, np.eye(n)); Pf = (Pf+Pf.T)/2
    P = [[Fraction(Pf[i, j]) for j in range(n)] for i in range(n)]
    P = [[(P[i][j]+P[j][i])/2 for j in range(n)] for i in range(n)]
    NPN = [[sum(N[k][i]*P[k][l]*N[l][j] for k in range(n) for l in range(n)) for j in range(n)] for i in range(n)]
    lam = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(Pf, Nf.T@Pf@Nf)))))
    rho2 = Fraction(min(lam*(1+1e-6)+1e-12, 1-1e-12))
    for _ in range(60):
        if positive_definite([[rho2*P[i][j]-NPN[i][j] for j in range(n)] for i in range(n)]):
            break
        rho2 = (rho2+1)/2
    else:
        raise ValueError('no proven contraction of the posterior map')
    if rho2 >= 1:
        raise ValueError('no proven contraction of the posterior map')
    ev = np.linalg.eigvalsh(Pf); lo, hi = Fraction(ev[0]*(1-1e-6)), Fraction(ev[-1]*(1+1e-6))
    eye = lambda v: [[v if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    while not positive_definite([[P[i][j]-eye(lo)[i][j] for j in range(n)] for i in range(n)]):
        lo /= 2
    while not positive_definite([[eye(hi)[i][j]-P[i][j] for j in range(n)] for i in range(n)]):
        hi *= 2
    return sqrt_upper(hi/lo), sqrt_upper(rho2)


def recentre(M):
    """The midpoints of an Arb matrix (exact binary values) and the 2-norms of each column's radii."""
    from flint import arb
    mids = [[arb(x.mid()) for x in row] for row in M]
    up = lambda r: Fraction(math.nextafter(float(r), math.inf)) if r != 0 else Fraction(0)
    rads = [sqrt_upper(sum((up(M[i][j].rad())**2 for i in range(len(M))), Fraction(0))) for j in range(len(M[0]))]
    return mids, rads


def mm(A, B):
    from flint import arb
    return [[sum((A[i][k]*B[k][j] for k in range(len(B))), arb(0)) for j in range(len(B[0]))] for i in range(len(A))]


def sqrt_upper(x):
    """A rational upper bound of sqrt(x), x >= 0 rational: binary64, checked exactly."""
    v = math.sqrt(float(x))
    while Fraction(v)**2 < x:
        v = math.nextafter(v, math.inf)
    return Fraction(v)


def norm_upper(entries):
    """A rational upper bound of the Euclidean norm of Arb entries (from each |x|'s upper end)."""
    return sqrt_upper(sum((_upper(abs(x))**2 for x in entries), Fraction(0)))


def frobenius_upper(A):
    return norm_upper([x for row in A for x in row])


def float_columns(Z):
    """An m x q Arb matrix as binary64 mid and radius matrices with x in [mid - rad, mid + rad]."""
    m, q = len(Z), len(Z[0]); mid = np.empty((m, q)); rad = np.empty((m, q))
    for i in range(m):
        for j in range(q):
            a = Z[i][j]
            lo = math.nextafter(float(a.lower()), -math.inf); hi = math.nextafter(float(a.upper()), math.inf)
            c = (lo+hi)/2
            mid[i, j] = c; rad[i, j] = math.nextafter(max(hi-c, c-lo), math.inf)
    return mid, rad


def zonotope_norm_bound(mid, rad, tail, K):
    """A proven upper bound (exact rational) on max |z|_2 over z = sum_c t_c x_c + w, |t_c| <= 1,
    x_c within mid_c +- rad_c, |w|_2 <= tail: the face grid of resolution K (module docstring)."""
    m, q = mid.shape
    if K & (K-1):
        raise ValueError('the grid resolution must be a power of two (exact binary64 grid points)')
    ticks = -1.0+2.0*np.arange(K+1)/K
    colabs = np.abs(mid).sum(1)*(1+gamma(q+2)); radsum = rad.sum(1)*(1+gamma(q+2))
    best = 0.0
    for face in range(m):
        others = [i for i in range(m) if i != face]
        grid = np.array(list(product(ticks, repeat=m-1))) if m > 1 else np.zeros((1, 0))
        for start in range(0, len(grid), 8192):
            block = grid[start:start+8192]; G = np.empty((len(block), m)); G[:, face] = 1.0; G[:, others] = block
            H = np.abs(G@mid).sum(1)                      # sum_c |fl(g.mid_c)|, summed in binary64
            A = np.abs(G)@colabs; R = np.abs(G)@radsum
            Uup = H/(1-gamma(q+2))+(gamma(m+1)*A+R)/(1-gamma(m+2))
            norm_lo = np.sqrt((G*G).sum(1))*(1-4*U)       # below |g|: |g|^2 is exact (dyadic grid points), sqrt rounds by u
            best = max(best, float((Uup/norm_lo).max()))
    # the few binary64 operations on each candidate (at most u each), and underflow (at most
    # 2^-1074 per operation, at most (q + m + 2) m operations per candidate)
    best = Fraction(math.nextafter(best*(1+16*U), math.inf))+Fraction((q+m+2)*m, 2**1070)
    cos2 = 1-Fraction(m-1, K*K)
    return (best+tail)**2/cos2   # an upper bound on the squared norm


def kf_honest_bound(profile, K):
    """(proven upper bound on every honest score r' S^-1 r of the KF, report)."""
    from flint import arb, ctx
    old = ctx.prec; ctx.prec = 200
    try:
        A = [[_q(v) for v in row] for row in profile['A']]; Kg = [[_q(v) for v in row] for row in profile['K']]
        S = [[_q(v) for v in row] for row in profile['S']]
        w, c, meas, e0 = ([_q(v) for v in profile[k]] for k in ('w', 'correction', 'measurement', 'initial'))
        n, m = len(A), len(Kg[0])
        C = [[Fraction(int(i == j)) for j in range(n)] for i in range(m)]
        IKC = [[Fraction(int(i == j))-sum(Kg[i][k]*C[k][j] for k in range(m)) for j in range(n)] for i in range(n)]
        N = [[sum(IKC[i][k]*A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        diag = lambda v: [[v[i] if i == j else Fraction(0) for j in range(len(v))] for i in range(len(v))]
        B = [[sum(IKC[i][k]*diag(w)[k][j] for k in range(n)) for j in range(n)]
             + [-Kg[i][j]*meas[j] for j in range(m)] + [c[i] if i == j else Fraction(0) for j in range(n)] for i in range(n)]
        E0 = diag(e0)   # the initial error: one term per residual (k - 1 lags), bounded separately
        LT = cholesky_transpose(invert(S))
        ar = lambda M: [[_arb(x) for x in row] for row in M]
        LTC = mm(LT, ar(C)); LTCA = mm(LTC, ar(A)); Na = ar(N)
        kappa, rho = contraction(N); G = kappa/(1-rho)            # sum_i ||N^i||_2 <= G
        nLTCA = frobenius_upper(LTCA)
        cols = [mm(LTC, ar(diag(w))), mm(LT, ar(diag(meas)))]    # the reading's own defect and error
        # V_t = N^t B and W_t = N^t E0 iterated re-centred: the computed columns differ from the
        # exact ones by at most eps (2-norm, per column) over every lag
        V, rv = recentre(ar(B)); W0, rw = recentre(ar(E0)); q = len(B[0])
        dV = max(rv); dW = max(rw); t = 0; initial = Fraction(0); scale_v = scale_w = Fraction(0)
        while True:
            Z = mm(LTCA, V); cols.append(Z)
            Zi = mm(LTCA, W0)
            init_t = sum(norm_upper([Zi[i][j] for i in range(m)]) for j in range(n)); initial = max(initial, init_t)
            size = max(_upper(abs(x)) for row in Z for x in row)
            scale_v = max(scale_v, size); scale_w = max(scale_w, init_t)
            V, rv = recentre(mm(Na, V)); W0, rw = recentre(mm(Na, W0)); dV = max(dV, *rv); dW = max(dW, *rw); t += 1
            if size <= scale_v*Fraction(1, 2**70) and init_t <= scale_w*Fraction(1, 2**70):   # both negligible (exact zeros stop at once)
                break
            if t > 200000:
                raise ValueError('the honest residual series does not converge')
        epsV, epsW = (G+kappa)*dV, (G+kappa)*dW    # sum_s kappa rho^(t-1-s) |delta_s| + kappa rho^t |E_0|
        # the re-centring error of every computed column (q per lag, t lags), and the tail after lag t:
        # sum_(i>=0) ||L'CA N^i v_t|| <= ||L'CA||_F G (||v~_t|| + epsV) per column
        recentring = nLTCA*epsV*q*t
        tail = nLTCA*G*sum(norm_upper([V[i][j] for i in range(n)])+epsV for j in range(q))
        initial = initial+nLTCA*epsW*n
        initial = max(initial, nLTCA*kappa*sum(norm_upper([W0[i][j] for i in range(n)])+epsW for j in range(n)))
        tail = tail+recentring
        Zall = [[x for block in cols for x in block[i]] for i in range(m)]
        mid, rad = float_columns(Zall)
        bound = zonotope_norm_bound(mid, rad, tail+initial, K)
        return bound, dict(method='proven: the zonotope of the certificate error model, face grid with covering angle',
                           lags=t, generators=int(mid.shape[1]), grid_resolution=K, tail=float(tail), initial_term=float(initial),
                           contraction=dict(kappa=float(kappa), rho=float(rho)))
    finally:
        ctx.prec = old


def box_score_bound(box, Sinv):
    """max of r' Sinv r over |r_j| <= box_j (Sinv positive definite, exact): at a vertex of the
    box (a convex function's maximum over a box), checked over every vertex in exact rationals."""
    m = len(box); best = Fraction(0)
    for signs in product((-1, 1), repeat=m):
        r = [s*Fraction(b) for s, b in zip(signs, box)]
        best = max(best, sum(r[i]*Fraction(Sinv[i][j])*r[j] for i in range(m) for j in range(m)))
    return best
