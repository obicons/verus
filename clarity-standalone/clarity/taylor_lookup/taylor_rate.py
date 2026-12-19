"""First-order Taylor prediction over a hold split into k pieces, with every
remainder bounded through the exact rate at the decision, x'(0) = Az + Bu
. With u held, x'' = A x', so on piece j |x'(t)| <= Pd^(j+1)|x'(0)|,
Pd = (I - d|A|)^-1 (d = h/k). Taylor step x_{j+1} = x_j + d x'(t_j); its
remainder on piece j is <= (d^2/2)|A| Pd^(j+1)|x'(0)|; carried through later
pieces by |I + dA| <= I + d|A|. All bounds are matrices on |x'(0)|, so a sign
cancellation inside Az + Bu is kept. Works with numpy floats (design) or exact
rationals (checker): pass `one`, `zero`, `inv`."""


def matmul(a, b, zero):
    return [[sum((a[i][l]*b[l][j] for l in range(len(b))), zero) for j in range(len(b[0]))] for i in range(len(a))]


def plan(A, B, h, k, one, zero, inv):
    n = len(A); d = h/k
    I = [[one if i == j else zero for j in range(n)] for i in range(n)]
    absA = [[abs(v) for v in r] for r in A]
    S = [[I[i][j]+d*A[i][j] for j in range(n)] for i in range(n)]
    T = [[I[i][j]+d*absA[i][j] for j in range(n)] for i in range(n)]
    Pd = inv([[I[i][j]-d*absA[i][j] for j in range(n)] for i in range(n)])
    rate = [r[:] for r in Pd]                        # bound on |x'(t)| on piece j, times |x'(0)|
    R = [[zero]*n for _ in range(n)]                 # accumulated remainder, times |x'(0)|
    pieces = []
    Sp = [r[:] for r in I]                           # S^j
    for j in range(k):
        local = [[d*d/2*v for v in r] for r in matmul(absA, rate, zero)]
        pieces.append(dict(S=Sp, rate=rate, R=R, local=local))
        R = [[x+y for x, y in zip(ra, rb)] for ra, rb in zip(matmul(T, R, zero), local)]
        rate = matmul(Pd, rate, zero)
        Sp = matmul(S, Sp, zero)
    M = Sp
    N = [zero]*n; Spow = [r[:] for r in I]
    for _ in range(k):
        N = [x+d*sum((Spow[i][l]*B[l] for l in range(n)), zero) for i, x in enumerate(N)]
        Spow = matmul(S, Spow, zero)
    return dict(M=M, N=N, R=R, pieces=pieces, d=d, T=T, S=S)
