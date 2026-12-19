"""Connect each repaired witness to nuXmv's nonnegative proof-term rules.

The checker verifies polynomial identities from the actual source recurrence;
it never takes a stored target-error inequality as an input premise.
Source/domain/rounding applicability is tracked separately by the driver.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib
import json
from .algebra import (Poly, require, matrix, dot, mv,
                      positive_ldl, quadratic, positive_quadratic_terms, box_terms)


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)



def inverse(a):
    n = len(a)
    rows = [list(r)+[Q(i == j) for j in range(n)] for i, r in enumerate(a)]
    for i in range(n):
        pivot = next((j for j in range(i, n) if rows[j][i]), None)
        require(pivot is not None, 'singular certificate score')
        rows[i], rows[pivot] = rows[pivot], rows[i]
        v = rows[i][i]
        rows[i] = [x/v for x in rows[i]]
        for j in range(n):
            if j != i:
                v = rows[j][i]
                rows[j] = [x-v*y for x, y in zip(rows[j], rows[i])]
    return [row[n:] for row in rows]


def hash_rational(stream, value):
    """Length-delimited binary integers avoid decimal-conversion limits."""
    value = Q(value)
    for integer in (int(value.numerator), int(value.denominator)):
        stream.update(b'-' if integer < 0 else b'+')
        integer = abs(integer)
        encoded = integer.to_bytes(max(1, (integer.bit_length()+7)//8), 'big')
        stream.update(len(encoded).to_bytes(8, 'big'))
        stream.update(encoded)


def detector_budget(weights, tau, drift):
    require(weights and all(w > 0 for w in weights), 'invalid detector proof weights')
    # Collect the actual sum of weight_k*(g_k-g_(k-1)), including g_0.
    terms = {}
    for k, w in enumerate(weights):
        terms[k] = terms.get(k, Q(0))-w
        terms[k+1] = terms.get(k+1, Q(0))+w
    expected = [-weights[0]]+[a-b for a, b in zip(weights[:-1], weights[1:])]+[weights[-1]]
    require([terms[k] for k in range(len(weights)+1)] == expected, 'detector polynomial telescoping failed')
    # Each term support - coefficient*g is a primitive statistic box term.
    return drift*sum(weights)+tau*sum(max(Q(0), c) for c in expected)


def completed_square(score, score_inverse, residual, coefficient, weight, decomposition):
    shift = [v/(2*weight) for v in mv(score, coefficient)]
    constant = dot(coefficient, mv(score, coefficient))/(4*weight)
    left = weight*quadratic(score_inverse, residual)+constant-dot(coefficient, residual)
    right = positive_quadratic_terms(score_inverse, [x-s for x, s in zip(residual, shift)],
                                     weight=weight, decomposition=decomposition)
    require(left.equals(right), 'completed-square polynomial identity failed')
    return constant, right


def linear_witness(profile, row, *, prepared=None):
    a, k, s, sinv, ldl = prepared or prepare_linear(profile)
    n = len(a)
    h, steps = row['honest'], row['steps']
    weights = [Q(max(float(v), 1e-18)) for v in row['lambda_']]
    nu = list(map(lambda v: Q(float(v)), row['nu']))
    require(h in range(len(s)) and len(weights) == len(nu) == steps, 'linear witness case/length mismatch')
    coordinate = row['coordinate']
    expected_target = a[coordinate] if _method(profile['device']) == 'free-coordinate' else [Q(coordinate == i) for i in range(n)]
    p = [Q(float(v)) for v in row['target']]
    require(p == expected_target, 'linear witness target mismatch')
    expected_initial = profile['coarse'][h]['bounds'] if steps == profile['suffix'] else profile['initial']
    require(row['initial'] == expected_initial, 'uncertified window-start enclosure')
    initial = list(map(Q, row['initial']))
    w_bound, c_bound, eta_bound = [list(map(Q, profile[name])) for name in ('w', 'correction', 'measurement')]
    e = [Poly.variable('e'+str(i)) for i in range(n)]
    r = [Poly.variable('r'+str(i)) for i in range(len(s))]
    w = [Poly.variable('w'+str(i)) for i in range(n)]
    c = [Poly.variable('c'+str(i)) for i in range(n)]
    eta = Poly.variable('eta')
    successor = [x-y+z-t for x, y, z, t in zip(mv(a, e), mv(k, r), w, c)]
    truthful_zero = dot(a[h], e)+w[h]+eta-r[h]
    total = Q(0)
    for weight, vnu in zip(reversed(weights), reversed(nu)):
        require(weight > 0, 'nonpositive support multiplier')
        before = [sum(p[i]*a[i][j] for i in range(n))+vnu*a[h][j] for j in range(n)]
        residual_coeff = [-sum(p[i]*k[i][j] for i in range(n))-vnu*Q(j == h) for j in range(len(s))]
        shared_coeff = [v+vnu*Q(i == h) for i, v in enumerate(p)]
        # Expand source dynamics and the truthful equality independently.
        actual = dot(p, successor)+vnu*truthful_zero-dot(before, e)
        sw, tw = box_terms(shared_coeff, w, w_bound)
        sc, tc = box_terms([-v for v in p], c, c_bound)
        se, te = box_terms([vnu], [eta], [eta_bound[h]])
        constant, squares = completed_square(s, sinv, r, residual_coeff, weight, ldl)
        left = weight*quadratic(sinv, r)+constant+sw+sc+se-actual
        require(left.equals(squares+tw+tc+te), 'source recurrence/support polynomial identity failed')
        total += constant+sw+sc+se
        p = before
    initial_support, _ = box_terms(p, e, initial)
    total += initial_support+detector_budget(weights, Q(float(profile['config']['cusum_threshold'])),
                                            Q(float(profile['config']['cusum_drift'])))
    if _method(profile['device']) == 'free-coordinate':
        total += w_bound[coordinate]
    require(total <= Q(row['bound']), 'stored envelope bound is below the proved support bound')
    return total


def prepare_linear(profile):
    a, k, s = [matrix(profile[key]) for key in ('A', 'K', 'S')]
    positive_ldl(s)
    sinv = inverse(s)
    return a, k, s, sinv, positive_ldl(sinv)


def _witness(shared, row):
    profile, prepared, device = shared
    return linear_witness(profile, row, prepared=prepared)


def check_support(directory, *, progress=None):
    setup = json.loads((directory/'setup.json').read_text())
    profile = setup['profile']
    device = profile['device']
    require(device in __import__('clarity.methods', fromlist=['linear_models']).linear_models(), 'unsupported envelope instance')
    rows = [json.loads(line) for line in (directory/'certificates.jsonl').read_text().splitlines()]
    prepared = prepare_linear(profile)
    seen, proof_hash, proof_steps = set(), hashlib.sha256(), 0
    from clarity.verification.parallel import pmap
    witnesses = pmap(_witness, (profile, prepared, device), rows)
    for i, row in enumerate(rows):
        key = (row['honest'], row['steps'], row['coordinate'])
        require(key not in seen, 'duplicate envelope witness')
        seen.add(key)
        bound = witnesses[i]
        proof_hash.update(json.dumps([key, row], sort_keys=True, separators=(',', ':')).encode())
        hash_rational(proof_hash, bound)
        proof_steps += row['steps']
        if progress and (i+1) % 128 == 0:
            progress(dict(device=device, checked=i+1, total=len(rows)))
    cap = profile['suffix']
    targets = tuple(profile['construction']['bounds']['shield_region']['indices'])   # the shield state's positions (from the SysML)
    channels = len(profile['S'])
    required = {(h, n, t) for h in range(channels) for n in range(1, cap+1) for t in targets}
    require(seen == required, 'missing envelope target, prefix or truthful case')
    return dict(verified=True, device=device, certificates=len(rows),
                recurrence_steps=proof_steps, polynomial_identity_sha256=proof_hash.hexdigest(),
                target_error_bound_assumed=False,
                proof_rules=['nonnegative-certificate', 'target-from-certificate', 'source-cusum-budget'],
                remaining_application_premises=['source-domain-induction', 'runtime-arithmetic-refinement',
                                                'truthful-channel-and-timing-refinement'])
