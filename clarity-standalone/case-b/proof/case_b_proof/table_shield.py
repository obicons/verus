"""Independent exact checks of the table shield, pendulum, motor and buck.

The shield (clarity/verification/taylor_box.py over clarity/taylor_lookup
payloads) admits a voltage for the KF uncertainty box when it satisfies every
row of every table cell the box touches, evaluated at the box corners in that
cell. This module checks, from the SysML source and without regenerating the
table:
1. recipe: the table's dynamics, acceleration and displacement coefficients
   are those of the SysML hold (as native_motor.recipe_certificate, any n);
2. Taylor rows: every source first-order Bernstein constraint (first-order
   Taylor prediction of the safety quantity with its signed second-derivative
   remainder, on 32 pieces of the hold) is present, correctly rounded outward
   for binary64 evaluation, and each omitted one is dominated in its cell;
3. recovery rows: every cell holds either one refusing row, or one voltage
   interval (constant, or affine u = K.z + t) with which every state of the
   cell ends the hold inside the recovery region by the first-order Taylor
   prediction plus its remainder; checked in exact rationals at every cell
   corner and both ends of the interval (the condition is convex in the state
   and in the voltage);
4. region: the recovery region's own certificate (exact, at construction);
5. box rule: every row is affine in (x, |x|) with the outward-rounding signs
   that make lower rows convex and upper rows concave, so corner values bound
   the whole box (checked: penalty signs).
Native/compiler arithmetic semantics stay inside the trusted boundary, as for
native_motor.py."""
from fastq import Q
import hashlib, itertools, json, math, struct, sys
from .algebra import require, matrix, mm, mv, dot
from .support import inverse


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


UNIT, TINY = Q(1, 2**53), Q(1, 2**1075)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe_certificate(recipe, profile, device):
    spec = profile['construction']['model']
    indices = profile['construction']['bounds']['shield_region']['indices']
    a, b = matrix(recipe['A']), list(map(Q, recipe['B']))
    f, g = matrix(spec['F']), matrix(spec['G'])
    h, n = Q(recipe['h']), recipe['n']
    from clarity.facts import facts
    bounded = list(facts(device)['bounds'].values())   # the SysML safety bounds, in state order
    require(recipe['kind'] == 'lti' and n == len(indices) and len(recipe['yi']) == len(bounded), 'unsupported table recipe')
    require(recipe['source_sha256'] == profile['model_sha256'] and h == Q(spec['period']), 'table source/hold mismatch')
    require(a == [[f[i][j] for j in indices] for i in indices] and b == [g[i][0] for i in indices], 'table dynamics mismatch')
    require(matrix(recipe['A2']) == mm(a, a) and list(map(Q, recipe['AB'])) == mv(a, b), 'acceleration coefficient identity failed')
    absolute = [[abs(v) for v in row] for row in a]
    m = [[Q(i == j)-h*absolute[i][j] for j in range(n)] for i in range(n)]
    resolvent = inverse(m)
    require(mm(m, resolvent) == [[Q(i == j) for j in range(n)] for i in range(n)]
            and all(v >= 0 for row in resolvent for v in row), 'displacement resolvent is invalid')
    weights = mv(resolvent, [Q(1)]*n)
    require(all(w >= 1 and h*v < w for w, v in zip(weights, mv(absolute, weights))), 'source displacement contraction failed')
    required, available = [], []
    for k, y in enumerate(recipe['yi']):
        required.append([h*dot(list(map(abs, mm(a, a)[y])), col) for col in zip(*resolvent)])
        available.append(list(map(Q, recipe['S'][k])))
        require(len(available[k]) == n and all(0 <= v <= s for v, s in zip(required[k], available[k])), 'second-derivative remainder is insufficient')
    y = recipe['yi'][0]
    # The table's input domain is the SysML input range (clarity.facts), within the magnitude
    # the earlier domain proofs use.
    from clarity.facts import facts
    low, high = (Q(v) for v in facts(device)['input_range'])
    require(list(map(Q, recipe['action'])) == [low, high] and max(abs(low), abs(high)) <= Q(profile['voltage']), 'table executed-input domain mismatch')
    lo, hi = map(Q, recipe['limits'][0])
    # Every table limit lies within its state's SysML safety bound (strict where the SysML is).
    for (tlo, thi), bound in zip([tuple(map(Q, v)) for v in recipe['limits']], bounded):
        blo, bhi = Q(bound['low']), Q(bound['high'])
        require((blo < tlo if bound['low_strict'] else blo <= tlo) and tlo < thi
                and (thi < bhi if bound['high_strict'] else thi <= bhi), 'table limits are not inside the SysML safety bounds')
    return dict(verified=True, source_sha256=profile['model_sha256'], period=str(h), safety_index=y,
                displacement_resolvent=[[str(v) for v in row] for row in resolvent],
                required_remainder=[list(map(str, r)) for r in required], retained_remainder=[list(map(str, r)) for r in available],
                meaning='Every exact source hold has y(t) = y(0) + t f_y(0) + t^2 a/2 with the checked signed acceleration enclosure.')


def source_constraints(recipe, pieces=32):
    """Bernstein controls of each signed first-order enclosure boundary (any n,
    every safety output of the recipe)."""
    n = recipe['n']
    a, a2 = matrix(recipe['A']), matrix(recipe['A2'])
    b, ab = list(map(Q, recipe['B'])), list(map(Q, recipe['AB']))
    h = Q(recipe['h'])
    controls = {(Q(0), Q(0))}
    for k in range(pieces):
        left, right = h*k/pieces, h*(k+1)/pieces
        controls.update(((left, left*left/2), ((left+right)/2, left*right/2), (right, right*right/2)))
    result, seen = [], set()
    def add(c, d):
        kind = 0 if d > 0 else 1 if d < 0 else 2
        row = tuple(-v/d for v in c) if d else tuple(c)
        if (kind, row) not in seen:
            seen.add((kind, row)); result.append((kind, row))
    lo, hi = map(Q, recipe['action'])
    add([-lo]+[Q(0)]*n, Q(1)); add([hi]+[Q(0)]*n, Q(-1))
    for k, y in enumerate(recipe['yi']):
        _output_constraints(add, controls, n, y, a, a2, b, ab, list(map(Q, recipe['S'][k])), *map(Q, recipe['limits'][k]))
    return result


def _output_constraints(add, controls, n, y, a, a2, b, ab, s, lower, upper):
    for sign in itertools.product((-1, 1), repeat=n):
        delta = [sum(s[j]*sign[j]*a[j][i] for j in range(n)) for i in range(n)]
        control_delta = sum(s[j]*sign[j]*b[j] for j in range(n))
        for is_lower, cap in ((True, lower), (False, upper)):
            acceleration = [v+(-d if is_lower else d) for v, d in zip(a2[y], delta)]
            control_acceleration = ab[y]+(-control_delta if is_lower else control_delta)
            for linear_weight, acceleration_weight in sorted(controls):
                c = [-cap]+[linear_weight*f+acceleration_weight*v for f, v in zip(a[y], acceleration)]
                c[y+1] += 1
                d = linear_weight*b[y]+acceleration_weight*control_acceleration
                add(c if is_lower else [-v for v in c], d if is_lower else -d)


def proposed_row(kind, row, n):
    values = list(map(float, row))
    if not any(row[1:]):
        constant = values[0]
        if (kind == 0 and Q(constant) < row[0]) or (kind != 0 and Q(constant) > row[0]):
            constant = math.nextafter(constant, math.inf if kind == 0 else -math.inf)
        return (float(kind), constant, *values[1:], *([0.]*n))
    gamma = Q(64, 2**53-64)
    error = [2*(abs(Q(v)-r)+gamma*abs(Q(v))) for v, r in zip(values, row)]
    penalties = []
    for e in error[1:]:
        p = float(e)
        if Q(p) < e: p = math.nextafter(p, math.inf)
        penalties.append(p if kind == 0 else -p)
    target = Q(values[0])+(error[0] if kind == 0 else -error[0])
    constant = float(target)
    if (kind == 0 and Q(constant) < target) or (kind != 0 and Q(constant) > target):
        constant = math.nextafter(constant, math.inf if kind == 0 else -math.inf)
    # As prepare.rounded_global: a (near-)zero constant is moved
    # outward by 2^-1060 to cover subnormal underflow (a zero source limit).
    if abs(constant) < 2.0**-1020:
        constant = constant+(2.0**-1060 if kind == 0 else -2.0**-1060)
    return (float(kind), constant, *values[1:], *penalties)


def check_rounded_row(kind, source, stored, magnitude, n):
    """As native_motor.check_rounded_row, any n: gamma_{2n} for the native
    recurrence c + sum a_j x_j + sum p_j |x_j|, and the penalty signs that make
    a lower row convex and an upper row concave in x (the box rule)."""
    require(len(stored) == 2*n+2 and stored[0] == kind and all(map(math.isfinite, stored)), 'invalid native constraint row')
    c = Q(stored[1]); coeff = list(map(Q, stored[2:2+n])); pen = list(map(Q, stored[2+n:]))
    if not any(coeff+pen):
        require(all(v == 0 for v in source[1:]) and ((c >= source[0]) if kind == 0 else (c <= source[0])), 'constant constraint is not conservative')
        return
    direction = 1 if kind == 0 else -1
    terms = 2*n
    gamma = Q(4*terms, 2**53-4*terms)
    underflow = 4*terms*TINY/(1-4*terms*UNIT)   # one TINY per product and per add, with slack
    native = [c]+coeff+pen
    total, err, tiny = [abs(c)]+[Q(0)]*terms, [Q(0)]*(terms+1), Q(0)
    for j, value in enumerate(native[1:], 1):
        total[j] += abs(value); err[j] += UNIT*abs(value); tiny += TINY
        err = [(1+UNIT)*e+UNIT*t for e, t in zip(err, total)]; tiny = (1+UNIT)*tiny+TINY
    require(all(e <= gamma*abs(v) for e, v in zip(err, native)) and tiny <= underflow, 'gamma bound omits a native multiply/add error')
    require(direction*(c-source[0]) >= gamma*abs(c)+underflow, 'native constant omits evaluation rounding')
    for actual, penalty, required in zip(coeff, pen, source[1:]):
        require(direction*penalty >= abs(actual-required)+gamma*(abs(actual)+abs(penalty)), 'native feature penalty is insufficient')
        require(direction*penalty >= 0, 'penalty sign breaks the box rule')
    total = abs(c)+sum((abs(v)+abs(p))*bound for v, p, bound in zip(coeff, pen, magnitude))
    require((1+gamma)*total+underflow < Q(sys.float_info.max), 'native constraint may overflow')


def read_table(path, n):
    require(sys.byteorder == 'little' and struct.calcsize('Q') == 8 and struct.calcsize('I') == 4, 'unchecked table ABI')
    data = path.read_bytes()
    magic, dim, flags, cells, functions, count, n0, n1, n2 = struct.unpack_from('<9Q', data)
    sizes = (n0, n1, n2)
    require(magic == 0x434c415249545933 and dim == n and flags == 2*n and all(v >= 2 for v in sizes[:n])
            and all(v == 0 for v in sizes[n:]) and cells == math.prod(v-1 for v in sizes[:n]),
            'invalid header (a cell-local table is required: no global evaluation outside the grid)')
    width = 2*n+2
    require(len(data) == 72+8*(sum(sizes)+cells+1)+4*count+8*functions*width, 'table layout/length mismatch')
    pos = 72
    def take(fmt, number):
        nonlocal pos
        r = struct.unpack_from('<'+str(number)+fmt, data, pos); pos += struct.calcsize(fmt)*number; return r
    edges = [take('d', s) for s in sizes[:n]]
    offsets, indices = take('Q', cells+1), take('I', count)
    rows = list(zip(*[iter(take('d', functions*width))]*width))
    require(all(all(map(math.isfinite, e)) and all(x < y for x, y in zip(e, e[1:])) for e in edges), 'edges are not ordered cells')
    require(offsets[0] == 0 and offsets[-1] == count and all(x <= y for x, y in zip(offsets, offsets[1:]))
            and all(i < functions for i in indices), 'invalid cell indices')
    require(all(r[0] in (0., 1., 2.) and all(map(math.isfinite, r)) for r in rows), 'invalid coefficient')
    return dict(edges=edges, offsets=offsets, indices=indices, rows=rows, cells=cells, functions=functions, sha256=hashlib.sha256(data).hexdigest())


def cell_corners(edges, key):
    sizes = [len(e)-1 for e in edges]; ix = []
    for s in reversed(sizes):
        key, r = divmod(key, s); ix.append(r)
    ix.reverse()
    return ix, [tuple(Q(e[j+bit]) for e, j, bit in zip(edges, ix, bits)) for bits in itertools.product((0, 1), repeat=len(edges))]


def check_cell_pruning(cell_rows, raw, source_rows, by_native, low, high, edge_den):
    """Each omitted source row is dominated in this cell by a retained one (exact)."""
    retained = set(cell_rows)
    choices = {}
    for kind in (0, 1):
        direction = 1 if kind == 0 else -1
        ids = [by_native[i] for i in retained if by_native[i] is not None and source_rows[by_native[i]][0] == kind]
        choices[kind] = sorted(ids, key=lambda rid: direction*(2*raw[rid][1][0]*edge_den+sum(v*(lo+hi) for v, lo, hi in zip(raw[rid][1][1:], low, high))), reverse=True)
    omitted = 0
    for index, (kind, row) in enumerate(raw):
        if kind == 2:
            minimum = row[0]*edge_den+sum(v*(lo if v >= 0 else hi) for v, lo, hi in zip(row[1:], low, high))
            # an input-independent row may fail on a cell only if
            # the cell keeps it; the native evaluator then refuses any box
            # corner where it is negative (lookup.cpp: kind 2, v < 0), and the
            # row is concave (penalty signs), so the corners give its minimum.
            require(minimum >= 0 or raw_native[index] in retained, 'unconditional Bernstein constraint fails on a cell and is not enforced there'); continue
        if raw_native[index] in retained: continue
        direction = 1 if kind == 0 else -1
        for cand in choices[kind]:
            diff = [direction*(x-y) for x, y in zip(raw[cand][1], row)]
            if diff[0]*edge_den+sum(v*(lo if v >= 0 else hi) for v, lo, hi in zip(diff[1:], low, high)) >= 0: break
        else:
            require(False, 'pruning lacks a dominance witness')
        omitted += 1
    return omitted


raw_native = []


def _recovery_checks(device):
    """Exact endpoint test for the recovery rows: (corners, u per corner) ->
    every corner's first-order Taylor end plus remainder inside the region."""
    if _method(device) == 'free-coordinate':
        from clarity.pendulum.residual_detector import PendulumPhysics
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        import clarity.pendulum.recoverability as R
        sh = PendulumLipschitzShield(PendulumPhysics.from_sysml().source_path); rec = sh.recovery
        A, B, h, tube = rec.source; base = 1-R.ETA-rec.native
        def ok(corners, us):
            zabs = tuple(max(abs(c[i]) for c in corners) for i in range(3))
            left = base-R.norm_bound(R.taylor_remainder(A, B, h, tube, zabs, max(abs(u) for u in us)))
            if left <= 0: return False
            return all(R.value(tuple(a+n*u for a, n in zip(R.mv(rec.M, z), rec.N))) <= left*left for z, u in zip(corners, us))
        return ok, rec.report, tuple(-v for v in R.K)
    if _method(device) == 'offset':
        from clarity.prepared_devices.models import DeviceModel
        from clarity.prepared_devices.buck_taylor_recovery import BuckTaylorRecovery, value as bvalue, K as BK
        rec = BuckTaylorRecovery(DeviceModel(device))
        def ok(corners, us):
            left = min(rec._left(x, u) for x, u in zip(corners, us))
            if left <= 0: return False
            return all(bvalue(rec.end(x, u)) <= left*left for x, u in zip(corners, us))
        return ok, rec.report, BK
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.taylor_recovery import MotorTaylorRecovery, value, mv as mmv, K as MK
    rec = MotorTaylorRecovery(MotorModel())
    def ok(corners, us):
        lefts = [rec._left(z, u) for z, u in zip(corners, us)]
        left = min(lefts)
        if left <= 0: return False
        return all(value(tuple(a+n*u for a, n in zip(mmv(rec.M, z), rec.N))) <= left*left for z, u in zip(corners, us))
    return ok, rec.report, MK


def _check_cells(args):
    device, table, raw, source_rows, by_native, edge_den, start, stop = args
    global raw_native
    raw_native = table['source_to_native']
    ok, _, K = _recovery_checks(device)
    n = len(table['edges'])
    bad, omitted, refusing, recovery_cells = [], 0, 0, 0
    edges_int = [[int(Q(v)*edge_den) for v in e] for e in table['edges']]
    for key in range(start, stop):
        ix, corners = cell_corners(table['edges'], key)
        low = tuple(edges_int[d][ix[d]] for d in range(n)); high = tuple(edges_int[d][ix[d]+1] for d in range(n))
        cell_rows = table['indices'][table['offsets'][key]:table['offsets'][key+1]]
        taylor_rows = [i for i in cell_rows if by_native[i] is not None]
        extra = [i for i in cell_rows if by_native[i] is None]
        omitted += check_cell_pruning(taylor_rows, raw, source_rows, by_native, low, high, edge_den)
        rows = [table['rows'][i] for i in extra]
        if len(rows) == 1:
            r = rows[0]
            require(r[0] == 2. and r[1] < 0 and not any(r[2:]), f'cell {key}: invalid refusing row'); refusing += 1; continue
        require(len(rows) == 2 and {rows[0][0], rows[1][0]} == {0., 1.}, f'cell {key}: one recovery interval required')
        lo_row, hi_row = (rows[0], rows[1]) if rows[0][0] == 0. else (rows[1], rows[0])
        slope = tuple(Q(v) for v in lo_row[2:2+n])
        require(tuple(Q(v) for v in hi_row[2:2+n]) == slope and not any(lo_row[2+n:]) and not any(hi_row[2+n:]), f'cell {key}: recovery rows must share one slope')
        require(not any(slope) or slope == tuple(K), f'cell {key}: a sloped recovery row must follow the backup gain')
        tlo, thi = Q(lo_row[1]), Q(hi_row[1])
        if any(slope):
            mag = max(sum(abs(k)*abs(x) for k, x in zip(slope, c)) for c in corners)
            pad = Q(2*n, 2**53-2*n)*2*(abs(tlo)+abs(thi)+mag)+n*TINY
            tlo, thi = tlo+pad, thi-pad
        if tlo > thi: bad.append(key); continue
        for t in (tlo, thi):
            us = [t+sum(k*x for k, x in zip(slope, c)) for c in corners]
            if not ok(corners, us): bad.append(key); break
        recovery_cells += 1
    return bad, omitted, refusing, recovery_cells


def check_table(device, source, profile, workers=None):
    directory = source/'clarity/taylor_lookup'
    manifest = json.loads((directory/'manifest.json').read_text())
    recipe_path = directory/'inputs'/(device+'.json'); payload_path = directory/'payload'/(device+'.bin')
    recipe = json.loads(recipe_path.read_text()); metadata = manifest['models'][device]
    n = recipe['n']
    require(digest(recipe_path) == metadata['first_order_bound_source_sha256'], 'recipe differs from the table binding')
    table = read_table(payload_path, n)
    require(table['sha256'] == metadata['sha256'] and metadata['source_sha256'] == profile['model_sha256'], 'payload/source binding changed')
    mathematical = recipe_certificate(recipe, profile, device)
    constraints = source_constraints(recipe)
    magnitude = [max(abs(Q(e[0])), abs(Q(e[-1]))) for e in table['edges']]
    positions = {}
    for i, row in enumerate(table['rows']): positions.setdefault(tuple(row), []).append(i)
    by_native = [None]*table['functions']; source_to_native = []
    for index, (kind, row) in enumerate(constraints):
        proposed = proposed_row(kind, row, n)
        require(proposed in positions, 'table is missing a source Bernstein constraint')
        native = positions[proposed][0]
        require(by_native[native] is None, 'a native row conflates distinct source constraints')
        by_native[native] = index; source_to_native.append(native)
        check_rounded_row(kind, row, table['rows'][native], magnitude, n)
    table['source_to_native'] = source_to_native
    den = math.lcm(*(v.denominator for _, row in constraints for v in row))
    raw = [(kind, tuple(int(v*den) for v in row)) for kind, row in constraints]
    edge_den = math.lcm(*(Q(v).denominator for e in table['edges'] for v in e))
    _, region_report, _ = _recovery_checks(device)
    require(region_report['checked'], 'recovery region certificate failed')
    import multiprocessing as mp
    chunks = [(device, table, raw, constraints, by_native, edge_den, s, min(s+256, table['cells'])) for s in range(0, table['cells'], 256)]
    from clarity.workers import count
    with mp.get_context('fork').Pool(workers or count()) as pool:
        results = pool.map(_check_cells, chunks)
    bad = [k for r in results for k in r[0]]
    require(not bad, f'recovery interval fails its exact check in {len(bad)} cells, e.g. {bad[:5]}')
    inputs = {str(p.relative_to(source)): digest(p) for p in (recipe_path, payload_path, directory/'lookup.cpp', directory/'manifest.json')}
    return dict(verified=True, device=device, source_sha256=profile['model_sha256'], input_sha256=inputs,
                derivative_certificate=mathematical, source_constraints=len(constraints), native_functions=table['functions'],
                cells=table['cells'], omitted_constraints_checked=sum(r[1] for r in results),
                pruning=dict(verified=True, cells=table['cells'], omitted_constraints_checked=sum(r[1] for r in results)),
                refusing_cells=sum(r[2] for r in results), recovery_cells_checked=sum(r[3] for r in results),
                region=region_report,
                implication='For every state in a box and every voltage the table admits for it, the safety quantity '
                            'stays within its SysML limit over the whole hold and the hold ends inside the recovery region.')
