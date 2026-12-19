"""Independent exact checks of the motor's prepared whole-hold lookup.

No table is regenerated or installed. Floating coefficients only propose
constraints; exact source identities, directed rounding and cell-wise affine
dominance establish their meaning. Native/compiler arithmetic semantics remain
inside the declared trusted boundary.
"""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import hashlib
import itertools
import math
import struct
import sys
from .algebra import require, matrix, mm, mv, dot
from .support import inverse

UNIT, TINY = Q(1,2**53), Q(1,2**1075)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe_certificate(recipe, profile):
    spec = profile['construction']['model']
    indices = profile['construction']['bounds']['shield_region']['indices']
    a, b = matrix(recipe['A']), list(map(Q,recipe['B']))
    f, g = matrix(spec['F']), matrix(spec['G'])
    h, n = Q(recipe['h']), recipe['n']
    require(recipe['kind']=='lti' and n==2 and recipe['yi']==[1], 'unsupported motor table recipe')
    require(recipe['source_sha256']==profile['model_sha256'] and h==Q(spec['period']), 'motor table source/hold mismatch')
    require(a==[[f[i][j] for j in indices] for i in indices] and b==[g[i][0] for i in indices], 'motor table dynamics mismatch')
    require(matrix(recipe['A2'])==mm(a,a) and list(map(Q,recipe['AB']))==mv(a,b), 'motor acceleration coefficient identity failed')
    absolute = [[abs(v) for v in row] for row in a]
    m = [[Q(i==j)-h*absolute[i][j] for j in range(n)] for i in range(n)]
    resolvent = inverse(m)
    require(mm(m,resolvent)==[[Q(i==j) for j in range(n)] for i in range(n)]
            and all(v>=0 for row in resolvent for v in row), 'motor displacement resolvent is invalid')
    weights = mv(resolvent,[Q(1)]*n)
    require(all(w>=1 and h*v<w for w,v in zip(weights,mv(absolute,weights))), 'motor source displacement contraction failed')
    required = [h*dot(list(map(abs,mm(a,a)[1])),col) for col in zip(*resolvent)]
    available = list(map(Q,recipe['S'][0]))
    require(len(available)==n and all(0<=v<=s for v,s in zip(required,available)), 'motor second-derivative remainder is insufficient')
    require(list(map(Q,recipe['action']))==[-Q(profile['voltage']),Q(profile['voltage'])], 'motor table executed-input domain mismatch')
    from clarity.dc_motor.model import MotorModel
    model = MotorModel()
    require(Q(model.I)==model.exact_parameters.limit, 'binary64 motor current gate differs from its exact source limit')
    require(list(map(Q,recipe['limits'][0]))==[-Q(model.I),Q(model.I)], 'motor table does not imply the source current limit')
    return dict(verified=True, source_sha256=profile['model_sha256'], period=str(h),
                displacement_resolvent=[[str(v) for v in row] for row in resolvent],
                positive_contraction_weights=list(map(str,weights)), required_remainder=list(map(str,required)),
                retained_remainder=list(map(str,available)),
                meaning='Every exact source hold has y(t)=y(0)+t*f_y(0)+t^2*a/2 with the checked signed acceleration enclosure.')


def source_constraints(recipe, pieces=32):
    """Bernstein controls of each signed first-order enclosure boundary."""
    a, a2 = matrix(recipe['A']), matrix(recipe['A2'])
    b, ab = list(map(Q,recipe['B'])), list(map(Q,recipe['AB']))
    s, h = list(map(Q,recipe['S'][0])), Q(recipe['h'])
    lower, upper = map(Q,recipe['limits'][0])
    controls = {(Q(0),Q(0))}
    for k in range(pieces):
        left, right = h*k/pieces, h*(k+1)/pieces
        controls.update(((left,left*left/2),((left+right)/2,left*right/2),(right,right*right/2)))
    result, seen = [], set()

    def add(c,d):
        kind = 0 if d>0 else 1 if d<0 else 2
        row = tuple(-v/d for v in c) if d else tuple(c)
        if (kind,row) not in seen:
            seen.add((kind,row))
            result.append((kind,row))
    lo, hi = map(Q,recipe['action'])
    add([-lo,Q(0),Q(0)],Q(1))
    add([hi,Q(0),Q(0)],Q(-1))
    for sign in itertools.product((-1,1),repeat=2):
        delta = [sum(s[j]*sign[j]*a[j][i] for j in range(2)) for i in range(2)]
        control_delta = sum(s[j]*sign[j]*b[j] for j in range(2))
        for is_lower, cap in ((True,lower),(False,upper)):
            acceleration = [v+(-d if is_lower else d) for v,d in zip(a2[1],delta)]
            control_acceleration = ab[1]+(-control_delta if is_lower else control_delta)
            for linear_weight, acceleration_weight in sorted(controls):
                c = [-cap]+[linear_weight*f+acceleration_weight*v for f,v in zip(a[1],acceleration)]
                c[2] += 1
                d = linear_weight*b[1]+acceleration_weight*control_acceleration
                add(c if is_lower else [-v for v in c], d if is_lower else -d)
    return result


def proposed_row(kind, row):
    """Match payload rows without relying on preparation/set iteration order."""
    values = list(map(float,row))
    if not any(row[1:]):
        constant = values[0]
        if (kind==0 and Q(constant)<row[0]) or (kind!=0 and Q(constant)>row[0]):
            constant = math.nextafter(constant,math.inf if kind==0 else -math.inf)
        return (float(kind),constant,*values[1:],0.,0.)
    gamma = Q(64,2**53-64)
    error = [2*(abs(Q(v)-r)+gamma*abs(Q(v))) for v,r in zip(values,row)]
    penalties = []
    for e in error[1:]:
        p = float(e)
        if Q(p)<e:
            p = math.nextafter(p,math.inf)
        penalties.append(p if kind==0 else -p)
    target = Q(values[0])+(error[0] if kind==0 else -error[0])
    constant = float(target)
    if (kind==0 and Q(constant)<target) or (kind!=0 and Q(constant)>target):
        constant = math.nextafter(constant,math.inf if kind==0 else -math.inf)
    return (float(kind),constant,*values[1:],*penalties)


def check_rounded_row(kind, source, stored, magnitude):
    require(len(stored)==6 and stored[0]==kind and all(map(math.isfinite,stored)), 'invalid motor native constraint row')
    c, a0, a1, p0, p1 = map(Q,stored[1:])
    if not any((a0,a1,p0,p1)):
        require(all(v==0 for v in source[1:]) and ((c>=source[0]) if kind==0 else (c<=source[0])), 'constant native motor constraint is not conservative')
        return
    direction = 1 if kind==0 else -1
    gamma = Q(16,2**53-16)
    underflow = 16*TINY/(1-16*UNIT)
    # Bind gamma_16 to this actual four-product/four-add recurrence rather
    # than importing a floating error formula as an unchecked assertion.
    total_coefficients, error_coefficients = [abs(c),Q(0),Q(0),Q(0),Q(0)], [Q(0)]*5
    tiny_error = Q(0)
    native_coefficients = (c,a0,a1,p0,p1)
    for j,value in enumerate(native_coefficients[1:],1):
        total_coefficients[j] += abs(value)
        error_coefficients[j] += UNIT*abs(value)
        tiny_error += TINY
        error_coefficients = [(1+UNIT)*e+UNIT*t for e,t in zip(error_coefficients,total_coefficients)]
        tiny_error = (1+UNIT)*tiny_error+TINY
    require(all(e<=gamma*abs(value) for e,value in zip(error_coefficients,native_coefficients))
            and tiny_error<=underflow, 'gamma bound omits an actual native multiply/add error')
    require(direction*(c-source[0])>=gamma*abs(c)+underflow, 'motor native constant omits evaluation rounding')
    for actual, penalty, required in zip((a0,a1),(p0,p1),source[1:]):
        require(direction*penalty>=abs(actual-required)+gamma*(abs(actual)+abs(penalty)), 'motor native feature penalty is insufficient')
    total = abs(c)+sum((abs(v)+abs(p))*bound for v,p,bound in zip((a0,a1),(p0,p1),magnitude))
    require((1+gamma)*total+underflow<Q(sys.float_info.max), 'motor native constraint may overflow on an admitted state')


def read_table(path,dimension=2):
    require(sys.byteorder=='little' and struct.calcsize('Q')==8 and struct.calcsize('I')==4,
            'native motor table ABI is not the checked little-endian layout')
    data = path.read_bytes()
    require(len(data)>=72, 'truncated motor table')
    magic,n,flags,cells,functions,count,n0,n1,n2 = struct.unpack_from('<9Q',data)
    sizes = (n0,n1,n2)
    require(dimension in (2,3) and magic==0x434c415249545933 and n==dimension and flags==256+2*n
            and all(v>=2 for v in sizes[:n]) and all(v==0 for v in sizes[n:])
            and cells==math.prod(v-1 for v in sizes[:n]), 'invalid motor table header')
    width = 2*n+2
    expected = 72+8*(sum(sizes)+cells+1)+4*count+8*functions*width
    require(len(data)==expected, 'motor table layout/length mismatch')
    position = 72

    def take(fmt, number):
        nonlocal position
        size = struct.calcsize(fmt)
        result = struct.unpack_from('<'+str(number)+fmt,data,position)
        position += size*number
        return result
    edges = [take('d',size) for size in sizes[:n]]
    offsets, indices = take('Q',cells+1), take('I',count)
    rows = list(zip(*[iter(take('d',functions*width))]*width))
    require(all(all(map(math.isfinite,e)) and all(a<b for a,b in zip(e,e[1:])) for e in edges), 'motor table edges are not finite ordered cells')
    require(offsets[0]==0 and offsets[-1]==count and all(a<=b for a,b in zip(offsets,offsets[1:]))
            and all(i<functions for i in indices), 'motor table has invalid cell indices')
    require(all(row[0] in (0.,1.,2.) and all(map(math.isfinite,row)) for row in rows), 'invalid native motor table coefficient')
    return dict(edges=edges,offsets=offsets,indices=indices,rows=rows,cells=cells,functions=functions,
                sha256=hashlib.sha256(data).hexdigest())


def check_pruning(table, source_rows, by_native):
    """Exact integer affine box support at every cell, without corner lists."""
    denominator = math.lcm(*(v.denominator for _,row in source_rows for v in row))
    raw = [(kind,tuple(int(v*denominator) for v in row)) for kind,row in source_rows]
    edge_denominator = math.lcm(*(Q(v).denominator for e in table['edges'] for v in e))
    edges = [[int(Q(v)*edge_denominator) for v in e] for e in table['edges']]
    certificate = hashlib.sha256()
    omitted, constant_constraints = 0,0
    for key in range(table['cells']):
        i,j = divmod(key,len(edges[1])-1)
        low, high = (edges[0][i],edges[1][j]), (edges[0][i+1],edges[1][j+1])
        retained = set(table['indices'][table['offsets'][key]:table['offsets'][key+1]])
        choices = {}
        for kind in (0,1):
            ids = [by_native[index] for index in retained if source_rows[by_native[index]][0]==kind]
            direction = 1 if kind==0 else -1
            choices[kind] = sorted(ids,key=lambda rid: direction*(2*raw[rid][1][0]*edge_denominator
                +sum(v*(lo+hi) for v,lo,hi in zip(raw[rid][1][1:],low,high))),reverse=True)
        for index,(kind,row) in enumerate(raw):
            if kind==2:
                minimum = row[0]*edge_denominator+sum(v*(lo if v>=0 else hi) for v,lo,hi in zip(row[1:],low,high))
                require(minimum>=0, f'motor unconditional Bernstein constraint is not valid on cell {key}')
                constant_constraints += 1
                continue
            native = table['source_to_native'][index]
            if native in retained:
                continue
            direction = 1 if kind==0 else -1
            witness = None
            for candidate in choices[kind]:
                difference = [direction*(a-b) for a,b in zip(raw[candidate][1],row)]
                minimum = difference[0]*edge_denominator+sum(v*(lo if v>=0 else hi) for v,lo,hi in zip(difference[1:],low,high))
                if minimum>=0:
                    witness = candidate
                    break
            require(witness is not None, f'motor pruning lacks an exact dominance witness: cell {key}, constraint {index}')
            certificate.update(struct.pack('<3Q',key,index,witness))
            omitted += 1
    return dict(verified=True,cells=table['cells'],omitted_constraints_checked=omitted,
                unconditional_constraints_checked=constant_constraints,affine_dominance_sha256=certificate.hexdigest(),
                rule='A retained source bound dominates each omitted affine source bound throughout its indexed cell.')


