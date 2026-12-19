"""Defect-aware support certificates with independent exact-rational checking."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import hashlib,json,math
import copy
from functools import lru_cache
import numpy as np
from .kf_validated_flow import fq,ceilq




def json_write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def matrix(a):return [[fq(v) for v in row] for row in a]
def norm(a):return max(sum(map(abs,row)) for row in a)
def eye(n):return [[Q(i==j) for j in range(n)] for i in range(n)]
def mm(a,b):return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]
def upperfloat(v):
    value=float(v)
    return math.nextafter(value,math.inf) if fq(value)<v else value


def linear_profile(device,old_setup,old_env):
    from clarity.paths import ROOT
    from clarity.uniform_model import model_path
    source_hash=digest(model_path(device))
    return copy.deepcopy(_linear_profile(device,json.dumps(old_setup,sort_keys=True),json.dumps(old_env,sort_keys=True),source_hash))


def shield_positions(device):
    """The shield state's coordinates among the plant's states (SysML order): the pendulum
    shield's own state (lipschitz_shield.hold_data), every plant state otherwise."""
    from clarity.uniform_model import load,model_path
    full=list(load(model_path(device)).state_keys)
    if _method(device) != 'free-coordinate':return list(range(len(full)))
    from clarity.pendulum.lipschitz_shield import shield_keys
    return [full.index(k) for k in shield_keys()]


@lru_cache(maxsize=16)
def _linear_profile(device,setup_payload,envelope_payload,source_hash):
    old_setup,old_env=json.loads(setup_payload),json.loads(envelope_payload)
    from clarity.paths import ROOT
    from .linear_block import build_linear_block
    from .linear_kf import matrix as exact_matrix,eye as exact_eye
    from .linear_bounds import decision_rounding,absolute_map,upper
    if _method(device) == 'free-coordinate':
        from clarity.pendulum.residual_detector import PendulumPhysics
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        model=PendulumPhysics.from_sysml()
        path=model.source_path;source=PendulumLipschitzShield(path)
    elif _method(device) == 'offset':
        # The buck table shield (FirstOrderDevice) and its Taylor-checked region.
        from clarity.prepared_devices.models import DeviceModel
        from clarity.taylor_lookup.adapters import FirstOrderDevice
        source=FirstOrderDevice(device);model=source.model;path=model.path
    else:
        from clarity.dc_motor.model import MotorModel
        from clarity.dc_motor.shield import MotorShield
        model=MotorModel();path=model.path;source=MotorShield(model)
    detector={key:old_env['config'][key] for key in ('cusum_threshold','cusum_drift')}
    horizon=old_env.get('horizon_steps',old_env.get('task_horizon'))
    from clarity.design import load
    # The converged start (Assumption A, ASSUMPTIONS.md 4.9): one bound per state.
    bound=str(load(device)['case_b']['initial_error_bound'])
    block=build_linear_block(path,source,detector,horizon,linear=True,start_error=bound)
    spec,kf,errors=block['model'],block['kf'],block['bounds']
    coverage={}
    for case in block['runtime']['attack_cases']:
        choices=[i for i,value in enumerate(case['influence']) if Q(value)==0]
        if not choices:raise ValueError('raw source sensor requires the general source-projection enclosure')
        coverage[case['source_field']]=choices[0]
    if kf['delay_steps'] not in (0,1):   # the SysML reading delay (linear_spec.measurement_delay)
        raise ValueError('source observation timing is unsupported by the existing execution adapter')
    a,b=exact_matrix(kf['A']),[Q(row[0]) for row in kf['B']];n=len(a)
    # The attack-support recurrence measures the first m state coordinates
    # directly (C = I[:m]); the pendulum measures all four, the motor both.
    # Check that interface explicitly before reusing its checked dual proposals.
    m=len(kf['C'])
    if not 1<=m<=n or exact_matrix(kf['C'])!=exact_eye(n)[:m] or any(any(map(Q,row)) for row in kf['D']) or any(map(Q,kf['observation_offset'])) or any(map(Q,kf['offset'])):
        raise ValueError('generated observation/affine map is incompatible with the existing support recurrence')
    inverse=exact_matrix(kf['inverse_coordinates'])
    if any(v for i,row in enumerate(inverse) for j,v in enumerate(row) if i!=j) or any(map(Q,spec['coordinate_offset'])):
        raise ValueError('existing support conversion requires diagonal source coordinates without offsets')
    scale=[inverse[i][i] for i in range(n)]
    from scipy.signal import place_poles
    # Numerical pole placement proposes coefficients. coarse() checks contraction.
    comparison=[]
    for h in range(m):
        indices=list(range(n)) if n==2 or h==0 else list(range(1,n))
        sub=np.array([[float(a[i][j]) for j in indices] for i in indices])
        observation=np.array([float(a[h][j]) for j in indices])[:,None]
        poles=np.linspace(.4,.7,len(indices))
        proposed=place_poles(sub.T,observation,poles).gain_matrix.T[:,0]
        lift=[Q(0)]*n
        for i,value in zip(indices,proposed):lift[i]=fq(value)
        comparison.append(lift)
    pred=list(map(Q,errors['prediction_arithmetic']));corr=list(map(Q,errors['correction_arithmetic']))
    defect=list(map(Q,errors['flow_defect']));w=[v+r for v,r in zip(defect,pred)]
    estimate_domain=list(map(Q,errors['protected_estimate_domain']))
    physical_estimate=absolute_map(inverse,estimate_domain)
    decision=decision_rounding(kf,spec,physical_estimate,Q(errors['input_bound']))
    # A decision-center conversion is outside the posterior recurrence.
    margin=list(map(upper,decision[1:] if _method(device) == 'free-coordinate' else decision))
    arithmetic_budget=upper(max(pred+corr+decision))
    measurement=list(map(Q,errors['measurement_error']))
    conv=dict(gain=[[float(Q(v)) for v in row] for row in kf['K']],
        normalization=[[float(Q(v)) for v in row] for row in kf['S']],
        source_stability=kf['convergence'],start='the converged start (ASSUMPTIONS.md 4.9)',
        start_error=errors['start_error'],initial_error_rational=errors['initial_error'])
    return dict(device=device,raw_sensor_cases=coverage,model_sha256=spec['source_sha256'],A=kf['A'],B=list(map(str,b)),
        K=kf['K'],S=kf['S'],scale=list(map(str,scale)),domain=errors['source_domain'],
        voltage=errors['input_bound'],initial=errors['initial_error'],start_error=errors['start_error'],start_error_kf=errors['start_error_kf'],
        convergence=conv,config=detector,defect=dict(radius=errors['flow_defect']),w=list(map(str,w)),
        correction=list(map(str,corr)),measurement=list(map(str,measurement)),
        comparison=[[str(v) for v in row] for row in comparison],source_initial_state=spec['initial_state'],
        arithmetic_budget=str(arithmetic_budget),measurement_budget=str(max(measurement)),
        horizon=horizon,suffix=old_setup['suffix'],
        decision_rounding=list(map(str,margin)),construction=block)


def coarse(profile,h,initial):
    a,k=matrix(profile['A']),matrix(profile['K']);n=len(a);l=list(map(Q,profile['comparison'][h]))
    f=[[a[i][j]-l[i]*a[h][j] for j in range(n)] for i in range(n)]
    channels=len(k[0])
    g=[[l[i]*Q(j==h)-k[i][j] for j in range(channels)] for i in range(n)]
    indices=list(range(n)) if n==2 or h==0 else [1,2,3]
    if len(indices)<n and any(f[i][0] for i in indices):raise ValueError('comparison subsystem does not close')
    f=[[f[i][j] for j in indices] for i in indices];g=[g[i] for i in indices]
    w=list(map(Q,profile['w']));c=list(map(Q,profile['correction']));m=Q(profile['measurement'][h])
    extra=[sum(abs(Q(i==j)-l[i]*Q(j==h))*w[j] for j in range(n))+c[i]+abs(l[i])*m for i in indices]
    power=eye(len(indices));powers=[]
    for block in range(1,401):
        powers.append(power);power=mm(power,f)
        if norm(power)<Q(1,2):break
    else:raise ValueError('comparison contraction failed')
    contraction=norm(power)
    s=matrix(profile['S']);cap=fq(profile['config']['cusum_threshold'])+fq(profile['config']['cusum_drift'])
    from clarity.pendulum.kf_envelope import sqrtq
    residual=sqrtq(cap*max(s[i][i] for i in range(channels)))
    inputs=[[v*residual for v in row]+[extra[i]*Q(i==j) for j in range(len(indices))] for i,row in enumerate(g)]
    tail=sum(norm(mm(p,inputs)) for p in powers)/(1-contraction)
    transient=max(norm(p) for p in powers)*max(initial)
    power=eye(len(indices));bounds=[Q(0)]*len(indices)
    for _ in range(180 if n==4 else 96):
        impulse=mm(power,inputs)
        bounds=[v+sum(map(abs,row)) for v,row in zip(bounds,impulse)]
        power=mm(power,f)
    bounds=[ceilq(v+sum(map(abs,row))*tail+transient) for v,row in zip(bounds,power)]
    if len(indices)<n:
        inc=sum(abs(a[0][j])*bounds[j-1] for j in indices)+residual*sum(map(abs,k[0]))+w[0]+c[0]
        bounds=[ceilq(initial[0]+profile['horizon']*inc)]+bounds
    return dict(block=block,contraction=str(contraction),bounds=list(map(str,bounds)))


def _row_bound(profile,item):
    row,initial=item;return linear_bound(profile,row,initial)


def linear_bound(profile,row,initial):
    # The same exact value in GMP rationals (identical on every compared row; 18x faster).
    from .fast_rational import linear_bound as exact
    return exact(profile,row,initial)


def construct(device,source,output,horizon=None):
    source,output=Path(source),Path(output);output.mkdir(parents=True,exist_ok=False)
    old_setup=json.loads((source/'setup.json').read_text());old_env=json.loads((source/'envelope.json').read_text())
    # The CUSUM threshold is declared in the design file; the drift and the attack length N
    # are the synthesis's (computed by the pipeline from the SysML and the design file's rule).
    # An explicit horizon replaces the attack length.
    from clarity.design import load
    cusum=load(device)['cusum']
    if old_env['config']['cusum_threshold']!=cusum['threshold']:raise ValueError(f'{device} synthesis CUSUM threshold differs from the design file')
    recorded=old_env.get('horizon_steps',old_env.get('task_horizon'))
    if horizon is None:horizon=recorded
    if old_env.get('horizon_steps')!=horizon:
        if type(horizon) is not int or horizon<1:raise ValueError('positive integer horizon required')
        old_env=dict(old_env,horizon_steps=horizon)
    # The synthesis supplies proposals. Every resulting bound is checked again.
    profile=linear_profile(device,old_setup,old_env)
    original='dual-certificates.jsonl' if _method(device) == 'free-coordinate' else 'certificates.jsonl'
    rows=[json.loads(v) for v in (source/original).read_text().splitlines()]
    position={j:i for i,j in enumerate(shield_positions(device))}
    n=len(position);radii=[Q(0)]*n
    initial=list(map(Q,profile['initial']));profile['coarse']=[coarse(profile,h,initial) for h in range(len(profile['S']))]
    from .parallel import pmap
    starts=[list(map(Q,profile['coarse'][row['honest']]['bounds'])) if row['steps']==profile['suffix'] else initial for row in rows]
    bounds=pmap(_row_bound,profile,list(zip(rows,starts)))
    for row,b,bound in zip(rows,starts,bounds):
        row['initial']=list(map(str,b));row['bound']=str(bound)
        index=position[row['coordinate']] if _method(device) == 'free-coordinate' else row['coordinate']
        radii[index]=max(radii[index],Q(row['bound'])*Q(profile['scale'][index])+Q(profile['decision_rounding'][index]))
    with (output/'certificates.jsonl').open('w') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    env=dict(old_env,rational_radius=list(map(str,radii)),radius=list(map(upperfloat,radii)),repair_schema='clarity.kf-converged-start.v1',
        protected_length=profile['horizon'],initial_error=profile['initial'],start_error=profile['start_error'],
        arithmetic_budget=profile['arithmetic_budget'],measurement_budget=profile['measurement_budget'])
    env['status']='certified_continuous_defect_envelope'
    env['model_sha256']=profile['model_sha256']
    env['arithmetic']='validated source-flow defects, exact residual/CUSUM and checked point arithmetic'
    env['convergence']=profile['convergence'];env['config']=profile['config']
    if any(Q(s) != 1 for s in profile['scale']):env['normalized_rational_radius']=[str(v/Q(s)) for v,s in zip(radii,profile['scale'])]
    setup=dict(profile=profile,source_setup=old_setup,source_envelope=old_env)
    json_write(output/'setup.json',setup);json_write(output/'envelope.json',env)
    json_write(output/'repaired.json',dict(schema=env['repair_schema'],device=device,source_hash=profile['model_sha256']))
    result=check(output);json_write(output/'independent-check.json',result)
    return result


def check(directory):
    directory=Path(directory);setup=json.loads((directory/'setup.json').read_text());profile=setup['profile'];device=profile['device']
    if type(profile['horizon']) is not int or profile['horizon']<1:raise ValueError('positive integer protected length required')
    if any(not math.isfinite(float(v)) or float(v)<=0 for v in profile['config'].values()):raise ValueError('positive finite detector configuration required')
    expected=linear_profile(device,setup['source_setup'],setup['source_envelope'])
    expected['coarse']=[coarse(expected,h,list(map(Q,expected['initial']))) for h in range(len(expected['S']))]
    if expected!=profile:raise ValueError('source/defect/converged-start reconstruction mismatch')
    env=json.loads((directory/'envelope.json').read_text());radii=[Q(0)]*len(env['radius']);seen=set()
    lines=[json.loads(line) for line in (directory/'certificates.jsonl').read_text().splitlines()]
    from .parallel import pmap
    values=pmap(_row_bound,profile,[(row,list(map(Q,profile['coarse'][row['honest']]['bounds'] if row['steps']==profile['suffix'] else profile['initial']))) for row in lines])
    for position,row in enumerate(lines):
        h=row['honest'];steps=row['steps']
        if h not in range(len(profile['S'])) or not 1<=steps<=profile['suffix']:raise ValueError('invalid certificate case')
        i=row['coordinate'];target=profile['A'][i] if _method(device) == 'free-coordinate' else [str(Q(i==j)) for j in range(len(shield_positions(device)))]
        if list(map(fq,row['target']))!=list(map(Q,target)):raise ValueError('linear target mismatch')
        initial=profile['coarse'][h]['bounds'] if steps==profile['suffix'] else profile['initial']
        if row['initial']!=initial or len(row['lambda_'])!=steps or len(row['nu'])!=steps:raise ValueError('linear witness mismatch')
        value=values[position];key=(h,steps,i)
        index=shield_positions(device).index(i)
        radii[index]=max(radii[index],Q(row['bound'])*Q(profile['scale'][index])+Q(profile['decision_rounding'][index]))
        if key in seen or value>Q(row['bound']):raise ValueError('invalid or duplicate support certificate')
        seen.add(key)
    expected_keys={(h,n,k) for h in range(len(profile['S'])) for n in range(1,profile['suffix']+1) for k in ((1,2,3) if _method(device) == 'free-coordinate' else (0,1))}
    if seen!=expected_keys:raise ValueError('missing prefix/case coverage')
    if env['config']!=profile['config'] or env['model_sha256']!=profile['model_sha256'] or env['protected_length']!=profile['horizon']:raise ValueError('repaired metadata mismatch')
    if env['arithmetic_budget']!=profile['arithmetic_budget'] or env['measurement_budget']!=profile['measurement_budget']:raise ValueError('numerical budget mismatch')
    if env['convergence']!=profile['convergence'] or env['initial_error']!=profile['initial'] or env['start_error']!=profile['start_error']:raise ValueError('runtime converged-start metadata mismatch')
    if env.get('horizon_steps',env.get('task_horizon'))!=profile['horizon']:raise ValueError('runtime horizon mismatch')
    if any(Q(s) != 1 for s in profile['scale']) and list(map(Q,env['normalized_rational_radius']))!=[Q(v)/Q(s) for v,s in zip(env['rational_radius'],profile['scale'])]:raise ValueError('normalized margin conversion mismatch')
    if any(Q(r)<v for r,v in zip(env['rational_radius'],radii)) or any(fq(r)<Q(q) for r,q in zip(env['radius'],env['rational_radius'])):raise ValueError('runtime envelope shrank')
    return dict(verified=True,device=device,certificates=len(seen),continuous_defect_checked=True,converged_start_checked=True,
        arithmetic='exact rational support certificates and outward interval transition bounds',radius=env['radius'])
