"""Calculated N-step enclosures using each source sensor's honest projection."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import json
from functools import lru_cache
import numpy as np
from .linear_kf import matrix,eye,mm,mv,transpose
from .linear_bounds import upper,sqrt_upper,absolute_map,decision_rounding


def norm(a):return max((sum(map(abs,row)) for row in a),default=Q(0))


def dual_cost(kf,bounds,detector,h,target,witness):
    from .kf_certificate_replay import positive_inverse,square_identity,budget
    a,c,k,s=map(lambda key:matrix(kf[key]),('A','C','K','S'));h=matrix(h);v=mm(h,c)
    weights=list(map(Q,witness['weights']));nus=matrix(witness['nu']);p=list(target);cost=Q(0)
    if len(weights)!=witness['steps'] or len(nus)!=len(weights) or any(value<=0 for value in weights):raise ValueError('invalid source dual witness lengths or weights')
    if any(len(row)!=len(h) for row in nus):raise ValueError('invalid source honest-projection witness shape')
    inv=positive_inverse(s)
    w=[Q(x)+Q(y) for x,y in zip(bounds['flow_defect'],bounds['prediction_arithmetic'])]
    corr=[Q(x)+Q(y) for x,y in zip(bounds['correction_arithmetic'],bounds['initial_error'])]
    for weight,nu in zip(reversed(weights),reversed(nus)):
        hv=[sum(nu[i]*h[i][j] for i in range(len(h))) for j in range(len(c))]
        truth=[sum(nu[i]*v[i][j] for i in range(len(v))) for j in range(len(a))]
        residual=[-sum(k[i][j]*p[i] for i in range(len(a)))-hv[j] for j in range(len(c))]
        cost+=square_identity(s,inv,residual,weight)
        cost+=sum(abs(pi+hi)*wi+abs(pi)*ci for pi,hi,wi,ci in zip(p,truth,w,corr))
        cost+=sum(abs(value)*Q(error) for value,error in zip(hv,bounds['measurement_error']))
        p=[sum((p[i]+truth[i])*a[i][j] for i in range(len(a))) for j in range(len(a))]
    return upper(cost+budget(weights,Q(detector['cusum_threshold']),Q(detector['cusum_drift'])))


def dual_proposal(kf,detector,h,target,steps):
    import cvxpy as cp
    a,c,k,s=(np.array(matrix(kf[key]),float) for key in ('A','C','K','S'));h=np.array(matrix(h),float)
    # Remove coordinates that cannot affect either the safety target or the
    # honest observation. This is a source-calculated invariant subsystem.
    observed=h@c;target=np.array(target,float)
    indices={i for row in np.vstack((observed,target[None])) for i,value in enumerate(row) if value}
    while True:
        following=indices|{j for i in indices for j,value in enumerate(a[i]) if value}
        if following==indices:break
        indices=following
    indices=sorted(indices);a=a[np.ix_(indices,indices)];c=c[:,indices];k=k[indices,:];target=target[indices]
    n=len(a);m=len(c);steps+=1
    increment=k@s@k.T+np.array(matrix(kf['Q']),float)[np.ix_(indices,indices)]
    diagonal=np.diag(increment);fallback=np.diag(np.array(matrix(kf['P0']),float))[indices]
    scale=np.sqrt(np.where(diagonal>0,diagonal,fallback))
    rs=np.sqrt(np.diag(s));hs=np.sqrt(np.diag(h@s@h.T))
    e=cp.Variable((n,steps+1));r=cp.Variable((m,steps));z=cp.Variable(steps+1)
    physical=cp.multiply(scale[:,None],e);residual=cp.multiply(rs[:,None],r)
    constraints=[e[:,0]==0,z>=0,z<=float(Q(detector['cusum_threshold']))];energies=[];truth=[]
    inv=np.diag(rs)@np.linalg.inv(s)@np.diag(rs)
    dynamics=np.diag(1/scale)@a@np.diag(scale);gain=np.diag(1/scale)@k@np.diag(rs)
    honest_state=np.diag(1/hs)@h@c@a@np.diag(scale);honest_residual=np.diag(1/hs)@h@np.diag(rs)
    for j in range(steps):
        constraints.append(e[:,j+1]==dynamics@e[:,j]-gain@r[:,j])
        honest=honest_state@e[:,j]-honest_residual@r[:,j]==0
        energy=cp.quad_form(r[:,j],cp.psd_wrap(inv))<=float(Q(detector['cusum_drift']))+z[j+1]-z[j]
        constraints += [honest,energy];truth.append(honest);energies.append(energy)
    target=np.array(target,float);output=max(abs(target*scale))
    problem=cp.Problem(cp.Maximize(target@physical[:,-1]/output),constraints)
    try:problem.solve(solver='CLARABEL',tol_gap_abs=1e-8,tol_feas=1e-8,tol_gap_rel=1e-8,max_iter=200)
    except cp.error.SolverError:
        try:problem.solve(solver='CLARABEL',tol_gap_abs=1e-6,tol_feas=1e-6,tol_gap_rel=1e-6,max_iter=300)
        except cp.error.SolverError:problem.solve(solver='SCS',eps=1e-5,max_iters=20000)

    if problem.status not in ('optimal','optimal_inaccurate'):raise ValueError('source projection dual search failed')
    weights=[str(Q(max(1e-18,output*float(np.asarray(row.dual_value).item())))) for row in energies]
    nu=[[str(Q(float(value)*output/hs[i])) for i,value in enumerate(np.asarray(row.dual_value).reshape(-1))] for row in truth]
    return dict(steps=steps,weights=weights,nu=nu)


def one_case(kf,bounds,detector,projection,targets,steps):
    a,c,k,s=map(lambda key:matrix(kf[key]),('A','C','K','S'));n=len(a)
    h=matrix(projection);v=mm(h,c)
    indices={i for row in targets+v for i,value in enumerate(row) if value}
    while True:
        expanded=indices|{j for i in indices for j,value in enumerate(a[i]) if value}
        if expanded==indices:break
        indices=expanded
    indices=sorted(indices)
    if not indices:raise ValueError('source safety/error subsystem is empty')
    sub=[[a[i][j] for j in indices] for i in indices]
    observed=mm(v,a);observed=[[row[j] for j in indices] for row in observed]
    if not observed:raise ValueError('single source sensor leaves no honest measurement for this bound')
    from scipy.signal import place_poles
    poles=np.linspace(.4,.7,len(indices))
    proposed=place_poles(np.array(sub,float).T,np.array(observed,float).T,poles).gain_matrix.T
    l=[[Q(0)]*len(h) for _ in range(n)]
    for i,row in zip(indices,proposed):l[i]=[Q(float(value)) for value in row]
    lv=mm(l,v);lh=mm(l,h)
    j=[[Q(i==col)-lv[i][col] for col in range(n)] for i in range(n)]
    f=mm(j,a);g=[[x-y for x,y in zip(row,kr)] for row,kr in zip(lh,k)]
    w=[Q(x)+Q(y) for x,y in zip(bounds['flow_defect'],bounds['prediction_arithmetic'])]
    forcing=[sum(abs(x)*bound for x,bound in zip(row,w))+Q(corr)+sum(abs(x)*Q(bound) for x,bound in zip(hr,bounds['measurement_error']))
             for row,corr,hr in zip(j,bounds['correction_arithmetic'],lh)]
    f=[[f[i][col] for col in indices] for i in indices];g=[g[i] for i in indices]
    forcing=[forcing[i] for i in indices];initial=[Q(bounds['initial_error'][i]) for i in indices]
    cap=Q(detector['cusum_threshold'])+Q(detector['cusum_drift'])
    def impulse(power):
        transformed=mm(power,g)
        return [upper(sqrt_upper(cap*sum(row[i]*s[i][j]*row[j] for i in range(len(row)) for j in range(len(row))))+extra)
                for row,extra in zip(transformed,absolute_map(power,forcing))]
    power=eye(len(indices));powers=[];contraction=None
    for block in range(1,401):
        powers.append(power);power=mm(power,f)
        if norm(power)<Q(1,2):contraction=norm(power);break
    if contraction is None:
        if steps>400:raise ValueError('calculated source comparison has not established contraction')
        length=steps
    else:length=min(steps,max(64,4*len(indices)*len(powers)))
    power=eye(len(indices));accumulated=[Q(0)]*len(indices);peak=[Q(0)]*len(indices)
    for _ in range(length):
        term=impulse(power);accumulated=[upper(a+b) for a,b in zip(accumulated,term)]
        power=mm(power,f);current=[upper(a+b) for a,b in zip(accumulated,absolute_map(power,initial))]
        peak=[max(a,b) for a,b in zip(peak,current)]
    if steps>length:
        uniform=sum(max(impulse(p)) for p in powers)/(1-contraction)
        transient=max(norm(p) for p in powers)*max(initial)
        tail=absolute_map(power,[uniform]*len(indices))
        peak=[max(v,upper(a+b+transient)) for v,a,b in zip(peak,accumulated,tail)]
    error=[Q(0)]*n
    for i,value in zip(indices,peak):error[i]=value
    radius=[upper(sum(abs(row[i])*error[i] for i in range(n))) for row in targets]
    return dict(indices=indices,honest_projection=projection,comparison=[[str(value) for value in row] for row in l],
        contraction=None if contraction is None else str(contraction),prefix_length=length,
        posterior_error=list(map(str,error)),target_error=list(map(str,radius)))


def derive_enclosure(spec,kf,bounds,contract,detector,steps,witnesses=None):
    payload=json.dumps([spec,kf,bounds,contract,detector,steps,witnesses],sort_keys=True)
    return json.loads(_cached(payload))


@lru_cache(maxsize=16)
def _cached(payload):
    spec,kf,bounds,contract,detector,steps,witnesses=json.loads(payload)
    a=matrix(kf['A']);inverse=matrix(kf['inverse_coordinates']);n=len(a);power=eye(n)
    lag=[Q(0)]*n;w=[Q(x)+Q(y) for x,y in zip(bounds['flow_defect'],bounds['prediction_arithmetic'])]
    for _ in range(kf['delay_steps']):
        lag=[x+y for x,y in zip(lag,absolute_map(power,w))];power=mm(a,power)
    projection=mm(inverse,power);indices=bounds['shield_region']['indices'];targets=[projection[i] for i in indices]
    domain=[Q(x)+abs(Q(offset)) for x,offset in zip(bounds['protected_estimate_domain'],spec['coordinate_offset'])]
    physical=absolute_map(inverse,domain)
    rounding=decision_rounding(kf,spec,physical,Q(bounds['input_bound']))
    extra=absolute_map(inverse,lag);radii=[Q(0)]*len(indices);cases=[];computed={};proposals={}
    for case_index,attack in enumerate(contract['attack_cases']):
        key=json.dumps(attack['honest_projection'])
        if key not in computed:computed[key]=one_case(kf,bounds,detector,attack['honest_projection'],targets,steps)
        case=dict(computed[key],source_field=attack['source_field'])
        if len(attack['honest_projection'])==len(kf['C']) and steps<=96:
            c=matrix(kf['C']);k=matrix(kf['K']);jc=mm(k,c)
            correction=[[Q(i==j)-jc[i][j] for j in range(n)] for i in range(n)]
            honest_f=mm(correction,a)
            noise=[Q(x)+Q(y) for x,y in zip(bounds['flow_defect'],bounds['prediction_arithmetic'])]
            forcing=[Q(corr)+sum(abs(value)*bound for value,bound in zip(row,noise))+sum(abs(value)*Q(bound) for value,bound in zip(kr,bounds['measurement_error'])) for row,corr,kr in zip(correction,bounds['correction_arithmetic'],k)]
            error=list(map(Q,bounds['initial_error']));peak=[Q(0)]*len(targets)
            for prefix in range(1,steps+1):
                power=eye(n);forced=[Q(0)]*n
                for _ in range(prefix):
                    forced=[x+y for x,y in zip(forced,absolute_map(power,forcing))];power=mm(power,honest_f)
                values=[x+y for x,y in zip(forced,absolute_map(power,error))]
                peak=[max(value,bound) for value,bound in zip(peak,absolute_map(targets,values))]
            case['target_error']=[str(min(Q(old),upper(new))) for old,new in zip(case['target_error'],peak)]
        elif steps<=96:
            checked=[];optimized=[]
            supplied=None if witnesses is None else witnesses['cases'][case_index].get('dual_witnesses')
            if supplied is not None and len(supplied)!=len(targets):raise ValueError('source target witness coverage mismatch')
            for target_index,target in enumerate(targets):
                proposal_key=(key,target_index)
                if supplied is None and proposal_key not in proposals:proposals[proposal_key]=dual_proposal(kf,detector,attack['honest_projection'],target,steps)
                witness=proposals[proposal_key] if supplied is None else supplied[target_index]
                if witness['steps']!=steps+1:raise ValueError('source prefix-padding witness horizon mismatch')
                positive=dual_cost(kf,bounds,detector,attack['honest_projection'],target,witness)
                negative=dict(witness,nu=[[str(-Q(value)) for value in row] for row in witness['nu']])
                opposite=dual_cost(kf,bounds,detector,attack['honest_projection'],target,negative)
                if opposite<positive:witness=negative;positive=opposite
                checked.append(witness);optimized.append(str(min(Q(case['target_error'][target_index]),positive)))
            case['target_error']=optimized;case['dual_witnesses']=checked
        radius=[upper(Q(value)+extra[i]+rounding[i]) for value,i in zip(case['target_error'],indices)]
        case['physical_radius']=list(map(str,radius));cases.append(case)
        radii=[max(a,b) for a,b in zip(radii,radius)]
    return json.dumps(dict(schema='clarity.source-sensor-enclosure.v1',horizon=steps,cases=cases,
        indices=indices,physical_radius=list(map(str,radii)),sensor_identity='unknown',
        arithmetic='exact rational comparison identities and accepted-CUSUM ellipsoid support bounds'),sort_keys=True)
