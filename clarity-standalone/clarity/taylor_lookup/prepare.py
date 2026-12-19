"""OFFLINE ONLY: compile certified first-order admissible-action lookup tables."""
import functools,itertools,json,math,os,struct,sys,time
from concurrent.futures import ProcessPoolExecutor
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
from .common import Pair,sha,bootstrap,REPO
from .offline import PreparedPredictor,NoPrediction
bootstrap()

@functools.lru_cache(None)
def predictor(name):return PreparedPredictor(name)

def settings(name):
    """The model's table construction settings (design file, section tables)."""
    from clarity.design import load
    return load(name)['tables']

def rounded(row,kind,domain):
    q=list(row);v=list(map(float,q));err=sum(abs(Q(a)-b)*Q(float(r)) for a,b,r in zip(v,q,[1.]+domain))
    # Conversion error plus a gamma_32 bound for native products and sums.
    variable=sum(abs(Q(a))*Q(float(r)) for a,r in zip(v[1:],domain))
    if variable:err+=Q(64,2**53-64)*(abs(q[0])+variable+1)
    target=q[0]+err if kind==0 else q[0]-err
    v[0]=float(target)
    if (kind==0 and Q(v[0])<target) or (kind!=0 and Q(v[0])>target):v[0]=math.nextafter(v[0],math.inf if kind==0 else -math.inf)
    return [float(kind),*v]

def rounded_global(row,kind):
    values=list(map(float,row));gamma=Q(64,2**53-64)
    if not any(row[1:]):
        target=row[0];v=float(target)
        if (kind==0 and Q(v)<target) or (kind!=0 and Q(v)>target):v=math.nextafter(v,math.inf if kind==0 else -math.inf)
        return [float(kind),v,*values[1:],*([0.]*(len(row)-1))]
    error=[2*(abs(Q(v)-q)+gamma*abs(Q(v))) for v,q in zip(values,row)]
    penalties=[]
    for e in error[1:]:
        v=float(e)
        if Q(v)<e:v=math.nextafter(v,math.inf)
        penalties.append(v if kind==0 else -v)
    target=Q(values[0])+error[0] if kind==0 else Q(values[0])-error[0];c=float(target)
    if (kind==0 and Q(c)<target) or (kind!=0 and Q(c)>target):c=math.nextafter(c,math.inf if kind==0 else -math.inf)
    # A (near-)zero constant (a zero source limit, the buck's 0 V) also covers
    # subnormal underflow of the native products.
    if abs(c)<2.0**-1020:c=c+(2.0**-1060 if kind==0 else -2.0**-1060)
    return [float(kind),c,*values[1:],*penalties]

def functions(corners,limits,action,h,nf,domain,steps,global_lti=False):
    result=[];seen=set()
    def add(c,d):
        if d:
            kind=0 if d>0 else 1;row=tuple(-v/d for v in c)
        else:kind=2;row=tuple(c)
        key=(kind,row)
        if key not in seen:result.append(rounded_global(row,kind) if global_lti else rounded(row,kind,domain));seen.add(key)
    add([-action[0]]+[Q(0)]*nf,Q(1));add([action[1]]+[Q(0)]*nf,Q(-1))
    controls={(Q(0),Q(0))}
    for j in range(steps):
        a=h*j/steps;b=h*(j+1)/steps
        controls.update(((a,a*a/2),((a+b)/2,a*b/2),(b,b*b/2)))
    for y,lowfield,highfield,lowgain,highgain,lowaccs,highaccs in corners:
        for lower,field,gain,accs,cap in ((True,lowfield,lowgain,lowaccs,limits[y][0]),(False,highfield,highgain,highaccs,limits[y][1])):
            for acc,ag in accs:
                for gweight,aweight in controls:
                    c=[gweight*f+aweight*a for f,a in zip(field,acc)];c[y+1]+=1;c[0]-=cap
                    d=gweight*gain+aweight*ag
                    if not lower:c=[-v for v in c];d=-d
                    add(c,d)
    return np.asarray(result,np.float64)

def vertices(edges,index,nf):
    points=np.asarray(list(itertools.product(*[(e[j],e[j+1]) for e,j in zip(edges,index)])),float)
    if nf==2*points.shape[1]:points=np.column_stack((points,np.abs(points)))
    elif nf==3 and points.shape[1]==2:points=np.column_stack((points,points[:,0]*points[:,1]))
    return np.column_stack((np.ones(len(points)),points))

def prune(rows,vs):
    values=rows[:,1:]@vs.T;middle=values.mean(axis=1);keep=[]
    for kind in (0,1,2):
        ids=np.flatnonzero(rows[:,0]==kind)
        if not len(ids):continue
        if kind==2:
            scale=1+np.abs(rows[ids,1:])@np.max(np.abs(vs),axis=0)
            keep.extend(ids[np.min(values[ids],axis=1)<1e-12*scale]);continue
        champ=ids[np.argmax(middle[ids]) if kind==0 else np.argmin(middle[ids])]
        delta=rows[ids,1:]-rows[champ,1:]
        difference=delta@vs.T
        pad=1e-12*(1+np.abs(delta)@np.max(np.abs(vs),axis=0))
        active=np.max(difference,axis=1)>-pad if kind==0 else np.min(difference,axis=1)<pad
        keep.extend(ids[active])
    return np.asarray(sorted(set(keep)),np.uint32)

def write_motor_source():
    """The motor's native preflight: its SysML bridge transition, the exact
    held-input map and the shield's recovery constants."""
    from clarity.dc_motor.model import MotorModel
    from clarity.dc_motor.shield import MotorShield
    from clarity.dc_motor.compiled_monitor import native_source
    from clarity.dc_motor.bridge import BRIDGE_BUDGET
    from clarity.methods import only;from clarity.uniform_model import model_path
    m=MotorModel(model_path(only('centred')));s=MotorShield(m);header=native_source(m)
    for name,value in dict(MOTOR_V=m.V,MOTOR_I=m.I,MOTOR_C=s.c,MOTOR_Z=s.z,MOTOR_BRIDGE=float(BRIDGE_BUDGET)).items():header+=f'constexpr double {name}={float(value).hex()};\n'
    header+='constexpr double MOTOR_M[4]={'+','.join(float(v).hex() for row in m.Mq for v in row)+'};\n'
    header+='constexpr double MOTOR_G[2]={'+','.join(float(v).hex() for v in m.Gq)+'};\n'
    header+=f'constexpr double MOTOR_FA={float(s.fa).hex()};\nconstexpr double MOTOR_FB={float(s.fb).hex()};\n'
    header+='inline bool motor_region(double w,double i){return std::isfinite(w+i)&&std::abs(i)<=MOTOR_I&&std::abs(w+MOTOR_C*i)<=MOTOR_Z;}\n'
    (HERE/'motor_source.h').write_text(header)

def lti(name):
    from clarity.methods import recovery;from clarity.uniform_model import model_path
    p=predictor(name);n=p.n;corners=[];method=recovery(name)   # the recovery method chosen from the SysML
    if method=='free-coordinate':
        from clarity.pendulum.lipschitz_shield import PendulumLipschitzShield
        m=PendulumLipschitzShield(model_path(name));bounds=list(map(float,m.recovery.bounds));counts=settings(name)['safety_cells']
        edges=[np.linspace(-b,b,k+1) for b,k in zip(bounds,counts)]
    elif method=='centred':
        from clarity.dc_motor.model import MotorModel
        m=MotorModel(model_path(name));from clarity.dc_motor.taylor import TaylorCurrentPredictor;bound=float(TaylorCurrentPredictor(m).initial_speed_bound);n0,n1=settings(name)['safety_edges'];edges=[np.linspace(-bound,bound,n0),np.linspace(-m.I,m.I,n1)]
    else:
        from clarity.prepared_devices.models import DeviceModel
        m=DeviceModel(name);n0,n1=settings(name)['safety_edges'];edges=[np.linspace(m.bounds[0],m.bounds[1],n0),np.linspace(m.bounds[2],m.bounds[3],n1)]
    domain=[max(abs(e[0]),abs(e[-1])) for e in edges]
    for k,y in enumerate(p.yi):
        accs=[[],[]]
        for sign in itertools.product((-1,1),repeat=n):
            delta=[sum(p.S[k][j]*sign[j]*p.A[j][i] for j in range(n)) for i in range(n)]
            du=sum(p.S[k][j]*sign[j]*p.B[j] for j in range(n))
            accs[0].append(([Q(0)]+[p.A2[y][i]-delta[i] for i in range(n)],p.AB[y]-du))
            accs[1].append(([Q(0)]+[p.A2[y][i]+delta[i] for i in range(n)],p.AB[y]+du))
        corners.append((y,[Q(0)]+p.A[y],[Q(0)]+p.A[y],p.B[y],p.B[y],*accs))
    limits={y:p.limits[k] for k,y in enumerate(p.yi)}
    rows=functions(corners,limits,p.action,p.h,n,domain,settings(name)['hold_subdivisions'],global_lti=True)
    indices=[];offsets=[0]
    for ix in itertools.product(*(range(len(e)-1) for e in edges)):
        ids=prune(rows,vertices(edges,ix,2*n));indices.extend(ids);offsets.append(len(indices))
    return name,edges,2*n,rows,np.asarray(offsets,np.uint64),np.asarray(indices,np.uint32)

def scalar_poly(p,index):
    """g on scalar interval `index` as base + slope x (Pairs), the secant error on g's side."""
    e=Q(float(p.scalar['edges'][index]));r=p.scalar['rows'][index];base=Pair(*r[:2]);slope=Pair(*r[2:4]);error=Q(float(r[4]))
    return base-slope*e+(Pair(-error,0) if p.bend>0 else Pair(0,error)),slope

def nonlinear_fields(p,edges,index):
    """Each rate on the cell as Pairs over the features (1, x0, x1[, x0 x1]), from the SysML split
    form: g of a term's state by its secant on the scalar interval that holds the cell."""
    nf=p.nf;R=p.rates;zero=lambda:[Pair(0) for _ in range(nf+1)];fields=[]
    for i in range(p.n):
        f=zero();f[0]=f[0]+R['base'][i]
        for j in range(p.n):f[j+1]=f[j+1]+R['A'][i][j]
        for t in R['terms']:
            st=t['state'];mid=(edges[st][index[st]]+edges[st][index[st]+1])/2
            k=min(len(p.scalar['edges'])-2,np.searchsorted(p.scalar['edges'],mid,side='right')-1);a,b=scalar_poly(p,k)
            row=zero()
            if not t['multiplier']:row[0]=a;row[st+1]=b
            elif len(t['multiplier'])==1 and t['multiplier'][0][1]==1 and t['multiplier'][0][0]!=st and nf==3:
                m=t['multiplier'][0][0];row[m+1]=a;row[3]=b          # (a + b x_s) x_m = a x_m + b x_s x_m
            else:raise ValueError('a nonlinear term outside the table features')
            for c in range(nf+1):f[c]=f[c]+t['coef'][i]*row[c]
        fields.append(f)
    return fields,R['B']

def nonlinear_chunk(task):
    name,edges,start,stop=task;p=predictor(name);nf=p.nf;shape=[len(e)-1 for e in edges]
    rows=[];offsets=[0]
    for key in range(start,stop):
        ix=np.unravel_index(key,shape);vs=vertices(edges,ix,nf);fields,gains=nonlinear_fields(p,edges,ix)
        midpoint=[(edges[j][ix[j]]+edges[j][ix[j]+1])/2 for j in range(2)]
        try:acc=p._region_acc(p.box(midpoint))
        except NoPrediction:   # a cell the inputs give no acceleration row: one always-refusing row
            rows.append([2.0,-1.0]+[0.0]*nf);offsets.append(len(rows));continue
        corners=[]
        for k,y in enumerate(p.yi):
            a,b,c,d=acc[k]
            corners.append((y,[v.lo for v in fields[y]],[v.hi for v in fields[y]],gains[y].lo,gains[y].hi,
                            [([a]+[Q(0)]*nf,b)],[([c]+[Q(0)]*nf,d)]))
        domain=np.max(np.abs(vs[:,1:]),axis=0).tolist();limits={y:p.limits[k] for k,y in enumerate(p.yi)}
        cell=functions(corners,limits,p.action,p.h,nf,domain,settings(name)['hold_subdivisions'])
        cell=cell[prune(cell,vs)];rows.extend(cell);offsets.append(len(rows))
    return name,start,np.asarray(rows,np.float64),np.asarray(offsets,np.uint64)

def write_table(result):
    name,edges,nf,rows,offsets,indices=result;path=HERE/'payload'/(name+'.bin');n=len(edges);p=predictor(name)
    with path.open('wb') as f:
        from clarity.methods import estimator
        f.write(struct.pack('<9Q',0x434c415249545933,n,nf|(256 if estimator(name)=='kf' else 0),len(offsets)-1,len(rows),len(indices),*(list(map(len,edges))+[0]*(3-n))))
        for e in edges:np.asarray(e,np.float64).tofile(f)
        offsets.tofile(f);indices.tofile(f);rows.tofile(f)
    return dict(model=name,source=Path(p.spec['source']).relative_to(REPO).as_posix(),source_sha256=p.source_hash,hold_seconds=str(p.h),
        dimension=n,features=nf,cells=len(offsets)-1,functions=len(rows),mean_candidates=len(indices)/(len(offsets)-1),
        bytes=path.stat().st_size,sha256=sha(path),first_order_bound_source_sha256=sha(HERE/'inputs'/(name+'.json')))

def linear_models():
    """The models with affine SysML rates (clarity.methods), in order."""
    from clarity.methods import models,estimator
    return [m for m in models() if estimator(m)=='kf']

def nonlinear_models():
    from clarity.methods import models,estimator
    return [m for m in models() if estimator(m)=='ekf']

def recovery_method(m):
    from clarity.methods import recovery
    return recovery(m)

def main():
    if '--lti-only' in sys.argv:
        path=HERE/'preparation.json';receipt=json.loads(path.read_text())
        for name in linear_models():receipt['models'][name]=write_table(lti(name));print(name,receipt['models'][name],flush=True)
        path.write_text(json.dumps(receipt,indent=2)+'\n');return
    begun=time.time();(HERE/'payload').mkdir(exist_ok=False);results={}
    for name in linear_models():results[name]=write_table(lti(name));print(name,results[name],flush=True)
    specs={}
    for name in nonlinear_models():
        p=predictor(name);edges=[np.asarray(e) for e in p.edges]
        # a cell lies within one scalar interval in every state a nonlinear term reads
        for st in {t['state'] for t in p.rates['terms']}:edges[st]=np.unique(np.r_[edges[st],p.scalar['edges']])
        shape=[len(e)-1 for e in edges];specs[name]=(edges,shape,[])
    tasks=[(name,edges,start,min(start+128,math.prod(shape))) for name,(edges,shape,_) in specs.items() for start in range(0,math.prod(shape),128)]
    with ProcessPoolExecutor(max_workers=__import__('clarity.workers', fromlist=['count']).count()) as pool:
        for name,start,rows,offsets in pool.map(nonlinear_chunk,tasks):specs[name][2].append((start,rows,offsets))
    for name,(edges,shape,chunks) in specs.items():
        chunks.sort(key=lambda x:x[0]);rows=np.concatenate([r for _,r,_ in chunks]);offsets=[0];base=0
        for _,r,off in chunks:offsets.extend((off[1:]+base).tolist());base+=len(r)
        results[name]=write_table((name,edges,predictor(name).nf,rows,np.asarray(offsets,np.uint64),np.arange(len(rows),dtype=np.uint32)))
        print(name,results[name],flush=True)
    if any(recovery_method(m)=='centred' for m in linear_models()):write_motor_source()
    print('prepared',f'{time.time()-begun:.0f}s',flush=True)   # not in the receipt: the rebuild's files are the same on every run
    (HERE/'preparation.json').write_text(json.dumps(dict(models=results,nominal_time_order=1,
        offline_rule='Bernstein inner polytope of the previously validated first-order enclosure; all time constraints eliminated offline',
        runtime='state-indexed lookup of precomputed admissible-action bound functions; no Taylor evaluator or solver',
        rounding='exact rational offline construction; bounded binary64 table coefficients and evaluation; certified dominance pruning'),indent=2)+'\n')
if __name__=='__main__':main()
