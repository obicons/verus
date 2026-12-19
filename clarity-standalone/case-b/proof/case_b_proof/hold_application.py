"""Backend predicates and the runtime selector binding."""
import ast
import copy
import hashlib
import json
import re
import subprocess
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from .algebra import Poly, require, matrix, mm, mv, quadratic, positive_ldl, positive_quadratic_terms
from .runtime_equations import EquationBinding, canonical
from .backend_bindings import return_value


def _named(key):
    """The model whose detected SysML properties choose method `key` (clarity.methods.only)."""
    from clarity.methods import only
    return only(key)



def cpp_body(source, signature):
    require(source.count(signature)==1, 'native evaluator signature changed: '+signature)
    start = source.index('{',source.index(signature))
    depth = 1
    for end in range(start+1,len(source)):
        depth += (source[end]=='{')-(source[end]=='}')
        if depth==0:
            return source[start+1:end]
    require(False,'unclosed native evaluator body')


def tokens(source):
    source = re.sub(r'//[^\n]*|/\*.*?\*/','',source,flags=re.S)
    return re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d*)?|[^\s]',source)


def bind_native(root):
    relative = 'clarity/taylor_lookup/lookup.cpp'
    text = (root/relative).read_text()
    bodies = {
        'explicit Table(': '''std::ifstream in(path,std::ios::binary);uint64_t h[9];in.read((char*)h,sizeof(h));
          if(!in||h[0]!=0x434c415249545933ULL)throw 1;
          n=h[1];global=h[2]&256;nf=h[2]&255;cells=h[3];functions=h[4];count=h[5];
          if(n<2||n>3||nf<n||nf>6||cells>10000000||functions>100000000)throw 1;
          for(int j=0;j<3;j++){ne[j]=h[6+j];edges[j].resize(ne[j]);in.read((char*)edges[j].data(),8*ne[j]);}
          offsets.resize(cells+1);indices.resize(count);rows.resize(functions*(nf+2));
          in.read((char*)offsets.data(),8*(cells+1));in.read((char*)indices.data(),4*count);in.read((char*)rows.data(),8*rows.size());
          if(!in||offsets.back()!=count)throw 1;
          crows.resize(count*(nf+2));
          for(uint64_t i=0;i<count;i++){if(indices[i]>=functions)throw 1;std::copy_n(&rows[(uint64_t)indices[i]*(nf+2)],nf+2,&crows[i*(nf+2)]);}''',
        'int cell(': '''key=0;for(unsigned j=0;j<n;j++){
          if(!std::isfinite(x[j])||x[j]<edges[j].front()||x[j]>edges[j].back())return 2;
          size_t k=std::upper_bound(edges[j].begin(),edges[j].end(),x[j])-edges[j].begin()-1;
          k=std::min(k,edges[j].size()-2);key=key*(edges[j].size()-1)+k;
        }return 0;''',
        'int at(': '''double feature[6]={x[0],x[1],n==3?x[2]:x[0]*x[1],0.,0.,0.};
          if(global||nf==2*n)for(unsigned j=0;j<n;j++)feature[n+j]=std::abs(x[j]);
          double lo=-INFINITY,hi=INFINITY;
          for(uint64_t i=all?0:offsets[key];i<(all?functions:offsets[key+1]);i++){
            const double*r=all?&rows[i*(nf+2)]:&crows[i*(nf+2)];double v=r[1];
            for(unsigned j=0;j<nf;j++)v+=r[2+j]*feature[j];
            if(r[0]==0.)lo=std::max(lo,v);else if(r[0]==1.)hi=std::min(hi,v);else if(v<0.)return 1;
          }out[0]=lo;out[1]=hi;return lo<=hi?0:1;''',
        'int point(': '''uint64_t k;int rc=cell(x,k);if(!rc)return at(x,k,out);
          if(global){for(unsigned j=0;j<n;j++)if(!std::isfinite(x[j]))return 2;return at(x,0,out,true);}return rc;''',
        'int lookup_interval(': '''try{return box?((Table*)handle)->box(box,x,out):((Table*)handle)->point(x,out);}catch(...){return 2;}''',
        # the table shield's box evaluation (cell-local tables: every cell the box touches, every row
        # at the sub-box corners). box_general is that evaluation as written first (thread-local knot
        # lists, cell() of each sub-box's middle, at() at each corner). box is the same evaluation:
        # - the knots are the same values (the box ends and the edges strictly inside, on the stack;
        #   box_general when a dimension has more than 62 inside edges);
        # - a sub-box's cell is cell()'s: the cell its knot position names is taken only where the
        #   middle satisfies e[k] <= middle < e[k+1] (or is the domain's end in the last cell), which
        #   is upper_bound's result, else cell() itself;
        # - corners computes, for each corner, at()'s value of every row with the same operations in
        #   the same order (r[1], then + r[2+j] f_j for j in feature order, the features as at()'s),
        #   reduces each corner's lower and upper ends over the rows in row order as at() does, and
        #   folds the corners in corner order as box_general does (the feature count a compile-time
        #   constant where box dispatches on nf, the same count); a condition row below 0 at any
        #   corner, or an empty corner, refuses (rc 1) as at() does.
        # So the result, and every refusal, is box_general's, bit for bit.
        'int box(': '''
  bool point_box=true;for(unsigned j=0;j<n;j++){
   if(!std::isfinite(b[2*j])||!std::isfinite(b[2*j+1])||b[2*j]>x[j]||b[2*j+1]<x[j])return 2;
   point_box &= b[2*j]==b[2*j+1];
  }
  if(point_box)return point(x,out);
  if(global){
   out[0]=-INFINITY;out[1]=INFINITY;
   for(unsigned corner=0;corner<(1u<<n);corner++){
    double p[3]={b[(corner&1)],b[2+((corner>>1)&1)],n==3?b[4+((corner>>2)&1)]:0.},v[2];
    int rc=point(p,v);if(rc)return rc;out[0]=std::max(out[0],v[0]);out[1]=std::min(out[1],v[1]);
   }return out[0]<=out[1]?0:1;
  }
  constexpr size_t KMAX=64;double kn[3][KMAX];size_t kc[3];int64_t first[3];bool fits=true;
  for(unsigned j=0;j<n;j++){
   if(b[2*j]<edges[j].front()||b[2*j+1]>edges[j].back())return 2;
   auto f=std::upper_bound(edges[j].begin(),edges[j].end(),b[2*j]),l=std::lower_bound(f,edges[j].end(),b[2*j+1]);
   first[j]=f-edges[j].begin();size_t m=(size_t)(l-f);if(m+2>KMAX){fits=false;break;}
   kn[j][0]=b[2*j];std::copy(f,l,&kn[j][1]);kn[j][m+1]=b[2*j+1];kc[j]=m+2;
  }
  if(!fits)return box_general(b,out);
  if(n==2){kn[2][0]=kn[2][1]=0.;kc[2]=2;first[2]=0;}
  out[0]=-INFINITY;out[1]=INFINITY;
  for(size_t i=0;i+1<kc[0];i++)for(size_t j=0;j+1<kc[1];j++)for(size_t k=0;k+1<kc[2];k++){
   const double a[3]={kn[0][i],kn[1][j],kn[2][k]},c[3]={kn[0][i+1],kn[1][j+1],kn[2][k+1]};
   const size_t at_[3]={i,j,k};
   double middle[3]={(a[0]+c[0])/2,(a[1]+c[1])/2,(a[2]+c[2])/2};
   uint64_t key=0;bool direct=true;
   for(unsigned d=0;d<n&&direct;d++){
    const std::vector<double>&e=edges[d];int64_t last=(int64_t)e.size()-2;
    int64_t kk=std::min<int64_t>(first[d]-1+(int64_t)at_[d],last);
    if(kk<0||!(e[kk]<=middle[d]&&(middle[d]<e[kk+1]||(kk==last&&middle[d]==e[kk+1]))))direct=false;
    else key=key*(e.size()-1)+(uint64_t)kk;
   }
   if(!direct){int rc=cell(middle,key);if(rc)return rc;}
   int rc=n==3?(nf==6?corners<3,6>(a,c,key,out):corners<3,0>(a,c,key,out)):(nf==4?corners<2,4>(a,c,key,out):nf==3?corners<2,3>(a,c,key,out):nf==2?corners<2,2>(a,c,key,out):corners<2,0>(a,c,key,out));if(rc)return rc;
  }
  return out[0]<=out[1]?0:1;
 ''',
        'int corners(': '''
  constexpr unsigned CN=1u<<NN;double f[CN][6],lo[CN],hi[CN];
  for(unsigned q=0;q<CN;q++){
   double p[3]={(q&1)?c[0]:a[0],(q&2)?c[1]:a[1],NN==3?((q&4)?c[2]:a[2]):0.};
   f[q][0]=p[0];f[q][1]=p[1];f[q][2]=NN==3?p[2]:p[0]*p[1];f[q][3]=0.;f[q][4]=0.;f[q][5]=0.;
   if(global||nf==2*n)for(unsigned j=0;j<NN;j++)f[q][NN+j]=std::abs(p[j]);
   lo[q]=-INFINITY;hi[q]=INFINITY;
  }
  const unsigned F=FF?FF:(unsigned)nf;
  for(uint64_t i=offsets[key];i<offsets[key+1];i++){
   const double*r=&crows[i*(nf+2)];double v[CN];
   for(unsigned q=0;q<CN;q++)v[q]=r[1];
   for(unsigned j=0;j<F;j++){const double w=r[2+j];for(unsigned q=0;q<CN;q++)v[q]+=w*f[q][j];}
   if(r[0]==0.){for(unsigned q=0;q<CN;q++)lo[q]=std::max(lo[q],v[q]);}
   else if(r[0]==1.){for(unsigned q=0;q<CN;q++)hi[q]=std::min(hi[q],v[q]);}
   else{for(unsigned q=0;q<CN;q++)if(v[q]<0.)return 1;}
  }
  for(unsigned q=0;q<CN;q++){if(!(lo[q]<=hi[q]))return 1;out[0]=std::max(out[0],lo[q]);out[1]=std::min(out[1],hi[q]);}
  return 0;
 ''',
        'int box_general(': '''
  static thread_local std::vector<double> knots[3];
  for(unsigned j=0;j<n;j++){
   if(b[2*j]<edges[j].front()||b[2*j+1]>edges[j].back())return 2;
   knots[j].clear();knots[j].push_back(b[2*j]);
   auto first=std::upper_bound(edges[j].begin(),edges[j].end(),b[2*j]),last=std::lower_bound(first,edges[j].end(),b[2*j+1]);
   knots[j].insert(knots[j].end(),first,last);
   knots[j].push_back(b[2*j+1]);
  }
  if(n==2)knots[2].assign(2,0.);
  out[0]=-INFINITY;out[1]=INFINITY;
  for(size_t i=0;i+1<knots[0].size();i++)for(size_t j=0;j+1<knots[1].size();j++)for(size_t k=0;k+1<knots[2].size();k++){
   double middle[3]={(knots[0][i]+knots[0][i+1])/2,(knots[1][j]+knots[1][j+1])/2,(knots[2][k]+knots[2][k+1])/2};
   uint64_t key;int rc=cell(middle,key);if(rc)return rc;
   for(unsigned corner=0;corner<(1u<<n);corner++){
    double p[3]={knots[0][i+((corner>>0)&1)],knots[1][j+((corner>>1)&1)],knots[2][k+((corner>>2)&1)]},v[2];
    rc=at(p,key,v);if(rc)return rc;out[0]=std::max(out[0],v[0]);out[1]=std::min(out[1],v[1]);
   }
  }return out[0]<=out[1]?0:1;
 ''',
    }
    for signature, expected in bodies.items():
        require(tokens(cpp_body(text,signature))==tokens(expected), 'native motor evaluator changed: '+signature)
    b = EquationBinding(root)
    b.paths[relative] = hashlib.sha256(text.encode()).hexdigest()
    path = 'clarity/taylor_lookup/adapters.py'
    interval = b.method(path,'ExecutableMotorPrediction','interval')
    b.assign(interval,'lo, hi','self.prepared.interval(state)')
    b.assign(interval,'low','inward(q(lo)+self.budget,True) if q(lo)>-self.limit else lo')
    b.assign(interval,'high','inward(q(hi)-self.budget,False) if q(hi)<self.limit else hi')
    b.guard(interval,'low>high')
    return_value(interval,'(low,high)')
    constructor = b.method(path,'ExecutableMotorPrediction','__init__')
    b.assign(constructor,'self.prepared','LookupTable(_MODEL)')   # _MODEL: the centred method's model (clarity.methods)
    b.assign(constructor,'self.budget','BRIDGE_BUDGET')
    accepts = b.method(path,'ExecutableMotorPrediction','accepts')
    b.assign(accepts,'lo, hi','self.interval(state)')
    return_value(accepts,'q(lo)<=q(float(volts))<=q(hi)')
    interval = b.method('clarity/dc_motor/shield.py','MotorShield','interval')
    b.assign(interval,'taylor_lo, taylor_hi','self.taylor.interval(state)')
    b.assign(interval,'lo, hi','(max(lo,taylor_lo),min(hi,taylor_hi))')
    b.guard(interval,'lo>hi')
    return_value(interval,'(lo,hi)')
    lookup = b.method('clarity/taylor_lookup/lookup.py','LookupTable','interval')
    defaults = {arg.arg:ast.unparse(value) for arg,value in zip(lookup.args.kwonlyargs,lookup.args.kw_defaults)}
    require(defaults=={'state_box':'None','allowed':'None','limits':'None'},'native point lookup defaults changed')
    calls = [n for n in ast.walk(lookup) if isinstance(n,ast.Call) and ast.unparse(n.func)=='self.lib.lookup_interval']
    require(len(calls)==1 and ast.dump(calls[0],include_attributes=False)==canonical(
        'self.lib.lookup_interval(self.handle,self._point(*values),self._box(*box) if box is not None else None,out)'),
        'native motor point/box argument binding changed')
    lookup_constructor = b.method('clarity/taylor_lookup/lookup.py','LookupTable','__init__')
    b.assign(lookup_constructor,'self.directory',"HERE/'payload'")
    b.assign(lookup_constructor,'self.handle',"self.lib.lookup_create(str(self.directory/(name+'.bin')).encode())")
    b.assign(lookup_constructor,'self._point','C.c_double*self.n')
    b.assign(lookup_constructor,'self._out','C.c_double*2')
    verify = b.function('clarity/taylor_lookup/lookup.py','verify')
    branch = next(n for n in verify.body if isinstance(n,ast.If))
    proxy = copy.deepcopy(verify)
    proxy.body = branch.body
    for target,expression in (
        ('lib',"C.CDLL(str(HERE/'liblookup.so'))"),
        ('lib.lookup_create.argtypes','[C.c_char_p]'),('lib.lookup_create.restype','C.c_void_p'),
        ('lib.lookup_interval.argtypes','[C.c_void_p,C.POINTER(C.c_double),C.POINTER(C.c_double),C.POINTER(C.c_double)]'),
        ('lib.lookup_interval.restype','C.c_int')):
        b.assign(proxy,target,expression)
    common = b.function('clarity/taylor_lookup/common.py','inward')
    b.assign(common,'v','q(v)')
    b.assign(common,'f','float(v)')
    tests = [n for n in common.body if isinstance(n,ast.If)]
    require(len(tests)==1 and ast.dump(tests[0].test,include_attributes=False)==canonical(
        '(lower and Q(f)<v) or (not lower and Q(f)>v)'), 'bridge allowance is not rounded inward')
    proxy = copy.deepcopy(common)
    proxy.body = tests[0].body
    b.assign(proxy,'f','math.nextafter(f,math.inf if lower else -math.inf)')
    return_value(common,'f')
    from clarity.dc_motor.bridge import BRIDGE_BUDGET
    require(BRIDGE_BUDGET>=0,'motor lookup bridge allowance expands its interval')
    return dict(verified=True,source_sha256=b.paths,checked_relations=b.records,
                native_methods_checked=list(bodies),lookup_point_path=True,
                interval_restriction='The source bridge allowance and endpoint/recovery intersections only narrow the native interval.')


def pendulum_lookup_layout(root,profile):
    """The extra lookup restriction has valid reads and finite arithmetic.

    Its action inequalities are not the pendulum hold theorem: that theorem
    is supplied independently by the required recovery/numerical gates.
    """
    from .native_motor import read_table,digest
    import sys
    directory = root/'clarity/taylor_lookup'
    table = read_table(directory/f'payload/{_named("free-coordinate")}.bin',3)
    metadata = json.loads((directory/'manifest.json').read_text())['models'][f'{_named("free-coordinate")}']
    require(table['sha256']==metadata['sha256'] and metadata['source_sha256']==profile['model_sha256']
            and metadata['dimension']==3,'pendulum lookup layout/source binding changed')
    region = profile['construction']['bounds']['shield_region']
    bounds = [Q(region['bounds'][i]) for i in region['indices']]
    for row in table['rows']:
        magnitude = abs(Q(row[1]))+sum(abs(Q(v))*bound for v,bound in zip(row[2:],bounds+bounds))
        require(magnitude*(1+Q(1,2**53))**16<Q(sys.float_info.max),'pendulum lookup may overflow inside the independently admitted recovery region')
    return dict(verified=True,input_sha256={f'clarity/taylor_lookup/payload/{_named("free-coordinate")}.bin':table['sha256']},
                cells=table['cells'],functions=table['functions'],valid_native_indices=True,
                independent_hold_theorem='The lookup is an additional restriction; the source W-region and numerical endpoint gates supply safety/domain closure.')


def rebuild_native(root, output):
    # The application's own build command (clarity/taylor_lookup/common.build_native), in a fresh
    # folder with copies of its two sources: the same names give the same bytes on every platform
    # (a macOS library records its own file name).
    import shutil
    from clarity.taylor_lookup.common import NATIVE_FLAGS
    folder = output/'native-rebuild'; folder.mkdir()
    for name in ('lookup.cpp','motor_source.h'):
        shutil.copyfile(root/'clarity/taylor_lookup'/name, folder/name)
    target = folder/'liblookup.so'
    command = ['g++',*NATIVE_FLAGS,'lookup.cpp','-o','liblookup.so']
    run = subprocess.run(command,text=True,capture_output=True,timeout=30,cwd=folder)
    (output/'native-build.txt').write_text(run.stdout+run.stderr)
    require(run.returncode==0,'independent native lookup build failed')
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    expected = hashlib.sha256((root/'clarity/taylor_lookup/liblookup.so').read_bytes()).hexdigest()
    require(actual==expected,'rebuilt native lookup differs from the actual application library')
    from clarity.paths import portable   # the record names the files repository- or run-relative
    return dict(verified=True,command=portable(command),sha256=actual,bit_identical_to_application=True,
                compiler_semantics_trusted=True)


def metric_box_certificate(weight, name):
    from clarity.verification.linear_bounds import sqrt_upper
    n = len(weight)
    alpha = [sqrt_upper(weight[i][i]) for i in range(n)]
    require(all(alpha[i]*alpha[j]>=abs(weight[i][j]) for i in range(n) for j in range(n)),
            'startup diagonal norm bound omits cross-coordinate energy')
    radii, unit = [[Poly.variable(prefix+str(i)) for i in range(n)] for prefix in ('radius','unit')]
    rho = sum((a*r for a,r in zip(alpha,radii)),Poly())
    error = [r*x for r,x in zip(radii,unit)]
    terms = Poly()
    for i,row in enumerate(weight):
        for j,value in enumerate(row):
            terms += (alpha[i]*alpha[j]-abs(value))*radii[i]*radii[j]
            terms += abs(value)*radii[i]*radii[j]*(1-(1 if value>=0 else -1)*unit[i]*unit[j])
    require((rho*rho-quadratic(weight,error)).equals(terms),'startup metric-box polynomial identity failed')
    return dict(verified=True,name=name,sqrt_diagonal_upper=list(map(str,alpha)),
                arbitrary_nonnegative_radii=True,normalized_box_product_identity=True)


def bind_selector(root):
    """The runtime selector is the table shield on the runtime radius box, for every protected hold
    (TaylorBoxSelector: clarity/verification/taylor_box.py)."""
    b = EquationBinding(root)
    runtime = 'clarity/verification/kf_checked_runtime.py'
    action = b.method(runtime, 'CheckedSelector', 'action')
    require(isinstance(action.body[-1], ast.Return)
            and ast.dump(action.body[-1].value, include_attributes=False) == canonical('self.box.select(proposal,center,radius)')
            and not any(isinstance(n, ast.Return) for n in action.body[:-1]),
            'runtime action does not use the table shield with the runtime radius')
    facts = b.method(runtime, 'CheckedSelector', 'facts')
    b.assign(facts, 'facts', 'self.box.facts(center,executed,radius)')
    tb = 'clarity/verification/taylor_box.py'
    for name in ('interval', 'facts', 'select'):
        method = b.method(tb, 'TaylorBoxSelector', name)
        require(not any(isinstance(n, ast.Name) and n.id == 'warm' for n in ast.walk(method)),
                'table shield has a separate startup branch')
    factory = b.function(tb, 'taylor_selector_factory')
    return_value(factory, 'CheckedSelector(bundle, model, linear_selector=TaylorBoxSelector)')
    return dict(verified=True,source_sha256=b.paths,checked_relations=b.records,
                radii_are_runtime_inputs=True,
                reason='Every protected hold uses the table shield on the runtime radius box.')
