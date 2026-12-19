"""Parser and semantic checker for the deliberately small DSTL SysML subset."""
from __future__ import annotations
import json, re
from decimal import Decimal
from pathlib import Path
from .contracts import FormulaSpec, Node, EXPR_KINDS, FORMULA_KINDS, ARITY, ROLES

class _Tok:
    def __init__(self,s,line,col): self.s,self.line,self.col=s,line,col
class _StringLiteral(str): pass
class _NumberLiteral(str): pass
def _where(p,t): return f"{p}:{t.line}:{t.col}"
def _tokens(text,p):
    pat=re.compile(r'''(?P<ws>\s+)|(?P<line>//[^\n]*)|(?P<block>/\*[\s\S]*?\*/)|(?P<string>"(?:\\.|[^"\\])*")|(?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<sym>::|>>|\*|[{}:;=])''')
    out=[]; i=0; line=1; col=1
    while i<len(text):
        m=pat.match(text,i)
        if not m: raise ValueError(f"{p}:{line}:{col}: unexpected character {text[i]!r}")
        s=m.group()
        if m.lastgroup not in ('ws','line','block'): out.append(_Tok(s,line,col))
        n=s.count('\n')
        if n: line+=n; col=len(s)-s.rfind('\n')
        else: col+=len(s)
        i=m.end()
    return out
class _Parser:
    def __init__(self,text,p):
        self.t=_tokens(text,p); self.i=0; self.p=p
        self.eofline=text.count('\n')+1
        self.eofcol=len(text.rsplit('\n',1)[-1])+1
    def peek(self,s=None): return self.t[self.i] if self.i<len(self.t) and (s is None or self.t[self.i].s==s) else None
    def take(self,s=None):
        t=self.peek()
        if t is None or (s is not None and t.s!=s):
            where=f"{self.p}:{self.eofline}:{self.eofcol}" if t is None else _where(self.p,t)
            raise ValueError(f"{where}: expected {s!r}, got {'end of input' if t is None else repr(t.s)}")
        self.i+=1; return t
    def ident(self):
        t=self.take()
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',t.s): raise ValueError(f"{_where(self.p,t)}: expected identifier")
        if t.s in {'and','or','not','until','true','false','package','private','import','item','attribute','ref','feature','part','action','state','def','in','out','bind','satisfy','specialize','extends'}:
            raise ValueError(f"{_where(self.p,t)}: reserved identifier {t.s!r} must be quoted; quoted identifiers are unsupported")
        return t.s
    def num(self):
        t=self.take()
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',t.s): raise ValueError(f"{_where(self.p,t)}: expected number")
        d=Decimal(t.s)
        if not d.is_finite(): raise ValueError(f"{_where(self.p,t)}: number must be finite")
        x=format(d,'f')
        if '.' in x: x=x.rstrip('0').rstrip('.')
        return _NumberLiteral('0' if x in ('','-0') else x)
    def val(self):
        t=self.peek()
        if t and t.s.startswith('"'):
            self.take()
            try: return _StringLiteral(json.loads(t.s))
            except Exception as e: raise ValueError(f"{_where(self.p,t)}: malformed escaped string: {e}")
        if t and t.s in ('true','false'): self.take(); return t.s=='true'
        return self.num()

def _node(p,nid,k,a,r,kindloc=None):
    if k not in EXPR_KINDS|FORMULA_KINDS: raise ValueError(f"{_where(p,kindloc)}: unknown node kind {k!r} on {nid!r}")
    fields={'Signal':{'unitName','sourcePath','role'},'Prop':{'sourcePath','role','sourceRequirement'},'Parameter':{'unitName','value','sourcePath','tunable'},'Literal':{'unitName','value'},'Add':{'unitName'},'Sub':{'unitName'},'Mul':{'unitName'},'Div':{'unitName'},'Abs':{'unitName'},'Le':{'scale','sourceRequirement'},'Ge':{'scale','sourceRequirement'},'Lt':{'scale','sourceRequirement'},'Gt':{'scale','sourceRequirement'},'Always':{'lowerSeconds','upperSeconds'},'Eventually':{'lowerSeconds','upperSeconds'},'Until':{'lowerSeconds','upperSeconds'}}
    expected=fields.get(k,set())
    if set(a)!=expected: raise ValueError(f"{p}: {nid!r} ({k}) attributes must be {sorted(expected)}, got {sorted(a)}")
    string_fields={'unitName','sourcePath','role','sourceRequirement'}
    real_fields={'value','scale','lowerSeconds','upperSeconds'}
    for key,v in a.items():
        if key in string_fields and not isinstance(v,_StringLiteral): raise ValueError(f"{p}: {nid}.{key} must be a quoted string")
        if key in real_fields and not isinstance(v,_NumberLiteral): raise ValueError(f"{p}: {nid}.{key} must be a numeric literal")
        if key=='tunable' and type(v) is not bool: raise ValueError(f"{p}: {nid}.tunable must be a Boolean literal")
    names={0:[],1:['operand'],2:['left','right']}[ARITY[k]]
    if [x for x,_ in r]!=names: raise ValueError(f"{p}: {nid!r} references must be {names}")
    allowed=set().union(*fields.values())
    if set(a)-allowed: raise ValueError(f"{p}: unknown attributes {sorted(set(a)-allowed)}")
    return Node(nid,k,tuple(v for _,v in r),str(a['value']) if 'value' in a else None,str(a['unitName']) if 'unitName' in a else '1',str(a['sourcePath']) if 'sourcePath' in a else '',str(a['role']) if 'role' in a else 'physical',a.get('tunable',False),str(a['scale']) if 'scale' in a else '1',str(a['lowerSeconds']) if 'lowerSeconds' in a else '0',str(a['upperSeconds']) if 'upperSeconds' in a else '0',str(a['sourceRequirement']) if 'sourceRequirement' in a else '')

def parse_companion(path,library_paths=())->FormulaSpec:
    p=Path(path)
    try: q=_Parser(p.read_text(encoding='utf-8'),p)
    except OSError as e: raise ValueError(f"{p}: {e}") from e
    q.take('package'); q.ident(); q.take('{')
    imports=[]
    while q.peek('private'):
        q.take(); q.take('import'); name=q.ident(); q.take('::'); q.take('*'); q.take(';'); imports.append(name)
    if set(imports)-{'ScalarValues','DSTL'} or 'ScalarValues' not in imports or 'DSTL' not in imports: raise ValueError(f"{p}: only ScalarValues::* and DSTL::* imports are supported")
    q.take('item'); name=q.ident(); q.take(':'); q.take('Specification'); q.take('{')
    sa={}; ns=[]; root=None; root_seen=False
    while not q.peek('}'):
        if q.peek() is None: q.take('}')
        if q.peek('attribute'):
            q.take(); q.take(':'); q.take('>>'); key=q.ident(); q.take('='); v=q.val(); q.take(';')
            if key not in {'sourceFile','sourceSha256','stepDurationSeconds','smoothingSharpness'}: raise ValueError(f"{p}: unknown Specification attribute {key!r}")
            if key in sa: raise ValueError(f"{p}: duplicate Specification attribute {key!r}")
            string_fields={'sourceFile','sourceSha256'}
            if key in string_fields and not isinstance(v,_StringLiteral): raise ValueError(f"{p}: {key} must be a quoted string")
            if key in {'stepDurationSeconds','smoothingSharpness'} and not isinstance(v,_NumberLiteral): raise ValueError(f"{p}: {key} must be a numeric literal")
            sa[key]=v
        elif q.peek('ref'):
            q.take(); q.take('item'); q.take(':'); q.take('>>'); key=q.ident()
            if key!='root' or root_seen: raise ValueError(f"{p}: unknown or duplicate Specification reference {key!r}")
            q.take('='); root=q.ident(); q.take(';'); root_seen=True
        elif q.peek('item'):
            q.take(); nid=q.ident(); q.take(':'); kind=q.ident(); kindloc=q.t[q.i-1]; q.take('{'); a={}; r=[]
            while not q.peek('}'):
                if q.peek() is None: q.take('}')
                if q.peek('attribute'):
                    q.take(); q.take(':'); q.take('>>'); key=q.ident(); q.take('='); v=q.val(); q.take(';')
                    if key in a: raise ValueError(f"{p}: duplicate attribute {key!r} on node {nid!r}")
                    a[key]=v
                elif q.peek('ref'):
                    q.take(); q.take('item'); q.take(':'); q.take('>>'); key=q.ident(); q.take('='); v=q.ident(); q.take(';')
                    if key in [x for x,_ in r]: raise ValueError(f"{p}: duplicate reference {key!r} on node {nid!r}")
                    r.append((key,v))
                else:
                    t=q.peek(); raise ValueError(f"{_where(p,t)}: unknown node declaration")
            q.take('}'); ns.append(_node(p,nid,kind,a,r,kindloc))
        else:
            t=q.peek(); raise ValueError(f"{_where(p,t)}: unknown Specification declaration")
    q.take('}'); q.take('}')
    if q.peek(): raise ValueError(f"{_where(p,q.peek())}: trailing input")
    need={'sourceFile','sourceSha256','stepDurationSeconds','smoothingSharpness'}
    if set(sa)!=need: raise ValueError(f"{p}: missing Specification attributes {sorted(need-set(sa))}")
    if root is None: raise ValueError(f"{p}: missing root reference")
    spec=FormulaSpec(name,str(sa['sourceFile']),str(sa['sourceSha256']),str(sa['stepDurationSeconds']),tuple(ns),root,str(sa['smoothingSharpness']))
    validate_spec(spec); return spec

def validate_spec(spec:FormulaSpec)->None:
    def bad(s): raise ValueError(s)
    def dec(v,label):
        try: d=Decimal(v)
        except Exception: bad(f"{label} must be numeric")
        if not d.is_finite(): bad(f"{label} must be finite")
        return d
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',spec.name): bad('invalid specification identifier')
    if type(spec.source_file) is not str or not spec.source_file: bad('source_file must be a nonempty string')
    if type(spec.source_sha256) is not str or not re.fullmatch(r'[0-9a-fA-F]{64}',spec.source_sha256): bad('source_sha256 must be 64 hex characters')
    if type(spec.smoothing_sharpness) is not str or type(spec.step_duration_seconds) is not str: bad('numeric specification fields must be strings')
    h=dec(spec.step_duration_seconds,'step_duration_seconds')
    if h<=0: bad('step_duration_seconds must be positive')
    if dec(spec.smoothing_sharpness,'smoothing_sharpness')<=0: bad('smoothing_sharpness must be positive')
    if spec.schema_version!=1: bad('unsupported schema_version')
    ids=[n.id for n in spec.nodes]
    if len(ids)!=len(set(ids)): bad('duplicate node identifiers')
    nm=spec.node_map()
    if spec.root not in nm: bad(f"dangling root reference {spec.root!r}")
    for n in spec.nodes:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',n.id): bad(f"invalid node identifier {n.id!r}")
        if n.kind not in EXPR_KINDS|FORMULA_KINDS: bad(f"unknown node kind {n.kind!r}")
        if type(n.tunable) is not bool: bad(f"{n.id}: tunable must be boolean")
        if len(n.operands)!=ARITY[n.kind]: bad(f"{n.id}: arity mismatch")
        if any(o not in nm for o in n.operands): bad(f"{n.id}: dangling operand reference")
        if n.kind in ('Signal','Prop') and (not n.source_path or n.role not in ROLES): bad(f"{n.id}: invalid {n.kind} path or role")
        if n.kind=='Parameter' and not n.source_path: bad(f"{n.id}: Parameter source_path required")
        if n.kind in ('Parameter','Literal'):
            if n.value is None: bad(f"{n.id}: missing value")
            dec(n.value,f"{n.id}.value")
        if n.kind in ('Le','Ge','Lt','Gt') and dec(n.scale,f"{n.id}.scale")<=0: bad(f"{n.id}: scale must be positive")
        if n.kind in ('Always','Eventually','Until'):
            lo=dec(n.lower,f"{n.id}.lower"); hi=dec(n.upper,f"{n.id}.upper")
            if lo<0 or hi<lo: bad(f"{n.id}: invalid time window")
            # ceil(lo/h) <= floor(hi/h), using integer rational arithmetic.
            from fractions import Fraction
            a=Fraction(lo); b=Fraction(hi); step=Fraction(h)
            ceil_a=-((-a)//step)
            floor_b=b//step
            if ceil_a>floor_b: bad(f"{n.id}: time window contains no trace value")
    visiting=set(); done=set()
    def visit(i):
        if i in visiting: bad(f"cycle detected at {i!r}")
        if i in done:return
        visiting.add(i)
        for x in nm[i].operands: visit(x)
        visiting.remove(i); done.add(i)
    for i in nm: visit(i)
    typ={i:('Expr' if n.kind in EXPR_KINDS else 'Formula') for i,n in nm.items()}
    for n in spec.nodes:
        expected='Expr' if n.kind in ('Le','Ge','Lt','Gt','Add','Sub','Mul','Div','Abs') else 'Formula'
        if any(typ[o]!=expected for o in n.operands): bad(f"{n.id}: operand has wrong type")
        if n.kind in ('Le','Ge','Lt','Gt','Add','Sub') and nm[n.operands[0]].unit!=nm[n.operands[1]].unit: bad(f"{n.id}: incompatible units")
        if n.kind in ('Add','Sub') and n.unit!=nm[n.operands[0]].unit: bad(f"{n.id}: result unit mismatch")
        if n.kind=='Abs' and n.unit!=nm[n.operands[0]].unit: bad(f"{n.id}: Abs must preserve unit")
        if n.kind=='Mul':
            lu,ru=(nm[o].unit for o in n.operands)
            if lu=='1': expected_unit=ru
            elif ru=='1': expected_unit=lu
            else: bad(f"{n.id}: multiplication requires a dimensionless operand")
            if n.unit!=expected_unit: bad(f"{n.id}: result unit mismatch")
        if n.kind=='Div':
            lu,ru=(nm[o].unit for o in n.operands)
            if ru=='1': expected_unit=lu
            elif lu==ru: expected_unit='1'
            else: bad(f"{n.id}: division requires a dimensionless denominator or matching units")
            if n.unit!=expected_unit: bad(f"{n.id}: result unit mismatch")
    if typ[spec.root]!='Formula': bad('root must be Formula')
