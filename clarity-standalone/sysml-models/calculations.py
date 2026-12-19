"""Pure arithmetic SysML calculations used by source-bound model adapters.

This module has no numerical-integrator or domain dependency. Unsupported
syntax raises rather than silently dropping source expressions.
"""
import functools
import math
import operator
import re

class Record(dict):
    def __getattr__(self, name):
        try: return self[name]
        except KeyError as exc: raise AttributeError(name) from exc

# Tokenize every character; never silently skip unsupported text.
_TOKEN = re.compile(r'\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\*\*|<=|>=|==|!=|[+*/%<>()?,.\-]))')
_OPS = {'or':(1,operator.or_),'and':(2,operator.and_), '==':(3,operator.eq),'!=':(3,operator.ne),'<':(3,operator.lt),'>':(3,operator.gt),'<=':(3,operator.le),'>=':(3,operator.ge),'+':(4,operator.add),'-':(4,operator.sub),'*':(5,operator.mul),'/':(5,operator.truediv),'%':(5,operator.mod),'**':(7,operator.pow)}
_FUNCS = {'sin':math.sin,'cos':math.cos,'sqrt':math.sqrt,'floor':math.floor,'exp':math.exp}

@functools.lru_cache(maxsize=None)
def expression_tree(text):
    tokens=[]; pos=0; text=text.strip()
    while pos<len(text):
        m=_TOKEN.match(text,pos)
        if not m: raise ValueError(f'Unsupported expression at {text[pos:]}')
        tokens.append(m.group(1) or m.group(2) or m.group(3)); pos=m.end()
    i=0
    def parse(minimum=0):
        nonlocal i
        if i>=len(tokens): raise ValueError('Truncated expression')
        t=tokens[i];i+=1
        if t=='if':
            cond=parse(); assert tokens[i]=='?';i+=1
            yes=parse(); assert tokens[i]=='else';i+=1
            no=parse(); node=('if',cond,yes,no)
        elif t in ('-','+','not'):
            node=('unary',t,parse(6))
        elif t=='(':
            node=parse(); assert tokens[i]==')';i+=1
        elif re.match(r'^\d',t): node=('number',t)
        elif t in ('true','false'): node=('number',t=='true')
        else:
            path=[t]
            while i<len(tokens) and tokens[i]=='.':
                i+=1;path.append(tokens[i]);i+=1
            if i<len(tokens) and tokens[i]=='(':
                i+=1; args=[]
                if tokens[i]!=')':
                    while True:
                        args.append(parse())
                        if tokens[i]!=',':break
                        i+=1
                assert tokens[i]==')';i+=1;node=('call','.'.join(path),args)
            else: node=('ref',path)
        while i<len(tokens) and tokens[i] in _OPS and _OPS[tokens[i]][0]>=minimum:
            op=tokens[i];i+=1;power=_OPS[op][0]
            node=('binary',op,node,parse(power if op=='**' else power+1))
        return node
    tree=parse()
    if i!=len(tokens):raise ValueError(f'Unconsumed expression tokens: {tokens[i:]}')
    return tree

def evaluate_tree(t, env, functions=None, scalar=None):
    def ev(node): return evaluate_tree(node, env, functions, scalar)
    kind=t[0]
    if kind=='number':
        if isinstance(t[1], bool): return t[1]
        return scalar(t[1]) if scalar else float(t[1])
    if kind=='ref':
        value=env[t[1][0]]
        for f in t[1][1:]:value=value[f]
        return value
    if kind=='if':return ev(t[2] if ev(t[1]) else t[3])
    if kind=='unary':
        x=ev(t[2])
        return -x if t[1]=='-' else +x if t[1]=='+' else not x
    if kind=='binary':return _OPS[t[1]][1](ev(t[2]),ev(t[3]))
    if kind=='call':
        if t[1]=='exp' and scalar is not None and not (functions and 'exp' in functions):
            raise ValueError('exp requires an explicit function binding in non-floating scalar mode')
        return (functions or _FUNCS)[t[1]](*(ev(a) for a in t[2]))
    raise ValueError(kind)

