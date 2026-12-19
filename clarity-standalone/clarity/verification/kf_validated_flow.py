"""Outward enclosures connecting the source ODE and recorded predictors."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from flint import arb_mat,ctx
from flint import arb,fmpq


def scalar(value):
    value=Q(value) if isinstance(value,(Q,int,str)) else Q(float(value))
    return arb(fmpq(int(value.numerator),int(value.denominator)))


def interval(lo,hi):
    lo,hi=Q(lo),Q(hi)
    if lo>hi:raise ValueError('reversed interval')
    return arb(fmpq(int(((lo+hi)/2).numerator),int(((lo+hi)/2).denominator)),
               fmpq(int(((hi-lo)/2).numerator),int(((hi-lo)/2).denominator)))


def ends(value):
    if not value.is_finite():raise ValueError('nonfinite validated enclosure')
    return Q(str(value.lower().fmpq())),Q(str(value.upper().fmpq()))


def magnitude(value):
    return max(map(abs,ends(value)))



def fq(v):return v if isinstance(v,Q) else Q(v) if isinstance(v,(str,int)) else Q(float(v))
def ceilq(v,digits=28):
    v=fq(v);s=10**digits
    return Q(-((-v.numerator*s)//v.denominator),s)
def upper(v):return ceilq(magnitude(v))


class Jet:
    """Taylor coefficients, including the factorial divisor, through a fixed order."""
    def __init__(self,c):self.c=list(c);self.n=len(c)-1
    @classmethod
    def constant(cls,value,n):return cls([value]+[scalar(0) for _ in range(n)])
    def cast(self,v):return v if isinstance(v,Jet) else Jet.constant(v if hasattr(v,'is_finite') else scalar(v),self.n)
    def __add__(self,v):
        v=self.cast(v);return Jet([a+b for a,b in zip(self.c,v.c)])
    __radd__=__add__
    def __neg__(self):return Jet([-v for v in self.c])
    def __sub__(self,v):return self+-self.cast(v)
    def __rsub__(self,v):return self.cast(v)+-self
    def __mul__(self,v):
        v=self.cast(v)
        return Jet([sum((self.c[j]*v.c[i-j] for j in range(i+1)),scalar(0)) for i in range(self.n+1)])
    __rmul__=__mul__
    def inv(self):
        c=[1/self.c[0]]
        for i in range(1,self.n+1):c.append(-sum((self.c[j]*c[i-j] for j in range(1,i+1)),scalar(0))/self.c[0])
        return Jet(c)
    def __truediv__(self,v):return self*self.cast(v).inv()
    def __rtruediv__(self,v):return self.cast(v)*self.inv()
    def exp(self):
        c=[self.c[0].exp()]
        for i in range(1,self.n+1):c.append(sum((j*self.c[j]*c[i-j] for j in range(1,i+1)),scalar(0))/i)
        return Jet(c)


def linear_source(device,model):
    spec=model.source_spec
    if any(map(Q,spec['offset'])) or len(spec['G'][0])!=1:
        raise ValueError('the existing plant adapter requires a homogeneous scalar-input source')
    return [list(map(Q,row)) for row in spec['F']],[Q(row[0]) for row in spec['G']],Q(spec['period'])


class ValidatedPlant:
    """A continuous-source test plant (an affine model) with interval state and scalar commands."""
    def __init__(self,device,model,state):
        self.device=device;self.model=model;self.commits=0;ctx.prec=1024
        self.state=[scalar(fq(v)) for v in state]
        a,b,h=linear_source(device,model);n=len(a)
        aug=arb_mat([[scalar(a[i][j]) if i<n and j<n else scalar(b[i]) if i<n and j==n else scalar(0) for j in range(n+1)] for i in range(n+1)])
        self.flow=(aug*scalar(h)).exp()
    def read(self):
        ctx.prec=1024
        values=[float(v.mid()) for v in self.state]
        errors=[max(abs(fq(c)-lo),abs(fq(c)-hi)) for c,(lo,hi) in zip(values,map(ends,self.state))]
        return tuple(values),tuple(errors)
    def advance(self,voltage):
        ctx.prec=1024
        col=arb_mat([[v] for v in self.state]+[[scalar(fq(voltage))]])
        result=self.flow*col;self.state=[result[i,0] for i in range(len(self.state))]
        self.commits+=1
        return self.read()[0]
