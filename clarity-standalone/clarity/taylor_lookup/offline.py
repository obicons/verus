"""Evaluate prepared first-order constraints; never construct a time flowmap.

Nominal trajectory is ALWAYS y+s*f_y(x,u). Signed intervals on y'' bound
the remainder. The scalar quadratic curves below are enclosure boundaries,
not a promoted nominal Taylor polynomial or a higher-order fallback.
"""
import bisect,json,math
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
from .common import HERE,REPO,Pair,pair,q,dot,mv,inward,sha,bootstrap
bootstrap()
from clarity.pendulum.recoverability import sqrt_bounds

class NoPrediction(RuntimeError):pass

def clip_linear(lo,hi,c,d):
    # c+d*u >= 0, exact rational arithmetic.
    if d>0:lo=max(lo,-c/d)
    elif d<0:hi=min(hi,-c/d)
    elif c<0:return None
    return (lo,hi) if lo<=hi else None

def clip_concave(lo,hi,a,b,c):
    if a==0:return clip_linear(lo,hi,c,b)
    assert a<0
    disc=b*b-4*a*c
    if disc<0:return None
    radius=sqrt_bounds(disc)[0]/(-2*a);center=-b/(2*a)
    lo,hi=max(lo,center-radius),min(hi,center+radius)
    return (lo,hi) if lo<=hi else None

def quadratic_range(c,b,a,h):
    # q(s)=c+b*s+(a/2)*s^2, evaluated exactly at both endpoints and vertex.
    values=[c,c+h*b+h*h*a/2]
    if a:
        t=-b/a
        if 0<t<h:values.append(c+t*b+t*t*a/2)
    return min(values),max(values)

class PreparedPredictor:
    def __init__(self,name,directory=None):
        self.directory=Path(directory or HERE/'inputs');self.manifest=json.loads((self.directory/'manifest.json').read_text())
        if self.manifest['schema']!='clarity.explicit-first-order.v2':raise ValueError('wrong Taylor payload schema')
        for rel,digest in self.manifest['files'].items():
            if sha(self.directory/rel)!=digest:raise ValueError('Taylor payload hash mismatch: '+rel)
        self.spec=json.loads((self.directory/(name+'.json')).read_text());self.name=name
        self.spec['source']=str(REPO/'sysml-models'/self.spec['source'].split('sysml-models/')[-1])  # relative or absolute
        if sha(self.spec['source'])!=self.spec['source_sha256']:raise ValueError('SysML source changed')
        self.h=Q(self.spec['h']);self.n=self.spec['n'];self.yi=self.spec['yi'];self.action=tuple(map(Q,self.spec['action']))
        self.limits=[tuple(map(Q,v)) for v in self.spec['limits']];self.source_hash=self.spec['source_sha256']
        self.digest=sha(self.directory/'manifest.json');self.calls=0
        if self.spec['kind']=='lti':
            self.A=[[Q(v) for v in row] for row in self.spec['A']];self.B=list(map(Q,self.spec['B']))
            self.A2=[[Q(v) for v in row] for row in self.spec['A2']];self.AB=list(map(Q,self.spec['AB']))
            self.S=[[Q(v) for v in row] for row in self.spec['S']]
        else:
            self.edges=self.spec['edges'];self.rows=self.spec['acceleration_rows'];self.scalar=self.spec['scalar']
            r=self.spec['rates'];P=lambda v:Pair(*v)
            self.rates=dict(base=[P(v) for v in r['base']],A=[[P(v) for v in row] for row in r['A']],B=[P(v) for v in r['B']],
                            terms=[dict(state=t['state'],multiplier=[tuple(m) for m in t['multiplier']],coef=[P(v) for v in t['coef']]) for t in r['terms']])
            self.monotone=self.spec['monotone'];self.bend=self.scalar['bend']
            if self.n!=2:raise ValueError('the nonlinear tables are for two states')
            # cell features: 1, the states, and their product where a term multiplies g by another state
            self.nf=self.n+(1 if any(t['multiplier'] for t in self.rates['terms']) else 0)
        self.report=dict(method='prepared first-order Taylor with signed second-derivative remainder',nominal_time_order=1,
            remainder='r_y(s) in [a_lower(u),a_upper(u)]*s^2/2',prepared_sha256=self.digest,
            whole_cell_pass_fail_masks=False,higher_order_fallback=False)

    def box(self,state,state_box=None):
        values=tuple(map(float,state))
        if len(values)!=self.n or not all(map(math.isfinite,values)):raise ValueError('invalid finite physical state')
        if state_box is None:return [Pair(q(v)) for v in values]
        if len(state_box)!=2*self.n:raise ValueError('wrong activation-box dimension')
        result=[Pair(q(float(state_box[2*j])),q(float(state_box[2*j+1]))) for j in range(self.n)]
        if any(not math.isfinite(float(v)) for p in result for v in (p.lo,p.hi)):raise ValueError('nonfinite state enclosure')
        if any(not p.lo<=q(v)<=p.hi for p,v in zip(result,values)):raise ValueError('point outside activation box')
        return result

    def _scalar(self,value):
        value=q(value);edges=self.scalar['edges'];i=min(len(edges)-2,bisect.bisect_right(edges,float(value))-1)
        if i<0 or not q(edges[i])<=value<=q(edges[i+1]):raise NoPrediction('state outside prepared scalar-function domain')
        row=self.scalar['rows'][i];base=Pair(*row[:2]);slope=Pair(*row[2:4]);error=q(row[4]);v=base+slope*(value-q(edges[i]))
        # convex g lies below its secant (error below), concave above
        return Pair(v.lo-error,v.hi) if self.bend>0 else Pair(v.lo,v.hi+error)

    def _region_acc(self,box):
        choices=[]
        for e,p in zip(self.edges,box):
            if p.lo<q(e[0]) or p.hi>q(e[-1]):raise NoPrediction('outside original prepared state domain')
            lo=max(0,min(len(e)-2,bisect.bisect_right(e,float(p.lo))-1));hi=max(lo,min(len(e)-2,bisect.bisect_left(e,float(p.hi))-1))
            choices.append(range(lo,hi+1))
        rows=[self.rows[i*(len(self.edges[1])-1)+j] for i in choices[0] for j in choices[1]]
        if any(v is None for v in rows):raise NoPrediction('uncertified derivative-domain cell')
        return [(min(q(v[4*k]) for v in rows),min(q(v[4*k+2]) for v in rows),
                 max(q(v[4*k+1]) for v in rows),max(q(v[4*k+3]) for v in rows)) for k in range(len(self.yi))]

    def _nonlinear_field(self,point):
        """The rates at a point (Pairs) from the SysML split form, and their input coefficients."""
        x=[q(v) for v in point];R=self.rates;out=[]
        for i in range(self.n):
            v=R['base'][i]+sum((R['A'][i][j]*x[j] for j in range(self.n)),Pair(0))
            for t in R['terms']:
                g=self._scalar(x[t['state']])
                for m,pw in t['multiplier']:g=g*(x[m]**pw)
                v=v+t['coef'][i]*g
            out.append(v)
        return out,R['B']

    def _p1(self,box):
        # Fixed signs of I+s*A on this hold are validated at preparation.
        curves=[]
        if self.spec['kind']=='lti':
            for y in self.yi:
                corners=[]
                for lower in (True,False):
                    x=[(p.lo if lower else p.hi) if j==y or self.A[y][j]>=0 else (p.hi if lower else p.lo) for j,p in enumerate(box)]
                    corners.append((x[y],dot(self.A[y],x),self.B[y]))
                curves.append(corners)
            return curves
        for k,y in enumerate(self.yi):
            corners=[]
            for lower in (True,False):
                # the state itself at its own end; every other state where the rate is least (most)
                x=[(p.lo if lower else p.hi) if j==y or self.monotone[y][j]>0 else (p.hi if lower else p.lo) for j,p in enumerate(box)]
                field,gains=self._nonlinear_field(x);f=field[y];u_slope=gains[y]
                corners.append((x[y],f.lo if lower else f.hi,u_slope.lo if lower else u_slope.hi))
            curves.append(corners)
        return curves

    def pieces(self,box,low=None,high=None):
        low=max(self.action[0],q(low)) if low is not None else self.action[0]
        high=min(self.action[1],q(high)) if high is not None else self.action[1]
        if low>high:return []
        p1=self._p1(box)
        if self.spec['kind']!='lti':return [(low,high,[(p1[k][0],p1[k][1],acc) for k,acc in enumerate(self._region_acc(box))])]
        fbase=[sum((self.A[i][j]*box[j] for j in range(self.n)),Pair(0)) for i in range(self.n)]
        centers=[(p.lo+p.hi)/2 for p in fbase];widths=[(p.hi-p.lo)/2 for p in fbase]
        edges={low,high}
        for c,b in zip(centers,self.B):
            if b and low<-c/b<high:edges.add(-c/b)
        edges=sorted(edges);segments=list(zip(edges[:-1],edges[1:])) if len(edges)>1 else [(low,high)];result=[]
        for lo,hi in segments:
            mid=(lo+hi)/2;curves=[]
            for k,y in enumerate(self.yi):
                a=sum((self.A2[y][j]*box[j] for j in range(self.n)),Pair(0));r0=r1=Q(0)
                for j in range(self.n):
                    sign=1 if centers[j]+self.B[j]*mid>=0 else -1
                    r0+=self.S[k][j]*(widths[j]+sign*centers[j]);r1+=self.S[k][j]*sign*self.B[j]
                curves.append((p1[k][0],p1[k][1],(a.lo-r0,self.AB[y]-r1,a.hi+r0,self.AB[y]+r1)))
            result.append((lo,hi,curves))
        return result

    def accepts(self,state,u,*,state_box=None,limits=None):
        try:
            u=q(float(u));box=self.box(state,state_box);limits=limits or self.limits
            for lo,hi,curves in self.pieces(box,u,u):
                for k,(lower,upper,acc) in enumerate(curves):
                    l,h=map(q,limits[k]);c,g,b=lower;c2,g2,b2=upper
                    if quadratic_range(c,g+b*u,acc[0]+acc[1]*u,self.h)[0]<l:return False
                    if quadratic_range(c2,g2+b2*u,acc[2]+acc[3]*u,self.h)[1]>h:return False
                return True
            return False
        except (ValueError,OverflowError,NoPrediction):return False

    def enclosure(self,state,u,*,state_box=None):
        u=q(float(u));box=self.box(state,state_box);pieces=self.pieces(box,u,u)
        if not pieces:raise NoPrediction('control outside prepared action domain')
        result=[]
        for lower,upper,acc in pieces[0][2]:
            c,g,b=lower;c2,g2,b2=upper
            result.append((quadratic_range(c,g+b*u,acc[0]+acc[1]*u,self.h)[0],
                           quadratic_range(c2,g2+b2*u,acc[2]+acc[3]*u,self.h)[1]))
        return result

    def interval(self,state,*,state_box=None,allowed=None,limits=None):
        self.calls+=1;box=self.box(state,state_box);limits=limits or self.limits;accepted=[]
        for lo,hi,curves in self.pieces(box,*(allowed or (None,None))):
            breaks={lo,hi}
            for lower,upper,acc in curves:
                for (_,g,b),(a,d) in ((lower,acc[:2]),(upper,acc[2:])):
                    for c,slope in ((a,d),(g,b),(g+self.h*a,b+self.h*d)):
                        if slope and lo<-c/slope<hi:breaks.add(-c/slope)
            breaks=sorted(breaks);segments=list(zip(breaks[:-1],breaks[1:])) if len(breaks)>1 else [(lo,hi)]
            for left,right in segments:
                mid=(left+right)/2;current=(left,right)
                for k,(lower,upper,acc) in enumerate(curves):
                    l,h=map(q,limits[k]);c,g,b=lower;c2,g2,b2=upper;al,dl,ah,dh=acc
                    if c<l or c2>h:current=None;break
                    for const,slope in ((c+self.h*g+self.h*self.h*al/2-l,self.h*b+self.h*self.h*dl/2),
                                        (h-c2-self.h*g2-self.h*self.h*ah/2,-self.h*b2-self.h*self.h*dh/2)):
                        current=clip_linear(*current,const,slope) if current else None
                    if not current:break
                    if al+dl*mid>0 and g+b*mid<0 and g+b*mid+self.h*(al+dl*mid)>0:
                        current=clip_concave(*current,-b*b,2*(c-l)*dl-2*g*b,2*(c-l)*al-g*g)
                    if not current:break
                    if ah+dh*mid<0 and g2+b2*mid>0 and g2+b2*mid+self.h*(ah+dh*mid)<0:
                        current=clip_concave(*current,-b2*b2,-2*(h-c2)*dh-2*g2*b2,-2*(h-c2)*ah-g2*g2)
                    if not current:break
                if current:accepted.append(current)
        if not accepted:raise NoPrediction('no action passed the first-order Taylor constraint')
        # For each time the lower curve is concave in u and upper curve convex:
        # intersection is convex. Hull joins only certified feasible pieces.
        lo=min(v[0] for v in accepted);hi=max(v[1] for v in accepted)
        low,high=inward(lo,True),inward(hi,False)
        if low>high:raise NoPrediction('no representable certified action')
        if not self.accepts(state,low,state_box=state_box,limits=limits) or not self.accepts(state,high,state_box=state_box,limits=limits):
            raise ArithmeticError('first-order interval endpoint replay failed')
        return low,high
