"""Exact algebraic replay of every stored support certificate."""
from clarity.methods import of as _method   # the method detected from the model's SysML (clarity.methods)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import json
from pathlib import Path


def rational(v):return Q(v) if isinstance(v,(str,int,Q)) else Q(float(v))
def matrix(a):return [[rational(v) for v in row] for row in a]
def transpose(a):return [list(row) for row in zip(*a)]
def mv(a,x):return [sum(v*w for v,w in zip(row,x)) for row in a]
def dot(x,y):return sum(v*w for v,w in zip(x,y))


def positive_inverse(s):
    n=len(s)
    if not n or any(len(row)!=n for row in s):raise ValueError('square score matrix required')
    if any(s[i][j]!=s[j][i] for i in range(n) for j in range(n)):raise ValueError('asymmetric score matrix')
    lower=[[Q(i==j) for j in range(n)] for i in range(n)];diagonal=[]
    for i in range(n):
        d=s[i][i]-sum(lower[i][k]**2*diagonal[k] for k in range(i))
        if d<=0:raise ValueError('positive LDL coefficients required')
        diagonal.append(d)
        for j in range(i+1,n):
            lower[j][i]=(s[j][i]-sum(lower[j][k]*lower[i][k]*diagonal[k] for k in range(i)))/d
    for i in range(n):
        for j in range(n):
            if sum(lower[i][k]*diagonal[k]*lower[j][k] for k in range(n))!=s[i][j]:raise ValueError('LDL identity failed')
    augmented=[list(row)+[Q(i==j) for j in range(n)] for i,row in enumerate(s)]
    for i in range(n):
        pivot=augmented[i][i]
        if not pivot:raise ValueError('zero inverse pivot')
        augmented[i]=[v/pivot for v in augmented[i]]
        for j in range(n):
            if j==i:continue
            factor=augmented[j][i]
            augmented[j]=[a-factor*b for a,b in zip(augmented[j],augmented[i])]
    inverse=[row[n:] for row in augmented]
    for i in range(n):
        for j in range(n):
            if sum(s[i][k]*inverse[k][j] for k in range(n))!=Q(i==j):raise ValueError('inverse identity failed')
    return inverse


def square_identity(s,inverse,coefficient,weight):
    if weight<=0:raise ValueError('positive certificate weight required')
    shift=[v/(2*weight) for v in mv(s,coefficient)]
    constant=dot(coefficient,mv(s,coefficient))/(4*weight)
    # Compare every linear and constant coefficient of
    # weight*r^T*inverse*r - coefficient^T*r + constant
    # with weight*(r-shift)^T*inverse*(r-shift).
    linear=[-2*weight*v for v in mv(inverse,shift)]
    if linear!=[-v for v in coefficient]:raise ValueError('completed-square linear coefficient failed')
    if weight*dot(shift,mv(inverse,shift))!=constant:raise ValueError('completed-square constant failed')
    return constant


def budget(weights,tau,drift):
    coeff=[Q(0)]*(len(weights)+1)
    for j,w in enumerate(weights):coeff[j]-=w;coeff[j+1]+=w
    expected=[-weights[0]]+[a-b for a,b in zip(weights[:-1],weights[1:])]+[weights[-1]]
    if coeff!=expected:raise ValueError('detector telescoping identity failed')
    support=tau*sum(max(Q(0),v) for v in coeff)
    canonical=tau*(weights[-1]+sum(max(Q(0),a-b) for a,b in zip(weights[:-1],weights[1:])))
    if support!=canonical:raise ValueError('detector box support failed')
    return drift*sum(weights)+support


def replay(profiles):
    counts=dict(certificates=0,completed_square_identities=0,adjoint_identities=0,detector_telescoping_identities=0,
                positive_matrix_decompositions=0)
    for profile in profiles:
        directory=Path(profile['directory']);setup=json.loads((directory/'setup.json').read_text());cfg=setup['config']
        tau,drift=rational(cfg['cusum_threshold']),rational(cfg['cusum_drift'])
        if _method(profile['name']) in ('free-coordinate', 'centred'):
            a,k,s=matrix(profile['a']),matrix(profile['k']),matrix(setup['convergence']['normalization'])
            inverse=positive_inverse(s);counts['positive_matrix_decompositions']+=1
            path=directory/('dual-certificates.jsonl' if _method(profile['name']) == 'free-coordinate' else 'certificates.jsonl')
            for line in path.read_text().splitlines():
                record=json.loads(line);p=list(map(rational,record['target']));h=record['honest']
                weights=[Q(max(float(v),1e-18)) for v in record['lambda_']]
                nus=list(map(rational,record['nu']));initial=list(map(rational,record['initial']));value=Q(0)
                for weight,nu in zip(reversed(weights),reversed(nus)):
                    v=[-sum(k[i][j]*p[i] for i in range(len(p)))-nu*Q(j==h) for j in range(len(s))]
                    value+=square_identity(s,inverse,v,weight);counts['completed_square_identities']+=1
                    before=mv(transpose(a),p)
                    before=[x+nu*a[h][j] for j,x in enumerate(before)]
                    # Independently collect each state coefficient in the substituted recurrence.
                    expanded=[sum(p[i]*a[i][j] for i in range(len(p)))+nu*a[h][j] for j in range(len(p))]
                    if before!=expanded:raise ValueError('adjoint state identity failed')
                    p=before;counts['adjoint_identities']+=1
                value+=dot(list(map(abs,p)),initial)+budget(weights,tau,drift)
                if value>Q(record['bound']):raise ValueError('support output is below replayed bound')
                counts['certificates']+=1;counts['detector_telescoping_identities']+=1
        else:
            for line in (directory/'certificates.jsonl').read_text().splitlines():
                record=json.loads(line);case=setup['coefficients']['cases'][record['honest']]
                a,b=map(Q,case['A']);g=list(map(Q,case['G']));rho=Q(case['rho']);initial=list(map(Q,case['initial']))
                s=[[g[0],Q(0)],[Q(0),g[1]]];inverse=positive_inverse(s);counts['positive_matrix_decompositions']+=1
                weights=[Q(max(float(v),1e-18)) for v in record['lambda']]
                p=list(map(Q,record['target']));value=Q(0)
                for weight in reversed(weights):
                    v=[-p[0],p[1]]
                    value+=square_identity(s,inverse,v,weight)+abs(p[0])*rho
                    counts['completed_square_identities']+=1
                    before=mv([[a,Q(0)],[b,Q(0)]],p)
                    if before!=[a*p[0],b*p[0]]:raise ValueError('nonlinear inclusion adjoint failed')
                    p=before;counts['adjoint_identities']+=1
                value+=dot(list(map(abs,p)),initial)+budget(weights,tau,drift)
                if value>Q(record['bound']):raise ValueError('nonlinear output is below replayed bound')
                counts['certificates']+=1;counts['detector_telescoping_identities']+=1
    return dict(verified=True,arithmetic='exact rational coefficient identities and positive LDL decompositions',**counts)
