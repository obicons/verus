"""Extract affine source prohibitions and check a supplied operating region."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import re
from clarity.uniform_model import load
from .linear_spec import Polynomial, requirement_rows


def source_limits(path,spec):
    rows=requirement_rows(load(path),spec)
    if any(op not in ('<=','<') for _,_,_,op in rows):raise ValueError('affine source safety inequalities required')
    constraints=[(coefficients,offset) for _,coefficients,offset,_ in rows]
    bounds={}
    for row,offset in constraints:
        nonzero=[i for i,value in enumerate(row) if value]
        if len(nonzero)!=1:continue
        i=nonzero[0];limit=-offset/row[i];lo,hi=bounds.get(i,(None,None))
        if row[i]>0:hi=limit if hi is None else min(hi,limit)
        else:lo=limit if lo is None else max(lo,limit)
        bounds[i]=(lo,hi)
    return bounds,constraints


def verify_region(path,spec,partial,input_bound,box=None,input_box=None):
    """Every state in the region and every input satisfy every source
    prohibition. The region is |x_i| <= partial[i], or, when given, the box
    lo_i <= x_i <= hi_i (box: {state index: (lo, hi)}); the input is |u| <=
    input_bound, or input_box = (low, high). Strict source limits ('<') need a
    strictly negative value."""
    rows=requirement_rows(load(path),spec)
    if any(op not in ('<=','<') for _,_,_,op in rows):raise ValueError('affine source safety inequalities required')
    n=len(partial)
    for _,row,offset,op in rows:
        value=offset
        for i,(coefficient,bound) in enumerate(zip(row[:n],partial)):
            if coefficient and bound is None:raise ValueError('supplied shield leaves a source safety variable unconstrained')
            if box is not None and i in box:value+=max(coefficient*box[i][0],coefficient*box[i][1])
            elif bound is not None:value+=abs(coefficient)*bound
        for coefficient in row[n:]:
            value+=max(coefficient*input_box[0],coefficient*input_box[1]) if input_box is not None else abs(coefficient)*input_bound
        if value>0 or (op=='<' and value==0):raise ValueError('supplied shield region does not imply the source prohibitions')
    return True
