"""Seeded independent scalar/PyTorch semantic differential audit."""
from collections import Counter
from datetime import datetime, timezone
import json,math,random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from clarity_dstl.backend import compile_spec,evaluate
from clarity_dstl.contracts import FormulaSpec,Node,Trace
from tests.oracle import oracle_evaluate

rng=random.Random(20261028)
counts=Counter();evaluated=0;gradient_checks=0;max_exact_delta=0.;max_smooth_delta=0.
for trial in range(200):
 nodes=[Node('x','Signal',source_path='audit.x'),Node('y','Signal',source_path='audit.y'),
        Node('one','Literal',value='1'),Node('p','Parameter',value='0.63',source_path='audit.p',tunable=True),
        Node('ay','Abs',('y',)),Node('denom','Add',('ay','one')),
        Node('ratio','Div',('x','denom')),Node('product','Mul',('ratio','p')),
        Node('error','Sub',('product','y')),Node('absolute','Abs',('error',))]
 expressions=('x','y','ratio','product','error','absolute')
 predicates=[]
 for j,kind in enumerate(('Le','Lt','Ge','Gt')):
  identifier=f'predicate{j}';predicates.append(identifier)
  nodes.append(Node(identifier,kind,(rng.choice(expressions),'p'),scale='1'))
 def formula(depth):
  if depth==0:return rng.choice(predicates)
  kind=rng.choice(('And','Or','Not','Always','Eventually','Until'))
  children=(formula(depth-1),) if kind in ('Not','Always','Eventually') else (formula(depth-1),formula(depth-1))
  identifier=f'node{len(nodes)}'
  # Include non-grid-aligned physical bounds and nonzero temporal lower limits.
  lo,hi=rng.choice((('0','0'),('0','0.2'),('0.1','0.2'),('0.05','0.25')))
  nodes.append(Node(identifier,kind,children,lower=lo if kind in ('Always','Eventually','Until') else '0',upper=hi if kind in ('Always','Eventually','Until') else '0'))
  return identifier
 root=formula(3)
 spec=FormulaSpec('audit','audit.sysml','0'*64,'0.1',tuple(nodes),root,smoothing_sharpness='7')
 compiled=compile_spec(spec)
 for node in nodes:counts[node.kind]+=1
 n=compiled.horizon+4
 tr=Trace([i*.1 for i in range(n)],{'x':[rng.uniform(-2,2) for _ in range(n)],'y':[rng.uniform(-2,2) for _ in range(n)]})
 for index in (0,2):
  expected=oracle_evaluate(spec,tr,at_index=index)
  actual=evaluate(compiled,tr,at_index=index)
  assert (actual.status,actual.truth)==(expected.status,expected.truth),(trial,index,actual,expected)
  exact_delta=abs(float(actual.exact_robustness)-expected.exact_robustness)
  smooth_delta=abs(float(actual.smooth_robustness)-expected.smooth_robustness)
  max_exact_delta=max(max_exact_delta,exact_delta);max_smooth_delta=max(max_smooth_delta,smooth_delta)
  assert exact_delta<1e-10 and smooth_delta<1e-10,(trial,index,exact_delta,smooth_delta)
  evaluated+=1
 # Compare the production gradient with finite differences of the independent interpreter.
 parameter=torch.tensor(.63,dtype=torch.float64,requires_grad=True)
 result=evaluate(compiled,tr,{'p':parameter})
 gradient=torch.autograd.grad(result.smooth_robustness,parameter,allow_unused=True)[0] if result.smooth_robustness.requires_grad else None
 gradient=0. if gradient is None else float(gradient)
 eps=1e-6
 positive=oracle_evaluate(spec,tr,{'p':.63+eps}).smooth_robustness
 negative=oracle_evaluate(spec,tr,{'p':.63-eps}).smooth_robustness
 finite_difference=(positive-negative)/(2*eps)
 assert math.isfinite(gradient) and math.isclose(gradient,finite_difference,rel_tol=2e-4,abs_tol=2e-6),(trial,gradient,finite_difference)
 gradient_checks+=1
print(json.dumps({'created_at':datetime.now(timezone.utc).isoformat(),'host':'Workstation','seed':20261028,
 'formula_graphs':200,'root_evaluations':evaluated,'independent_finite_difference_gradient_checks':gradient_checks,
 'maximum_exact_delta':max_exact_delta,'maximum_smooth_delta':max_smooth_delta,'node_kind_counts':dict(counts),
 'status':'passed','method':'Production tensor evaluator versus independently implemented scalar loops; gradients compared with independent scalar finite differences'},indent=2))
