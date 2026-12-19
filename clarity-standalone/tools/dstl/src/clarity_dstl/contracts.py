"""Immutable interfaces for source-bound temporal-logic companions."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Mapping

EXPR_KINDS=frozenset(('Signal','Parameter','Literal','Add','Sub','Mul','Div','Abs'))
# Prop: a Boolean signal (an atomic proposition). Globally: always over the
# whole trace, with no time bound (for models that state no episode length).
FORMULA_KINDS=frozenset(('Prop','Le','Ge','Lt','Gt','And','Or','Not','Always','Eventually','Until','Globally'))
ARITY={'Signal':0,'Parameter':0,'Literal':0,'Prop':0,'Abs':1,'Not':1,'Always':1,'Eventually':1,'Globally':1,
       **{k:2 for k in ('Add','Sub','Mul','Div','Le','Ge','Lt','Gt','And','Or','Until')}}
# The IR's invariant conjuncts (bindings/sysml.py): the safety requirements,
# checked at run time and by nuXmv; the #Obligation requirements, checked by
# nuXmv only (the run-time monitor leaves them out); and the requirements
# written with the STL operators (any kind), proved by nuXmv and evaluated by
# the run-time monitor for observation only (they never end an episode).
SAFETY='safe_through_deadline'
OBLIGATIONS='obligations_through_deadline'
TEMPORAL='temporal_through_deadline'
ROLES=frozenset(('physical','reported','estimate','command','target'))

@dataclass(frozen=True)
class Node:
    id:str
    kind:str
    operands:tuple[str,...]=()
    value:str|None=None
    unit:str='1'
    source_path:str=''
    role:str='physical'
    tunable:bool=False
    scale:str='1'
    lower:str='0'
    upper:str='0'
    source_requirement:str=''

@dataclass(frozen=True)
class FormulaSpec:
    name:str
    source_file:str
    source_sha256:str
    step_duration_seconds:str
    nodes:tuple[Node,...]
    root:str
    smoothing_sharpness:str='10'
    schema_version:int=1
    def node_map(self)->dict[str,Node]:return {n.id:n for n in self.nodes}
    def to_dict(self)->dict:return asdict(self)
    @classmethod
    def from_dict(cls,value:Mapping):
        v=dict(value);v['nodes']=tuple(Node(**{**n,'operands':tuple(n.get('operands',()))}) for n in v['nodes']);return cls(**v)

@dataclass(frozen=True)
class SourceBinding:
    path:str
    unit:str
    role:str='physical'

@dataclass(frozen=True)
class ModelFacts:
    model_path:str
    source_sha256:str
    step_duration_seconds:str
    parameters:Mapping[str,str]
    signals:Mapping[str,SourceBinding]
    properties:Mapping[str,str]
    task:Mapping[str,str]=field(default_factory=dict)
    horizon_seconds:str='10'

@dataclass(frozen=True)
class ResolvedSpec:
    spec:FormulaSpec
    facts:ModelFacts

@dataclass(frozen=True)
class CompanionManifest:
    path:str
    source_sha256:str
    content_sha256:str

@dataclass(frozen=True)
class Trace:
    timestamps:Any
    signals:Mapping[str,Any] # keys are Signal node IDs, not qualified source paths

@dataclass(frozen=True)
class EvaluationResult:
    status:str # 'ok' or 'insufficient_data'; malformed input raises ValueError
    truth:bool|None
    exact_robustness:Any|None
    smooth_robustness:Any|None
    diagnostics:tuple[str,...]=()

@dataclass(frozen=True)
class ValidationResult:
    valid:bool
    diagnostics:tuple[str,...]=()
    command:tuple[str,...]=()
    exit_code:int=0

# Implemented by assigned owners, not this interface module:
# emit.emit_companion(spec:FormulaSpec, output_path:Path)->CompanionManifest
# validate.validate_sysml(path:Path, library_paths:tuple[Path,...]=())->ValidationResult
# parse.parse_companion(path:Path, library_paths:tuple[Path,...]=())->FormulaSpec
# parse.validate_spec(spec:FormulaSpec)->None (raises ValueError)
# bindings.sysml.extract_model(model_path:Path,horizon_seconds:str='10')->ModelFacts
# bindings.sysml.build_spec(facts:ModelFacts)->FormulaSpec
# bindings.common.resolve_bindings(spec:FormulaSpec,model_path:Path)->ResolvedSpec
# backend.compile_spec(spec:FormulaSpec|ResolvedSpec)->CompiledSpec
# backend.evaluate(compiled:CompiledSpec, trace:Trace,
#                  parameters:Mapping[str,Any]|None=None, at_index:int=0)->EvaluationResult
# All numeric execution results remain torch tensors for autograd.
