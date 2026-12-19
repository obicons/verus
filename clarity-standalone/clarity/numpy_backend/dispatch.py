"""Portable dispatch for the five current continuous PPO trainers."""
import json
from pathlib import Path
from clarity.paths import ROOT

def pipeline_names():
    """The continuous models' command-line names (clarity.design.pipeline_name)."""
    from clarity.design import pipeline_name
    from clarity.methods import models
    return [pipeline_name(m) for m in models()]


def prepare(args):
    from .runtime_adapters import make_adapter,verify_payload
    from .initializers import recipe_metadata
    metadata=recipe_metadata(args.model)
    adapter=make_adapter(args.model,args.seed,args.schedule_episodes,dict(metadata,shield_options=args.shield_options))
    args.output.mkdir(parents=True,exist_ok=False)
    # Every model is verified the same way, from its uniform SysML model.
    from clarity.verification.uniform import verify_model
    formal=verify_model(args.model,args.output/'formal',nuxmv=args.nuxmv,timeout_seconds=args.timeout)
    report=dict(model=args.model,model_sha256=adapter.model_source_hash,formal=formal,
                shield_options=args.shield_options,lookup_manifest_sha256=verify_payload())
    (args.output/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def run(args):
    from clarity.design import folder
    args.model=folder(args.model)
    from .training import train,evaluate
    if args.mode=='train':return train(args)
    if args.mode=='evaluate':return evaluate(args)
    return prepare(args)
