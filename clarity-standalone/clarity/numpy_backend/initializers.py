"""NumPy actor-only supervised initialization from random weights on the current model."""
import json
from pathlib import Path
import numpy as np
from .faithful import FaithfulPPO
from .core import GaussianActorCritic

# Network architecture, PPO settings and observation/action coordinates per model.
from clarity.design import training as _training
# Each model's PPO recipe (policy, settings, metadata), from its design file.
from clarity.methods import models as _models, recovery as _method
RECIPES={m:_training(m)['ppo']['recipe'] for m in _models()}


def recipe_metadata(model):
    """Recipe metadata plus the pendulum scales extracted from SysML."""
    metadata=dict(RECIPES[model]['metadata'])
    if _method(model)=='free-coordinate':
        from clarity.pendulum.observation_scales import observation_scales
        metadata['observation_scales']=observation_scales()
    return metadata


def load_initializer(args):
    if args.initializer is not None:
        path=args.initializer
        engine,metadata=FaithfulPPO.load(path)
        if metadata['model']!=args.model or metadata['seed']!=args.seed:
            raise ValueError('initializer model/seed mismatch')
        if engine.updates or engine.optimizer.steps:
            raise ValueError('initializer must have a fresh RL optimizer')
        if not metadata.get('full_original_initialization') and not metadata.get('coverage_initialization'):
            raise ValueError('a coverage-initialized actor is required')
        return engine,metadata,path
    recipe=RECIPES[args.model]
    policy=GaussianActorCritic(**recipe['policy'],seed=args.seed)
    engine=FaithfulPPO(policy,**recipe['settings'])
    from clarity.initialization.actor import initialize
    from clarity.design import pipeline_name
    model=pipeline_name(args.model)
    shield_options=dict(args.shield_options)
    if _method(args.model)=='exp-inverse':
        shield_options={('shield_'+k if k in ('backend','artifact','prepared_digest') else k):v for k,v in shield_options.items()}
    report=initialize(policy,model,args.output/'initialization',seed=args.seed,
                      shield_options=shield_options,dataset=args.initialization_data,
                      epochs=args.initialization_epochs,motor_coordinates='legacy')
    # The coverage check has already required the dataset to match the current model file.
    dataset=args.initialization_data or args.output/'initialization'/'data'
    source=json.loads((Path(dataset)/'coverage.json').read_text())['model_source_sha256']
    metadata=dict(recipe_metadata(args.model),model_sha256=source)
    metadata.update(seed=args.seed,actor_imported=False,critic_imported=False,critic_copied=False,
                    training_provenance='NumPy coverage-checked supervised actor initialization',
                    coverage_initialization=report)
    path=args.output/'initializer.npz';engine.save(path,metadata)
    return engine,metadata,path
