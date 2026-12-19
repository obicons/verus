"""Reproducible source-benchmark and explicit bounded robustness scenarios."""
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import functools
import math
import numpy as np
from clarity.pendulum.recoverability import W

from clarity.methods import only as _only
_MODEL = _only('free-coordinate')   # the model whose SysML properties choose this method (clarity.methods)

FAMILIES=('nominal_rest','displaced_arm','tilted_pendulum','moving_start')


def _source():
    from clarity.uniform_model import load, model_path
    return load(model_path(_MODEL))


# The plant state keys (SysML order) and the target the completion condition compares with.
STATE_KEYS=tuple(_source().state_keys)
from clarity.initialization.sysml_teacher import facts as _facts
TARGET=_facts(_MODEL)['target'].replace('.','::')


@functools.cache
def _shield_index():
    from clarity.pendulum.lipschitz_shield import shield_keys
    return tuple(STATE_KEYS.index(k) for k in shield_keys())


def region_value(state):
    z=tuple(Q.from_float(float(state[i])) for i in _shield_index())
    return sum(z[i]*W[i][j]*z[j] for i in range(len(z)) for j in range(len(z)))


def first_decision_state(state):
    # The native engine advances its existing zero-voltage startup interval
    # before requesting the first neural action. This predicts that existing
    # operation (the exact held-input step) for validation/metadata; it does
    # not advance the simulator.
    phi=_startup_matrix()
    return [sum(phi[i][j]*float(state[j]) for j in range(len(state))) for i in range(len(state))]


@functools.cache
def _startup_matrix():
    """Held-input state matrix of the uniform pendulum's exact linear hold."""
    from clarity.continuous_hold import float_held_input_matrices
    from clarity.uniform_model import load, model_path
    source=load(model_path(_MODEL))
    _,A,_=source.affine_hold()
    phi,_=float_held_input_matrices(tuple(tuple(map(float,row)) for row in A),
                                    source.value('plant::stepDurationSeconds',exact_value=True))
    return phi


@functools.cache
def _sysml_ranges():
    """The start groups and the target range of the uniform pendulum's #ScenarioConstraint, each group
    classified by the states it varies (clarity.facts): none (the rest start), only the tracked state
    (displaced), only the bounded state (tilted; the group with the positive range), several (moving)."""
    from fractions import Fraction
    from clarity.facts import facts
    f=facts(_MODEL);keys=f['states'];tracked=keys.index(f['tracked'])
    bounded=[keys.index(k) for k in f['bounds']]
    if len(bounded)!=1:raise ValueError('the scenario families need one bounded state')
    bounded=bounded[0];groups=[[(float(Fraction(a)),float(Fraction(b))) for a,b in g] for g in f['start_groups']]
    varying=lambda g:{i for i,(a,b) in enumerate(g) if a!=b}
    displaced=[g[tracked] for g in groups if varying(g)=={tracked}]
    tilted=[g[bounded] for g in groups if varying(g)=={bounded} and g[bounded][0]>=0]
    moving=[g for g in groups if len(varying(g))>1]
    if len(displaced)!=1 or len(tilted)!=1 or len(moving)!=1:
        raise ValueError('the SysML start groups do not give the displaced, tilted and moving families')
    return dict(displaced=displaced[0],tilted=tilted[0],moving=moving[0],target_high=float(Fraction(f['target_range'][1])),
                tracked=tracked,bounded=bounded,n=len(keys),readings=[(r['attribute'],keys.index(r['state'])) for r in f['readings']])


def scenario_bank(count,seed,role):
    if type(count) is not int or count<1 or role not in {'training','validation','evaluation'}:
        raise ValueError('positive scenario count and explicit split required')
    rng=np.random.default_rng(seed);bank=[];pairs=math.ceil(count/2)
    # Start groups and target range from the SysML; the smallest target magnitude and the
    # nonterminal start margin are design (training.scenarios).
    from clarity.design import load as _design
    s=_design(_MODEL)['training']['scenarios']
    g=_sysml_ranges();low=math.radians(s['smallest_target_degrees']);high=g['target_high']
    for pair in range(pairs):
        family=FAMILIES[pair%4];local=pair//4;per_family=math.ceil(pairs/4)
        if role=='evaluation' and local==0:target=high
        elif role=='evaluation' and local==1:target=low
        else:
            # Stratified magnitudes cover the whole range without a random cluster.
            index=local if role!='evaluation' else local-2
            bins=per_family if role!='evaluation' else max(1,per_family-2)
            target=low+(high-low)*(index+rng.random())/max(1,bins)
        for _ in range(1000):
            x=[0.]*g['n']
            if family=='displaced_arm':x[g['tracked']]=float(rng.uniform(*g['displaced']))
            if family=='tilted_pendulum':x[g['bounded']]=float(rng.choice([-1,1])*rng.uniform(*g['tilted']))
            if family=='moving_start':
                x=[float(rng.uniform(*r)) for r in g['moving']]
            if abs(x[g['tracked']]-target)>math.radians(s['start_margin_degrees']):break
        else:raise RuntimeError('could not sample a nonterminal certified start')
        for sign in (1,-1):
            if len(bank)==count:break
            initial=[sign*v for v in x];r=sign*target;values=dict(zip(STATE_KEYS,initial));values[TARGET]=r
            # Cold estimator, initialized at the true angle so there is no fake
            # encoder angle jump. Physical rates may be nonzero; estimates start0.
            for attribute,i in g['readings']:values[attribute]=initial[i]   # the sensor's memory at the true state
            bank.append({'scenario_id':f'{role}-{seed}-{len(bank):05d}','family':family,'target_degrees':math.degrees(r),'initial_state':initial,'initial_region_value':float(region_value(initial)),'first_decision_state':first_decision_state(initial),'first_decision_region_value':float(region_value(first_decision_state(initial))),'source_scope':'source upright-rest benchmark' if family=='nominal_rest' else 'project robustness initial condition; physical equations unchanged','overrides':values})
    if role=='training':rng.shuffle(bank)
    return bank


def bind_scenarios(env,count,seed,role):
    bank=scenario_bank(count,seed,role);position=0
    def sample():
        nonlocal position
        if position>=len(bank):raise RuntimeError('scenario bank exhausted')
        row=bank[position];position+=1;env.active_scenario=row
        return dict(row['overrides'])
    env._sample_scenario=sample
    return bank
