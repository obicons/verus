"""Support envelope for an episode start error, for any linear Case B device.

The start-error input is a bound in physical state units, one
per SysML state field (Assumption A). It is converted to KF coordinates,
z = T x + c, as |T| eps, then carried to the algebraic epoch -1
(episode_error.py). The proof's exact witnesses are recomputed from that bound and
rechecked independently. The 96-update proposals are reused only as proposals.
"""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
from pathlib import Path
import copy, hashlib, json
from episode_source import require


def _method(device):
    """The recovery and shield method detected from the model's SysML (clarity.methods)."""
    from clarity.methods import of
    return of(device)


SCHEMA = 'clarity.case-b.episode-start-error.v1'


def load_input(path, profile):
    """The initial error bound, by SysML state field, in physical units."""
    def unique(items):
        out = {}
        for k, v in items:
            require(k not in out, 'duplicate JSON key: '+k)
            out[k] = v
        return out
    value = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    require(set(value) == {'schema', 'device', 'model_sha256', 'coordinate_system', 'maximum_absolute_error'}, 'exact start-error schema required')
    require(value['schema'] == SCHEMA and value['device'] == profile['device'], 'start-error schema or device mismatch')
    require(value['model_sha256'] == profile['model_sha256'], 'start-error input is for another model')
    require(value['coordinate_system'] == 'physical-state', 'bounds must be in physical state coordinates')
    fields = list(profile['construction']['model']['state_fields'])
    rows = value['maximum_absolute_error']
    require(set(rows) == set(fields), 'one bound per SysML state field required')
    eps = []
    for name in fields:
        require(type(rows[name]) is str, 'exact decimal or rational string required: '+name)
        q = Q(rows[name])
        require(q >= 0, 'negative bound: '+name)
        eps.append(q)
    t = [[Q(v) for v in row] for row in profile['construction']['kf']['coordinates']]
    kf_eps = [sum(abs(a)*e for a, e in zip(row, eps)) for row in t]
    return dict(device=value['device'], model_sha256=value['model_sha256'], state_fields=fields,
                physical=list(map(str, eps)), kf=list(map(str, kf_eps)),
                input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                meaning='|x(0) - xhat(0)| per state field, before the time-0 packet (Assumption A)')


def construct(parent, start, user, output):
    """start: the KF-coordinate posterior bound at the algebraic epoch -1."""
    from clarity.verification.kf_repair import coarse, linear_bound, upperfloat
    from case_b_proof.support import check_support
    parent, output = Path(parent), Path(output)
    setup = json.loads((parent/'setup.json').read_text())
    original = setup['profile']
    require(original['device'] in __import__('clarity.methods', fromlist=['linear_models']).linear_models(), 'linear Case B device required')
    profile = copy.deepcopy(original)
    profile['initial'] = list(map(str, start))
    profile['coarse'] = [coarse(profile, h, list(map(Q, start))) for h in range(len(profile['S']))]
    original_rows = 'certificates.jsonl'
    rows = [json.loads(line) for line in (parent/original_rows).read_text().splitlines()]
    indices = profile['construction']['bounds']['shield_region']['indices']
    maxima = [Q(0)]*len(indices)
    from clarity.verification.parallel import pmap
    from clarity.verification.kf_repair import _row_bound
    starts = [profile['coarse'][row['honest']]['bounds'] if row['steps'] == profile['suffix'] else profile['initial'] for row in rows]
    bounds = pmap(_row_bound, profile, [(row, list(map(Q, b))) for row, b in zip(rows, starts)])
    for row, b, bound in zip(rows, starts, bounds):
        row['initial'] = list(map(str, b))
        row['bound'] = str(bound)
        # As kf_repair.construct: KF-coordinate bounds times the state scale
        # (the SysML reading scales; 1 where a reading is the state), plus the decision rounding.
        i = indices.index(row['coordinate'])
        scale = Q(profile['scale'][i])   # the SysML reading scale (1 for unscaled readings)
        maxima[i] = max(maxima[i], Q(row['bound'])*scale+Q(profile['decision_rounding'][i]))
    old = json.loads((parent/'envelope.json').read_text())
    result = dict(schema='clarity.case-b.episode-envelope.v1', device=original['device'], model_sha256=profile['model_sha256'],
                  config=copy.deepcopy(old['config']), convergence=copy.deepcopy(old['convergence']), horizon=profile['horizon'],
                  start_error=user, epoch_minus_one_error=list(map(str, start)),
                  rational_radius=list(map(str, maxima)), radius=list(map(upperfloat, maxima)),
                  parent_radius=old['radius'],
                  **({'normalized_rational_radius': [str(v/Q(s)) for v, s in zip(maxima, profile['scale'])]} if any(Q(s) != 1 for s in profile['scale']) else {}),
                  window=dict(length=profile['suffix'], selection='inherited proposal length; not the attack length N'),
                  parent_sha256={name: hashlib.sha256((parent/name).read_bytes()).hexdigest() for name in ('setup.json', 'envelope.json', original_rows)})
    output.mkdir(parents=True, exist_ok=False)
    (output/'setup.json').write_text(json.dumps(dict(profile=profile, start_error=user), indent=2)+'\n')
    (output/'certificates.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result['independent_polynomial_check'] = check_support(output)
    (output/'envelope.json').write_text(json.dumps(result, indent=2)+'\n')
    return result
