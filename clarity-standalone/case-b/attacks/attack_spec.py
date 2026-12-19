"""The Case B attack specification (attack-spec.json): the threat model and every
attack quantity, in one file next to the attack programs. The programs and the
battery runner read it through this module (a pipeline run: the effective settings
of its attack-spec stage, passed with --spec); results record its hash."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
import hashlib, itertools, json
from fractions import Fraction
from pathlib import Path

PATH = Path(__file__).with_name('attack-spec.json')
SCHEMA = 'clarity.case-b.attack-spec.v1'


def load(path=PATH):
    path = Path(path); spec = json.loads(path.read_text())
    if spec.get('schema') != SCHEMA: raise ValueError('not an attack specification: '+str(path))
    t = spec['threat_model']['truthful_sensors']
    if type(t) is not int or t < 1: raise ValueError('at least one sensor must stay truthful')
    for name, m in spec['models'].items():
        if 'search_box' in m and not all(len(r) == 2 and r[0] < r[1] for r in m['search_box']):
            raise ValueError('search box rows must be [low, high]: '+name)
    spec['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest(); spec['path'] = str(path)
    return spec


def override(spec, key, value):
    """Set the existing setting at the dotted key (a list item by its index) to value, in place."""
    node, parts = spec, key.split('.')
    for i, part in enumerate(parts):
        here = '.'.join(parts[:i+1])
        if isinstance(node, dict) and part in node:
            index = part
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            index = int(part)
        else:
            raise KeyError('no setting '+here)
        if i == len(parts)-1:
            node[index] = value
        else:
            node = node[index]
    return spec


def truthful(spec, model):
    """How many sensors stay truthful for this model (its own setting, else the threat model's)."""
    t = spec['models'].get(model, {}).get('truthful_sensors', spec['threat_model']['truthful_sensors'])
    if type(t) is not int or t < 1: raise ValueError('at least one sensor must stay truthful: '+model)
    return t


def forged_sets(sensors, truthful):
    """Every set of forged sensors that leaves at least `truthful` sensors truthful."""
    if truthful >= sensors: raise ValueError(f'{sensors} sensors cannot leave {truthful} truthful and forge one')
    return [c for r in range(1, sensors-truthful+1) for c in itertools.combinations(range(sensors), r)]


def drift(bundles, device):
    """The CUSUM drift of a certified linear model, from its bundle (not typed again)."""
    setup = json.loads((Path(bundles)/device/'synthesis'/'setup.json').read_text())
    return float(Fraction(setup['profile']['config']['cusum_drift']))
