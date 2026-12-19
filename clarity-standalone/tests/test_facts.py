"""The facts read from each SysML model (clarity.facts): the detected properties, and that they come
from the spec alone (a copy of the model under other package, type and folder names gives the same
facts)."""
import json
import re
import shutil
from fractions import Fraction

import pytest

from clarity.facts import facts
from clarity.uniform_model import model_path

MODELS = ('pendulum', 'motor', 'buck', 'tanks', 'reactor')


@pytest.mark.parametrize('name', MODELS)
def test_properties_follow_from_the_spec(name):
    f = facts(name); p = f['properties']
    assert p['affine'] == (not f['nonlinear'])
    assert p['free_coordinates'] == bool(f['free'])
    assert set(f['shield_state']) | set(f['free']) == set(f['states'])
    assert set(f['bounds']) <= set(f['shield_state'])
    assert p['slew'] == (f['slew'] is not None)
    for r in f['readings']:
        assert r['state'] in f['states'] and Fraction(r['step']) > 0 and Fraction(r['scale']) != 0
    lo, hi = map(Fraction, f['input_range']); assert lo < hi
    assert f['tracked'] in f['states']


def test_detected_properties_of_the_five_models():
    p = {m: facts(m)['properties'] for m in MODELS}
    assert [m for m in MODELS if p[m]['affine']] == ['pendulum', 'motor', 'buck']
    assert [m for m in MODELS if p[m]['free_coordinates']] == ['pendulum']
    assert [m for m in MODELS if p[m]['slew']] == ['reactor']
    assert [m for m in MODELS if p[m]['invariant']] == ['reactor']
    assert [m for m in MODELS if p[m]['offset_readings']] == ['reactor']
    assert [m for m in MODELS if p[m]['concave_one_state']] == ['tanks']
    assert [m for m in MODELS if p[m]['exp_inverse_times_state']] == ['reactor']


def test_invariant_has_no_nonlinear_term():
    from clarity.rate_forms import rates
    f = facts('reactor'); r = rates('reactor')
    for l in f['invariants']:
        for t in r.terms:
            assert sum(Fraction(a)*Fraction(str(c[0])) for a, c in zip(l, t.coef)) == 0


@pytest.mark.parametrize('name', MODELS)
def test_renamed_copy_gives_the_same_facts(tmp_path, name):
    """Other package and type names and another folder: the facts (and so the chosen methods)
    are the same, so nothing depends on a model's name."""
    text = model_path(name).read_text()
    package = re.search(r'^\s*package\s+(\w+)', text, re.M).group(1)
    renamed = re.sub(r'\b'+package+r'\b', 'RenamedPackage', text)
    folder = tmp_path/'some-other-name'; folder.mkdir()
    (folder/'model.sysml').write_text(renamed)
    for extra in model_path(name).parent.glob('*.json'):
        shutil.copy(extra, folder/extra.name)
    a, b = facts(name), facts(folder/'model.sysml')
    for key in ('properties', 'states', 'input', 'readings', 'bounds', 'shield_state', 'free', 'slew',
                'invariants', 'tracked', 'start_groups', 'controller', 'rates', 'nonlinear', 'hold'):
        assert json.dumps(a[key], default=str) == json.dumps(b[key], default=str), key
