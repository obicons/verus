import json
from pathlib import Path
import pytest
from clarity_dstl.parse import parse_companion, validate_spec

ROOT=Path(__file__).parent.parent

def test_bootstrap_matches_canonical():
    spec=parse_companion(ROOT/'companions/bootstrap.dstl.sysml', (ROOT/'sysml/DSTL.sysml',))
    expected=json.loads((ROOT/'tests/fixtures/canonical.json').read_text())
    actual=spec.to_dict()
    actual['nodes']=[{**n,'operands':list(n['operands'])} for n in actual['nodes']]
    assert actual==expected
    validate_spec(spec)

def test_equivalent_numeric_spelling_normalizes(tmp_path):
    text=(ROOT/'companions/bootstrap.dstl.sysml').read_text().replace('0.1;', '1e-1;').replace('10.0;', '1e1;').replace('0.35;', '.3500;')
    f=tmp_path/'equivalent.sysml'; f.write_text(text)
    spec=parse_companion(f)
    assert spec.step_duration_seconds=='0.1'
    assert spec.smoothing_sharpness=='10'
    assert spec.node_map()['limit'].value=='0.35'

@pytest.mark.parametrize('edit, fragment', [
    (lambda s:s.replace('item theta : Signal', 'item theta : Mystery'), 'unknown node kind'),
    (lambda s:s.replace('role = "physical";', 'role = "physical"; attribute :>> role = "physical";'), 'duplicate attribute'),
    (lambda s:s.replace('= theta;', '= missing;'), 'dangling operand'),
    (lambda s:s.replace('lowerSeconds = 0.0', 'lowerSeconds = 0.05').replace('upperSeconds = 0.2', 'upperSeconds = 0.09'), 'contains no trace value'),
    (lambda s:s.replace('ref item :>> root = safe;', 'ref item :>> root = absent;'), 'dangling root'),
    (lambda s:s + ' junk', 'trailing input'),
])
def test_rejects_malformed_companions(tmp_path, edit, fragment):
    f=tmp_path/'bad.sysml'
    f.write_text(edit((ROOT/'companions/bootstrap.dstl.sysml').read_text()))
    with pytest.raises(ValueError, match=fragment): parse_companion(f)

def test_comments_escaped_strings_and_source_locations(tmp_path):
    src=(ROOT/'companions/bootstrap.dstl.sysml').read_text().replace('package Bootstrap {','// heading\npackage Bootstrap { /* block */')
    src=src.replace('"balance"', json.dumps('bal\n"ance"'))
    f=tmp_path/'comments.sysml'; f.write_text(src)
    parsed=parse_companion(f)
    assert parsed.node_map()['balance'].source_requirement=='bal\n"ance"'
    f.write_text(src.replace('item theta : Signal','item theta : Unknown'))
    with pytest.raises(ValueError, match=r'comments.sysml:\d+:\d+'):
        parse_companion(f)

def test_type_and_cycle_validation_cover_unused_nodes():
    spec=parse_companion(ROOT/'companions/bootstrap.dstl.sysml')
    nodes=spec.nodes+(spec.nodes[3].__class__('unused','Abs',('safe',),unit='rad'),)
    with pytest.raises(ValueError, match='wrong type'):
        validate_spec(spec.__class__(**{**spec.__dict__,'nodes':nodes}))

def test_dimensionless_multiplication_and_division_units():
    spec=parse_companion(ROOT/'companions/bootstrap.dstl.sysml')
    literal=spec.nodes[1].__class__('factor','Literal',value='2',unit='1')
    mul=spec.nodes[1].__class__('scaled','Mul',('factor','theta'),unit='rad')
    div=spec.nodes[1].__class__('ratio','Div',('theta','theta'),unit='1')
    good=spec.__class__(**{**spec.__dict__,'nodes':spec.nodes+(literal,mul,div)})
    validate_spec(good)
    badmul=spec.nodes[1].__class__('bad_product','Mul',('theta','limit'),unit='rad')
    with pytest.raises(ValueError,match='multiplication requires a dimensionless operand'):
        validate_spec(spec.__class__(**{**spec.__dict__,'nodes':spec.nodes+(badmul,)}))
    other=spec.nodes[1].__class__('other','Signal',unit='s',source_path='system.other')
    baddiv=spec.nodes[1].__class__('bad_ratio','Div',('theta','other'),unit='rad')
    with pytest.raises(ValueError,match='division requires'):
        validate_spec(spec.__class__(**{**spec.__dict__,'nodes':spec.nodes+(other,baddiv)}))

@pytest.mark.parametrize('edit, fragment', [
    (lambda s:s.replace('stepDurationSeconds = 0.1', 'stepDurationSeconds = "0.1"'), 'numeric literal'),
    (lambda s:s.replace('sourceFile = "fixture.sysml"', 'sourceFile = 7'), 'quoted string'),
    (lambda s:s.replace('tunable = true', 'tunable = 1'), 'Boolean literal'),
    (lambda s:s.replace('item theta : Signal', 'item and : Signal'), 'reserved identifier'),
    (lambda s:s.replace('package Bootstrap {', 'package Bootstrap { # metadata\\n'), 'unexpected character'),
])
def test_rejects_wrong_literal_types_hash_and_reserved_ids(tmp_path,edit,fragment):
    p=tmp_path/'bad.sysml'
    p.write_text(edit((ROOT/'companions/bootstrap.dstl.sysml').read_text()))
    with pytest.raises(ValueError,match=fragment): parse_companion(p)

@pytest.mark.parametrize('truncated', [
    lambda s:s[:s.index('  item limit')],
    lambda s:s[:s.rfind(' }')],
])
def test_truncated_bodies_raise_located_value_error(tmp_path,truncated):
    p=tmp_path/'truncated.sysml'
    p.write_text(truncated((ROOT/'companions/bootstrap.dstl.sysml').read_text()))
    with pytest.raises(ValueError,match=r'truncated.sysml:\d+:\d+'):
        parse_companion(p)

def test_direct_spec_requires_real_boolean_tunable():
    spec=parse_companion(ROOT/'companions/bootstrap.dstl.sysml')
    parameter=spec.node_map()['limit']
    bad_parameter=parameter.__class__(**{**parameter.__dict__,'tunable':'true'})
    bad=spec.__class__(**{**spec.__dict__,'nodes':tuple(bad_parameter if n.id=='limit' else n for n in spec.nodes)})
    with pytest.raises(ValueError,match='tunable must be boolean'):
        validate_spec(bad)
