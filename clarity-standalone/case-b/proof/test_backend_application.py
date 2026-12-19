"""Reject unsound lookup, pruning, selector and native-source certificates."""
import copy
from fastq import Q  # GMP exact rationals; CLARITY_FRACTIONS=python restores Fraction
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from test_step_preservation import source, bundles, profiles, application_imports, ChangedSource
from case_b_proof.algebra import CertificateError
from case_b_proof.native_motor import (recipe_certificate,source_constraints,proposed_row,
    check_rounded_row,read_table,check_pruning)
from case_b_proof.hold_application import bind_native,bind_selector,metric_box_certificate,rebuild_native


@pytest.fixture(scope='module')
def recipe(source):
    return json.loads((source/'clarity/taylor_lookup/inputs/motor.json').read_text())


@pytest.mark.parametrize('field',('A2','S','h','limits','source_sha256'))
def test_motor_recipe_rejects_wrong_source_or_remainder(recipe,profiles,field):
    bad=copy.deepcopy(recipe)
    if field=='A2':
        bad[field][0][0]='0'
    elif field=='S':
        bad[field][0]=['0','0']
    elif field=='h':
        bad[field]='1'
    elif field=='limits':
        bad[field]=[['-211','211']]
    else:
        bad[field]='different'
    with pytest.raises(CertificateError):
        recipe_certificate(bad,profiles['motor'])


@pytest.mark.parametrize('kind',(0,1,2))
@pytest.mark.parametrize('mutation',('constant','penalty'))
def test_native_rows_need_rounding_reserves(kind,mutation):
    original=(Q(100),Q(3),Q(-2))
    row=list(proposed_row(kind,original))
    check_rounded_row(kind,original,row,[Q(364),Q(210)])
    if mutation=='constant':
        row[1]=float(original[0])
    else:
        row[4:]=[0.,0.]
    with pytest.raises(CertificateError):
        check_rounded_row(kind,original,row,[Q(364),Q(210)])


@pytest.mark.parametrize('mutation',('length','offset','index','nan','edge'))
def test_native_table_rejects_malformed_layout(source,tmp_path,mutation):
    import struct
    data=bytearray((source/'clarity/taylor_lookup/payload/motor.bin').read_bytes())
    _,_,_,cells,functions,count,n0,n1,_=struct.unpack_from('<9Q',data)
    if mutation=='length':
        del data[-1]
    elif mutation=='offset':
        struct.pack_into('<Q',data,72+8*(n0+n1+cells),count+1)
    elif mutation=='index':
        struct.pack_into('<I',data,72+8*(n0+n1+cells+1),functions)
    elif mutation=='nan':
        struct.pack_into('<d',data,len(data)-8,float('nan'))
    else:
        struct.pack_into('<d',data,72,float('inf'))
    path=tmp_path/'table.bin'
    path.write_bytes(data)
    with pytest.raises(CertificateError):
        read_table(path)


def test_pruned_constraint_needs_a_whole_cell_dominance_witness():
    table=dict(cells=1,edges=[[0.,1.],[0.,1.]],offsets=[0,2],indices=[0,1],source_to_native=[0,1,2])
    by_native=[0,1,2]
    valid=[(0,(Q(-1),Q(0),Q(0))),(1,(Q(1),Q(0),Q(0))),(0,(Q(-2),Q(0),Q(0)))]
    assert check_pruning(table,valid,by_native)['verified']
    invalid=valid[:2]+[(0,(Q(0),Q(1),Q(0)))]
    with pytest.raises(CertificateError,match='dominance witness'):
        check_pruning(table,invalid,by_native)


@pytest.mark.parametrize('old,new',(
    ('lo=std::max(lo,v)','lo=std::min(lo,v)'),
    ('feature[n+j]=std::abs(x[j])','feature[n+j]=x[j]'),
    ('indices[i]*(nf+2)]','indices[0]*(nf+2)]'),   # the contiguous per-cell rows
    ('((Table*)handle)->point(x,out)','((Table*)handle)->point(out,out)'),
))
def test_native_evaluator_mutations(source,tmp_path,old,new):
    changed=ChangedSource(source,tmp_path,'clarity/taylor_lookup/lookup.cpp',old,new)
    with pytest.raises(CertificateError):
        bind_native(changed)


@pytest.mark.parametrize('relative,old,new',(
    ('clarity/taylor_lookup/adapters.py','inward(q(lo)+self.budget,True)','inward(q(lo)-self.budget,True)'),
    ('clarity/taylor_lookup/adapters.py','q(lo)<=q(float(volts))<=q(hi)','q(lo)-1<=q(float(volts))<=q(hi)+1'),
    ('clarity/verification/kf_checked_runtime.py','return self.box.select(proposal,center,radius)','return self.box.select(proposal,center,None)'),
    ('clarity/verification/kf_checked_runtime.py','facts=self.box.facts(center,executed,radius)','facts=self.box.facts(center,executed,None)'),
    ('clarity/verification/taylor_box.py','linear_selector=TaylorBoxSelector)','linear_selector=None)'),
))
def test_hold_or_selector_argument_mutations(source,tmp_path,relative,old,new):
    changed=ChangedSource(source,tmp_path,relative,old,new)
    checker=bind_native if ('self.budget' in old or 'q(lo)<=' in old) else bind_selector
    with pytest.raises(CertificateError):
        checker(changed)


def test_metric_box_cross_terms_are_required():
    assert metric_box_certificate([[Q(1),Q(1,2)],[Q(1,2),Q(1)]],'synthetic')['verified']
    with pytest.raises(CertificateError,match='cross-coordinate'):
        metric_box_certificate([[Q(1),Q(2)],[Q(2),Q(1)]],'invalid')


def test_independent_build_must_match_actual_library(source,tmp_path,monkeypatch):
    from case_b_proof import hold_application
    def fake_build(command,**kwargs):   # a compiler that writes another library (in its working folder)
        Path(kwargs.get('cwd','.'),command[-1]).write_bytes(b'not the application library')
        return SimpleNamespace(returncode=0,stdout='',stderr='')
    monkeypatch.setattr(hold_application.subprocess,'run',fake_build)
    with pytest.raises(CertificateError,match='differs from the actual'):
        rebuild_native(source,tmp_path)


def test_actual_native_and_selector_bindings(source,recipe,profiles):
    assert bind_native(source)['verified']
    assert bind_selector(source)['verified']
    assert recipe_certificate(recipe,profiles['motor'])['verified']
    assert len(source_constraints(recipe))==510
