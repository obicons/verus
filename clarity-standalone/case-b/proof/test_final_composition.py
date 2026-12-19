"""Reject broken source joins, missing start premises and substituted evidence."""
import copy
import json
import os
from pathlib import Path
import pytest
from test_step_preservation import source,bundles,application_imports,ChangedSource
from case_b_proof.algebra import CertificateError
from case_b_proof.final_context import bind_composition
from case_b_proof.final_models import protected_model
from case_b_proof.composition_closure import start_interface,close_dependencies


@pytest.mark.parametrize('relative,old,new',(
 ('clarity/verification/kf_checked_runtime.py',"epoch=self.gate.state['step']+1","epoch=self.gate.state['step']"),
 ('clarity/verification/kf_checked_runtime.py','facts=self.selector.facts(center,actual,self._held_input,epoch,radius=radius)','facts=self.selector.facts(center,action,self._held_input,epoch,radius=radius)'),
 ('clarity/verification/kf_checked_runtime.py','self.gate.state=after','self.estimate=None;self.gate.state=after'),
 ('clarity/verification/taylor_box.py','linear_selector=TaylorBoxSelector)','linear_selector=None)'),
 ('clarity/verification/kf_protocol.py',"if self.op == 'and': return all(args)","if self.op == 'and': return any(args)"),
))
def test_final_source_mutations(source,tmp_path,relative,old,new):
    with pytest.raises(CertificateError):
        bind_composition(ChangedSource(source,tmp_path,relative,old,new))


@pytest.fixture
def run():
    root=os.environ.get('CASE_B_PROOF_RUN')
    if not root:pytest.skip('combined verification output required')
    root=Path(root);out=root/'final-composition'
    return root,out,json.loads((out/'contexts.json').read_text()),json.loads((out/'start-interfaces.json').read_text()),json.loads((out/'results.json').read_text())


@pytest.mark.parametrize('kind',('initial-error','retained-cusum','start-epoch','start-clause','other-start'))
def test_missing_start_premise_is_rejected(run,kind):
    _,_,contexts,_,_=run
    c=copy.deepcopy(contexts['motor']);case=c['cases'][0]
    _,imports=protected_model(c,case)
    if kind=='start-clause':del imports['clauses']['start']
    elif kind=='other-start':c['start_epoch']=0
    else:imports['start_premises'].remove(kind)
    with pytest.raises(CertificateError):start_interface(c,case,imports)


@pytest.mark.parametrize('kind',('failed-result','missing-induction','substituted-model'))
def test_evidence_graph_rejects_invalid_proof(run,bundles,kind):
    root,out,contexts,interfaces,results=run
    changed=copy.deepcopy(results)
    if kind=='failed-result':changed[0]['passed']=False
    elif kind=='missing-induction':changed=[r for r in changed if r['name']!='motor-truthful-0-protected']
    else:changed[0]['smv_sha256']='0'*64
    with pytest.raises(CertificateError):close_dependencies(root,out,bundles,contexts,interfaces,changed)
