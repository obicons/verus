"""Check that the combined proof's recorded evidence still matches the source it proved (inherited)."""
import sys as _sys; from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1])); import casebpaths   # repository paths (case-b/casebpaths.py)
from pathlib import Path
import hashlib,json


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value,message):
    if not value:raise ValueError(message)


def inherited(source,proof,evidence):
    source,proof,evidence=map(Path,(source,proof,evidence))
    summary=json.loads((evidence/'summary.json').read_text())
    pins=json.loads((evidence/'source-binding.json').read_text())   # the source the proof hashed when it ran
    invocation=json.loads((evidence/'invocation.json').read_text())
    require(summary['status']=='passed' and summary['certificate_complete'] is True and not summary['open_obligations'],
            'original fixed-horizon certificate is incomplete')
    require(summary['source_sha256']==pins,'original certificate source manifest differs')
    checked={}
    for relative,digest in pins.items():
        path=source/relative
        require(path.resolve().is_relative_to(source.resolve()) and sha(path)==digest,'changed source: '+relative)
    for group in ('implementation_sha256','input_sha256'):
        require(invocation[group]==summary[group],'original invocation/summary differs: '+group)
        for recorded,digest in invocation[group].items():
            from clarity.paths import located   # the invocation records its files repository- or run-relative
            path=located(recorded)
            if group=='implementation_sha256':
                require(path.resolve().is_relative_to(proof.resolve()),'imported proof directory differs from pinned implementation')
            require(sha(path)==digest,'changed original dependency: '+recorded)
    require(sha(source/'tools/nuxmv/bin/nuXmv')==summary['nuxmv_sha256']==invocation['nuxmv_sha256'],'nuXmv identity changed')
    # All inherited model results, including the import rules and mutations,
    # are bound to their actual SMV and recorded run result.
    for path in sorted(evidence.rglob('result.json')):
        result=json.loads(path.read_text())
        if 'smv_sha256' not in result:continue
        require(result['passed'] is True and result['status']==result['expected'],'failed inherited model: '+str(path))
        require(sha(path.with_name('model.smv'))==result['smv_sha256'],'inherited SMV changed: '+str(path))
        checked[str(path.relative_to(evidence))]=sha(path)
        checked[str(path.with_name('model.smv').relative_to(evidence))]=result['smv_sha256']
    require(bool(checked),'no inherited proof models')
    links=json.loads((evidence/'application-links.json').read_text())
    closure=json.loads((evidence/'final-composition/closed-dependencies.json').read_text())
    require(links['checked'] and links['certificate_complete'],'original application links incomplete')
    require(sha(evidence/'final-composition/closed-dependencies.json')==links['final_composition_sha256'],'original closure changed')
    records=[record for claim in links['claims'].values() for record in claim['evidence']]
    records += [record for claim in closure['imports'].values() for record in claim['checked_evidence']]
    records += closure['primitive_evidence']
    for record in records:
        path=evidence/record['path']
        require(path.resolve().is_relative_to(evidence.resolve()) and sha(path)==record['sha256'],'inherited application evidence changed: '+record['path'])
        checked[record['path']]=record['sha256']
    for relative,digest in closure['composition_evidence_sha256'].items():
        require(sha(evidence/'final-composition'/relative)==digest,'original composition artifact changed: '+relative)
        checked['final-composition/'+relative]=digest
    return dict(checked=True,source_files=len(pins),model_result_files=sum(k.endswith('/result.json') for k in checked),
                evidence_sha256=checked,original_scope='fixed initialized horizon; used only for unchanged theorem components',
                reused_initialization_as_onset=False,source_sha256=pins)


