"""Records name files without the machine's folders (clarity/paths.py)."""
import pytest

from clarity import paths
from clarity.paths import ROOT, located, portable, portable_text, record_copy, shown


def test_shown_and_located_round_trip(tmp_path, monkeypatch):
    run = tmp_path/'run'; (run/'buck/train').mkdir(parents=True)
    monkeypatch.setenv(paths.RUN, str(run))
    assert shown(ROOT/'sysml-models/uniform/buck/model.sysml') == 'sysml-models/uniform/buck/model.sysml'
    assert shown(run/'buck/train') == '<run>/buck/train' and shown(run) == '<run>'
    assert located('<run>/buck/train') == (run/'buck/train').resolve() and located('<run>') == run.resolve()
    assert located('sysml-models/uniform') == ROOT/'sysml-models/uniform'
    assert portable(dict(a=[str(run/'x'), '--seed', 45], b=str(ROOT/'pipeline.py'))) == dict(a=['<run>/x', '--seed', 45], b='pipeline.py')


def test_portable_text_and_record_copy(tmp_path, monkeypatch):
    run = tmp_path/'run'; run.mkdir()
    monkeypatch.setenv(paths.RUN, str(run))
    text = f'Command being timed: "{ROOT}/.venv/bin/python {ROOT}/case-b/x.py --output {run}/buck/out /usr/bin/g++"'
    assert portable_text(text) == 'Command being timed: ".venv/bin/python case-b/x.py --output <run>/buck/out /usr/bin/g++"'
    (run/'a.time').write_text(text)
    record_copy(run/'a.time', tmp_path/'b.time')
    assert str(run) not in (tmp_path/'b.time').read_text() and str(ROOT) not in (tmp_path/'b.time').read_text()


def test_located_needs_the_run_folder(monkeypatch):
    monkeypatch.delenv(paths.RUN, raising=False)
    with pytest.raises(ValueError):
        located('<run>/buck')
