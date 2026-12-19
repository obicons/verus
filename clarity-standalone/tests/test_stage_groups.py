"""The stage groups are end-to-end pipelines and the attack batteries are opt-in (clarity/cli.py)."""
import pytest

from clarity import cli


def planned(capsys, tmp_path, *argv):
    assert cli.stages_main(['--dry-run', '--output', str(tmp_path), *argv]) == 0
    return [line.split()[0] for line in capsys.readouterr().out.splitlines()]


def bases(rows):
    return {row.split('/', 1)[1].split('@')[0] for row in rows}


def test_groups_include_the_groups_before_them(capsys, tmp_path):
    base = planned(capsys, tmp_path, '--stages', 'base', '--model', 'buck')
    case_b = planned(capsys, tmp_path, '--stages', 'case-b', '--model', 'buck')
    everything = planned(capsys, tmp_path, '--stages', 'all', '--model', 'buck')
    assert bases(base) == {'tables', 'verify', 'pretrain-data', 'pretrain', 'train', 'evaluate'}
    assert set(base) < set(case_b) < set(everything)
    assert {'certificate', 'honest', 'record', 'proof'} <= bases(case_b)
    assert {'paper-tables', 'results', 'record-results'} <= bases(everything)


def test_no_attack_stages_by_default(capsys, tmp_path):
    rows = planned(capsys, tmp_path, '--stages', 'all', '--model', 'all')
    assert not bases(rows) & {'attack-spec', 'battery', 'attacks'}
    with pytest.raises(SystemExit):   # an attack stage named without --batteries
        cli.stages_main(['--dry-run', '--output', str(tmp_path), '--stages', 'attacks', '--model', 'buck'])
    with pytest.raises(SystemExit):
        cli.stages_main(['--list-batteries', '--output', str(tmp_path), '--model', 'buck'])


def test_batteries_opt_in(capsys, tmp_path):
    rows = planned(capsys, tmp_path, '--stages', 'case-b', '--model', 'buck', '--batteries', 'all')
    assert {'attack-spec', 'battery', 'attacks'} <= bases(rows)
    assert rows.index('buck/attacks') > rows.index('buck/certificate')


def test_seeded_stages_run_for_every_seed(capsys, tmp_path):
    rows = planned(capsys, tmp_path, '--stages', 'base', '--model', 'tanks', '--seeds', '45,46,47')
    assert [r for r in rows if r.startswith('tanks/train@')] == ['tanks/train@45', 'tanks/train@46', 'tanks/train@47']
    assert [r for r in rows if r.startswith('tanks/evaluate@')] == ['tanks/evaluate@45', 'tanks/evaluate@46', 'tanks/evaluate@47']
    one = planned(capsys, tmp_path, '--stages', 'evaluate', '--model', 'tanks', '--seed', '46')
    assert [r for r in one if '@' in r] == ['tanks/pretrain@46', 'tanks/train@46', 'tanks/evaluate@46']
