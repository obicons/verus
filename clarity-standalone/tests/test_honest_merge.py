"""The linear models' honest runs over every controller merge into one summary (clarity/stages/case_b.py)."""
import json

from clarity.stages.case_b import controller_seeds, merged_honest


def part(episodes, completed, cusum, low, high):
    return dict(episodes=episodes, completed=completed, deadline=episodes-completed, alarms=0, refusals=0, unsafe=0,
                decisions_to_completion=dict(min=low, max=high), interventions=3, decisions=100, maximum_cusum=cusum,
                cusum_threshold=1e-9, maximum_region=0.5, maximum_first_decision_region=0.25, maximum_input=2.0,
                online_sdps=0, offline_preparation_seconds=1.5, controller=dict(seed='x'),
                rows=[dict(outcome='completed')]*completed+[dict(outcome='deadline')]*(episodes-completed))


def test_merged_summary_adds_counts_and_tags_rows():
    m = merged_honest('buck', [(45, part(4, 3, 0.0, 10, 20)), (46, part(4, 4, 0.0, 5, 30))])
    assert (m['controllers'], m['episodes'], m['completed'], m['deadline']) == (2, 8, 7, 1)
    assert m['decisions_to_completion'] == dict(min=5, max=30) and m['decisions'] == 200
    assert [r['controller_seed'] for r in m['rows']] == [45]*4+[46]*4
    assert [c['seed'] for c in m['by_controller']] == [45, 46] and 'rows' not in m['by_controller'][0]


def test_controller_seeds_from_the_controllers_record(tmp_path):
    (tmp_path/'controllers.json').write_text(json.dumps(dict(folder='x', files={'buck-46.npz': 'a', 'buck-45.npz': 'b'})))
    assert controller_seeds({('buck', 'controllers'): tmp_path}, 'buck') == [45, 46]
