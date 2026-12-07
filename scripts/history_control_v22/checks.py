import copy
import json

from history_control_v22 import common as shared
from history_control_v22 import decisions


def run():
    checks = []
    base = {'core_BA': .8, 'core_AUC': .9, 'mean_core_BA': .8, 'mean_core_AUC': .9,
            'raw_BA': .95, 'raw_BCE': .1, 'raw_real': .95, 'core_real': .8, 'U_BA': .75,
            'rank_BA': .8, 'worst_rank_BA': .75,
            'P1_J75': {'BA': .8, 'AUC': .9, 'real': .8, 'mean_BA': .8, 'mean_AUC': .9},
            'V17_R_mid': {'BA': .8, 'AUC': .9, 'real': .8, 'mean_BA': .8, 'mean_AUC': .9}}
    original_endpoints, original_groups = decisions.endpoints, decisions.groups
    current = copy.deepcopy(base)
    decisions.endpoints = lambda name: current if name == 'candidate' else base
    decisions.groups = lambda folder: {'128': {'n': 50, 'recall': .8}}
    try:
        current['core_BA'] += .003
        current['mean_core_BA'] += .002
        current['V17_R_mid']['BA'] += .012
        current['V17_R_mid']['mean_BA'] += .008
        result = decisions.compare('candidate', 'parent', 'GE')
        assert result['eligible'] and result['scope'] == 'target_scoped'
        checks.append('GE target gain qualifies below former global margin')
        current['core_BA'] = base['core_BA'] - .001
        assert not decisions.compare('candidate', 'parent', 'GE')['eligible']
        checks.append('Core regression blocks target qualification')
        current['core_BA'] = base['core_BA'] + .003
        current['V17_R_mid']['real'] = base['V17_R_mid']['real'] - .021
        assert not decisions.compare('candidate', 'parent', 'GE')['eligible']
        checks.append('Target real recall guard cannot be overridden')
        current = copy.deepcopy(base)
        current['core_BA'] += .005
        current['mean_core_BA'] += .001
        assert decisions.compare('candidate', 'parent', 'NR')['eligible']
        checks.append('Exact global margin survives floating point roundoff')
        current['mean_core_AUC'] -= .0051
        assert not decisions.compare('candidate', 'parent', 'NR')['eligible']
        checks.append('Mean AUC hard guard retained')
        current = copy.deepcopy(base)
        current['V17_R_mid']['BA'] += .012
        current['V17_R_mid']['mean_BA'] += .008
        assert decisions.compare('candidate', 'parent', 'NR_GE')['eligible']
        current['P1_J75']['BA'] -= .001
        assert not decisions.compare('candidate', 'parent', 'NR_GE')['eligible']
        checks.append('Combination targeted gain cannot conceal second target regression')
    finally:
        decisions.endpoints, decisions.groups = original_endpoints, original_groups
    plan = shared.load(shared.QUEUE)
    seen = set()
    core_updates = maximum_updates = 0
    for task in plan['tasks']:
        for parent in task.get('depends_on', []):
            assert parent.split()[0] in seen
        seen.add(task['id'])
        maximum_updates += task['formal_updates']
        if task['kind'] != 'conditional_from_scratch':
            core_updates += task['formal_updates']
    assert core_updates == 29750 and maximum_updates == 43750
    assert len(seen) == 13
    assert plan['evaluation']['registered_targets'] == {key: list(value) for key, value in shared.TARGETS.items()}
    assert plan['evaluation']['ranking_conditions'] == list(shared.RANK)
    assert plan['processing_factors']['NR']['all_direct_pre_mid'] == [10, 3, 3]
    checks.append('Protocol mappings, task dependencies and budget match executable queue')
    shared.save(shared.STATE / 'checks/decision_contract.json', {'passed': True, 'checks': checks,
                'GPU_updates': 0, 'numeric_delta_decimal_places': 12, 'synthetic_gate_tests_not_model_evidence': True})
    print(json.dumps({'passed': True, 'checks': checks}, ensure_ascii=False))


if __name__ == '__main__':
    run()
