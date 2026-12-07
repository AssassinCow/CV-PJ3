from pathlib import Path
import sys

from complementary_residual_v23 import common as source
from texture_pooling_v24.adapt import namespace_for


ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / 'research/texture_pooling_v24_20261207'
PLAN = ROOT / '实验规划/PJ3_v24_纹理条件池化终轮探索_实施合同_20261207.md'
QUEUE = ROOT / '实验规划/PJ3_v24_实验队列_20261207.json'
adapted = namespace_for(source, {'STATE': STATE, 'PLAN': PLAN, 'QUEUE': QUEUE})
for identity, value in adapted.items():
    if not identity.startswith('_') and identity not in ('ROOT', 'STATE', 'PLAN', 'QUEUE'):
        globals()[identity] = value


def task(identity, state, **values):
    path = STATE / 'progress.json'
    result = load(path) if path.exists() else {'protocol': 'PJ3-V24.1', 'tasks': {}}
    result['tasks'][identity] = {'status': state, 'at': timestamp(), **values}
    save(path, result)


def budget():
    path = STATE / 'budget.json'
    return load(path) if path.exists() else {'maximum_formal_updates': 28000, 'maximum_engineering_updates': 64,
                                            'engineering_updates': 0, 'attempts': [], 'engineering_attempts': []}


def reserve(name):
    ledger = budget()
    if not any(attempt['name'] == name for attempt in ledger['attempts']):
        require(sum(attempt['reserved_updates'] for attempt in ledger['attempts']) + 7000 <= 28000, 'V24 budget exceeded')
        ledger['attempts'].append({'name': name, 'reserved_updates': 7000, 'completed_updates': 0, 'status': 'running'})
        save(STATE / 'budget.json', ledger)


adapted.update(budget=budget, reserve=reserve, task=task)


def freeze_sources(destination, stage):
    if destination.exists():
        for relative, expected in load(destination)['source_hashes'].items():
            require(digest(ROOT / relative) == expected, 'Frozen V24 dependency changed: ' + relative)
        return
    paths = {PLAN, QUEUE}
    paths.update((STATE / 'roles').glob('*.csv'))
    paths.update((ROOT / 'scripts/texture_pooling_v24').glob('*.py'))
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_relative_to(ROOT) and path.suffix == '.py' and path.is_file():
                paths.add(path)
    freeze(destination, {'protocol': 'PJ3-V24.1', 'stage': stage, 'ordinary_only': True,
           'maximum_formal_updates': 28000, 'source_hashes': {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths)}})


def freeze_training():
    freeze_sources(STATE / 'contracts/training.json', 'formal_training')
