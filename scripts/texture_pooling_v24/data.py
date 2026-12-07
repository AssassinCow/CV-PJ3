import shutil

from complementary_residual_v23 import data as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared


Sampler = source.Sampler
TrainingImages = source.archived.TrainingImages
collate = source.collate
loader = source.loader
adapted = namespace_for(source, {'shared': shared})
panel_path = adapted['panel_path']


class CachedImages(source.CachedImages):
    def __init__(self, role, condition):
        self.rows = shared.role(role)
        self.condition = condition
        self.path = panel_path(role, condition)
        self.array = None


def prepare_roles():
    source_folder = shared.ROOT / shared.load(shared.QUEUE)['data']['roles_source']
    for role in ('fit6800', 'select600', 'cal600', 'dev1200', 'test1000'):
        original = source_folder / (role + '.csv')
        target = shared.STATE / 'roles' / original.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shared.require(shared.digest(original) == shared.digest(target), 'V24 roles differ')
        else:
            shutil.copyfile(original, target)
    roles = {role: shared.role(role) for role in ('fit6800', 'select600', 'cal600', 'dev1200', 'test1000')}
    ids = {role: {row['image_id'] for row in rows} for role, rows in roles.items()}
    shared.require([len(roles[role]) for role in roles] == [6800, 600, 600, 1200, 1000], 'V24 role counts differ')
    shared.require(ids['fit6800'].isdisjoint(ids['dev1200']) and ids['select600'].isdisjoint(ids['cal600'])
                   and ids['select600'] | ids['cal600'] == ids['dev1200'], 'V24 role overlap')
    for role in ('fit6800', 'select600', 'cal600'):
        shared.require(sum(int(row['label']) for row in roles[role]) * 2 == len(roles[role]), 'V24 class balance differs')
    shared.freeze(shared.STATE / 'checks/roles.json', {'passed': True, 'counts': {role: len(rows) for role, rows in roles.items()},
                  'data_source': str(source_folder.relative_to(shared.ROOT)), 'test_training': False})
