from complementary_residual_v23 import evaluation as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared
from texture_pooling_v24.data import CachedImages, loader
from texture_pooling_v24.models import forward, load_run


adapted = namespace_for(source, {'shared': shared, 'CachedImages': CachedImages, 'loader': loader,
                                'forward': forward, 'load_run': load_run, 'LOADERS': {}})
for identity in ('predict', 'evaluate_saved', 'prediction_rows', 'reference_predictions', 'rows_for',
                 'summary_rows', 'paired_bootstrap', 'stability'):
    globals()[identity] = adapted[identity]
