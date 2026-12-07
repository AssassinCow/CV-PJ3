from complementary_residual_v23 import training as source
from texture_pooling_v24.adapt import namespace_for
from texture_pooling_v24 import common as shared
from texture_pooling_v24.data import Sampler, TrainingImages, loader
from texture_pooling_v24.evaluation import evaluate_saved
from texture_pooling_v24.models import forward, model_for


adapted = namespace_for(source, {'shared': shared, 'Sampler': Sampler, 'TrainingImages': TrainingImages,
                                'loader': loader, 'evaluate_saved': evaluate_saved,
                                'forward': forward, 'model_for': model_for})
train_step = adapted['train_step']
restore_loader = adapted['restore_loader']
verify_exposure = adapted['verify_exposure']
train = adapted['train']
equal_tree = source.equal_tree
