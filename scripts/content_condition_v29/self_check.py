"""CPU architecture and selection checks; no optimizer or dataset pixels."""
import torch

from scripts.architecture_methods_models_v1 import Ferret
from scripts.content_condition_v29 import common as c
from scripts.content_condition_v29.models import build_model, parameter_report
from scripts.content_condition_v29.selection import select


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    parent = Ferret(dim=32).eval()
    candidate = build_model().eval()
    control = build_model(variant='FUSE').eval()
    report = parameter_report(candidate)
    c.require(report['parameters'] == 208745 and report['BN_count'] == 18, 'Runtime count mismatch')
    c.require(parameter_report(control)['parameters'] == report['parameters'], 'FUSE capacity mismatch')
    parent_state = parent.state_dict()
    c.require(all(torch.equal(value, candidate.state_dict()[key]) for key, value in parent_state.items()),
              'Shared fresh parent initialization shifted')
    c.require(all(torch.equal(value, control.state_dict()[key]) for key, value in candidate.state_dict().items()),
              'COND/FUSE initial states differ')
    images = torch.randn(2, 3, 64, 64)
    counts = {'median_calls': 0}
    def count_median(unused_module, unused_args, unused_result):
        counts['median_calls'] += 1
    hook = candidate.lpd.register_forward_hook(count_median)
    with torch.inference_mode():
        expected, actual, alternative = parent(images), candidate(images), control(images)
    hook.remove()
    c.require(torch.equal(expected, actual) and torch.equal(actual, alternative), 'step0 parent mismatch')
    c.require(counts['median_calls'] == 1, 'Median applied more than once')
    history = [{'block': block, 'summary': {'raw': {'BA': .96, 'BCE': .2-block/1000},
                                         'G': {'BA': .87, 'AUC': .95}}} for block in range(1, 51)]
    history[31]['summary'] = {'raw': {'BA': .96, 'BCE': .001}, 'G': {'BA': .60, 'AUC': .95}}
    decision = select(history)
    c.require(decision['roles']['RAW_BCE']['block'] == 32 and decision['primary_block'] != 32,
              'Processing collapse guard failed')
    for index in range(30, 50):
        history[index]['summary'] = ({'raw': {'BA': .99, 'BCE': .1}, 'G': {'BA': .70, 'AUC': .90}}
                                    if index % 2 else {'raw': {'BA': .90, 'BCE': .2}, 'G': {'BA': .90, 'AUC': .99}})
    c.require(select(history)['primary_block'] is None, 'Empty feasible set silently relaxed')
    c.save(c.STATE/'checks/CPU_self_check.json', {'passed': True, 'parameter_report': report,
        'fresh_parent_parameters_equal': True, 'COND_FUSE_initial_states_equal': True,
        'step0_FP32_outputs_exact': True, 'median_calls_per_forward': 1,
        'selection_collapse_and_empty_set_checks': True, 'optimizer_updates': 0,
        'GPU_checked': False, 'model_source_sha256': c.sha(c.ROOT/'scripts/content_condition_v29/models.py')})
    print(report)
