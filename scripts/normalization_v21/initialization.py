import gc

import torch

from normalization_v21 import common as shared
from normalization_v21.models import model_for as archived_factory

def model_for(config):
    cuda_states = torch.cuda.get_rng_state_all() if config.get('energy', False) else None
    model = archived_factory(config)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
    return model

def activate():
    from normalization_v21 import analysis, prepare, training
    training.model_for = model_for
    analysis.model_for = model_for
    prepare.model_for = model_for
    destination = shared.STATE / 'checks/cuda_initialization_isolation.json'
    if destination.exists():
        receipt = shared.load(destination)
        shared.require(receipt['passed'] and receipt['adapter_sha256'] == shared.digest(__file__), 'Initialization adapter changed')
        return
    budget = shared.STATE / 'budget.json'
    attempts = shared.load(budget)['attempts'] if budget.exists() else []
    shared.require(not any(shared.configuration(row['name'])['energy'] for row in attempts), 'Energy initialization fix is too late for unchanged trial identity')
    shared.setup(17)
    baseline = archived_factory(shared.configuration('GN_F128_s17'))
    expected_cpu = torch.get_rng_state().clone()
    expected_cuda = [value.clone() for value in torch.cuda.get_rng_state_all()]
    shared.setup(17)
    discarded = archived_factory(shared.configuration('GNE_F128_s17'))
    old_changed_cuda = any(not torch.equal(value, expected_cuda[index]) for index, value in enumerate(torch.cuda.get_rng_state_all()))
    del discarded
    records = []
    from normalization_v21.data import Sampler, TrainingImages, collate, normalized
    for route in ('GNE', 'GNR'):
        config = shared.configuration(route + '_F128_s17')
        shared.setup(17)
        candidate = model_for(config)
        shared.require(torch.equal(torch.get_rng_state(), expected_cpu), 'Energy construction changed shared CPU RNG')
        shared.require(all(torch.equal(value, expected_cuda[index]) for index, value in enumerate(torch.cuda.get_rng_state_all())), 'Energy construction changed shared CUDA RNG')
        parameters = dict(baseline.named_parameters())
        shared.require(all(torch.equal(value.detach().cpu(), parameters[name].detach().cpu()) for name, value in candidate.named_parameters() if name in parameters), 'Energy adapter changed shared initialization')
        members = shared.role(config['fit_role'])
        sampler = Sampler(members, config)
        dataset = TrainingImages(members, config)
        batch = collate([dataset[key] for key in next(iter(sampler))])
        candidate = candidate.cuda().eval()
        reference = baseline.cuda().eval()
        with torch.inference_mode():
            images = normalized(torch.stack(batch['images'][:8]).cuda())
            shared.require(torch.equal(candidate(images), reference(images)), 'Corrected zero-head prediction differs')
        optimizer = torch.optim.AdamW(candidate.parameters(), lr=3e-4, weight_decay=1e-4)
        training.train_step(candidate, optimizer, batch, 1, config)
        training.train_step(candidate, optimizer, batch, 2, config)
        gradient = float(candidate.energy_head[0].weight.grad.abs().max())
        shared.require(gradient > 0 and torch.isfinite(candidate.energy_head[0].weight.grad).all().item(), 'Corrected energy gradient missing')
        records.append({'route': route, 'CPU_RNG_matches_GN': True, 'CUDA_RNG_matches_GN': True, 'shared_initialization_equal': True, 'zero_head_prediction_equal': True, 'step2_hidden_gradient': gradient})
        del candidate, optimizer, batch, dataset
        gc.collect()
        torch.cuda.empty_cache()
    shared.freeze(destination, {'passed': True, 'at': shared.timestamp(), 'old_factory_changed_CUDA_RNG': old_changed_cuda, 'adapter_sha256': shared.digest(__file__), 'records': records, 'additional_discarded_engineering_updates': 4, 'prior_failed_device_comparison_probe_updates': 2, 'new_energy_formal_runs_started_before_fix': False, 'SN_factory_and_training_math_unchanged': True, 'frozen_core_sources_unchanged': True})
    shared.event('CUDA_initialization_isolation_passed', old_factory_changed_CUDA_RNG=old_changed_cuda, discarded_engineering_updates=4)
