import hashlib
import json
from pathlib import Path
import shutil

import torch

import history_control_v1 as study


BASE_SETUP = study.current.setup


def strict_setup():
    BASE_SETUP()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def main():
    diagnostic = json.loads((study.STATE / 'precision_diagnostic.json').read_text(encoding='utf-8'))
    precise = next(row for row in diagnostic['results'] if not row['tf32_allowed'])
    study.require(precise['same_context_128_vs64_max_patch_logit_difference'] <= 1e-4, 'Strict FP32 did not resolve numerical discrepancy')
    archive = study.STATE / 'delivery_attempt_tf32'
    if not archive.exists():
        archive.mkdir(parents=True)
        source = study.STATE / 'delivery'
        for path in source.glob('*.csv'):
            shutil.copy2(path, archive / path.name)
        for name in ('error_deliver.json', 'replay_diagnostic.json', 'precision_diagnostic.json', 'delivery_console.log'):
            if (study.STATE / name).exists():
                shutil.copy2(study.STATE / name, archive / name)
    inference_sources = [Path(__file__), study.ROOT / 'scripts/history_control_v1.py', study.ROOT / 'scripts/updated_competition.py']
    receipt = {'float32_inputs_and_weights': True, 'autocast': False,
               'cuda_matmul_TF32': False, 'cudnn_convolution_TF32': False, 'matmul_precision': 'highest',
               'frozen_training_source_unchanged': True, 'frozen_checkpoint_unchanged': True,
               'reason': 'Strict FP32 resolves shape-dependent TF32 replay differences; no tolerance relaxation, training or checkpoint reselection.',
               'sources': {str(path.relative_to(study.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in inference_sources}}
    study.save_json(study.STATE / 'strict_inference_protocol.json', receipt)
    study.current.setup = strict_setup
    study.deliver()
    verification_path = study.STATE / 'delivery/verification.json'
    verification = json.loads(verification_path.read_text(encoding='utf-8'))
    verification['strict_inference_protocol'] = receipt
    study.save_json(verification_path, verification)
    handoff_path = study.STATE / 'handoff.json'
    handoff = json.loads(handoff_path.read_text(encoding='utf-8'))
    handoff['strict_inference_protocol'] = receipt
    study.save_json(handoff_path, handoff)


if __name__ == '__main__':
    main()
