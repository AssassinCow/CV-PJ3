import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ImageDataset, RGB_MEAN, RGB_STD, collate_images, file_sha256, read_split
from src.models import build_model
from src.train import evaluate


class TestDataset(ImageDataset):
    def __init__(self, identifiers):
        self.paths = [(ROOT / 'data' / 'dataset' / 'test' / name).resolve() for name in identifiers]
        allowed = (ROOT / 'data' / 'dataset' / 'test').resolve()
        if any(not path.is_relative_to(allowed) or not path.is_file() for path in self.paths):
            raise ValueError('Invalid test image path')
        self.rows = [{'image_id': name, 'group_id': name, 'label': 0} for name in identifiers]
        self.mode = 'native'
        self.size = 128
        self.seed = 17
        self.training = False
        self.jpeg_probability = 0.0
        self.eval_crops = 5
        self.cache_size = 0
        self.cache = {}


def main():
    directory = ROOT / 'runs' / 'B01_npr_base_s17'
    output = ROOT / 'analysis' / 'original_npr_submission_20261124'
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    result = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    checkpoint_path = directory / 'best.pt'
    checkpoint_hash = file_sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint['best']['epoch'] != 106 or config['jpeg_probability'] != 0:
        raise ValueError('Original checkpoint or configuration differs')
    if checkpoint['split_sha256'] != file_sha256(ROOT / 'splits' / 'manifest.csv'):
        raise ValueError('Original split has changed')
    if any(file_sha256(ROOT / name) != digest for name, digest in result['source_hashes'].items()):
        raise ValueError('Original training implementation has changed')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the original evaluation precision')
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda')
    model = build_model('npr').to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    normalization = (torch.tensor(RGB_MEAN, device=device).reshape(1, 3, 1, 1),
                     torch.tensor(RGB_STD, device=device).reshape(1, 3, 1, 1))
    dev_rows = read_split(ROOT / 'splits' / 'manifest.csv', 'dev')
    dev_data = ImageDataset(ROOT / 'data', dev_rows, 'native', 128, 17, False, eval_crops=5)
    dev_loader = DataLoader(dev_data, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_images)
    metrics, predictions = evaluate(model, dev_loader, device, normalization, True, torch.bfloat16, 64)
    with (directory / 'predictions_dev.csv').open(encoding='utf-8-sig', newline='') as handle:
        reference = {row['image_id']: int(row['prediction']) for row in csv.DictReader(handle)}
    if len(predictions) != 1200 or len(reference) != 1200:
        raise ValueError('Unexpected development size')
    changed = sum(row['prediction'] != reference[row['image_id']] for row in predictions)
    if changed > 2 or abs(metrics['accuracy'] - checkpoint['best']['accuracy']) > 2 / 1200:
        raise ValueError(f'Development replay differs: {metrics}, changed={changed}')
    print(json.dumps({'development_accuracy': metrics['accuracy'], 'prediction_changes': changed}), flush=True)
    template = ROOT / 'data' / 'sample_submission.csv'
    with template.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['image_id', 'label']:
            raise ValueError('Unexpected template schema')
        identifiers = [row['image_id'] for row in reader]
    if len(identifiers) != 1000 or len(set(identifiers)) != 1000 or any(Path(name).name != name for name in identifiers):
        raise ValueError('Unexpected template identifiers')
    test_data = TestDataset(identifiers)
    loader = DataLoader(test_data, batch_size=16, shuffle=False, num_workers=0, collate_fn=collate_images)
    rows = []
    with torch.inference_mode():
        for batch in loader:
            images = batch['images'].to(device)
            outputs = []
            for start in range(0, len(images), 64):
                inputs = (images[start:start + 64] - normalization[0]) / normalization[1]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    outputs.append(model(inputs).float().reshape(-1))
            logits = torch.cat(outputs)
            image_logits = torch.zeros(len(batch['image_ids']), device=device)
            image_logits.index_add_(0, batch['owners'].to(device), logits)
            image_logits /= batch['counts'].to(device)
            for image_id, logit, count in zip(batch['image_ids'], image_logits.cpu().tolist(), batch['counts'].tolist()):
                if not math.isfinite(logit) or not 1 <= count <= 5:
                    raise ValueError('Invalid prediction')
                rows.append({'image_id': image_id, 'logit': logit, 'prediction': int(logit >= 0), 'view_count': count})
    if [row['image_id'] for row in rows] != identifiers or file_sha256(checkpoint_path) != checkpoint_hash:
        raise ValueError('Prediction coverage or checkpoint identity mismatch')
    output.mkdir(parents=True, exist_ok=False)
    submission = output / 'submission_original_npr_s17.csv'
    with submission.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image_id', 'label'])
        writer.writeheader()
        writer.writerows({'image_id': row['image_id'], 'label': row['prediction']} for row in rows)
    with (output / 'predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['image_id', 'logit', 'prediction', 'view_count'])
        writer.writeheader()
        writer.writerows(rows)
    with submission.open(encoding='utf-8', newline='') as handle:
        saved = list(csv.DictReader(handle))
    if [row['image_id'] for row in saved] != identifiers or any(int(row['label']) != pred['prediction'] for row, pred in zip(saved, rows)):
        raise ValueError('Saved submission failed verification')
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'run_id': config['run_id'],
               'checkpoint': str(checkpoint_path), 'checkpoint_sha256': checkpoint_hash, 'epoch': 106,
               'original_validation_accuracy': checkpoint['best']['accuracy'], 'replay_validation_accuracy': metrics['accuracy'],
               'replay_changed_labels': changed, 'validation_images': 1200, 'test_images': len(rows),
               'original_test_pipeline': 'RGB decode; no JPEG reencoding; native 128 center and corners deduplicated; mean logits; threshold zero',
               'precision': 'CUDA bfloat16', 'template_sha256': file_sha256(template),
               'submission_sha256': file_sha256(submission), 'predictions_sha256': file_sha256(output / 'predictions.csv'),
               'predicted_ai': sum(row['prediction'] for row in rows), 'uploaded': False, 'competition_score': None,
               'test_labels_available': False, 'training_or_calibration': False, 'test_label_note': 'Placeholder values used only to reuse collate_images; never fed to model or scored'}
    (output / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
