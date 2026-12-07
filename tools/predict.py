import argparse
import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='FP32 ordinary F_S inference for 512x512 RGB images; fixed threshold 0.5.')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trusted ordinary Ferret-S checkpoint with a model state.')
    parser.add_argument('--input', type=Path, required=True, help='Image directory, searched recursively.')
    parser.add_argument('--output', type=Path, required=True, help='New CSV path; existing outputs are never overwritten.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    arguments = parser.parse_args()
    if arguments.batch_size < 1:
        parser.error('--batch-size must be positive')
    if arguments.output.exists():
        parser.error('output already exists')
    if not arguments.input.is_dir():
        parser.error('input is not a directory')
    paths = sorted(path for path in arguments.input.rglob('*') if path.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp') and path.is_file())
    if not paths or len({path.name for path in paths}) != len(paths):
        parser.error('input must contain images with unique filenames')
    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(ROOT))
    from scripts.architecture_methods_models_v1 import Ferret
    if arguments.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    state = torch.load(arguments.checkpoint, map_location='cpu', weights_only=True)
    if state.get('kind') != 'raw':
        parser.error('checkpoint must explicitly identify ordinary raw weights')
    model = Ferret(dim=32)
    model.load_state_dict(state['model'], strict=True)
    model.to(arguments.device).eval()
    mean = torch.tensor((0.485, 0.456, 0.406), device=arguments.device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=arguments.device).view(1, 3, 1, 1)
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(paths), arguments.batch_size):
            selected = paths[offset:offset + arguments.batch_size]
            images = []
            for path in selected:
                with Image.open(path) as image:
                    if image.size != (512, 512) or image.mode != 'RGB':
                        parser.error('expected native 512x512 RGB: ' + str(path))
                    images.append(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255)
            logits = model((torch.stack(images).to(arguments.device) - mean) / std).flatten().float()
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite inference output')
            for path, logit, probability in zip(selected, logits.cpu().tolist(), logits.sigmoid().cpu().tolist()):
                predictions.append({'image_id': path.name, 'logit': logit, 'probability': probability, 'prediction': int(logit >= 0)})
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=('image_id', 'logit', 'probability', 'prediction'))
        writer.writeheader()
        writer.writerows(predictions)
    print(f'Saved {len(predictions)} ordinary F_S predictions to {arguments.output}')


if __name__ == '__main__':
    main()
