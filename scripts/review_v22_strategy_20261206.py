import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/strategy_review_v22_20261206'
HASHES = {}


def record_hash(path):
    result = hashlib.sha256(path.read_bytes()).hexdigest()
    HASHES[str(path.relative_to(ROOT))] = result
    return result


def frame(relative):
    path = ROOT / relative
    record_hash(path)
    return pd.read_csv(path)


def function_from_file(relative, name, namespace):
    path = ROOT / relative
    record_hash(path)
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    selected = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


def historical_headers():
    summary = []
    inventory = hashlib.sha256()
    groups = (('train_real', ROOT / 'data/dataset/train/0_real'),
              ('train_AI', ROOT / 'data/dataset/train/1_fake'),
              ('test_unlabeled', ROOT / 'data/dataset/test'))
    for name, folder in groups:
        formats, sizes, quantization, bpp = Counter(), Counter(), [], []
        non_square = 0
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            with Image.open(path) as image:
                formats[image.format] += 1
                sizes[image.size] += 1
                non_square += image.width != image.height
                bpp.append(path.stat().st_size / (image.width * image.height))
                tables = getattr(image, 'quantization', {})
                if image.format == 'JPEG':
                    quantization.append(float(np.mean(tables[0])))
                inventory.update(json.dumps([str(path.relative_to(ROOT)), path.stat().st_size, image.format, image.size, tables], sort_keys=True).encode())
        summary.append({'group': name, 'images': sum(formats.values()), 'formats': dict(formats),
                        'non_square': int(non_square), 'distinct_dimensions': len(sizes),
                        'median_bytes_per_pixel': float(np.median(bpp)),
                        'JPEG_luma_table_mean_median': float(np.median(quantization)) if quantization else None,
                        'distinct_JPEG_luma_table_means': len(set(quantization)),
                        'JPEG_luma_table_mean_counts': dict(Counter(str(value) for value in quantization)),
                        'format_does_not_prove_complete_prior_history': True})
    return summary, inventory.hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    template = frame('data/versions/ai_detection_20261125/sample_submission.csv')
    source_folder = 'research/antigravity_review_20261206/submissions_20261206/'
    specifications = (
        ('AE_encoded40', .750, '1_submission_V20_AE_F0_encoded_b40_single_s17.csv', 'research/normalization_v20_20261205/predictions/AE_F0/block040/test1000/encoded/c3a01fff8039.csv'),
        ('SN40', .749, '2_submission_V21_SN_F0_b40_single_s17.csv', 'research/normalization_v21_20261206/predictions/SN_F0_s17/block040/test1000/native/c3a01fff8039.csv'),
        ('P00_40', .752, '3_submission_V19_P00_F0_b40_single_s17.csv', 'research/robust_single_v19_20261204/test_distributions/P00_s17/block040.csv'),
        ('GN40', .702, '4_submission_V20_GN_F0_b40_single_s17.csv', 'research/normalization_v20_20261205/predictions/GN_F0_s17/block040/test1000/native/c3a01fff8039.csv'),
        ('H_MIX40', .736, '5_submission_V19_H_MIX_F0_b40_single_s17.csv', 'research/robust_single_v19_20261204/test_distributions/H_MIX_s17/block040.csv'),
    )
    feedback = []
    for name, score, filename, prediction_path in specifications:
        submitted = frame(source_folder + filename)
        prediction = frame(prediction_path).set_index('image_id').loc[template.image_id].reset_index()
        assert submitted.image_id.tolist() == template.image_id.tolist()
        assert submitted.label.tolist() == prediction.prediction.tolist()
        assert set(prediction.label) == {-1}
        feedback.append({'name': name, 'reported_score': score, 'source': 'user-supplied Gemini conversation',
                         'independently_fetched_score': False, 'prediction_identity_matched': True,
                         'predicted_AI': int(submitted.label.sum()), 'submitted_file': source_folder + filename})
    pd.DataFrame(feedback).to_csv(OUTPUT / 'new5_feedback_identity.csv', index=False, encoding='utf-8-sig')
    tails = []
    for name in ('SN_F0_s17', 'GNE_F0_s17', 'TC_GNE_F0_s17'):
        predictions = []
        for block in range(35, 41):
            relative = 'research/normalization_v21_20261206/predictions/' + name + '/block%03d/test1000/native/c3a01fff8039.csv' % block
            path = ROOT / relative
            if not path.exists() and block == 35 and name.startswith('TC_'):
                relative = relative.replace('/TC_GNE_F0_s17/', '/GNE_F0_s17/')
            selected = frame(relative).set_index('image_id').loc[template.image_id]
            assert set(selected.label) == {-1}
            predictions.append(selected.prediction.to_numpy())
        changes = np.diff(np.stack(predictions), axis=0) != 0
        tails.append({'name': name, 'start': 35, 'end': 40, 'adjacent_flip_events': int(changes.sum()),
                      'distinct_images_ever_flipped': int(changes.any(axis=0).sum()),
                      'last_transition_flips': int(changes[-1].sum()), 'test_correctness_unknown': True})
    pd.DataFrame(tails).to_csv(OUTPUT / 'tail_stability_metrics.csv', index=False, encoding='utf-8-sig')
    function_namespace = {'math': math}
    legacy_rate = function_from_file('src/train.py', 'learning_rate', function_namespace)
    config_path = ROOT / 'runs/V16_F_S_s17/config.json'
    record_hash(config_path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    old_rate = lambda step: legacy_rate(config, step, 26250, 875) * (.25 if step >= 5250 else 1)
    full_rate = function_from_file('scripts/representation_v18/common.py', 'rate', {'math': math, 'previous': SimpleNamespace(rate_for=old_rate)})
    rates = [{'step': step, 'FS_original': old_rate(step), 'V18_complete_cosine': full_rate(step, {'schedule': 'complete'}),
              'V22_proposed_cosine': legacy_rate(config, step, 7000, 875)} for step in (0, 874, 5249, 5250, 6125, 6999)]
    pd.DataFrame(rates).to_csv(OUTPUT / 'learning_rate_comparison.csv', index=False, encoding='utf-8-sig')
    parameter_map = frame('research/representation_v18_20261204/synthesis/parameter_effect_map.csv')
    prior_lr = parameter_map[parameter_map.name.eq('B_LR_s17')].iloc[0].to_dict()
    header_summary, header_inventory = historical_headers()
    receipt = {'completed': True, 'new_training': False, 'new_model_inference': False, 'test_labels_used': False,
               'test_threshold_fit': False, 'new_proxy_panel_evaluation': False, 'original_assets_modified': False,
               'new_feedback': feedback, 'tail_stability': tails, 'learning_rates': rates,
               'previous_complete_cosine_result': prior_lr, 'historical_header_summary': header_summary,
               'header_inventory_sha256': header_inventory, 'source_hashes': HASHES,
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUTPUT / 'review_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'tail_stability': tails, 'learning_rates': rates, 'historical_header_summary': header_summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
