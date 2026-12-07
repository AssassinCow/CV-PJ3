from collections import Counter, defaultdict
import json
from pathlib import Path

from audit_competition_update import DATA, ROOT, STATE, read_csv, require, save_json, sha256_file


def main():
    active = json.loads((ROOT / 'research/current_competition.json').read_text(encoding='utf-8'))
    require(active['competition'] == 'https://www.kaggle.com/competitions/ai-generated-image-detection', 'Wrong active competition')
    require(active['data_root'] == str(DATA.relative_to(ROOT)), 'Wrong active data root')
    config_path = ROOT / active['config']
    config = json.loads(config_path.read_text(encoding='utf-8'))
    require(not config['forced_jpeg'] and not config['scale_restore'] and not config['consistency_loss'], 'Retired processing remains active')
    require(config['jpeg_probability'] == 0 and config['pairing'] == 'none' and config['seed'] == 17, 'Unexpected baseline recipe')
    for relative, digest in config['source_and_dataset_hashes'].items():
        require(sha256_file(ROOT / relative) == digest, f'Frozen active dependency changed: {relative}')
    rows = read_csv(ROOT / active['manifest'])
    groups = defaultdict(set)
    for row in rows:
        path = (DATA / row['image_path']).resolve()
        require(path.is_relative_to((DATA / 'dataset/train').resolve()) and path.is_file(), 'Non-training path in split')
        groups[row['group_id']].add(row['split'])
    require(all(len(roles) == 1 for roles in groups.values()), 'Group crosses splits')
    counts = Counter((row['split'], row['label']) for row in rows)
    require(counts == {('train', '0'): 2800, ('train', '1'): 2800, ('dev', '0'): 600,
                       ('dev', '1'): 600, ('audit', '0'): 600, ('audit', '1'): 600}, 'Incorrect split counts')
    old = json.loads((ROOT / 'runs/B01_npr_base_s17/environment.json').read_text(encoding='utf-8'))
    require(all(sha256_file(ROOT / relative) == digest for relative, digest in old['source_hashes'].items()), 'Frozen legacy source changed')
    require(sha256_file(ROOT / 'splits/manifest.csv') == old['split_sha256'], 'Legacy split changed')
    require(sha256_file(ROOT / 'data/train_labels.csv') == 'aae0d61fefc0ba55bc1264d1d3dc4ab7d4148aa849e370715059f6839a55e012', 'Legacy labels changed')
    train = json.loads((STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
    test = json.loads((STATE / 'test_metadata.json').read_text(encoding='utf-8'))['records']
    require({(row['actual_format'], row['mode'], row['width'], row['height']) for row in train + test} == {('PNG', 'RGB', 512, 512)}, 'Current image contract differs')
    require(not ({row['pixel_sha256'] for row in train} & {row['pixel_sha256'] for row in test}), 'Train/test pixel overlap')
    template = read_csv(DATA / 'sample_submission.csv')
    require([row['image_id'] for row in template] == [row['image_id'] for row in test], 'Template and test ordering differ')
    report = {'passed': True, 'active_competition': active['competition'], 'versioned_training_images': len(train),
              'versioned_test_images': len(test), 'legacy_source_and_data_preserved': True,
              'frozen_active_dependencies_match': True, 'train_test_isolation_passed': True,
              'all_current_images_are_native_RGB512_PNG': True, 'forced_JPEG_disabled': True,
              'new_template_order_passed': True, 'source_config_sha256': sha256_file(config_path)}
    verification_path = STATE / 'delivery/verification.json'
    if verification_path.exists():
        verification = json.loads(verification_path.read_text(encoding='utf-8'))
        submission = ROOT / verification['submission']
        predictions = read_csv(STATE / 'delivery/test_predictions.csv')
        exported = read_csv(submission)
        require(sha256_file(submission) == verification['submission_sha256'], 'Submission SHA256 differs')
        require([row['image_id'] for row in exported] == [row['image_id'] for row in template], 'Wrong submission IDs/order')
        require(len(exported) == 1000 and all(int(row['label']) == int(float(prediction['logit']) >= 0) for row, prediction in zip(exported, predictions)), 'Wrong threshold or row count')
        report.update(submission_passed=True, submission=str(submission.relative_to(ROOT)),
                      development_accuracy=verification['development_metrics']['accuracy'],
                      competition_accuracy=verification['competition_accuracy'])
    save_json(STATE / 'independent_migration_review.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
