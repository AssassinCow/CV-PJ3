from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np

from audit_competition_update import DATA, ROOT, STATE, inspect_image, read_csv, save_json, write_csv
from check_update_content_identity import candidate_indices, centered_old, make_bands


def main():
    old_rows = [{'image_id': row['image_id'], 'image_path': f'dataset/test/{row["image_id"]}'}
                for row in read_csv(ROOT / 'data/sample_submission.csv')]
    current = json.loads((STATE / 'test_metadata.json').read_text(encoding='utf-8'))['records']
    with ThreadPoolExecutor(max_workers=4) as executor:
        old = list(executor.map(inspect_image, [('test', row, ROOT / 'data') for row in old_rows]))
        centered = list(executor.map(centered_old, [value[0] for value in old]))
        current_thumbs = list(executor.map(lambda row: inspect_image(('test', row, DATA))[1], current))
    alternatives = [('full-frame thumbnail', [value[0] for value in old], [value[1] for value in old]),
                    ('center-square thumbnail', [value[0] for value in centered], [value[1] for value in centered])]
    alternatives = [(name, records, thumbnails, make_bands(records)) for name, records, thumbnails in alternatives]
    matches = []
    codecs = Counter()
    for index, row in enumerate(current):
        candidates = {}
        for geometry, references, thumbnails, bands in alternatives:
            for candidate in candidate_indices(row, references, bands):
                error = float(np.abs(current_thumbs[index].astype(np.float32) - thumbnails[candidate]).mean()) / 255
                if error > 0.02:
                    continue
                identity = references[candidate]['image_id']
                if identity not in candidates or error < candidates[identity]['thumbnail_mae']:
                    candidates[identity] = {'new_image_id': row['image_id'], 'old_image_id': identity,
                                            'match_geometry': geometry, 'thumbnail_mae': error,
                                            'old_actual_format': references[candidate]['actual_format']}
        if len(candidates) == 1:
            result = next(iter(candidates.values()))
            matches.append(result)
            codecs[result['old_actual_format']] += 1
    if matches:
        write_csv(STATE / 'test_content_lineage.csv', matches)
    result = {'new_test_images': len(current), 'uniquely_matched_to_old_test': len(matches),
              'unique_old_test_matches': len({row['old_image_id'] for row in matches}),
              'historical_codecs_of_matched_images': dict(codecs),
              'matching_rule': 'Unlabeled image content only; pHash <=6, dHash <=8, 64x64 thumbnail MAE <=0.02; full-frame or center-square',
              'full_pixel_equivalence_claimed': False, 'test_labels_accessed_or_inferred': False,
              'used_for_training_or_model_selection': False,
              'current_model_configuration_remains_raw_without_JPEG': True}
    save_json(STATE / 'test_lineage.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
