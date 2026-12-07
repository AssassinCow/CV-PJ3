from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from PIL import Image
from PIL import ImageOps
from scipy.fft import dctn

from audit_competition_update import DATA, ROOT, STATE, read_csv, require, save_json, write_csv


def candidate_indices(row, records, bands):
    phash, dhash = int(row['phash'], 16), int(row['dhash'], 16)
    pool = set()
    for shift in range(0, 64, 8):
        pool.update(bands[(shift, (phash >> shift) & 255)])
    return [index for index in pool if (phash ^ int(records[index]['phash'], 16)).bit_count() <= 6
            and (dhash ^ int(records[index]['dhash'], 16)).bit_count() <= 8]


def make_bands(records):
    result = defaultdict(list)
    for index, row in enumerate(records):
        phash = int(row['phash'], 16)
        for shift in range(0, 64, 8):
            result[(shift, (phash >> shift) & 255)].append(index)
    return result


def thumbnail(row):
    with Image.open(DATA / row['image_path']) as image:
        return np.asarray(image.convert('RGB').resize((64, 64), Image.Resampling.LANCZOS))


def centered_old(row):
    with Image.open(ROOT / 'data' / row['image_path']) as source:
        image = ImageOps.fit(source.convert('RGB'), (64, 64), method=Image.Resampling.LANCZOS)
        array = np.asarray(image)
        gray = np.asarray(image.resize((9, 8), Image.Resampling.BILINEAR).convert('L'))
        dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
        gray = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS).convert('L'), dtype=np.float64)
        spectral = dctn(gray, norm='ortho')[:8, :8]
        bits = spectral > np.median(spectral.ravel()[1:])
        bits[0, 0] = False
        phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    return {**row, 'phash': f'{phash:016x}', 'dhash': f'{dhash:016x}'}, array


def main():
    old = json.loads((ROOT / 'analysis/data_audit/training_image_metadata.json').read_text(encoding='utf-8'))['records']
    old_thumbs = np.load(ROOT / 'analysis/data_audit/training_thumbnails.npz')['thumbnails']
    current = json.loads((STATE / 'train_metadata.json').read_text(encoding='utf-8'))['records']
    testing = json.loads((STATE / 'test_metadata.json').read_text(encoding='utf-8'))['records']
    with ThreadPoolExecutor(max_workers=8) as executor:
        new_thumbs = np.stack(list(executor.map(thumbnail, current)))
        test_thumbs = np.stack(list(executor.map(thumbnail, testing)))
    np.savez_compressed(STATE / 'training_thumbnails.npz', thumbnails=new_thumbs)
    old_bands, new_bands = make_bands(old), make_bands(current)
    old_split = {row['image_id']: row for row in read_csv(ROOT / 'splits/manifest.csv')}
    mapping = []
    for index, row in enumerate(current):
        matches = []
        for candidate in candidate_indices(row, old, old_bands):
            error = float(np.abs(new_thumbs[index].astype(np.float32) - old_thumbs[candidate]).mean()) / 255
            if error <= 0.02:
                matches.append((error, candidate))
        matches.sort()
        if len(matches) == 1:
            error, candidate = matches[0]
            reference = old[candidate]
            require(row['label'] == reference['label'], 'New/old training content matches but labels conflict')
            split = old_split[reference['image_id']]
            mapping.append({'image_id': row['image_id'], 'old_image_id': reference['image_id'], 'label': row['label'],
                            'old_split': split['split'], 'old_group_id': split['group_id'],
                            'thumbnail_mae': error, 'match_geometry': 'full-frame thumbnail',
                            'exact_pixels': row['pixel_sha256'] == reference.get('pixel_sha256', '')})
        else:
            mapping.append({'image_id': row['image_id'], 'old_image_id': '', 'label': row['label'],
                            'old_split': '', 'old_group_id': '', 'thumbnail_mae': -1,
                            'match_geometry': '', 'exact_pixels': False})
    with ThreadPoolExecutor(max_workers=8) as executor:
        centered = list(executor.map(centered_old, [row for row in old if row['label'] == 0]))
    centered_records = [value[0] for value in centered]
    centered_thumbs = np.stack([value[1] for value in centered])
    centered_bands = make_bands(centered_records)
    for index, row in enumerate(current):
        if mapping[index]['old_image_id'] or row['label'] != 0:
            continue
        matches = []
        for candidate in candidate_indices(row, centered_records, centered_bands):
            error = float(np.abs(new_thumbs[index].astype(np.float32) - centered_thumbs[candidate]).mean()) / 255
            if error <= 0.02:
                matches.append((error, candidate))
        if len(matches) == 1:
            error, candidate = matches[0]
            reference = centered_records[candidate]
            split = old_split[reference['image_id']]
            mapping[index].update(old_image_id=reference['image_id'], old_split=split['split'],
                                  old_group_id=split['group_id'], thumbnail_mae=error,
                                  match_geometry='center-square thumbnail')
    overlap_counts = {}
    for name, references, bands, thumbnails in [('new_train', current, new_bands, new_thumbs), ('old_train', old, old_bands, old_thumbs),
                                               ('old_train_center', centered_records, centered_bands, centered_thumbs)]:
        matched = set()
        for index, row in enumerate(testing):
            for candidate in candidate_indices(row, references, bands):
                error = float(np.abs(test_thumbs[index].astype(np.float32) - thumbnails[candidate]).mean()) / 255
                if error <= 0.01:
                    matched.add(index)
        overlap_counts['new_test_vs_' + name] = len(matched)
    require(overlap_counts['new_test_vs_new_train'] == 0, 'Near-duplicate new train/test overlap; stop before training')
    write_csv(STATE / 'training_content_identity.csv', mapping)
    matched = [row for row in mapping if row['old_image_id']]
    report = {'matched_training_images': len(matched), 'unmatched_training_images': len(mapping) - len(matched),
              'unique_old_training_matches': len({row['old_image_id'] for row in matched}),
              'matching_rule': 'pHash Hamming <=6, dHash Hamming <=8, 64x64 RGB thumbnail MAE <=0.02, unique candidate; full-frame then center-square thumbnails; labels checked only for training-to-training matches',
              'thumbnail_matching_does_not_establish_full_pixel_identity': True,
              'test_overlap_rule': 'same hash candidates, thumbnail MAE <=0.01; no test labels accessed or inferred',
              'test_near_overlap_counts': overlap_counts,
              'complete_one_to_one_training_match': len(matched) == len(current) and len({row['old_image_id'] for row in matched}) == len(old)}
    save_json(STATE / 'content_identity.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
