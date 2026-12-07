import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

import numpy as np
from PIL import Image
from scipy.fft import dctn

from sync_competition_update import ROOT, STATE, save_json


DATA = ROOT / 'data/versions/ai_detection_20261125'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def copy_manifests():
    source = json.loads((STATE / 'source.json').read_text(encoding='utf-8'))
    for name in ('train_labels.csv', 'sample_submission.csv'):
        entry = next(item for item in source['files'] if item['path'] == name)
        payload = (STATE / 'source_text' / name).read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(payload)).encode() + b'\0' + payload).hexdigest()
        require(blob == entry['oid'], f'Pinned CSV blob differs: {name}')
        destination = DATA / name
        require(not destination.exists() or destination.read_bytes() == payload, 'Existing versioned CSV differs')
        destination.write_bytes(payload)


def extract(filename):
    require(filename in ('train.zip', 'test.zip'), 'Unknown archive')
    archive = DATA / filename
    role = Path(filename).stem
    source = json.loads((STATE / 'source.json').read_text(encoding='utf-8'))
    entry = next(item for item in source['files'] if item['path'] == filename)
    require(archive.stat().st_size == entry['size'] and sha256_file(archive) == entry['lfs']['oid'], 'Archive identity differs')
    receipt = STATE / f'extraction_{role}.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf-8'))
        require(saved['archive_sha256'] == entry['lfs']['oid'], 'Extraction identity differs')
        require(all((DATA / member).is_file() for member in saved['members']), 'Extracted member missing')
        print(json.dumps({'role': role, 'phase': 'already_extracted', 'files': len(saved['members'])}), flush=True)
        return
    members = []
    total = 0
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            if role == 'train' and member.filename == 'train_labels.csv':
                require(handle.read(member) == (STATE / 'source_text/train_labels.csv').read_bytes(),
                        'Embedded training labels differ from pinned CSV')
                continue
            relative = PurePosixPath(member.filename)
            destination = (DATA / relative).resolve()
            require(not relative.is_absolute() and '..' not in relative.parts and '\\' not in member.filename,
                    'Unsafe ZIP path')
            require(destination.is_relative_to((DATA / 'dataset' / role).resolve()), 'ZIP member escaped declared role')
            require(not stat.S_ISLNK(member.external_attr >> 16), 'ZIP symlink rejected')
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            require(destination.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp'}, 'Unexpected archive member')
            require(member.filename not in members, 'Duplicate ZIP member')
            total += member.file_size
            require(total < 40 * 1024 ** 3 and member.file_size < 100 * 1024 ** 2, 'Unexpected ZIP expansion')
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix('.extracting')
            with handle.open(member) as incoming, temporary.open('wb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
            require(temporary.stat().st_size == member.file_size, 'Extracted size differs')
            temporary.replace(destination)
            members.append(member.filename)
    save_json(receipt, {'archive_sha256': entry['lfs']['oid'], 'members': members, 'uncompressed_bytes': total,
                        'zip_crc_verified_during_read': True, 'at': datetime.now(timezone.utc).isoformat()})
    copy_manifests()
    print(json.dumps({'role': role, 'phase': 'extracted', 'files': len(members), 'uncompressed_bytes': total}), flush=True)


def inspect_image(item):
    role, row, base = item
    path = (base / row['image_path']).resolve()
    require(path.is_relative_to((base / 'dataset' / role).resolve()), 'Image escaped declared role')
    with Image.open(path) as source:
        size, original_mode, encoding = source.size, source.mode, source.format
        image = source.convert('RGB')
        pixels = np.asarray(image)
        digest = hashlib.sha256()
        digest.update(f'RGB:{size[0]}x{size[1]}:'.encode())
        digest.update(pixels.tobytes())
        thumbnail = np.asarray(image.resize((64, 64), Image.Resampling.LANCZOS))
        gray = np.asarray(image.resize((9, 8), Image.Resampling.BILINEAR).convert('L'))
        dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
        gray = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS).convert('L'), dtype=np.float64)
        spectral = dctn(gray, norm='ortho')[:8, :8]
        bits = spectral > np.median(spectral.ravel()[1:])
        bits[0, 0] = False
        phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        tables = getattr(source, 'quantization', None)
        table_hash = hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest() if tables else ''
        exif = bool(source.getexif())
    record = {'image_id': row['image_id'], 'label': int(row.get('label', -1)), 'image_path': row['image_path'],
              'width': size[0], 'height': size[1], 'mode': original_mode, 'actual_format': encoding,
              'file_sha256': sha256_file(path), 'pixel_sha256': digest.hexdigest(), 'phash': f'{phash:016x}',
              'dhash': f'{dhash:016x}', 'jpeg_table_sha256': table_hash, 'has_exif': exif}
    return record, thumbnail


def summary(rows):
    return {'count': len(rows), 'actual_formats': dict(Counter(row['actual_format'] for row in rows)),
            'modes': dict(Counter(row['mode'] for row in rows)),
            'square': sum(row['width'] == row['height'] for row in rows),
            'short_side_below128': sum(min(row['width'], row['height']) < 128 for row in rows),
            'size_types': len({(row['width'], row['height']) for row in rows}),
            'common_sizes': [{'size': list(size), 'count': count} for size, count in Counter((row['width'], row['height']) for row in rows).most_common(10)],
            'jpeg_quantization_groups': dict(Counter(row['jpeg_table_sha256'] for row in rows if row['jpeg_table_sha256'])),
            'has_exif': sum(row['has_exif'] for row in rows)}


def grouped_training(records, thumbnails):
    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def merge(first, second):
        require(records[first]['label'] == records[second]['label'], 'Duplicate training content has conflicting labels')
        parents[find(second)] = find(first)

    exact = {}
    bands = defaultdict(list)
    near_pairs = []
    for index, row in enumerate(records):
        if row['pixel_sha256'] in exact:
            merge(index, exact[row['pixel_sha256']])
        exact[row['pixel_sha256']] = index
        phash, dhash = int(row['phash'], 16), int(row['dhash'], 16)
        candidates = set()
        for shift in range(0, 64, 8):
            candidates.update(bands[(shift, (phash >> shift) & 255)])
        for other in candidates:
            if (phash ^ int(records[other]['phash'], 16)).bit_count() > 4:
                continue
            if (dhash ^ int(records[other]['dhash'], 16)).bit_count() > 6:
                continue
            error = float(np.abs(thumbnails[index].astype(np.float32) - thumbnails[other]).mean()) / 255
            if error <= 0.01:
                merge(index, other)
                near_pairs.append({'first_id': row['image_id'], 'second_id': records[other]['image_id'], 'thumbnail_mae': error})
        for shift in range(0, 64, 8):
            bands[(shift, (phash >> shift) & 255)].append(index)
    groups = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)
    for indices in groups.values():
        identity = min(records[index]['pixel_sha256'] for index in indices)[:20]
        for index in indices:
            records[index]['group_id'] = 'new_' + identity
    return groups, near_pairs


def audit(workers):
    copy_manifests()
    labels = read_csv(DATA / 'train_labels.csv')
    template = read_csv(DATA / 'sample_submission.csv')
    require(len(labels) == 8000 and Counter(row['label'] for row in labels) == {'0': 4000, '1': 4000}, 'Unexpected labeled manifest')
    require(len(template) == 1000 and list(template[0]) == ['image_id', 'label'], 'Unexpected submission template')
    require(len({row['image_id'] for row in labels}) == len(labels), 'Duplicate training IDs')
    require(len({row['image_id'] for row in template}) == len(template), 'Duplicate test IDs')
    require(not ({row['image_id'] for row in labels} & {row['image_id'] for row in template}), 'Train/test IDs overlap')
    tests = [{'image_id': row['image_id'], 'image_path': f'dataset/test/{row["image_id"]}'} for row in template]
    require({path.name for path in (DATA / 'dataset/train').iterdir() if path.is_file()} == {row['image_id'] for row in labels}, 'Training archive and manifest differ')
    require({path.name for path in (DATA / 'dataset/test').iterdir() if path.is_file()} == {row['image_id'] for row in tests}, 'Test archive and template differ')
    with ThreadPoolExecutor(max_workers=workers) as executor:
        new_values = list(executor.map(inspect_image, [('train', row, DATA) for row in labels] + [('test', row, DATA) for row in tests]))
    train = [value[0] for value in new_values[:len(labels)]]
    test = [value[0] for value in new_values[len(labels):]]
    train_pixels = {row['pixel_sha256'] for row in train}
    test_pixels = {row['pixel_sha256'] for row in test}
    require(not train_pixels & test_pixels, 'New train/test exact pixel overlap; stop before training')
    groups, near_pairs = grouped_training(train, [value[1] for value in new_values[:len(labels)]])
    save_json(STATE / 'train_metadata.json', {'records': train})
    save_json(STATE / 'test_metadata.json', {'records': test, 'labels_available': False})
    write_csv(STATE / 'test_manifest.csv', test)
    old_labels = read_csv(ROOT / 'data/train_labels.csv')
    old_test = [{'image_id': row['image_id'], 'image_path': f'dataset/test/{row["image_id"]}'} for row in read_csv(ROOT / 'data/sample_submission.csv')]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        old_values = list(executor.map(inspect_image, [('train', row, ROOT / 'data') for row in old_labels] + [('test', row, ROOT / 'data') for row in old_test]))
    old_train = [value[0] for value in old_values[:len(old_labels)]]
    old_testing = [value[0] for value in old_values[len(old_labels):]]
    overlaps = {}
    for new_name, new_rows in [('new_train', train), ('new_test', test)]:
        for old_name, old_rows in [('old_train', old_train), ('old_test', old_testing)]:
            overlaps[new_name + '_vs_' + old_name] = {key: len({row[key] for row in new_rows} & {row[key] for row in old_rows}) for key in ('file_sha256', 'pixel_sha256')}
    source = json.loads((STATE / 'source.json').read_text(encoding='utf-8'))
    report = {'revision': source['revision'], 'new_train': {str(label): summary([row for row in train if row['label'] == label]) for label in (0, 1)},
              'new_test': summary(test), 'old_train': {str(label): summary([row for row in old_train if row['label'] == label]) for label in (0, 1)},
              'old_test': summary(old_testing), 'old_new_overlap': overlaps,
              'new_train_test_exact_overlap': 0, 'training_groups': len(groups),
              'training_duplicate_groups': sum(len(indices) > 1 for indices in groups.values()),
              'near_duplicate_pairs': near_pairs, 'new_train_manifest_sha256': sha256_file(DATA / 'train_labels.csv'),
              'new_template_sha256': sha256_file(DATA / 'sample_submission.csv'),
              'old_training_weights_are_not_new_training_initialization': True,
              'test_metadata_is_read_only_and_not_for_training_selection': True}
    save_json(STATE / 'dataset_audit.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['extract', 'audit'])
    parser.add_argument('--file', choices=['train.zip', 'test.zip'])
    parser.add_argument('--workers', type=int, default=8)
    arguments = parser.parse_args()
    if arguments.command == 'extract':
        require(arguments.file is not None, '--file required')
        extract(arguments.file)
    else:
        audit(arguments.workers)


if __name__ == '__main__':
    main()
