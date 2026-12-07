import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import time
import urllib.parse
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'research/competition_update_20261125'
REPOSITORY = 'emiliiia/ai_detection'
COMPETITION = 'https://www.kaggle.com/competitions/ai-generated-image-detection'


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def opener():
    try:
        with socket.create_connection(('127.0.0.1', 7897), timeout=2):
            proxy = 'http://127.0.0.1:7897'
    except OSError:
        proxy = None
    handler = urllib.request.ProxyHandler({'http': proxy, 'https': proxy} if proxy else {})
    return urllib.request.build_opener(handler), proxy


def fetch(url, destination):
    client, proxy = opener()
    request = urllib.request.Request(url, headers={'User-Agent': 'PJ3-dataset-version-audit/1.0'})
    with client.open(request, timeout=45) as response:
        payload = response.read(6000000)
        record = {'url': url, 'final_url': response.url, 'status': response.status,
                  'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                  'at': datetime.now(timezone.utc).isoformat(), 'proxy': proxy}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    with (STATE / 'requests.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
    return payload, record


def inspect():
    STATE.mkdir(parents=True, exist_ok=True)
    payload, record = fetch(f'https://huggingface.co/api/datasets/{REPOSITORY}', STATE / 'hf_repository.json')
    metadata = json.loads(payload)
    revision = metadata['sha']
    payload, tree_record = fetch(f'https://huggingface.co/api/datasets/{REPOSITORY}/tree/{revision}?recursive=true&expand=true', STATE / 'hf_tree.json')
    tree = json.loads(payload)
    files = [item for item in tree if item['type'] == 'file']
    save_json(STATE / 'source.json', {'competition': COMPETITION, 'repository': REPOSITORY,
                                    'revision': revision, 'repository_request': record,
                                    'tree_request': tree_record, 'files': files})
    reads = [(item['path'], f'https://huggingface.co/datasets/{REPOSITORY}/raw/{revision}/{urllib.parse.quote(item["path"])}')
             for item in files if item['path'].lower().endswith(('.md', '.txt', '.csv')) and item.get('size', 0) < 1000000]
    reads.append(('competition_overview.html', COMPETITION + '/overview'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        tasks = {executor.submit(fetch, url, STATE / 'source_text' / Path(name).name): name for name, url in reads}
        for task in concurrent.futures.as_completed(tasks):
            name = tasks[task]
            try:
                content, result = task.result()
                print(json.dumps({'name': name, **result, 'preview': content.decode('utf-8', errors='replace')[:3500]}, ensure_ascii=False), flush=True)
            except Exception as error:
                print(json.dumps({'name': name, 'error': str(error)}, ensure_ascii=False), flush=True)
    print(json.dumps({'revision': revision, 'files': files}, ensure_ascii=False), flush=True)


def download(filename):
    source = json.loads((STATE / 'source.json').read_text(encoding='utf-8'))
    matches = [item for item in source['files'] if item['path'] == filename]
    if len(matches) != 1 or not matches[0].get('lfs', {}).get('oid'):
        raise ValueError('Exactly one pinned LFS archive is required')
    entry = matches[0]
    expected = entry['lfs']['oid']
    destination = ROOT / 'data/versions/ai_detection_20261125' / Path(filename).name
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{source["revision"]}/{urllib.parse.quote(filename)}'
    partial = destination.with_suffix(destination.suffix + '.partial')
    if destination.exists():
        digest = hashlib.sha256()
        with destination.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if destination.stat().st_size != entry['size'] or digest.hexdigest() != expected:
            raise ValueError('Existing archive differs from pinned LFS object')
        print(json.dumps({'phase': 'already_downloaded_and_verified', 'path': str(destination)}, ensure_ascii=False), flush=True)
        return
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'User-Agent': 'PJ3-dataset-version-audit/1.0'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        request = urllib.request.Request(url, headers=headers)
        client, proxy = opener()
        try:
            with client.open(request, timeout=60) as response:
                if offset and response.status != 206:
                    raise ValueError('Server did not honor resumed download')
                digest = hashlib.sha256()
                if offset:
                    with partial.open('rb') as existing:
                        for chunk in iter(lambda: existing.read(8 * 1024 * 1024), b''):
                            digest.update(chunk)
                count, started, previous = offset, time.monotonic(), time.monotonic()
                with partial.open('ab' if offset else 'wb') as handle:
                    for chunk in iter(lambda: response.read(4 * 1024 * 1024), b''):
                        handle.write(chunk)
                        digest.update(chunk)
                        count += len(chunk)
                        if time.monotonic() - previous >= 30:
                            save_json(STATE / f'download_status_{Path(filename).stem}.json', {'phase': 'downloading', 'file': filename, 'bytes': count,
                                      'expected_bytes': entry['size'], 'mib_per_second': (count - offset) / (1024 ** 2) / (time.monotonic() - started)})
                            print(json.dumps({'downloaded_bytes': count, 'expected_bytes': entry['size']}, ensure_ascii=False), flush=True)
                            previous = time.monotonic()
                if count != entry['size'] or digest.hexdigest() != expected:
                    raise ValueError('Downloaded archive size or SHA256 differs from pinned LFS object')
                partial.replace(destination)
                save_json(STATE / f'download_receipt_{Path(filename).stem}.json', {'repository': REPOSITORY, 'revision': source['revision'],
                          'file': filename, 'bytes': count, 'sha256': expected, 'matches_lfs': True,
                          'path': str(destination), 'proxy': proxy, 'completed_at': datetime.now(timezone.utc).isoformat()})
                print(json.dumps({'phase': 'verified', 'bytes': count, 'sha256': expected, 'path': str(destination)}, ensure_ascii=False), flush=True)
                return
        except Exception as error:
            print(json.dumps({'attempt': attempt + 1, 'error': str(error)}, ensure_ascii=False), flush=True)
            if attempt == 3:
                raise
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['inspect', 'download'])
    parser.add_argument('--file')
    arguments = parser.parse_args()
    if arguments.command == 'inspect':
        inspect()
    else:
        if not arguments.file:
            parser.error('--file is required for download')
        download(arguments.file)


if __name__ == '__main__':
    main()
