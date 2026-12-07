import os
from pathlib import Path
import time
import uuid


def temporary_path(path):
    path = Path(path)
    return path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')


def replace_file(source, destination, timeout=5.):
    deadline = time.monotonic() + timeout
    delay = .01
    while True:
        try:
            os.replace(source, destination)
            return
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (5, 32, 33)
            remaining = deadline - time.monotonic()
            if not transient or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .25)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_path(path)
    temporary.write_text(text, encoding='utf-8')
    replace_file(temporary, path)


def read_text(path, timeout=5.):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return Path(path).read_text(encoding='utf-8')
        except OSError as error:
            transient = isinstance(error, PermissionError) or getattr(error, 'winerror', None) in (5, 32, 33)
            remaining = deadline - time.monotonic()
            if not transient or remaining <= 0:
                raise
            time.sleep(min(.05, remaining))
