"""Atomic local write helpers and verified artifact paths."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import json_text


@contextmanager
def atomic_output(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": "\n"}
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                            delete=False, **kwargs) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_jsonl(path, rows):
    with atomic_output(path) as stream:
        for row in rows:
            stream.write(json_text(row) + "\n")


def digest(path):
    checksum = sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            size += len(chunk)
            checksum.update(chunk)
    return checksum.hexdigest(), size


def local_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact path escapes the corpus directory")
    return path


def verified_path(root, artifact):
    if artifact is None or artifact.status not in {"success", "partial"} or not artifact.path:
        return None
    try:
        path = local_path(root, artifact.path)
        if (path.is_file() and path.stat().st_size == artifact.size
                and (artifact.sha256, artifact.size) == digest(path)):
            return path
    except (OSError, ValueError):
        pass
    return None
