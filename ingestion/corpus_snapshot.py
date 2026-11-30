"""Publish immutable corpus snapshots with deterministic content and evidence deltas."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .models import json_text
from .parser_runner import read_json, write_json
from .parsers.schema import fingerprint
from .repository import corpus_lock
from .storage import digest, local_path, write_jsonl

SCHEMA = "qresearch-corpus-v027.1"
NAMES = (
    "works.jsonl", "versions.jsonl", "sources.jsonl", "evidence.jsonl", "documents.jsonl",
    "equation_candidates.jsonl", "equations.jsonl", "theorem_conditions.jsonl", "claims.jsonl",
    "review_queue.jsonl", "rejected_records.jsonl", "paper_manifest.jsonl",
)
TRANSIENT = {"parser_run_path", "parser_run_root", "lookup_seconds"}


def stable(value):
    if isinstance(value, dict):
        return {key: stable(entry) for key,entry in value.items() if key not in TRANSIENT}
    if isinstance(value, list):
        return [stable(entry) for entry in value]
    return value


def changes(previous, current):
    old = {r["evidence_id"]: fingerprint(r) for r in previous}
    new = {r["evidence_id"]: fingerprint(r) for r in current}
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": sorted(k for k in old.keys() & new.keys() if old[k] != new[k]),
    }


def verify(path):
    path = Path(path)
    if path.is_symlink() or (path/"manifest.json").is_symlink():
        raise ValueError("Snapshot path must not be a symbolic link")
    body = read_json(local_path(path, "manifest.json"))
    info = {key: value for key,value in body.items() if key != "snapshot_id"}
    expected = set(NAMES) | {"change_manifest.json", "quality_report.json"}
    if (body.get("schema") != SCHEMA or set(body["files"]) != expected
        or fingerprint(info) != body.get("snapshot_id") or path.name != body["snapshot_id"]):
        raise ValueError("Invalid snapshot manifest or identity")
    for name,item in body["files"].items():
        if (path/name).is_symlink() or digest(local_path(path,name)) != (item["sha256"], item["bytes"]):
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    return body


def publish(root, name, datasets, quality, config, *, previous=None):
    root = Path(root)
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", name):
        raise ValueError("Snapshot name must be a safe lowercase name")
    if set(datasets) != set(NAMES):
        raise ValueError("Snapshot must contain all required datasets")
    canonical = {key: sorted(stable(value), key=json_text) for key,value in datasets.items()}
    base = local_path(root, name)
    previous_id = None
    old = []
    if previous is not None:
        from .scheduler import rows
        previous_id = verify(previous)["snapshot_id"]
        old = list(rows(Path(previous)/"evidence.jsonl"))
    delta = changes(old, canonical["evidence.jsonl"])
    with corpus_lock(base):
        with TemporaryDirectory(dir=base, prefix=".staged-") as tmp:
            stage = Path(tmp)/"payload"
            stage.mkdir()
            for key,value in canonical.items():
                write_jsonl(stage/key, value)
            write_json(stage/"change_manifest.json", {"previous_snapshot_id":previous_id, **delta})
            write_json(stage/"quality_report.json", stable(quality))
            files = {}
            for path in sorted(stage.iterdir()):
                checksum, length = digest(path)
                files[path.name] = {"sha256":checksum,"bytes":length}
            body = {"schema":SCHEMA, "snapshot_name":name, "config":stable(config), "files":files,
                    "counts":{key.removesuffix(".jsonl"):len(value) for key,value in canonical.items()},
                    "previous_snapshot_id":previous_id}
            identifier = fingerprint(body)
            destination = local_path(base,identifier)
            write_json(stage/"manifest.json", {**body,"snapshot_id":identifier})
            if destination.exists():
                existing = verify(destination)
            else:
                stage.rename(destination)
                existing = verify(destination)
    return destination, existing
