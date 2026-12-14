# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Stage one published, numbered checkpoint on a shared POSIX filesystem."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from koochak.storage.immutable import read_stable_regular_file, write_immutable_file


def ready(source: Path) -> dict:
    """Read one exact manifest without loading weights, importing torch, or waiting."""
    if not source.is_absolute() or not re.fullmatch(r"step[0-9]{9}\.pt", source.name):
        raise ValueError("Expected an absolute, numbered checkpoint path")
    sidecar = Path(f"{source}.ready.json")
    return validate_publication(source, json.loads(read_stable_regular_file(sidecar)))


def validate_publication(source: Path, record: dict) -> dict:
    if not source.is_absolute() or not re.fullmatch(r"step[0-9]{9}\.pt", source.name):
        raise ValueError("Expected an absolute, numbered checkpoint path")
    sidecar = Path(f"{source}.ready.json")
    expected = {"v": 1, "artifact_id": f"checkpoint/{source.name}", "path": str(source),
                "manifest_path": str(sidecar)}
    if (not isinstance(record, dict) or set(record) != expected.keys() | {"size_bytes", "sha256"}
            or any(record.get(k) != v for k, v in expected.items())
            or type(record.get("v")) is not int or type(record.get("size_bytes")) is not int
            or record["size_bytes"] <= 0 or not isinstance(record.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", record["sha256"])):
        raise ValueError(f"Invalid checkpoint publication: {sidecar}")
    return record


def _check(file: Path, record: dict, output=None, *, staged=False) -> None:
    digest = hashlib.sha256()
    count = 0
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(file, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or (staged and before.st_mode & 0o222):
            raise ValueError(f"Expected a regular checkpoint and a read-only staged copy: {file}")
        while block := stream.read(8 << 20):
            digest.update(block)
            count += len(block)
            if output is not None:
                output.write(block)
        after = file.lstat()
        if (not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns
                or before.st_size != after.st_size or before.st_mode != after.st_mode):
            raise ValueError(f"Checkpoint changed during verification: {file}")
    if digest.hexdigest() != record["sha256"] or count != record["size_bytes"]:
        raise ValueError(f"Checkpoint bytes differ from publication: {file}")


def stage_checkpoint(source: Path, target: Path, sha256: str) -> dict:
    """Publish a checked copy. A retry can finish an interrupted commit."""
    record = ready(source)
    if (source == target or not target.is_absolute() or source.name != target.name
            or sha256 != record["sha256"]):
        raise ValueError("Requested checkpoint differs from its publication")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent) as copy:
            _check(source, record, copy)
            copy.flush()
            os.fchmod(copy.fileno(), 0o444)
            os.fsync(copy.fileno())
            try:
                os.link(copy.name, target)
            except FileExistsError:
                pass
    _check(target, record, staged=True)
    if ready(source) != record:
        raise ValueError("Source publication changed during staging")
    sidecar = Path(f"{target}.ready.json")
    receipt = dict(record, path=str(target), manifest_path=str(sidecar))
    write_immutable_file(sidecar, (json.dumps(receipt, sort_keys=True) + "\n").encode())
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("sha256", nargs="?", help="Expected SHA, or read the exact publication on a scheduler artifact edge")
    args = parser.parse_args()
    digest = args.sha256 if args.sha256 is not None else ready(args.source)["sha256"]
    print(json.dumps(stage_checkpoint(args.source, args.target, digest)), flush=True)
