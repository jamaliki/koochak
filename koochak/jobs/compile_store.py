"""Carry compiled kernels from one job to the next.

Every job compiles in its own node-local folder. Before the workload starts, the runner unpacks what earlier jobs compiled into that
folder; after a success it publishes the new files as one archive. Ranks and jobs therefore never open or replace each other's cache files
on a shared mount, where some filesystems fail under that load, and a shared mount only ever sees whole archives.

PyTorch and Triton key their entries by content, options and version, so an entry is either valid or never looked up. The archives hold
pickles that PyTorch loads: keep a store private to the user who runs the jobs.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

STORE_ENV = "KOOCHAK_COMPILE_STORE"
FOLDERS = {
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "extensions",
}
MAX_ARCHIVES = 32  # more than this are merged into one
MAX_BYTES = 8 << 30  # a store this large takes no more archives until someone clears it
_GROUP = "__grp__"  # Triton's index of one compiled kernel, which names its files by absolute path


def _copy(source, target=None) -> str:
    """The SHA-256 of ``source``, copied to ``target`` on the way."""

    digest = hashlib.sha256()
    while chunk := source.read(1 << 20):
        digest.update(chunk)
        if target:
            target.write(chunk)
    return digest.hexdigest()


def _files(local: Path) -> set[str]:
    """Finished cache files under ``local``, without locks and half-written ones."""

    found = set()
    for folder, directories, names in os.walk(local):
        directories[:] = [n for n in directories if not n.startswith("tmp.pid_") and n not in {"locks", ".locks"}]
        for name in names:
            if name != "lock" and not name.endswith((".lock", ".tmp")):
                found.add(os.path.relpath(os.path.join(folder, name), local))
    return found


def _map_group(content: bytes, change) -> bytes:
    document = json.loads(content)
    document["child_paths"] = {name: change(value) for name, value in document["child_paths"].items()}
    return json.dumps(document).encode()


def _unpack(archive: Path, local: Path) -> None:
    """Unpack one archive after checking the digest in its name. A failure, such as a full disk, leaves none of its files."""

    with tempfile.TemporaryFile(dir=local) as copy:
        with archive.open("rb") as source:
            digest = _copy(source, copy)
        if digest != archive.stem:
            raise ValueError("the archive's content differs from its name")
        copy.seek(0)
        with tarfile.open(fileobj=copy) as bundle:
            names = bundle.getnames()
            try:
                bundle.extractall(local, filter="data")
                for path in (local / name for name in names if os.path.basename(name).startswith(_GROUP)):
                    here = path.parent.joinpath
                    path.write_bytes(
                        _map_group(path.read_bytes(), lambda value, here=here: str(here(os.path.basename(value))))
                    )
            except BaseException:
                for name in names:
                    (local / name).unlink(missing_ok=True)
                raise


def restore(store: Path, local: Path) -> dict:
    """Unpack every readable archive in ``store``. A damaged or vanished one only costs its compile time."""

    started, used, skipped, size = time.monotonic(), [], [], 0
    for archive in sorted(store.glob("*.tar")):
        try:
            size += archive.stat().st_size
            _unpack(archive, local)
            used.append(archive.name)
        except (OSError, ValueError, KeyError, tarfile.TarError) as error:
            skipped.append(f"{archive.name}: {type(error).__name__}: {error}")
    return {
        "archives": used,
        "skipped": skipped,
        "bytes": size,
        "files": len(_files(local)),
        "seconds": round(time.monotonic() - started, 3),
    }


def _pack(local: Path, names: list[str], target) -> None:
    with tarfile.open(fileobj=target, mode="w") as bundle:
        for name in names:
            path = local / name
            if path.name.startswith(_GROUP):
                content = _map_group(path.read_bytes(), os.path.basename)
                member = bundle.gettarinfo(path, name)
                member.size = len(content)
                bundle.addfile(member, io.BytesIO(content))
            else:
                bundle.add(path, name, recursive=False)


def publish(store: Path, local: Path, before: set[str], restored: dict) -> dict:
    """Add the files compiled since ``before`` to ``store`` as one archive named by its digest."""

    started, present = time.monotonic(), _files(local)
    new = sorted(present - before)
    full = restored["bytes"] >= MAX_BYTES
    report = {"new_files": len(new), "bytes": 0, "merged": 0, "full": full}
    if not new or full:
        return report
    merge = len(restored["archives"]) >= MAX_ARCHIVES
    with tempfile.TemporaryFile(dir=local) as packed:
        _pack(local, sorted(present) if merge else new, packed)
        report["bytes"] = packed.tell()
        packed.seek(0)
        digest = _copy(packed)
        packed.seek(0)
        partial = store / f".{digest}.{os.getpid()}.partial"
        try:
            with partial.open("wb") as target:
                shutil.copyfileobj(packed, target, 1 << 20)
            os.replace(partial, store / f"{digest}.tar")
        finally:
            partial.unlink(missing_ok=True)
    if merge:
        for name in restored["archives"]:
            if name != f"{digest}.tar":
                (store / name).unlink(missing_ok=True)
        report["merged"] = len(restored["archives"])
    return {**report, "seconds": round(time.monotonic() - started, 3)}


class CompileStore:
    """One job's private compile folder, filled from a store and published back to it."""

    def __init__(self, store: str) -> None:
        self.store = Path(store)
        if not self.store.is_absolute():
            raise ValueError(f"{STORE_ENV} must be an absolute path")
        self.local = Path(tempfile.mkdtemp(prefix="koochak-compile-"))
        self.variables = {name: str(self.local / folder) for name, folder in FOLDERS.items()}
        for folder in self.variables.values():
            os.mkdir(folder)
        self.report: dict = {}
        self._before: set[str] = set()

    def restore(self) -> None:
        try:
            self.store.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as error:
            self.report["error"] = f"{type(error).__name__}: {error}"
        self.report["restored"] = restore(self.store, self.local)
        self._before = _files(self.local)

    def publish(self) -> None:
        """Keep a finished job's result even when its kernels cannot be saved."""

        try:
            self.report["published"] = publish(self.store, self.local, self._before, self.report["restored"])
        except (OSError, ValueError, KeyError, tarfile.TarError) as error:
            self.report["published"] = {"error": f"{type(error).__name__}: {error}"}

    def close(self) -> None:
        shutil.rmtree(self.local, ignore_errors=True)


__all__ = ["FOLDERS", "STORE_ENV", "CompileStore", "publish", "restore"]
