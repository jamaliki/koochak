"""Checkpoints published through a ``Store``: write-once mounts, URIs, background saves."""

from __future__ import annotations

import errno
import hashlib
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Mapping

import pytest
import torch

from koochak.loop import training_loop
from koochak.storage import checkpoint
from koochak.storage import store as store_lib
from koochak.storage.store import LocalStore


@pytest.fixture(autouse=True)
def no_stores_file(monkeypatch, tmp_path):
    monkeypatch.delenv("KOOCHAK_STORES", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


class RecordingStore:
    """Delegate to a LocalStore and record every mutation in order."""

    def __init__(self, inner: LocalStore) -> None:
        self.inner = inner
        self.ops: list[tuple[str, str]] = []

    def get(self, key, offset=0, length=None):
        return self.inner.get(key, offset, length)

    def open(self, key):
        return self.inner.open(key)

    def put(self, key, data):
        self.ops.append(("put", key))
        return self.inner.put(key, data)

    def stat(self, key):
        return self.inner.stat(key)

    def list(self, prefix=""):
        return self.inner.list(prefix)

    def delete(self, key):
        self.ops.append(("delete", key))
        self.inner.delete(key)

    def local_path(self, key):
        return self.inner.local_path(key)


def _payload(step: int, *, next_step: int | None = None) -> bytes:
    return checkpoint.serialize(
        {"step": step, "next_step": step + 1 if next_step is None else next_step, "model": {}}
    )


def _train_cfg(out_dir: Path, **overrides: Any) -> dict[str, Any]:
    return {
        "ddp": False,
        "device": "cpu",
        "max_steps": 3,
        "ckpt_every": 1,
        "log_every": 100,
        "keep_last_k": 10,
        "out_dir": str(out_dir),
        **overrides,
    }


def _step_fn(module: torch.nn.Module, batch: Mapping[str, torch.Tensor], _ctx: Mapping[str, Any]):
    return {"loss": torch.nn.functional.mse_loss(module(batch["x"]), batch["y"])}


def _dataset(count: int = 8) -> list[dict[str, torch.Tensor]]:
    return [{"x": torch.ones(1, 1), "y": torch.zeros(1, 1)} for _ in range(count)]


def _train(cfg: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return training_loop(
        model=model, dataset=_dataset(), step_fn=_step_fn, optimizer=optimizer, train_cfg=cfg, **kwargs
    )


def test_publish_commits_the_manifest_last_without_latest_on_write_once_stores(tmp_path: Path) -> None:
    root = tmp_path / "bucket"
    recording = RecordingStore(LocalStore(root, publish="exclusive"))
    data = _payload(1)

    path = checkpoint.publish(recording, "step000000001.pt", data)

    assert recording.ops == [("put", "step000000001.pt"), ("put", "step000000001.pt.ready.json")]
    assert checkpoint.publication(path) == {
        "v": 1,
        "artifact_id": "checkpoint/step000000001.pt",
        "path": str(root / "step000000001.pt"),
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "manifest_path": str(root / "step000000001.pt.ready.json"),
    }
    # A write-once store gets no latest.pt: without symlinks it would be a full copy.
    checkpoint.publish(LocalStore(root, publish="exclusive"), "step000000002.pt", _payload(2))
    assert not (root / "latest.pt").exists()
    assert sorted(p.name for p in root.iterdir()) == [
        "step000000001.pt",
        "step000000001.pt.ready.json",
        "step000000002.pt",
        "step000000002.pt.ready.json",
    ]


def test_transient_permission_denial_before_the_ready_manifest_preserves_checkpoint_bytes(tmp_path, monkeypatch):
    store = RecordingStore(LocalStore(tmp_path, publish="exclusive", permission_settle_seconds=30))
    name = "step000000001.pt"
    weights = tmp_path / name
    payload = _payload(1)
    real_makedirs = store_lib.os.makedirs
    denied = []

    def denied_once(directory, *args, **kwargs):
        if Path(directory) == tmp_path and weights.is_file() and not denied:
            denied.append(weights.read_bytes())
            raise PermissionError(errno.EACCES, "Permission denied", directory)
        return real_makedirs(directory, *args, **kwargs)

    monkeypatch.setattr(store_lib.os, "makedirs", denied_once)
    monkeypatch.setattr(store_lib.time, "sleep", lambda _: None)
    checkpoint.publish(store, name, payload)

    assert denied == [payload]
    assert store.ops == [("put", name), ("put", name + ".ready.json")]
    assert checkpoint.highest_valid_published(store) == str(weights)


def test_republishing_a_step_uncommits_it_before_replacing_it(tmp_path: Path) -> None:
    recording = RecordingStore(LocalStore(tmp_path, publish="exclusive"))
    checkpoint.publish(recording, "step000000003.pt", _payload(3))
    recording.ops.clear()
    replacement = _payload(3, next_step=3)

    path = checkpoint.publish(recording, "step000000003.pt", replacement)

    assert recording.ops == [
        ("delete", "step000000003.pt.ready.json"),
        ("delete", "step000000003.pt"),
        ("put", "step000000003.pt"),
        ("put", "step000000003.pt.ready.json"),
    ]
    assert Path(path).read_bytes() == replacement
    assert checkpoint.publication(path)["sha256"] == hashlib.sha256(replacement).hexdigest()


def test_quarantines_and_verifies_an_unpublished_checkpoint_before_replacement(tmp_path, caplog):
    store = RecordingStore(LocalStore(tmp_path, publish="exclusive"))
    filename = "step000000003.pt"
    orphan = b"checkpoint bytes without a ready manifest"
    published2 = _payload(2)
    checkpoint.publish(store, "step000000002.pt", published2)
    store.put(filename, orphan)
    store.ops.clear()
    new = _payload(3)
    checkpoint.publish(store, filename, new)

    archive = store.ops[0][1]
    assert archive.startswith(f"quarantine/{filename}.")
    assert store.ops == [
        ("put", archive), ("put", archive + ".json"), ("delete", filename),
        ("put", filename), ("put", filename + ".ready.json"),
    ]
    assert store.get(archive) == orphan
    assert json.loads(store.get(archive + ".json")) == {
        "v": 1, "source": filename, "size_bytes": len(orphan), "sha256": hashlib.sha256(orphan).hexdigest(),
    }
    assert hashlib.sha256(orphan).hexdigest() in caplog.text
    assert store.get(filename) == new and store.get("step000000002.pt") == published2


def test_invalid_quarantine_readback_leaves_the_original_in_place(tmp_path, monkeypatch):
    store = RecordingStore(LocalStore(tmp_path, publish="exclusive"))
    key = "step000000003.pt"
    orphan = b"orphan"
    store.put(key, orphan)
    real_open = store.open

    def corrupted_open(filename):
        if filename.startswith("quarantine/"):
            return BytesIO(b"forged")  # same size, different bytes
        return real_open(filename)

    monkeypatch.setattr(store, "open", corrupted_open)
    with pytest.raises(OSError, match="failed verification"):
        checkpoint.publish(store, key, _payload(3))
    assert store.get(key) == orphan
    assert store.stat(key + ".ready.json") is None
    assert not any(op == "delete" for op, _ in store.ops)
    assert not list((tmp_path / "quarantine").glob("*.json"))


def test_quarantine_stops_if_a_ready_manifest_appears(tmp_path, monkeypatch):
    store = RecordingStore(LocalStore(tmp_path, publish="exclusive"))
    key = "step000000003.pt"
    orphan = _payload(3)
    store.put(key, orphan)
    real_open = store.open

    def racing_open(filename):
        if filename.startswith("quarantine/"):
            meta = checkpoint._publication(str(tmp_path / key), len(orphan), hashlib.sha256(orphan).hexdigest())
            store.put(key + ".ready.json", json.dumps(meta).encode())
        return real_open(filename)

    monkeypatch.setattr(store, "open", racing_open)
    with pytest.raises(RuntimeError, match="changed during quarantine"):
        checkpoint.publish(store, key, _payload(3, next_step=3))
    assert store.get(key) == orphan
    assert not any(op == "delete" for op, _ in store.ops)


def test_prune_uncommits_each_old_checkpoint_before_deleting_it(tmp_path: Path) -> None:
    recording = RecordingStore(LocalStore(tmp_path, publish="exclusive"))
    for step in (1, 2, 3):
        checkpoint.publish(recording, f"step{step:09d}.pt", _payload(step), keep_last_k=2)

    deletes = [key for op, key in recording.ops if op == "delete"]
    assert deletes == ["step000000001.pt.ready.json", "step000000001.pt"]
    assert sorted(p.name for p in tmp_path.glob("step*.pt")) == ["step000000002.pt", "step000000003.pt"]


def test_prune_leaves_unpublished_steps_and_retains_the_requested_published_count(tmp_path):
    store = LocalStore(tmp_path, publish="exclusive")
    store.put("step000000001.pt", b"older orphan")
    store.put("step000000004.pt", b"newer orphan")
    for step in (2, 3):
        checkpoint.publish(store, f"step{step:09d}.pt", _payload(step), keep_last_k=2)
    assert store.list("step") == [
        "step000000001.pt", "step000000002.pt", "step000000002.pt.ready.json",
        "step000000003.pt", "step000000003.pt.ready.json", "step000000004.pt",
    ]


def test_job_permission_window_applies_to_checkpoint_locations_only(tmp_path, monkeypatch):
    schemes = tmp_path / "stores.yaml"
    schemes.write_text(
        f"version: 1\nstores:\n  objects:\n    type: local\n    root: {tmp_path}\n"
        "    permission_settle_seconds: 20\n"
    )
    monkeypatch.setenv("KOOCHAK_STORES", str(schemes))
    monkeypatch.setenv("KOOCHAK_CHECKPOINT_PERMISSION_SETTLE_SECONDS", "600")
    assert checkpoint.checkpoint_store("objects://run").permission_settle_seconds == 600
    assert store_lib.open_store("objects://run").permission_settle_seconds == 20
    assert checkpoint.checkpoint_store(tmp_path).permission_settle_seconds == 600
    monkeypatch.setenv("KOOCHAK_CHECKPOINT_PERMISSION_SETTLE_SECONDS", "nan")
    with pytest.raises(ValueError, match="must be finite"):
        checkpoint.checkpoint_store(tmp_path)


def test_unreadable_checkpoint_raises_instead_of_rolling_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path, publish="exclusive")
    for step in (2, 4):
        checkpoint.publish(store, f"step{step:09d}.pt", _payload(step))
    real_get = LocalStore.get

    def failing_get(self, key, offset=0, length=None):
        if key.startswith("step000000004"):
            raise OSError(errno.EIO, "Input/output error")
        return real_get(self, key, offset, length)

    monkeypatch.setattr(LocalStore, "get", failing_get)
    with pytest.raises(OSError) as raised:
        checkpoint.resolve_auto_resume(store)
    assert raised.value.errno == errno.EIO


def test_resume_waits_out_files_that_are_still_settling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path, publish="exclusive", read_settle_seconds=60)
    checkpoint.publish(store, "step000000005.pt", _payload(5))
    real_open = open
    refusals = []

    def settling_open(path, mode="r", *args, **kwargs):
        if len(refusals) < 2:
            refusals.append(path)
            raise OSError(errno.ETIME, "Timer expired")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(store_lib, "open", settling_open, raising=False)
    monkeypatch.setattr(store_lib.time, "sleep", lambda _seconds: None)

    resolved = checkpoint.resolve_auto_resume(store)

    assert resolved is not None and resolved[0] == str(tmp_path / "step000000005.pt")
    assert len(refusals) == 2


def test_checkpoint_dir_uri_keeps_checkpoints_apart_from_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = tmp_path / "bucket"
    stores = tmp_path / "stores.yaml"
    stores.write_text(
        "version: 1\nstores:\n  objects:\n    type: local\n"
        f"    root: {bucket}\n    publish: exclusive\n    read_settle_seconds: 5\n"
    )
    monkeypatch.setenv("KOOCHAK_STORES", str(stores))
    out_dir = tmp_path / "run"

    _train(_train_cfg(out_dir, checkpoint_dir="objects://runs/a", resume="auto"))

    checkpoints = bucket / "runs" / "a"
    assert sorted(p.name for p in checkpoints.glob("step*.pt")) == [
        "step000000001.pt",
        "step000000002.pt",
        "step000000003.pt",
    ]
    assert not list(out_dir.glob("step*")) and not (checkpoints / "latest.pt").exists()
    assert checkpoint.highest_valid_published("objects://runs/a") == str(checkpoints / "step000000003.pt")
    assert checkpoint.latest("objects://runs/a") == str(checkpoints / "step000000003.pt")

    steps: list[int] = []
    resumed = _train(
        _train_cfg(out_dir, checkpoint_dir="objects://runs/a", resume="auto", max_steps=5),
        hooks={"on_step_end": [lambda _logs, ctx: steps.append(int(ctx["step"]))]},
    )
    assert steps == [3, 4]
    assert resumed["next_step"] == 5


def test_background_saves_announce_each_checkpoint_after_it_commits(tmp_path: Path) -> None:
    announced: list[tuple[str, bool]] = []

    def on_checkpoint(path: str, ckpt: Mapping[str, Any], _ctx: Mapping[str, Any]) -> None:
        record = checkpoint.publication(path)
        announced.append((Path(path).name, record["sha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        assert ckpt["step"] == int(Path(path).stem[4:])

    _train(
        _train_cfg(tmp_path, checkpoint_async=True, max_steps=4),
        hooks={"on_checkpoint": [on_checkpoint]},
    )

    assert announced == [
        ("step000000001.pt", True),
        ("step000000002.pt", True),
        ("step000000003.pt", True),
        ("step000000004.pt", True),
    ]


def test_failed_background_save_fails_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_publish(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(checkpoint, "publish", broken_publish)
    with pytest.raises(OSError) as raised:
        _train(_train_cfg(tmp_path, checkpoint_async=True, max_steps=4))
    assert raised.value.errno == errno.ENOSPC


def test_only_one_background_publication_may_be_pending(tmp_path: Path) -> None:
    publisher = checkpoint.BackgroundPublisher(LocalStore(tmp_path), keep_last_k=3)
    try:
        path = publisher.submit("step000000001.pt", _payload(1), token="first")
        with pytest.raises(RuntimeError):
            publisher.submit("step000000002.pt", _payload(2))
        assert publisher.wait() == (path, "first")
        assert json.loads(Path(checkpoint.publication_path(path)).read_text())["path"] == path
        assert publisher.wait() is None
    finally:
        publisher.close()


class _ManualClock:
    """Stands in for ``store_lib.time`` so settling reads advance a clock instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _deny_permission(monkeypatch: pytest.MonkeyPatch, call: str, suffix: str, *, times: int | None):
    """Make ``os.<call>`` fail with EACCES on paths ending in ``suffix`` (``times`` times, or always)."""

    attempts: list[str] = []
    real = getattr(store_lib.os, call)

    def flaky(path, *args, **kwargs):
        if str(path).endswith(suffix):
            attempts.append(str(path))
            if times is None or len(attempts) <= times:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(store_lib.os, call, flaky)
    return attempts


def test_publish_survives_one_permission_denied_on_the_manifest_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The 2026-11-25 ms256k crash: the first thing publish does is stat the ready manifest.
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    recording = RecordingStore(
        LocalStore(tmp_path, publish="exclusive", read_settle_seconds=1200, permission_settle_seconds=60)
    )
    attempts = _deny_permission(monkeypatch, "stat", ".ready.json", times=1)
    data = _payload(7500)

    path = checkpoint.publish(recording, "step000007500.pt", data)

    assert len(attempts) == 2  # denied once, then answered
    assert recording.ops == [("put", "step000007500.pt"), ("put", "step000007500.pt.ready.json")]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step000007500.pt", "step000007500.pt.ready.json"]
    assert checkpoint.publication(path)["sha256"] == hashlib.sha256(data).hexdigest()
    resolved = checkpoint.resolve_auto_resume(LocalStore(tmp_path, publish="exclusive"))
    assert resolved is not None and resolved[0] == path


def test_republish_retries_denied_stat_and_delete_without_publishing_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    recording = RecordingStore(LocalStore(tmp_path, publish="exclusive", permission_settle_seconds=60))
    checkpoint.publish(recording, "step000000003.pt", _payload(3))
    recording.ops.clear()
    stats = _deny_permission(monkeypatch, "stat", "step000000003.pt", times=2)
    removals = _deny_permission(monkeypatch, "remove", "step000000003.pt.ready.json", times=1)
    replacement = _payload(3, next_step=3)

    path = checkpoint.publish(recording, "step000000003.pt", replacement)

    assert len(stats) == 3 and len(removals) == 2
    assert recording.ops == [
        ("delete", "step000000003.pt.ready.json"),
        ("delete", "step000000003.pt"),
        ("put", "step000000003.pt"),
        ("put", "step000000003.pt.ready.json"),
    ]
    assert Path(path).read_bytes() == replacement
    assert checkpoint.publication(path)["sha256"] == hashlib.sha256(replacement).hexdigest()


def test_publish_fails_with_the_original_error_when_permission_stays_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _ManualClock()
    monkeypatch.setattr(store_lib, "time", clock)
    recording = RecordingStore(LocalStore(tmp_path, publish="exclusive", permission_settle_seconds=30))
    attempts = _deny_permission(monkeypatch, "stat", ".ready.json", times=None)

    with pytest.raises(PermissionError) as raised:
        checkpoint.publish(recording, "step000000001.pt", _payload(1))

    assert raised.value.errno == errno.EACCES and raised.value.filename.endswith("step000000001.pt.ready.json")
    assert clock.now == 30.0 and len(attempts) > 1
    # Nothing was written: a failed publication leaves no partial checkpoint or manifest.
    assert recording.ops == [] and list(tmp_path.iterdir()) == []


def test_production_style_store_without_the_opt_in_still_fails_on_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ``read_settle_seconds`` alone (the bucket store) never covered EACCES; neither does the default.
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    store = LocalStore(tmp_path, publish="exclusive", read_settle_seconds=1200)
    attempts = _deny_permission(monkeypatch, "stat", ".ready.json", times=1)

    with pytest.raises(PermissionError):
        checkpoint.publish(store, "step000000001.pt", _payload(1))

    assert len(attempts) == 1 and list(tmp_path.iterdir()) == []


def test_training_loop_rides_out_a_permission_denied_on_a_checkpoint_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = tmp_path / "bucket"
    stores = tmp_path / "stores.yaml"
    stores.write_text(
        "version: 1\nstores:\n  objects:\n    type: local\n"
        f"    root: {bucket}\n    publish: exclusive\n    read_settle_seconds: 5\n"
        "    permission_settle_seconds: 60\n"
    )
    monkeypatch.setenv("KOOCHAK_STORES", str(stores))
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    attempts = _deny_permission(monkeypatch, "stat", "step000000002.pt.ready.json", times=1)

    result = _train(_train_cfg(tmp_path / "run", checkpoint_dir="objects://runs/a", resume="auto"))

    assert result["next_step"] == 3 and len(attempts) >= 2
    published = bucket / "runs" / "a"
    assert sorted(p.name for p in published.glob("step*.pt")) == [
        "step000000001.pt",
        "step000000002.pt",
        "step000000003.pt",
    ]
    assert checkpoint.highest_valid_published("objects://runs/a") == str(published / "step000000003.pt")


def _deny_listing(monkeypatch: pytest.MonkeyPatch, directory: Path, *, times: int | None, code: int = errno.EACCES):
    attempts: list[str] = []
    real = store_lib.os.scandir

    def flaky(path=".", *args, **kwargs):
        if str(path) == str(directory):
            attempts.append(str(path))
            if times is None or len(attempts) <= times:
                raise OSError(code, "Permission denied", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(store_lib.os, "scandir", flaky)
    return attempts


def test_resume_raises_when_a_denied_listing_would_read_as_no_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path, publish="exclusive")
    for step in (2, 4):
        checkpoint.publish(store, f"step{step:09d}.pt", _payload(step))
    attempts = _deny_listing(monkeypatch, Path(store.root), times=None)

    # Before, the denied scan listed nothing, so resume saw no checkpoint and the run started over.
    with pytest.raises(PermissionError):
        checkpoint.resolve_auto_resume(store)
    with pytest.raises(PermissionError):
        checkpoint.highest_valid_published(store)
    assert len(attempts) == 2
    monkeypatch.undo()
    assert checkpoint.resolve_auto_resume(store)[0] == str(tmp_path / "step000000004.pt")


def test_resume_waits_out_a_denied_listing_when_the_store_opts_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    store = LocalStore(tmp_path, publish="exclusive", permission_settle_seconds=60)
    checkpoint.publish(store, "step000000004.pt", _payload(4))
    attempts = _deny_listing(monkeypatch, Path(store.root), times=2)

    resolved = checkpoint.resolve_auto_resume(store)

    assert resolved is not None and resolved[0] == str(tmp_path / "step000000004.pt")
    assert len(attempts) == 3


def test_resume_raises_instead_of_falling_back_when_the_newest_checkpoint_stat_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalStore(tmp_path, publish="exclusive")
    for step in (2, 4):
        checkpoint.publish(store, f"step{step:09d}.pt", _payload(step))
    attempts = _deny_permission(monkeypatch, "stat", "step000000004.pt", times=None)

    # Before, isfile() turned the denial into "not a file" and resume rolled back to step 2.
    with pytest.raises(PermissionError) as raised:
        checkpoint.resolve_auto_resume(store)

    assert raised.value.errno == errno.EACCES and len(attempts) == 1
    monkeypatch.undo()
    monkeypatch.setattr(store_lib, "time", _ManualClock())
    patient = LocalStore(tmp_path, publish="exclusive", permission_settle_seconds=60)
    attempts = _deny_permission(monkeypatch, "stat", "step000000004.pt", times=2)
    resolved = checkpoint.resolve_auto_resume(patient)
    assert resolved is not None and resolved[0] == str(tmp_path / "step000000004.pt") and len(attempts) >= 3


def test_resume_still_skips_symlinked_and_directory_candidates(tmp_path: Path) -> None:
    store = LocalStore(tmp_path, publish="exclusive")
    checkpoint.publish(store, "step000000002.pt", _payload(2))
    target = tmp_path / "step000000002.pt"
    # A symlinked pair and a directory named like a checkpoint are not evidence.
    (tmp_path / "step000000007.pt").symlink_to(target)
    (tmp_path / "step000000007.pt.ready.json").symlink_to(tmp_path / "step000000002.pt.ready.json")
    (tmp_path / "step000000009.pt").mkdir()
    (tmp_path / "step000000009.pt.ready.json").mkdir()

    resolved = checkpoint.resolve_auto_resume(store)

    assert resolved is not None and resolved[0] == str(target)
    assert checkpoint.resolve_auto_resume(LocalStore(tmp_path / "empty", publish="exclusive")) is None


def test_training_loop_does_not_start_over_when_the_checkpoint_listing_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = tmp_path / "bucket"
    stores = tmp_path / "stores.yaml"
    stores.write_text(
        "version: 1\nstores:\n  objects:\n    type: local\n"
        f"    root: {bucket}\n    publish: exclusive\n    read_settle_seconds: 5\n"
    )
    monkeypatch.setenv("KOOCHAK_STORES", str(stores))
    out_dir = tmp_path / "run"
    _train(_train_cfg(out_dir, checkpoint_dir="objects://runs/a", resume="auto"))
    published = bucket / "runs" / "a"
    before = {p.name: p.read_bytes() for p in published.glob("step*")}

    monkeypatch.setattr(store_lib, "time", _ManualClock())
    attempts = _deny_listing(monkeypatch, published, times=None)
    steps: list[int] = []
    with pytest.raises(PermissionError):
        _train(
            _train_cfg(out_dir, checkpoint_dir="objects://runs/a", resume="auto", max_steps=5),
            hooks={"on_step_end": [lambda _logs, ctx: steps.append(int(ctx["step"]))]},
        )

    # The run stopped before training and replaced nothing; it did not restart from step 0.
    monkeypatch.undo()  # Path.glob scans through the patched os.scandir too
    assert steps == [] and attempts
    assert {p.name: p.read_bytes() for p in published.glob("step*")} == before
