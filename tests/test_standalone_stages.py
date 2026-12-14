import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koochak.jobs import standalone


@dataclass(frozen=True)
class Run:
    name: str = "evaluate"
    manifest_sha256: str = "a" * 64
    run_dir: str = "/shared/run/evaluate"


@dataclass(frozen=True)
class Resources:
    gpus: int = 1


def result(stdout="", code=0, truncated=False):
    return SimpleNamespace(stdout=stdout, exit_code=code, stderr="", stdout_truncated=truncated)


def test_lost_ack_never_replays_sbatch(tmp_path, monkeypatch):
    submit = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(standalone, "prepare_pazuzu_job", AsyncMock(return_value="job"))
    client = SimpleNamespace(submit_slurm=submit, read=AsyncMock(return_value=result()))

    def reconcile():
        return asyncio.run(standalone.submit_once(client, Run(), Resources(), ledger=tmp_path))

    with pytest.raises(TimeoutError):
        reconcile()
    assert reconcile() is None
    name = (tmp_path / "evaluate/submit").read_text()
    client.read.side_effect = [result(), result(f"123|{name}\n", truncated=True)]
    with pytest.raises(RuntimeError, match="Cannot reconcile"):
        reconcile()
    assert not (tmp_path / "evaluate/job-id").exists()
    client.read.side_effect = [result(), result(f"123|{name}\n")]
    assert reconcile() == "123"
    assert reconcile() == "123"
    submit.assert_awaited_once()
    with pytest.raises(FileExistsError):
        asyncio.run(standalone.submit_once(client, Run(), Resources(2), ledger=tmp_path))


def test_missing_publication_is_distinct_from_storage_failure():
    client = SimpleNamespace(read=AsyncMock(side_effect=[result(code=44), result(code=1)]))
    source = Path("/shared/step000070000.pt")
    assert asyncio.run(standalone.read_publication(client, source, python="/bin/python")) is None
    with pytest.raises(RuntimeError):
        asyncio.run(standalone.read_publication(client, source, python="/bin/python"))


def test_exact_milestone_admission_ignores_the_running_producer(tmp_path):
    from koochak.storage.stage import stage_checkpoint

    async def read(command):
        observed = subprocess.run(shlex.split(command), capture_output=True, text=True)
        return result(observed.stdout, observed.returncode)

    # This client has no scheduler API. Admission must not query the training job.
    client = SimpleNamespace(read=read)
    orphan = tmp_path / "step000070000.pt"
    orphan.write_bytes(b"unpublished")
    source = tmp_path / "step000100000.pt"
    staged = tmp_path / "verified" / source.name
    step105 = tmp_path / "step000105000.pt"
    def publish(file, data):
        file.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        Path(f"{file}.ready.json").write_text(json.dumps(dict(v=1, artifact_id=f"checkpoint/{file.name}",
            path=str(file), manifest_path=f"{file}.ready.json", size_bytes=len(data), sha256=digest)))
        return digest
    def gate(file, staged=None, expected=None):
        return asyncio.run(standalone.checkpoint_gate(client, file, python=sys.executable, staged=staged,
                                                      expected_sha256=expected))

    expected = publish(source, b"100k weights")
    publish(step105, b"later weights")
    assert gate(orphan).waiting_for == Path(f"{orphan}.ready.json")
    assert gate(source).sha256 == expected
    assert gate(source, staged).waiting_for == Path(f"{staged}.ready.json")
    stage_checkpoint(source, staged, expected)
    assert gate(source, staged).sha256 == expected
    source.unlink()
    Path(f"{source}.ready.json").unlink()
    assert gate(source, staged).sha256 is None
    assert gate(source, staged, expected).sha256 == expected
    with pytest.raises(ValueError, match="pinned SHA256"):
        gate(source, staged, "b" * 64)
    publish(source, b"changed producer publication")
    with pytest.raises(ValueError, match="staged receipt differs"):
        gate(source, staged)
