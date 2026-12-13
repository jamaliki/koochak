import asyncio
from dataclasses import dataclass
from pathlib import Path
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


def result(stdout="", code=0):
    return SimpleNamespace(stdout=stdout, exit_code=code, stderr="")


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
