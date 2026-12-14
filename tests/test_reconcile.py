import asyncio
from dataclasses import dataclass
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

from koochak.jobs import EnvironmentProfile, PreparedTask, PreparedWorkflow, prepare_run, reconcile, standalone


@dataclass
class Resources:
    gpus: int = 0


def test_restart_admits_the_cpu_gate_while_training_runs_and_keeps_healthy_siblings(tmp_path, monkeypatch):
    profile = EnvironmentProfile("test", sys.executable, {"PATH": "/bin"})
    def task(name, **edges):
        run = prepare_run(name=name, profile=profile, python_args=["-c", "pass"], cwd=str(tmp_path),
                          run_dir=str(tmp_path / name))
        return PreparedTask(name, run, {}, **edges)
    gate = {"task_id": "train", "kind": "artifact", "artifact_id": "checkpoint/step000100000.pt"}
    needs = ({"task_id": "verify", "condition": "succeeded"},)
    flow = PreparedWorkflow("request", "example", "project", (
        task("train"), task("verify", wait_for=(gate,)), task("a", needs=needs), task("b", needs=needs),
        task("audit", needs=({"task_id": "final", "condition": "succeeded"},)),
        task("final", needs=({"task_id": "b", "condition": "succeeded"},))))
    monkeypatch.setattr(standalone, "prepare_pazuzu_job", AsyncMock(return_value="staged job"))
    ids = iter(["1", "2", "3", "4"])
    async def submit(_job):
        return SimpleNamespace(job_id=next(ids))
    states = {}
    async def status(job):
        state = states.get(job, "RUNNING")
        return SimpleNamespace(state=state, terminal=state in {"FAILED", "COMPLETED"},
                               exit_code="1:0" if state == "FAILED" else "0:0", elapsed="00:05", reason=None)
    client = SimpleNamespace(submit_slurm=AsyncMock(side_effect=submit), slurm_status=status)
    artifact = AsyncMock(return_value="Waiting for the 100k publication")
    def tick():
        return asyncio.run(reconcile.reconcile_once(flow, client=client, ledger=tmp_path / "ledger",
            resources={t.task_id: Resources() for t in flow.tasks}, runtime_blocker=AsyncMock(return_value=None),
            artifact_blocker=artifact))["tasks"]
    assert tick()["verify"]["state"] == "waiting"
    artifact.return_value = None
    rows = tick()
    assert (rows["train"]["state"], rows["verify"]["job_id"], rows["a"]["state"]) == ("running", "2", "waiting")
    states["2"] = "COMPLETED"
    assert tick()["b"]["state"] == "submitted"
    states.update({"3": "COMPLETED", "4": "FAILED"})
    rows = tick()
    assert (rows["a"]["state"], rows["b"]["state"]) == ("succeeded", "failed")
    assert rows["final"]["state"] == "blocked" and "b failed" in rows["final"]["reason"]
    assert rows["audit"]["state"] == "blocked" and "b failed" in rows["audit"]["reason"]
    assert tick()["a"] == rows["a"]
    assert client.submit_slurm.await_count == 4


def test_metrics_view_ignores_a_partial_record_and_reads_only_a_bounded_tail():
    client = SimpleNamespace(read=AsyncMock(return_value=SimpleNamespace(
        exit_code=0, stdout='cut off}\n{"step": 105000}\n{"step":', stderr="")))
    assert asyncio.run(reconcile._metrics(client, "/run/train.jsonl")) == {"step": 105000}
    client.read.assert_awaited_once_with("tail -c 8192 -- /run/train.jsonl")
