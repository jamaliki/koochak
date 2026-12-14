"""Advance one standalone workflow once. No allocation or process waits for a file."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from graphlib import TopologicalSorter
import json
from pathlib import Path
import shlex

from ..storage.immutable import write_immutable_file
from .standalone import submit_once
from .workflow import PreparedWorkflow


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


async def _observe(client, run, resources, ledger):
    folder = ledger / run.name
    terminal = folder / "terminal.json"
    if terminal.exists():
        return json.loads(terminal.read_bytes())
    if not (folder / "submit").exists():
        return None
    job = await submit_once(client, run, resources, ledger=ledger)
    if job is None:
        return dict(state="uncertain", reason="Slurm has not confirmed acceptance; do not resubmit")
    status = await client.slurm_status(job)
    name = (folder / "submit").read_text()
    submitted = datetime.fromtimestamp((folder / "submit").stat().st_mtime, timezone.utc).isoformat()
    row = dict(job_id=job, elapsed=status.elapsed, scheduler_state=status.state, submitted_at=submitted,
               stdout=f"{run.run_dir}/{name}-{job}.out", stderr=f"{run.run_dir}/{name}-{job}.err")
    if status.terminal:
        if status.state == "COMPLETED" and status.exit_code is None:
            return dict(row, state="unknown", reason="Waiting for the accounting exit code")
        success = status.state == "COMPLETED" and status.exit_code == "0:0"
        row.update(state="succeeded" if success else "failed", reason=status.reason or status.state,
                   exit_code=status.exit_code)
        # Accounting fields may settle at different times. Keep the first terminal observation.
        try:
            write_immutable_file(terminal, _encode(row))
        except FileExistsError:
            return json.loads(terminal.read_bytes())
    else:
        state = {"RUNNING": "running", "COMPLETING": "running", "PENDING": "queued",
                 "CONFIGURING": "queued"}.get(status.state, "unknown")
        row.update(state=state, reason=status.reason or status.state)
    return row


async def _blocker(task, rows, artifact_blocker, runtime_blocker):
    waiting = None
    for edge in task.needs:
        upstream = edge["task_id"]
        state = rows[upstream]["state"]
        if state == "succeeded" or edge["condition"] == "terminal" and state == "failed":
            continue
        if state == "failed":
            return "blocked", f"{upstream} failed; this task requires its success"
        if state == "blocked":
            return "blocked", f"{upstream}: {rows[upstream]['reason']}"
        waiting = waiting or f"Waiting for {upstream} ({state})"
    if waiting:
        return "waiting", waiting
    for edge in task.wait_for:
        reason = await artifact_blocker(edge["task_id"], edge["artifact_id"])
        if reason is not None:
            producer = rows[edge["task_id"]]["state"]
            if producer in {"succeeded", "failed", "blocked"}:
                return "blocked", f"{reason}; producer {edge['task_id']} has {producer}"
            return "waiting", reason
    reason = await runtime_blocker(task)
    return ("waiting", reason) if reason is not None else None


def _pin_plan(workflow, resources, ledger):
    tasks = workflow.tasks
    if len({t.run.run_dir for t in tasks}) != len(tasks):
        raise ValueError("Each standalone task requires its own run directory")
    graph = {t.task_id: {e["task_id"] for e in (*t.needs, *t.wait_for)} for t in tasks}
    order = tuple(TopologicalSorter(graph).static_order())
    if set(resources) != set(graph):
        raise ValueError("Supply Slurm resources for each task in the plan")
    plan = {}
    for task in tasks:
        spec = resources[task.task_id]
        if getattr(spec, "dependency", None) is not None or task.recovery is not None:
            raise ValueError("Standalone admission uses plan edges; Scruffy owns evacuation policies")
        plan[task.task_id] = dict(manifest=task.run.manifest_sha256, resources=asdict(spec),
                                  needs=[dict(v) for v in task.needs], wait_for=[dict(v) for v in task.wait_for])
    write_immutable_file(ledger / "workflow.json", _encode(dict(workflow=workflow.workflow_id,
                         project=workflow.project_id, request=workflow.request_id, tasks=plan)))
    return order


async def _metrics(client, filename):
    # The first line may be cut. Only accept a complete JSON record.
    result = await client.read(shlex.join(["tail", "-c", "8192", "--", str(filename)]))
    if result.exit_code:
        return {"unavailable": result.stderr.strip()}
    for line in reversed(result.stdout.splitlines(keepends=True)):
        if line.endswith("\n"):
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {"unavailable": "No complete metrics record in the last 8 KiB"}


async def reconcile_once(workflow: PreparedWorkflow, *, client, ledger: Path, resources,
                         artifact_blocker, runtime_blocker, admit: bool = True, metric_files=None) -> dict:
    """Use one ledger per workflow. Call on notice or a low-rate timer.

    Supply Slurm resources by task ID. Both async checks return None for a
    verified input or an operator-facing reason to wait. Raise on corrupt
    evidence. A task with a terminal receipt cannot submit again.
    """
    tasks = workflow.tasks
    order = _pin_plan(workflow, resources, ledger)
    metric_files = metric_files or {}
    if set(metric_files) - set(resources) or any(not Path(f).is_absolute() for f in metric_files.values()):
        raise ValueError("Metrics require a planned task and an absolute JSONL path")
    rows = {}
    for task in tasks:
        key = task.task_id
        try:
            observed = await _observe(client, task.run, resources[key], ledger / key)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            observed = dict(state="unknown", reason=f"Cannot reconcile job: {exc}")
        rows[key] = {**(observed or {"state": "unsubmitted"}), "run_dir": task.run.run_dir,
                     "manifest_sha256": task.run.manifest_sha256}
    by_id = {task.task_id: task for task in tasks}
    for key in order:
        task, row = by_id[key], rows[key]
        if row["state"] != "unsubmitted":
            continue
        try:
            blocker = await _blocker(task, rows, artifact_blocker, runtime_blocker)
            if blocker is not None:
                row.update(state=blocker[0], reason=blocker[1])
            elif not admit:
                row.update(state="ready")
            else:
                job = await submit_once(client, task.run, resources[key], ledger=ledger / key)
                if job:
                    row.update(state="submitted", job_id=job)
                else:
                    row.update(state="uncertain", reason="No Slurm acknowledgement")
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            uncertain = (ledger / key / task.run.name / "submit").exists()
            row.update(state="uncertain" if uncertain else "blocked", reason=str(exc))
    for key, filename in metric_files.items():
        rows[key]["metrics_file"] = str(filename)
        try:
            rows[key]["metrics"] = await _metrics(client, filename)
        except (OSError, RuntimeError) as exc:
            rows[key]["metrics"] = {"unavailable": str(exc)}
    return dict(workflow=workflow.workflow_id, observed_at=datetime.now(timezone.utc).isoformat(), tasks=rows)
