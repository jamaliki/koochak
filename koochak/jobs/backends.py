"""Thin submission functions for prepared runs."""

from __future__ import annotations

import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from inspect import Parameter, signature
from pathlib import Path
from typing import Any

from .manifest import PreparedRun, stage_run
from .workflow import PreparedWorkflow

_REMOTE_STAGE = """
import hashlib
import os
import pathlib
import stat
import sys
import tempfile

def accept_existing(target, content):
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(target, flags)
    except OSError as error:
        raise SystemExit(f"refusing non-regular immutable artifact: {target}: {error}")
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise SystemExit(f"refusing non-regular immutable artifact: {target}")
        observed = b""
        while chunk := os.read(descriptor, 1024 * 1024):
            observed += chunk
        after = os.fstat(descriptor)
        current = os.lstat(target)
        if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino) or (before.st_dev, before.st_ino) != (current.st_dev, current.st_ino):
            raise SystemExit(f"immutable artifact changed while reading: {target}")
        if observed != content:
            raise SystemExit(f"refusing to replace different artifact: {target}")
        os.fchmod(descriptor, 0o444)
    finally:
        os.close(descriptor)

def stage(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target):
        accept_existing(target, content)
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary_name, 0o444)
        try:
            os.link(temporary_name, target)
        except FileExistsError:
            accept_existing(target, content)
    finally:
        os.unlink(temporary_name)

files = []
for index in range(1, len(sys.argv), 3):
    target, expected, size = sys.argv[index:index + 3]
    content = sys.stdin.buffer.read(int(size))
    if len(content) != int(size) or hashlib.sha256(content).hexdigest() != expected:
        raise SystemExit("artifact digest differs: " + target)
    files.append((pathlib.Path(target), content))
if sys.stdin.buffer.read(1):
    raise SystemExit("unexpected trailing artifact bytes")
for target, content in files:
    stage(target, content)
"""


async def _stage_run(client: Any, prepared: PreparedRun) -> None:
    args = [prepared.python, "-I", "-c", _REMOTE_STAGE]
    for artifact in prepared.artifacts:
        args.extend([artifact.path, artifact.sha256, str(len(artifact.content))])
    result = await client.run(
        shlex.join(args),
        stdin=b"".join(artifact.content for artifact in prepared.artifacts),
        timeout=60,
    )
    if result.exit_code:
        raise RuntimeError(
            f"failed to stage {prepared.run_dir}: {(result.stderr or result.stdout).strip()}"
        )


async def submit_pazuzu(
    client: Any,
    prepared: PreparedRun,
    *,
    resources: Any,
    log_dir: str,
) -> Any:
    """Stage a prepared run and submit it with a ``PazuzuClient``."""

    job = await prepare_pazuzu_job(client, prepared, resources=resources, log_dir=log_dir)
    return await client.submit_slurm(job)


async def prepare_pazuzu_job(client: Any, prepared: PreparedRun, *, resources: Any, log_dir: str) -> Any:
    """Stage the immutable launch files without submitting a scheduler request."""
    try:
        from pazuzu import SlurmJob
    except ImportError as exc:
        raise RuntimeError("submit_pazuzu requires the optional pazuzu package") from exc

    await _stage_run(client, prepared)
    return SlurmJob(
        name=prepared.name,
        argv=prepared.runner_argv(),
        cwd=prepared.cwd,
        log_dir=log_dir,
        resources=resources,
        environment={},
    )


def submit_scruffy(
    prepared: PreparedRun,
    *,
    root: str | Path,
    resources: Any,
    request_id: str,
    project_id: str,
    workflow_id: str | None = None,
    task_id: str | None = None,
    needs: list[dict[str, str]] | None = None,
    wait_for: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Stage and enqueue a prepared run through Scruffy's Python API.

    A preemptible run carries its recovery policy, which Scruffy honors only
    for workflow tasks, so it requires ``workflow_id`` and ``task_id``.
    """

    recovery = None
    if prepared.preemption is not None:
        if workflow_id is None or task_id is None:
            raise ValueError(
                "preemptible Scruffy jobs need workflow_id and task_id so Scruffy "
                "can queue their next attempt"
            )
        recovery = prepared.preemption.recovery()
    try:
        from scruffy import submit_job
    except ModuleNotFoundError as exc:
        if exc.name == "scruffy":
            raise RuntimeError(
                "submit_scruffy requires the optional dependency: "
                "install 'koochak[scruffy]'"
            ) from exc
        raise RuntimeError(
            "the installed scruffy-gpu package has a missing dependency; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "the installed scruffy-gpu package is incompatible with this Python; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        ) from exc

    parameters = signature(submit_job).parameters
    accepts_keywords = any(
        parameter.kind is Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    if wait_for and "wait_for" not in parameters and not accepts_keywords:
        raise RuntimeError(
            "the installed scruffy-gpu client does not support artifact conditions; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        )
    if recovery is not None and "recovery" not in parameters and not accepts_keywords:
        raise RuntimeError(
            "the installed scruffy-gpu client does not support recovery policies; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        )
    extra = {"recovery": recovery} if recovery is not None else {}

    stage_run(prepared)
    return submit_job(
        Path(root),
        argv=prepared.runner_argv(),
        name=prepared.name,
        cwd=Path(prepared.cwd),
        environment={},
        request=resources,
        request_id=request_id,
        project_id=project_id,
        workflow_id=workflow_id,
        task_id=task_id,
        needs=needs,
        wait_for=wait_for,
        **extra,
    )


def submit_scruffy_workflow(
    workflow: PreparedWorkflow,
    *,
    root: str | Path,
) -> dict[str, Any]:
    """Stage a complete prepared workflow, then submit it atomically to Scruffy.

    The Koochak side effect order is deliberate: every launch manifest must be
    durable before the one Scruffy API call is made.  The task mappings are
    passed unchanged to Scruffy so an older client cannot silently discard a
    dependency or recovery gate.
    """

    if not isinstance(workflow, PreparedWorkflow):
        raise TypeError("workflow must be a PreparedWorkflow")
    try:
        from scruffy import submit_workflow
    except ModuleNotFoundError as exc:
        if exc.name == "scruffy":
            raise RuntimeError(
                "submit_scruffy_workflow requires the optional dependency: "
                "install 'koochak[scruffy]'"
            ) from exc
        raise RuntimeError(
            "the installed scruffy-gpu package has a missing dependency; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "the installed scruffy-gpu package is incompatible with this Python; "
            "upgrade with 'pip install --upgrade koochak[scruffy]'"
        ) from exc

    specs = workflow.scruffy_tasks()
    json.dumps(specs, allow_nan=False)
    # Each file costs a few round trips on a shared filesystem. Leaving the pool
    # waits for every write and raises the first failure before the API call.
    with ThreadPoolExecutor(min(8, len(workflow.tasks))) as pool:
        list(pool.map(stage_run, [task.run for task in workflow.tasks]))
    return submit_workflow(
        Path(root),
        request_id=workflow.request_id,
        workflow_id=workflow.workflow_id,
        project_id=workflow.project_id,
        tasks=specs,
    )
