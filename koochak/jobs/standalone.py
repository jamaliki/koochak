"""Submit known-ready stages once through Pazuzu, with a durable local intent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shlex
from datetime import datetime, timezone, timedelta

from ..storage.immutable import write_immutable_file
from ..storage.stage import validate_publication
from .backends import prepare_pazuzu_job

_READ = """import os, stat, sys
try:
    fd = os.open(sys.argv[1], os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
except FileNotFoundError:
    sys.exit(44)
with os.fdopen(fd, 'rb') as stream:
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        sys.exit('expected regular ready manifest')
    data = stream.read(16385)
if len(data) > 16384:
    sys.exit('oversized ready manifest')
sys.stdout.buffer.write(data)
"""


async def _read_record(client, filename: Path, python: str):
    result = await client.read(shlex.join([python, "-I", "-c", _READ, str(filename)]))
    if result.exit_code == 44:
        return None
    if result.exit_code:
        raise RuntimeError(result.stderr or f"Cannot read {filename}")
    record = json.loads(result.stdout)
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {filename}")
    return record


async def read_publication(client, source: Path, *, python: str):
    """Read one small sidecar on the submit host. Only a missing file means waiting."""
    record = await _read_record(client, Path(f"{source}.ready.json"), python)
    return validate_publication(source, record) if record is not None else None


async def locked_runtime_blocker(client, run, *, python: str) -> str | None:
    """Compare the shared environment receipt with the prepared task before admission."""
    manifest = next(a for a in run.artifacts if a.path == run.manifest_path)
    env = json.loads(manifest.content)["environment"]
    if "uv_stage" not in env["preflight"]:
        return None
    filename = Path(run.python).parents[1] / "ready.json"
    record = await _read_record(client, filename, python)
    if record is None:
        return f"Waiting for prepared environment: {filename}"
    for key in ("script_sha256", "lock_sha256"):
        if record.get(key) != env["environment"]["set"][f"KOOCHAK_UV_{key.upper()}"]:
            raise ValueError(f"Environment receipt differs from the pinned {key}: {filename}")
    return None


@dataclass(frozen=True)
class CheckpointGate:
    sha256: str | None
    waiting_for: Path | None


async def checkpoint_gate(client, source: Path, *, python: str, staged: Path | None = None,
                          expected_sha256: str | None = None) -> CheckpointGate:
    """Admit a verifier on the source receipt, or an eval on its matching staged receipt."""
    if staged is not None and (staged == source or staged.name != source.name):
        raise ValueError("The staged path must name a separate copy of the exact checkpoint")
    if expected_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise ValueError("Expected a checkpoint SHA256")
    original = await read_publication(client, source, python=python)
    if original is None and (staged is None or expected_sha256 is None):
        return CheckpointGate(None, Path(f"{source}.ready.json"))
    if original is not None and expected_sha256 is not None and original["sha256"] != expected_sha256:
        raise ValueError("The checkpoint publication differs from the pinned SHA256")
    if staged is not None:
        checked = await read_publication(client, staged, python=python)
        if checked is None:
            return CheckpointGate(None, Path(f"{staged}.ready.json"))
        if original is None:
            if checked["sha256"] != expected_sha256:
                raise ValueError("The staged receipt differs from the pinned SHA256")
            return CheckpointGate(expected_sha256, None)
        if any(checked[key] != original[key] for key in ("size_bytes", "sha256")):
            raise ValueError("The staged receipt differs from the checkpoint publication")
    return CheckpointGate(original["sha256"], None)


async def _accepted_job(client, name, since):
    live = await client.read(f'squeue -h -u "$USER" --name={name} -o "%i|%j"')
    history = await client.read(f'sacct -nPX -u "$USER" --name={name} -S {since} '
                                '--format=JobIDRaw,JobName%80')
    if live.exit_code or history.exit_code or live.stdout_truncated or history.stdout_truncated:
        raise RuntimeError("Cannot reconcile the Slurm submission")
    ids = set()
    for row in (live.stdout + "\n" + history.stdout).splitlines():
        if row.strip():
            job, observed = row.strip().split("|")
            if observed.strip() == name and job.strip().isdigit():
                ids.add(job.strip())
    if len(ids) > 1:
        raise RuntimeError(f"More than one Slurm job matches {name}")
    return next(iter(ids), None)


async def submit_once(client, run, resources, *, ledger: Path):
    """Persist intent before sbatch. Return None when Slurm acceptance is uncertain."""
    spec = json.dumps([run.manifest_sha256, asdict(resources)], sort_keys=True)
    name = "kc-" + hashlib.sha256(spec.encode()).hexdigest()[:32]
    folder = ledger / run.name
    folder.mkdir(parents=True, exist_ok=True)
    spec_file = folder / "request.json"
    write_immutable_file(spec_file, spec.encode())
    job_file = folder / "job-id"
    if job_file.is_file():
        return job_file.read_text().strip()
    # The create-only winner submits. A crash at any point leaves the request
    # uncertain until a scheduler record confirms acceptance.
    claim = folder / "submit"
    prepared = None
    if not claim.exists():
        prepared = await prepare_pazuzu_job(client, replace(run, name=name),
                                            resources=resources, log_dir=run.run_dir)
    if prepared is not None and write_immutable_file(claim, name.encode()):
        handle = await client.submit_slurm(prepared)
        job = str(handle.job_id)
    else:
        # Include the preceding day for cluster timezone differences.
        start = datetime.fromtimestamp(claim.stat().st_mtime, timezone.utc) - timedelta(days=1)
        job = await _accepted_job(client, name, start.strftime("%Y-%m-%d"))
    if job is not None:
        write_immutable_file(job_file, job.encode())
    return job
