import hashlib
import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koochak.jobs import prepare_run, stage_run
from koochak.jobs.uv_stage import prepare_environment, script_profile
from koochak.jobs.standalone import locked_runtime_blocker
from koochak.storage import stage


def test_exact_stage_recovery(tmp_path):
    source = tmp_path / "step000100000.pt"
    target = tmp_path / "read" / source.name
    source.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    with pytest.raises(FileNotFoundError):
        stage.stage_checkpoint(source, target, digest)
    assert not target.exists()
    sidecar = Path(f"{source}.ready.json")
    sidecar.write_text(json.dumps(dict(v=1, artifact_id=f"checkpoint/{source.name}",
        path=str(source), size_bytes=7, sha256=digest, manifest_path=str(sidecar))))
    source.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="bytes differ"):
        stage.stage_checkpoint(source, target, digest)
    assert not target.exists()
    source.write_bytes(b"weights")
    target.write_bytes(b"weights")
    with pytest.raises(ValueError, match="read-only"):
        stage.stage_checkpoint(source, target, digest)
    target.chmod(0o444)  # interrupted after installation but before receipt
    receipt = stage.stage_checkpoint(source, target, digest)
    assert stage.stage_checkpoint(source, target, digest) == receipt
    assert stage.ready(target)["sha256"] == digest


def test_locked_job_runs_without_uv_or_training_packages(tmp_path):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is required for the locked environment integration test")
    script = Path(stage.__file__)
    root = tmp_path / "runtime"
    base = Path(sys.executable)
    prefix = prepare_environment(script, root, python=base, uv=Path(uv))
    assert prepare_environment(script, root, python=base, uv=Path(uv)) == prefix
    profile = script_profile(script, root, profile_id="cpu", variables={"PATH": "/bin"})
    assert profile.python == str(prefix / "bin/python")
    out = tmp_path / "run"
    args = ["-I", "-c", "import importlib.util,shutil; "
            "assert importlib.util.find_spec('torch') is None and shutil.which('uv') is None"]
    run = prepare_run(name="cpu", profile=profile, python_args=args,
                      cwd=str(tmp_path), run_dir=str(out))
    def admission(record, code=0):
        client = SimpleNamespace(read=AsyncMock(return_value=SimpleNamespace(
            exit_code=code, stdout=json.dumps(record), stderr="")))
        return asyncio.run(locked_runtime_blocker(client, run, python=sys.executable))
    assert "Waiting for prepared environment" in admission(None, 44)
    marker = json.loads((prefix / "ready.json").read_bytes())
    assert admission(marker) is None
    with pytest.raises(ValueError, match="lock_sha256"):
        admission({**marker, "lock_sha256": "0" * 64})
    stage_run(run)
    worker = subprocess.run(run.runner_argv(), check=True, text=True, capture_output=True)
    progress = [json.loads(line) for line in worker.stderr.splitlines() if line.startswith('{"kind": "preflight"')]
    assert [row["check"] for row in progress] == ["requirements", "uv_stage", "checks_passed"]
    proof = json.loads((out / "preflight.json").read_text())
    assert (proof["state"], proof["checks"]) == ("passed", ["uv_stage"])
    changed = tmp_path / "other.py"
    changed.write_text(script.read_text().replace('dependencies = []', 'dependencies = ["pytest"]'))
    Path(f"{changed}.lock").write_bytes(Path(f"{script}.lock").read_bytes())
    with pytest.raises(subprocess.CalledProcessError):
        prepare_environment(changed, root, python=base, uv=Path(uv))
    assert not Path(script_profile(changed, root, profile_id="other").python).exists()


@pytest.mark.parametrize("project", [False, True])
def test_sync_installs_the_locked_wheel_in_the_worker_interpreter(tmp_path, project, monkeypatch):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is required for the locked wheel integration test")
    wheel = tmp_path / "stage_probe-1.0-py3-none-any.whl"
    info = "stage_probe-1.0.dist-info"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("stage_probe.py", "VALUE = 31\n")
        archive.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: stage-probe\nVersion: 1.0\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in [*archive.namelist(), f"{info}/RECORD"]))
    script = tmp_path / "worker.py"
    script.write_text('# /// script\n# requires-python = ">=3.10"\n# dependencies = ["stage-probe"]\n'
                      f'# [tool.uv.sources]\n# stage-probe = {{ path = "{wheel.name}" }}\n# ///\n')
    target = ["--script", script]
    if project:
        script = tmp_path / "pyproject.toml"
        script.write_text('[project]\nname="worker"\nversion="0"\nrequires-python=">=3.10"\n'
                          'dependencies=["stage-probe"]\n[tool.uv]\npackage=false\n'
                          f'[tool.uv.sources]\nstage-probe={{ path="{wheel.name}" }}\n')
        target = ["--project", tmp_path]
    subprocess.run([uv, "lock", "--offline", *target, "--python", sys.executable], check=True)
    root = tmp_path / "release"
    cache = tmp_path / "package-cache"
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    prepared = prepare_environment(script, root, python=Path(sys.executable), uv=Path(uv))
    assert (cache / "CACHEDIR.TAG").is_file()
    profile = script_profile(script, root, profile_id="wheel")
    assert Path(profile.python) == prepared / "bin/python"
    subprocess.run([profile.python, "-I", "-c", "import stage_probe; assert stage_probe.VALUE == 31"], check=True)
