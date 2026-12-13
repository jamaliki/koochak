import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from koochak.jobs import prepare_run, stage_run
from koochak.jobs.uv_stage import prepare_environment, script_profile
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
    target.write_bytes(b"weights")  # interrupted after installation but before receipt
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
    stage_run(run)
    subprocess.run(run.runner_argv(), check=True)
    proof = json.loads((out / "preflight.json").read_text())
    assert (proof["state"], proof["checks"]) == ("passed", ["uv_stage"])
    changed = tmp_path / "other.py"
    changed.write_text(script.read_text().replace('dependencies = []', 'dependencies = ["pytest"]'))
    Path(f"{changed}.lock").write_bytes(Path(f"{script}.lock").read_bytes())
    with pytest.raises(subprocess.CalledProcessError):
        prepare_environment(changed, root, python=base, uv=Path(uv))
    assert not Path(script_profile(changed, root, profile_id="other").python).exists()
