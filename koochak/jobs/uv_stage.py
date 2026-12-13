"""Prepare locked script environments before submitting their workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from ..storage.immutable import write_immutable_file


def _digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _inputs(script: Path) -> dict[str, str]:
    lock = script.with_name("uv.lock") if script.name == "pyproject.toml" else Path(f"{script}.lock")
    return {"script_sha256": _digest(script), "lock_sha256": _digest(lock)}


def _prefix(root: Path, inputs: dict[str, str]) -> Path:
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return root.absolute() / key


def prepare_environment(script: Path, root: Path, *, python: Path, uv: Path) -> Path:
    """Install from the lock once. Use a separate root for each host ABI and toolchain."""
    if not python.is_absolute() or not uv.is_absolute():
        raise ValueError("Specify absolute paths for Python and uv")
    script = script.resolve(strict=True)
    inputs = _inputs(script)
    release = _prefix(root, inputs)
    version = subprocess.check_output([python, "-I", "-VV"], text=True).strip()
    recipe = {**inputs, "base_python": str(python), "python_version": version,
              "uv": subprocess.check_output([uv, "--version"], text=True).strip()}
    marker = release / "ready.json"
    if not release.is_symlink() and not release.exists():
        release.parent.mkdir(parents=True, exist_ok=True)
        build = Path(tempfile.mkdtemp(prefix=".build-", dir=release.parent))
        try:
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(("UV_", "PYTHON", "PIP_", "CONDA_"))
                   and key != "VIRTUAL_ENV"}
            if cache := os.environ.get("UV_CACHE_DIR"):
                if not Path(cache).is_absolute():
                    raise ValueError("UV_CACHE_DIR must be an absolute path")
                env["UV_CACHE_DIR"] = cache
            env["VIRTUAL_ENV"] = str(build)
            common = ["--no-config", "--no-python-downloads", "--python", str(python)]
            subprocess.run([uv, "venv", *common, str(build)], check=True, env=env)
            target = (["--project", script.parent, "--no-install-project"] if script.name == "pyproject.toml"
                      else ["--script", script])
            subprocess.run([uv, "sync", *common, *target, "--active", "--locked",
                            "--no-build", "--no-editable"], check=True, env=env)
            if _inputs(script) != inputs:
                raise ValueError("Script or lock changed during installation")
            write_immutable_file(build / marker.name, json.dumps(recipe, sort_keys=True).encode())
            try:
                release.symlink_to(build.name, target_is_directory=True)
            except FileExistsError:
                shutil.rmtree(build)
        except BaseException:
            if not release.is_symlink() or release.resolve() != build:
                shutil.rmtree(build, ignore_errors=True)
            raise
    if json.loads(marker.read_text()) != recipe or not os.access(release / "bin/python", os.X_OK):
        raise ValueError(f"Runtime differs from the requested build: {release}")
    return release


def script_profile(script: Path, root: Path, *, profile_id: str, variables=None, **requirements):
    """Plan locally using the worker's absolute release root. No uv process runs on the worker."""
    return locked_profile(root, **_inputs(script), profile_id=profile_id, variables=variables, **requirements)


def locked_profile(root: Path, *, script_sha256: str, lock_sha256: str, profile_id: str,
                   variables=None, **requirements):
    """Build the same profile from a pinned recipe when the target lock lives on another host."""
    from .profile import EnvironmentProfile

    if not root.is_absolute():
        raise ValueError("The worker runtime root must be absolute")
    inputs = dict(script_sha256=script_sha256, lock_sha256=lock_sha256)
    if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in inputs.values()):
        raise ValueError("A locked profile requires two SHA256 digests")
    release = _prefix(root, inputs)
    values = dict(variables or {})
    values["KOOCHAK_UV_SCRIPT_SHA256"] = inputs["script_sha256"]
    values["KOOCHAK_UV_LOCK_SHA256"] = inputs["lock_sha256"]
    values["PATH"] = f"{release}/bin:" + values.get("PATH", "/usr/bin:/bin")
    files = (*requirements.pop("files", ()), str(release / "ready.json"))
    preflight = ("uv_stage", *requirements.pop("preflight", ()))
    return EnvironmentProfile(profile_id, str(release / "bin/python"), values, files=files,
                              preflight=preflight, **requirements)


def check_runtime() -> None:
    """Check the worker's active venv against its launch manifest."""
    import sys

    record = json.loads((Path(sys.prefix) / "ready.json").read_text())
    for key in ("script_sha256", "lock_sha256"):
        if record.get(key) != os.environ[f"KOOCHAK_UV_{key.upper()}"]:
            raise ValueError(f"The uv environment differs from the launch manifest: {key}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("script", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--uv", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_environment(args.script, args.root, python=args.python, uv=args.uv))


if __name__ == "__main__":
    main()
