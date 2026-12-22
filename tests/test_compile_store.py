"""A job starts with the kernels earlier jobs compiled, and never shares a cache file with a running one."""

import json
import os
import sys
from pathlib import Path

import pytest

from koochak.jobs import (
    EnvironmentProfile,
    compile_store,
    prepare_run,
    runner,
    stage_run,
)
from koochak.jobs.compile_store import CompileStore


def compile_kernel(folder, key, content="cubin"):
    """Write one entry the way Triton's file cache does, with absolute paths in its group file."""
    entry = Path(folder) / key
    entry.mkdir(parents=True)
    (entry / "k.cubin").write_text(content)
    (entry / "k.json").write_text("{}")
    (entry / "lock").touch()
    paths = {name: str(entry / name) for name in ("k.cubin", "k.json")}
    (entry / "__grp__k.json").write_text(json.dumps({"child_paths": paths}))


def job(store, *keys):
    """Restore, compile ``keys``, publish; returns the report and the group files the job could read."""
    kernels = CompileStore(str(store))
    try:
        kernels.restore()
        triton = Path(kernels.variables["TRITON_CACHE_DIR"])
        found = {}
        for group in triton.glob("*/__grp__k.json"):
            paths = json.loads(group.read_text())["child_paths"]
            assert all(Path(value).parent == group.parent for value in paths.values())
            found[group.parent.name] = Path(paths["k.cubin"]).read_text()
        for key in keys:
            compile_kernel(triton, key, "cubin " + key)
        kernels.publish()
        return kernels.report, found, kernels.local
    finally:
        kernels.close()


def test_a_later_job_reads_earlier_kernels_from_its_own_folder(tmp_path):
    store = tmp_path / "store"
    report, found, first = job(store, "a", "b")
    assert found == {} and report["published"]["new_files"] == 6 and not first.exists()
    assert (store.stat().st_mode & 0o777) == 0o700
    report, found, second = job(store, "c")
    assert found == {"a": "cubin a", "b": "cubin b"} and second != first
    assert report["restored"]["files"] == 6 and report["published"]["new_files"] == 3
    report, found, _ = job(store)
    assert set(found) == {"a", "b", "c"} and report["published"]["new_files"] == 0
    assert len(list(store.iterdir())) == 2   # nothing new publishes nothing, and no partial file stays


def test_jobs_that_overlap_keep_each_others_kernels(tmp_path):
    one, two = CompileStore(str(tmp_path / "s")), CompileStore(str(tmp_path / "s"))
    for kernels, key in ((one, "a"), (two, "b")):
        kernels.restore()
        compile_kernel(kernels.variables["TRITON_CACHE_DIR"], key, key)
    for kernels in (one, two):
        kernels.publish()
        kernels.close()
    assert set(job(tmp_path / "s")[1]) == {"a", "b"}


@pytest.mark.parametrize("damage", [lambda data: data[: len(data) // 2], lambda data: data[:-1] + b"x", lambda data: b""])
def test_a_damaged_archive_costs_only_its_own_kernels(tmp_path, damage):
    store = tmp_path / "store"
    job(store, "a")
    broken = next(store.glob("*.tar"))
    job(store, "b")
    broken.write_bytes(damage(broken.read_bytes()))
    report, found, _ = job(store, "c")
    assert set(found) == {"b"} and broken.name in report["restored"]["skipped"][0]
    assert set(job(store)[1]) == {"b", "c"}


def test_many_archives_become_one_without_losing_another_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(compile_store, "MAX_ARCHIVES", 3)
    store = tmp_path / "store"
    for key in "abc":
        job(store, key)
    slow = CompileStore(str(store))
    slow.restore()
    job(store, "meanwhile")
    assert len(list(store.glob("*.tar"))) == 1
    compile_kernel(slow.variables["TRITON_CACHE_DIR"], "late")
    slow.publish()
    slow.close()
    assert set(job(store)[1]) == {"a", "b", "c", "meanwhile", "late"}


def test_a_full_store_still_serves_but_takes_no_more(tmp_path, monkeypatch):
    store = tmp_path / "store"
    job(store, "a")
    monkeypatch.setattr(compile_store, "MAX_BYTES", 1)
    report, found, _ = job(store, "b")
    assert set(found) == {"a"} and report["published"]["full"] and len(list(store.glob("*.tar"))) == 1


def test_a_failed_unpack_leaves_no_partial_kernel(tmp_path, monkeypatch):
    store = tmp_path / "store"
    job(store, "a")

    def disk_full(bundle, path, **_):
        (Path(path) / "triton/a").mkdir(parents=True)
        (Path(path) / "triton/a/k.cubin").write_text("cu")
        raise OSError(28, "No space left on device")

    kernels = CompileStore(str(store))
    with monkeypatch.context() as patch:
        patch.setattr("tarfile.TarFile.extractall", disk_full)
        kernels.restore()
    assert "No space" in kernels.report["restored"]["skipped"][0]
    assert not [path for path in kernels.local.rglob("*") if path.is_file()]
    kernels.close()


def test_an_unusable_store_does_not_fail_the_job(tmp_path):
    (tmp_path / "file").write_text("")
    report, found, _ = job(tmp_path / "file/store", "a")
    assert found == {} and "error" in report and "error" in report["published"]


WORKLOAD = """
import json, os, pathlib, sys
folder = pathlib.Path(os.environ["TRITON_CACHE_DIR"])
assert str(folder.parent) == str(pathlib.Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).parent)
pathlib.Path("seen").write_text(json.dumps(sorted(p.name for p in folder.iterdir())))
(folder / sys.argv[1]).mkdir(); (folder / sys.argv[1] / "k.cubin").write_text("x")
sys.exit(int(sys.argv[2]))
"""


def run(tmp_path, name, code=0, store=True):
    folder = tmp_path / name
    folder.mkdir()
    variables = {"PATH": "/usr/bin:/bin", "TRITON_CACHE_DIR": str(folder), "TORCHINDUCTOR_CACHE_DIR": str(folder)}
    if store:
        variables["KOOCHAK_COMPILE_STORE"] = str(tmp_path / "store")
    prepared = prepare_run(name=name, profile=EnvironmentProfile("store-test", sys.executable, variables=variables),
                           python_args=["-c", WORKLOAD, name, str(code)], cwd=str(folder), run_dir=str(folder / "run"))
    stage_run(prepared)
    old = dict(os.environ)
    try:
        assert runner.execute_manifest(prepared.manifest_path, prepared.manifest_sha256) == code
    finally:
        os.environ.clear()
        os.environ.update(old)
    return json.loads((folder / "seen").read_text()), json.loads((folder / "run/preflight.json").read_text())


def test_the_runner_gives_each_job_its_folder_and_records_what_it_reused(tmp_path):
    seen, result = run(tmp_path, "failed", code=3)   # it may have been stopped while writing a library
    assert seen == [] and result["state"] == "failed" and "published" not in result["compile_store"]
    seen, result = run(tmp_path, "one")
    assert seen == [] and result["compile_store"]["published"]["new_files"] == 1
    seen, result = run(tmp_path, "two")
    assert seen == ["one"] and result["compile_store"]["restored"]["files"] == 1
    assert result["state"] == "passed"


def test_a_profile_without_a_store_keeps_its_own_folders(tmp_path):
    seen, result = run(tmp_path, "plain", store=False)
    assert "plain" not in seen and "compile_store" not in result
