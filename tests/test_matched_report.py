import hashlib
import json

import pytest

from koochak.storage.artifact import DeclaredOutput, publish_artifact
from koochak.storage.matched import audit_milestone, verify_report


def test_verify_report_binds_the_checked_bytes_to_the_plan(tmp_path):
    file = tmp_path / "report.json"
    declaration = DeclaredOutput("eval/frozen", str(file))
    identity = dict(checkpoint_sha256="a" * 64, protocol_sha256="b" * 64)
    content = json.dumps(identity).encode()
    file.write_bytes(content)
    publish_artifact(declaration)
    assert verify_report(declaration, **identity) == hashlib.sha256(content).hexdigest()
    for key in identity:
        with pytest.raises(ValueError, match=key):
            verify_report(declaration, **{**identity, key: "c" * 64})
    file.write_bytes(content + b" ")
    with pytest.raises(ValueError, match="bytes differ"):
        verify_report(declaration, **identity)


def test_partial_reports_do_not_replay_the_control_or_healthy_panel(tmp_path):
    control = tmp_path / "saved.json"
    control.write_bytes(b"saved control")
    control_hash = hashlib.sha256(control.read_bytes()).hexdigest()
    identity = dict(checkpoint_sha256="a" * 64, protocol_sha256="b" * 64)
    a, b = (DeclaredOutput(key, str(tmp_path / key)) for key in ["a", "b"])

    def audit(**kwargs):
        return audit_milestone((a, b), **identity, saved_control=control, control_sha256=control_hash, **kwargs)

    assert audit()["state"] == "waiting"
    for output in (a, b):
        (tmp_path / output.artifact_id).write_text(json.dumps(identity))
        publish_artifact(output)
        if output is a:
            partial = audit(failures={"b": "Time limit"})
            assert partial["state"] == "partial" and partial["verified"] == 1
            assert partial["reports"]["b"] == {"state": "failed", "reason": "Time limit"}
    assert audit()["state"] == "complete"
    control.write_bytes(b"replaced")
    assert audit()["state"] == "failed"
