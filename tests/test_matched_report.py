import hashlib
import json

import pytest

from koochak.storage.artifact import DeclaredOutput, publish_artifact
from koochak.storage.matched import MatchedReport, audit_milestone, verify_report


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
    a, b = (DeclaredOutput(key, str(tmp_path / key)) for key in ["a", "b"])
    protocols = {"a": "b" * 64, "b": "c" * 64}

    def audit(**kwargs):
        reports = tuple(MatchedReport(o, protocols[o.artifact_id], control, control_hash) for o in (a, b))
        return audit_milestone(reports, checkpoint_sha256="a" * 64, **kwargs)

    assert audit()["state"] == "waiting"
    for output in (a, b):
        identity = dict(checkpoint_sha256="a" * 64, protocol_sha256=protocols[output.artifact_id],
                        saved_control_sha256=control_hash)
        (tmp_path / output.artifact_id).write_text(json.dumps(identity))
        publish_artifact(output)
        if output is a:
            partial = audit(failures={"b": "Time limit"})
            assert partial["state"] == "partial" and partial["verified"] == 1
            assert partial["reports"]["b"] == {"state": "failed", "reason": "Time limit"}
    assert audit()["state"] == "complete"
    protocols["b"] = protocols["a"]
    assert "protocol_sha256" in audit()["reports"]["b"]["reason"]
    protocols["b"] = "c" * 64
    control.write_bytes(b"another planned control")
    control_hash = hashlib.sha256(control.read_bytes()).hexdigest()
    mismatched = audit()
    assert mismatched["state"] == "failed"
    assert all("saved_control_sha256" in row["reason"] for row in mismatched["reports"].values())
    control.write_bytes(b"replaced")
    assert audit()["state"] == "failed"
