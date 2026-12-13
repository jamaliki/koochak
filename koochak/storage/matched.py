"""Check a JSON eval report against the run plan and the producer's receipt."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .artifact import DeclaredOutput, artifact_manifest_path, validate_artifact
from .immutable import read_stable_regular_file


def verify_report(output: DeclaredOutput, *, checkpoint_sha256: str, protocol_sha256: str) -> str:
    """Return the SHA of the checked bytes. Supply both expected SHAs from the plan."""
    if output.kind != "file":
        raise ValueError("A matched report must be a JSON file")
    expected = dict(checkpoint_sha256=checkpoint_sha256, protocol_sha256=protocol_sha256)
    for key, digest in expected.items():
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Expected a SHA256 for {key}")
    receipt = validate_artifact(output)
    payload = read_stable_regular_file(output.path)
    observed = hashlib.sha256(payload).hexdigest()
    if observed != receipt["sha256"]:
        raise ValueError("Report bytes changed during verification")
    report = json.loads(payload)
    for key, digest in expected.items():
        if not isinstance(report, dict) or report.get(key) != digest:
            raise ValueError(f"Report {key} differs from the run plan")
    return observed


def audit_milestone(outputs: tuple[DeclaredOutput, ...], *, checkpoint_sha256: str, protocol_sha256: str,
                    saved_control: Path, control_sha256: str, failures: dict[str, str] | None = None) -> dict:
    """Audit only the expected reports. Run on new evidence or request, not on every scheduler poll."""
    ids = {output.artifact_id for output in outputs}
    failures = failures or {}
    if not ids or len(ids) != len(outputs) or failures.keys() - ids:
        raise ValueError("Expected distinct reports and failures only for planned reports")
    rows = {}
    try:
        checked = hashlib.sha256(read_stable_regular_file(saved_control)).hexdigest()
        if checked != control_sha256:
            raise ValueError("Saved control differs from the run plan")
        control = {"state": "complete", "sha256": checked}
    except (ValueError, OSError) as exc:
        control = {"state": "failed", "reason": str(exc)}
    for output in outputs:
        identifier = output.artifact_id
        try:
            Path(artifact_manifest_path(output.path)).lstat()
            digest = verify_report(output, checkpoint_sha256=checkpoint_sha256, protocol_sha256=protocol_sha256)
            rows[identifier] = {"state": "complete", "sha256": digest}
        except FileNotFoundError:
            if identifier in failures:
                rows[identifier] = {"state": "failed", "reason": failures[identifier]}
            else:
                rows[identifier] = {"state": "waiting", "reason": f"Awaiting report publication: {output.path}"}
        except (ValueError, OSError) as exc:
            rows[identifier] = {"state": "failed", "reason": str(exc)}
    count = sum(row["state"] == "complete" for row in rows.values())
    if control["state"] == "failed":
        state = "failed"
    elif count == len(outputs):
        state = "complete"
    elif count:
        state = "partial"
    else:
        state = "failed" if any(row["state"] == "failed" for row in rows.values()) else "waiting"
    return dict(state=state, verified=count, expected=len(outputs), control=control, reports=rows)
