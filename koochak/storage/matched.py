"""Check a JSON eval report against the run plan and the producer's receipt."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path

from .artifact import DeclaredOutput, artifact_manifest_path, validate_artifact
from .immutable import read_stable_regular_file


def verify_report(output: DeclaredOutput, *, checkpoint_sha256: str, protocol_sha256: str,
                  saved_control_sha256: str | None = None) -> str:
    """Return the SHA of the bytes that match the identities in the plan."""
    if output.kind != "file":
        raise ValueError("A matched report must be a JSON file")
    expected = dict(checkpoint_sha256=checkpoint_sha256, protocol_sha256=protocol_sha256)
    if saved_control_sha256 is not None:
        expected["saved_control_sha256"] = saved_control_sha256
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


@dataclass(frozen=True)
class MatchedReport:
    output: DeclaredOutput
    protocol_sha256: str
    saved_control: Path
    saved_control_sha256: str


def audit_milestone(reports: tuple[MatchedReport, ...], *, checkpoint_sha256: str,
                    failures: dict[str, str] | None = None) -> dict:
    """Audit only the expected reports. Run on new evidence or request, not on every scheduler poll."""
    ids = {report.output.artifact_id for report in reports}
    failures = failures or {}
    if not ids or len(ids) != len(reports) or failures.keys() - ids:
        raise ValueError("Expected distinct reports and failures only for planned reports")
    rows, controls = {}, {}
    for report in reports:
        output = report.output
        identifier = output.artifact_id
        try:
            if report.saved_control not in controls:
                controls[report.saved_control] = hashlib.sha256(read_stable_regular_file(report.saved_control)).hexdigest()
            if controls[report.saved_control] != report.saved_control_sha256:
                raise ValueError(f"Saved control differs from the run plan: {report.saved_control}")
            try:
                Path(artifact_manifest_path(output.path)).lstat()
            except FileNotFoundError:
                rows[identifier] = ({"state": "failed", "reason": failures[identifier]} if identifier in failures else
                                    {"state": "waiting", "reason": f"Awaiting report publication: {output.path}"})
                continue
            digest = verify_report(output, checkpoint_sha256=checkpoint_sha256,
                                   protocol_sha256=report.protocol_sha256, saved_control_sha256=report.saved_control_sha256)
            rows[identifier] = dict(state="complete", sha256=digest, checkpoint_sha256=checkpoint_sha256,
                                    protocol_sha256=report.protocol_sha256, saved_control_sha256=report.saved_control_sha256)
        except (ValueError, OSError) as exc:
            rows[identifier] = {"state": "failed", "reason": str(exc)}
    count = sum(row["state"] == "complete" for row in rows.values())
    if count == len(reports):
        state = "complete"
    elif count:
        state = "partial"
    else:
        state = "failed" if any(row["state"] == "failed" for row in rows.values()) else "waiting"
    return dict(state=state, verified=count, expected=len(reports), reports=rows)
