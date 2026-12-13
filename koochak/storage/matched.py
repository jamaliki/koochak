"""Check a JSON eval report against the run plan and the producer's receipt."""

from __future__ import annotations

import hashlib
import json
import re

from .artifact import DeclaredOutput, validate_artifact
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
