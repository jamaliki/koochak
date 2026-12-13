import hashlib
import json

import pytest

from koochak.storage.artifact import DeclaredOutput, publish_artifact
from koochak.storage.matched import verify_report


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
