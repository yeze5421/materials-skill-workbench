"""Regression coverage for model dispatch and early backend failures."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_uppercase_mace_uses_mace_adapter(monkeypatch, tmp_path):
    import adapters
    import adapters.mace

    seen = {}

    class FakeMACE:
        def __init__(self, model, workdir):
            seen.update(model)

    monkeypatch.setattr(adapters.mace, "MACEAdapter", FakeMACE)
    adapters.create_adapter({"type": "MACE", "backend": "mace_torch"}, tmp_path)
    assert seen["type"] == "mace"


def test_preflight_reports_backend_failure(monkeypatch):
    from mlip_compare_lib import prediction
    from mlip_compare_lib.config import ConfigError
    from run_compare_job import check_backends

    def fail(model, workdir, config):
        raise ImportError("missing mace-torch")

    monkeypatch.setattr(prediction, "_construct_adapter", fail)
    with pytest.raises(ConfigError, match="missing mace-torch"):
        check_backends({"models": [{"id": "example"}]})
