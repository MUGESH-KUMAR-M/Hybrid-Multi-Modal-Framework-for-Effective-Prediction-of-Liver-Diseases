"""HCC-TACE-Seg external cohort: inputs never carry outcomes; outcomes stay sealed; the frozen bundle is unchanged."""
import hashlib
import json
from pathlib import Path

import pytest

from src.hcc import tcia

REPO = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not tcia.INPUTS_CSV.exists(), reason="HCC-TACE-Seg clinical table not downloaded")


@needs_data
def test_files_match_recorded_checksums():
    assert all(tcia.verify_files().values())


@needs_data
def test_inputs_have_no_outcome_or_response_columns():
    d = tcia.load_tcia_inputs()
    assert len(d) == 105
    assert not [c for c in d.columns if c in tcia.TCIA_FORBIDDEN_AS_INPUT or c.startswith("c_")]
    assert d.child_pugh_bc.notna().all() and d.multifocal.notna().all() and d.afp_ng_ml.notna().all()


def test_outcomes_are_sealed_by_default():
    with pytest.raises(PermissionError):
        tcia.load_tcia_outcomes()


def test_transport_bundle_is_frozen():
    b = REPO / "results/hcc_tace/transport_cox_bundle.json"
    if not b.exists():
        pytest.skip("bundle not built")
    want = json.loads((REPO / "config/frozen_bundles.json").read_text())["transport_cox_bundle.json"]
    assert hashlib.sha256(b.read_bytes()).hexdigest() == want
