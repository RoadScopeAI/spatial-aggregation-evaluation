import pytest

from run_revision_analysis import (
    CAPACITY_CONFIGS,
    CAPACITY_PARTITION,
    CAPACITY_SEEDS,
    COMMON_BOOTSTRAP_SEEDS,
    FIXED_BOOTSTRAP_SEEDS,
    PRIMARY_DIRECTORIES,
    capacity_source_files,
    require_complete,
)


def test_dataset_backbone_bootstrap_seed_registry_is_explicit_and_complete():
    assert FIXED_BOOTSTRAP_SEEDS == {
        ("METR-LA", "dcrnn"): 1800,
        ("METR-LA", "gwn"): 1801,
        ("PeMS-Bay", "dcrnn"): 1802,
        ("PeMS-Bay", "gwn"): 1803,
    }
    assert set(FIXED_BOOTSTRAP_SEEDS) == set(PRIMARY_DIRECTORIES)
    assert COMMON_BOOTSTRAP_SEEDS == {"METR-LA": 1900, "PeMS-Bay": 1901}
    assert set(CAPACITY_CONFIGS) == {"metr_la_dcrnn_h96", "pems_bay_dcrnn_h96"}
    assert CAPACITY_SEEDS == (0, 1)


def test_capacity_auxiliary_sources_are_exact_and_reject_extras(tmp_path):
    config = CAPACITY_CONFIGS["metr_la_dcrnn_h96"]
    directory = tmp_path / config["alternative"]
    directory.mkdir()
    for support in config["supports"]:
        for seed in CAPACITY_SEEDS:
            stem = f"{config['dataset']}_{CAPACITY_PARTITION}_dcrnn_observed_k{support}_seed{seed}"
            for suffix in ("result", "history", "audit"):
                (directory / f"{stem}.{suffix}.json").write_text("{}")
    assert len(capacity_source_files(tmp_path, config)) == 18
    (directory / "unexpected.result.json").write_text("{}")
    with pytest.raises(RuntimeError, match="unexpected"):
        capacity_source_files(tmp_path, config)


def test_completion_gate_accepts_only_valid_report():
    require_complete("toy", {
        "valid": True, "complete_cells": 10, "expected_cells": 10,
        "missing_count": 0, "malformed_count": 0,
    })


def test_completion_gate_rejects_missing_cells():
    with pytest.raises(RuntimeError, match="complete=9/10"):
        require_complete("toy", {
            "valid": False, "complete_cells": 9, "expected_cells": 10,
            "missing_count": 1, "malformed_count": 0,
        })


def test_completion_gate_reports_duplicates():
    with pytest.raises(RuntimeError, match="duplicates=1"):
        require_complete("toy", {
            "valid": False, "complete_cells": 10, "expected_cells": 10,
            "missing_count": 0, "duplicate_count": 1, "malformed_count": 0,
        })
