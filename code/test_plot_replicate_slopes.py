from pathlib import Path

import pytest

from plot_replicate_slopes import METRICS, plot_replicate_slopes, validate_payload


def _payload(curve_count=25):
    families = []
    for dataset in ("METR-LA", "PeMS-Bay"):
        for model in ("dcrnn", "gwn"):
            metrics = {}
            for index, (metric, _) in enumerate(METRICS):
                estimate = 0.1 + 0.05 * index
                metrics[metric] = {
                    "curve_slopes": [estimate + 0.001 * i for i in range(curve_count)],
                    "estimate": estimate,
                    "ci_low": estimate - 0.01,
                    "ci_high": estimate + 0.01,
                }
            families.append({
                "dataset": dataset,
                "model_kind": model,
                "partition_ids": [f"h{i}" for i in range(5)],
                "training_seeds": list(range(5)),
                "metrics": metrics,
            })
    return {"families": families}


def test_plot_requires_complete_5x5_replicates(tmp_path: Path):
    output = tmp_path / "replicates.pdf"
    plot_replicate_slopes(_payload(), output)
    assert output.is_file() and output.stat().st_size > 0
    assert output.with_suffix(".png").is_file()


def test_plot_rejects_incomplete_curve_list():
    with pytest.raises(ValueError, match="25 finite"):
        validate_payload(_payload(curve_count=24))
