from plot_scale_diagnostics import SCALE_SPECS, extract_rows, plot_scale_diagnostics


def _payload():
    families = []
    for dataset in ("METR-LA", "PeMS-Bay"):
        for model in ("dcrnn", "gwn"):
            families.append({
                "dataset": dataset,
                "model_kind": model,
                "curve_count": 25,
                "metrics": {
                    metric: {"estimate": 0.1, "ci_low": 0.08, "ci_high": 0.12}
                    for metric, _, _ in SCALE_SPECS
                },
            })
    return {"families": families}


def test_extracts_all_scale_family_combinations():
    rows = extract_rows(_payload())
    assert len(rows) == 4 * len(SCALE_SPECS)
    assert {row["statistic"] for row in rows} == {"SD", "IQR", "MAD", "Q05--95"}


def test_writes_vector_and_raster_outputs(tmp_path):
    output = tmp_path / "scales.pdf"
    plot_scale_diagnostics(_payload(), output)
    assert output.stat().st_size > 1_000
    assert output.with_suffix(".png").stat().st_size > 1_000
