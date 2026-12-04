import pytest

from analyze_multiset_fixed_task import analyze_multiset_fixed_task
from test_analyze_multiset_fixed_task import _records
from plot_revision_controls import plot_fixed_target_matrix, plot_fixed_target_trend_replicates


def test_fixed_target_plot_writes_pdf(tmp_path):
    payload = analyze_multiset_fixed_task(
        _records(), contexts=[10, 20, 40, 80, 100], n_bootstrap=20,
    )
    output = tmp_path / "fixed.pdf"
    plot_fixed_target_matrix({
        "metr_la_dcrnn": payload,
        "metr_la_gwn": payload,
        "pems_bay_dcrnn": payload,
        "pems_bay_gwn": payload,
    }, output)
    assert output.is_file()
    assert output.stat().st_size > 1_000
def test_fixed_target_plot_accepts_reversed_payload_order(tmp_path):
    payload = analyze_multiset_fixed_task(
        _records(), contexts=[10, 20, 40, 80, 100], n_bootstrap=20,
    )
    output = tmp_path / "fixed_reversed.pdf"
    plot_fixed_target_matrix({
        "pems_bay_gwn": payload,
        "pems_bay_dcrnn": payload,
        "metr_la_gwn": payload,
        "metr_la_dcrnn": payload,
    }, output)
    assert output.is_file()
    assert output.stat().st_size > 1_000

def test_fixed_target_trend_replicate_plot_requires_complete_cartesian_slopes(tmp_path):
    payload = analyze_multiset_fixed_task(
        _records(), contexts=[10, 20, 40, 80, 100], n_bootstrap=20,
    )
    payloads = {
        "metr_la_dcrnn": payload,
        "metr_la_gwn": payload,
        "pems_bay_dcrnn": payload,
        "pems_bay_gwn": payload,
    }
    output = tmp_path / "fixed_trend_replicates.pdf"
    plot_fixed_target_trend_replicates(payloads, output)
    assert output.is_file()
    assert output.stat().st_size > 1_000

    payload["contrasts"]["identity"]["crossed_log_context_trend"]["paired_records"].pop()
    with pytest.raises(ValueError, match="Cartesian mismatch"):
        plot_fixed_target_trend_replicates(payloads, tmp_path / "invalid.pdf")