import numpy as np
import pytest

from functional_form_diagnostics import fit_common_scale_forms, summarize_form_selection


def test_power_curve_wins_when_all_forms_are_scored_on_native_scale():
    counts = np.array([20, 40, 80, 160, 320], dtype=float)
    values = 0.7 * counts ** 0.42 * np.array([1.00, 1.01, 0.99, 1.01, 1.00])
    result = fit_common_scale_forms(counts, values)
    assert result["criterion_scale"] == "original metric scale"
    assert result["fits"]["power"]["delta_aic"] == pytest.approx(0.0)
    assert result["fits"]["linear"]["delta_aic"] > 0
    assert result["fits"]["logarithmic"]["delta_aic"] > 0


def test_diagnostics_export_residuals_predictions_and_aicc_for_every_form():
    counts = np.array([10, 20, 40, 80, 160], dtype=float)
    result = fit_common_scale_forms(counts, 2.0 + 0.02 * counts)
    for fit in result["fits"].values():
        assert len(fit["predictions"]) == len(counts)
        assert len(fit["residuals"]) == len(counts)
        assert np.isfinite(fit["aic_native_scale"])
        assert np.isfinite(fit["aicc_native_scale"])


def test_diagnostics_reject_nonpositive_metric_values():
    with pytest.raises(ValueError, match="positive finite"):
        fit_common_scale_forms(np.array([10, 20, 40, 80]), np.array([1.0, 0.0, 2.0, 3.0]))

def test_form_summary_reports_aicc_winners_and_delta_distributions():
    curves = []
    for winner in ("power", "power", "logarithmic"):
        fits = {}
        for form in ("power", "linear", "logarithmic"):
            delta = 0.0 if form == winner else 2.0
            fits[form] = {
                "aicc_native_scale": delta,
                "delta_aic": delta + 0.5,
                "delta_aicc": delta,
            }
        curves.append({"fits": fits})
    delta_aic, delta_aicc, winners = summarize_form_selection(curves)
    assert winners == {"power": 2, "linear": 0, "logarithmic": 1}
    assert delta_aicc["power"]["median"] == 0.0
    assert delta_aic["linear"]["median"] == 2.5
