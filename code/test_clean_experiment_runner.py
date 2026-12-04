import json
import numpy as np

from clean_experiment_runner import AggregationResult, _nodewise_relative_mae, write_aggregation_result, write_training_history


def test_nodewise_relative_mae_uses_declared_node_weights():
    pred = np.array([[[2., 2.]]])
    truth = np.zeros_like(pred)
    score = _nodewise_relative_mae(pred, truth, np.array([1., 4.]), np.array([1., 3.]))
    # normalized node errors are 2 and .5, weighted average is .875
    assert np.isclose(score, .875)


def test_aggregation_result_writer_emits_parseable_json(tmp_path):
    result = AggregationResult(
        dataset="toy", support_count=2, partition_id="nested", training_seed=0,
        model_kind="dcrnn", graph_variant="observed", aggregation="mean",
        raw_mae_equal=1.0, raw_mae_size_weighted=1.0,
        persistence_mae_equal=2.0, historical_mean_mae_equal=3.0,
        seasonal_naive_mae_equal=4.0, persistence_relative_mae=.5,
        pooled_std_relative_mae=.2, pooled_iqr_relative_mae=.3, pooled_mad_relative_mae=.4,
        pooled_q05_q95_relative_mae=.5, node_std_relative_mae=.6, node_iqr_relative_mae=.7,
        node_mad_relative_mae=.8, node_q05_q95_relative_mae=.9,
        best_epoch=1, stopped_epoch=1, train_wall_time_sec=.1,
    )
    path = tmp_path / "result.json"
    write_aggregation_result(path, result)
    assert json.load(path.open())["dataset"] == "toy"

def test_training_history_writer_emits_epoch_losses(tmp_path):
    history = type("History", (), {
        "train_loss": [1.0, .5],
        "validation_loss": [1.2, .6],
        "best_epoch": 2,
        "stopped_epoch": 2,
    })()
    path = tmp_path / "history.json"
    write_training_history(path, history)
    payload = json.load(path.open())
    assert payload["validation_loss"] == [1.2, .6]
    assert payload["best_epoch"] == 2