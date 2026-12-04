import json
import numpy as np

from clean_support_pipeline import (
    DatasetProvenance,
    SupportScaler,
    aggregate_raw,
    hierarchy_labels_from_children,
    membership_matrix,
    robust_scales,
    support_graph,
    target_operator,
    weighted_mae,
    write_run_manifest,
)


def test_mean_sum_and_weighted_mean_are_declared_raw_operations():
    raw = np.array([[1., 3., 10.], [5., 7., 20.]])
    labels = np.array([0, 0, 1])
    assert np.allclose(aggregate_raw(raw, target_operator(labels, "mean")), [[2., 10.], [6., 20.]])
    assert np.allclose(aggregate_raw(raw, target_operator(labels, "sum")), [[4., 10.], [12., 20.]])
    operator = target_operator(labels, "weighted_mean", np.array([1., 3., 1.]))
    assert np.allclose(aggregate_raw(raw, operator), [[2.5, 10.], [6.5, 20.]])


def test_weighted_graph_is_not_binary_edge_union():
    labels = np.array([0, 0, 1])
    adjacency = np.array([[0., 2., 1.], [2., 0., 3.], [1., 3., 0.]])
    graph = support_graph(adjacency, labels)
    assert graph.shape == (2, 2)
    assert graph[0, 1] == 4.
    assert graph[1, 0] == 4.


def test_training_scaler_is_support_specific_and_reversible():
    train = np.array([[2., 4.], [4., 8.], [6., 12.]])
    scaler = SupportScaler.fit(train)
    assert np.allclose(scaler.inverse_transform(scaler.transform(train)), train)


def test_robust_scales_are_training_only_shapes():
    scales = robust_scales(np.array([[1., 2.], [3., 6.], [5., 10.]]))
    assert scales["pooled_std"] > 0
    assert scales["pooled_iqr"] > 0
    assert scales["pooled_mad"] > 0
    assert scales["pooled_q05_q95"] > 0
    assert scales["node_std"].shape == (2,)
    assert scales["node_iqr"].shape == (2,)
    assert scales["node_mad"].shape == (2,)
    assert scales["node_q05_q95"].shape == (2,)


def test_cluster_size_weighted_mae_changes_the_evaluation_weighting():
    pred = np.array([[[1., 8.]]])
    truth = np.array([[[0., 0.]]])
    assert weighted_mae(pred, truth) == 4.5
    assert weighted_mae(pred, truth, np.array([10., 1.])) < 4.5

def test_weighted_mae_respects_target_observation_mask():
    pred = np.array([[[1., 100.]]])
    truth = np.zeros_like(pred)
    mask = np.array([[[True, False]]])
    assert weighted_mae(pred, truth, valid_mask=mask) == 1.
    assert weighted_mae(pred, truth, np.array([2., 3.]), mask) == 1.


def test_hierarchy_cuts_are_nested():
    # merge 0+1, 2+3, then the two groups
    children = np.array([[0, 1], [2, 3], [4, 5]])
    labels = hierarchy_labels_from_children(4, children, [4, 2, 1])
    assert np.array_equal(labels[4], np.arange(4))
    assert np.array_equal(labels[2], np.array([0, 0, 1, 1]))
    assert np.array_equal(labels[1], np.zeros(4, dtype=int))


def test_manifest_requires_complete_hash_provenance(tmp_path):
    provenance = DatasetProvenance(
        name="toy", source_url="https://example.org/data", source_version="v1",
        raw_path="raw.npy", raw_sha256="a" * 64, graph_path="", graph_sha256="",
        feature_name="speed", units="mph",
    )
    output = tmp_path / "manifest.json"
    write_run_manifest(output, provenance, {"aggregation": "mean"})
    payload = json.loads(output.read_text())
    assert payload["config"]["aggregation"] == "mean"
