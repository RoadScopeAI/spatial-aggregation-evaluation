import numpy as np

from target_set_design import stratified_target_sets


def test_stratified_target_sets_are_reproducible_unique_and_balanced():
    n = 30
    adjacency = np.zeros((n, n), dtype=float)
    for node in range(n - 1):
        adjacency[node, node + 1] = adjacency[node + 1, node] = 1.0
    values = np.arange(120 * n, dtype=float).reshape(120, n)
    first = stratified_target_sets(adjacency, values, n_sets=5, target_count=10, random_seed=4)
    second = stratified_target_sets(adjacency, values, n_sets=5, target_count=10, random_seed=4)
    assert [item.node_indices for item in first] == [item.node_indices for item in second]
    assert len({tuple(item.node_indices) for item in first}) == 5
    assert all(len(item.node_indices) == len(set(item.node_indices)) == 10 for item in first)
    assert all(len(set(item.graph_sector_bins)) >= 2 for item in first)
