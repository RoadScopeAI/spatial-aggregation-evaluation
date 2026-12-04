import pytest

from backfill_graph_diameter import merge_verified_graph_audit
from resource_audit import GraphAudit


def _payload():
    return {
        "graph": {
            "nodes": 3, "nonzero_edges": 4, "density_without_diagonal": 4 / 6,
            "mean_weighted_degree": 2.0, "mean_nonzero_degree": 4 / 3,
            "connected_components": 1,
        }
    }


def test_backfill_adds_only_verified_diameter():
    regenerated = GraphAudit(3, 4, 4 / 6, 2.0, 4 / 3, 1, 2)
    updated, changed = merge_verified_graph_audit(_payload(), regenerated)
    assert changed
    assert updated["graph"]["largest_component_diameter"] == 2
    assert "largest_component_diameter" not in _payload()["graph"]


def test_backfill_refuses_topology_mismatch():
    regenerated = GraphAudit(3, 2, 2 / 6, 1.0, 2 / 3, 1, 1)
    with pytest.raises(ValueError, match="mismatch"):
        merge_verified_graph_audit(_payload(), regenerated)
