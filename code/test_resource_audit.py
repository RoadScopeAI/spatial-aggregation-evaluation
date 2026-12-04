import json
import numpy as np
import pytest

from resource_audit import GraphAudit, RunAudit, graph_audit, parameter_audit, write_run_audit


def test_graph_audit_excludes_diagonal_from_density():
    adjacency = np.array([[1., 2., 0.], [2., 1., 3.], [0., 3., 1.]])
    audit = graph_audit(adjacency)
    assert audit.nodes == 3
    assert audit.nonzero_edges == 4
    assert np.isclose(audit.density_without_diagonal, 4 / 6)
    assert audit.connected_components == 1
    assert audit.largest_component_diameter == 2


def test_run_audit_is_machine_readable(tmp_path):
    graph = GraphAudit(2, 2, 1.0, 1.0, 1.0, 1, 1)
    audit = RunAudit(
        dataset="toy", support_id="k2", partition_id="nested-0", training_seed=7,
        graph=graph, parameters={"total_trainable_parameters": 4, "explicit_node_dependent_parameters": 0},
        best_epoch=3, stopped_epoch=5, train_validation_gap=.1, train_wall_time_sec=1.2,
        profile={"forward_flops": 10, "peak_cuda_memory_bytes": None},
    )
    output = tmp_path / "run_audit.json"
    write_run_audit(output, audit)
    assert json.loads(output.read_text())["graph"]["nodes"] == 2

def test_parameter_audit_counts_only_trainable_parameters():
    torch = pytest.importorskip("torch")

    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))
            self.node_embedding = torch.nn.Parameter(torch.ones(2, 4))
            self.frozen = torch.nn.Parameter(torch.ones(11), requires_grad=False)

    assert parameter_audit(ToyModel()) == {
        "total_trainable_parameters": 11,
        "explicit_node_dependent_parameters": 8,
    }
