import json

from audit_target_manifests import audit_manifest


def _manifest(n_sets=5):
    return {
        "dataset": "toy",
        "design": "test",
        "target_sets": [
            {
                "target_set_id": f"stratified_{index:02d}",
                "node_indices": list(range(index * 10, (index + 1) * 10)),
                "degree_bins": [0, 1, 2, 0, 1, 2, 0, 1, 2, 1],
                "variability_bins": [2, 1, 0, 2, 1, 0, 2, 1, 0, 1],
                "graph_sector_bins": [1, 2, 0, 1, 2, 0, 1, 2, 0, 1],
            }
            for index in range(n_sets)
        ],
    }


def test_target_manifest_audit_accepts_stratified_unique_sets(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest()), encoding="utf-8")
    report = audit_manifest(path)
    assert report["valid"]
    assert report["path"] == "manifest.json"
    portable = audit_manifest(path, report_path="revision_manifests/manifest.json")
    assert portable["path"] == "revision_manifests/manifest.json"
    assert report["pairwise_overlap"]["jaccard_max"] == 0.0
    assert report["unique_target_node_count"] == 50
    assert report["target_assignment_count"] == 50
    assert report["reused_target_node_count"] == 0
    assert report["maximum_target_node_reuse"] == 1
    assert report["global_bin_counts"]["degree_bins"] == {"0": 15, "1": 20, "2": 15}


def test_target_manifest_audit_rejects_missing_tertile(tmp_path):
    payload = _manifest()
    payload["target_sets"][0]["degree_bins"] = [0] * 10
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_manifest(path)
    assert not report["valid"]
    assert any("does not cover all tertiles" in error for error in report["errors"])


def test_target_manifest_audit_rejects_insufficient_diversity(tmp_path):
    payload = _manifest(n_sets=8)
    shared = list(range(10))
    for index, target_set in enumerate(payload["target_sets"]):
        target_set["node_indices"] = shared[:-1] + [10 + index]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = audit_manifest(path)
    assert not report["valid"]
    assert report["unique_target_node_count"] == 17
    assert report["maximum_target_node_reuse"] == 8
    assert any("unique target nodes" in error for error in report["errors"])
    assert any("pairwise target-set intersection" in error for error in report["errors"])
    assert any("reused" in error for error in report["errors"])