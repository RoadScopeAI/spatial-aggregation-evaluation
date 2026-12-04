import json
import sys
import types
import numpy as np
import pytest

from clean_support_pipeline import DatasetProvenance, sha256_file
from verified_data import (
    align_positive_metadata_weights,
    causal_impute_train_reference,
    load_dcrnn_hdf5,
    load_pems_npz_feature,
    load_verified_registry_entry,
)


def _provenance(path, digest):
    return DatasetProvenance(
        name="toy", source_url="https://example.org", source_version="v1",
        raw_path=str(path), raw_sha256=digest, graph_path="", graph_sha256="",
        feature_name="flow", units="vehicles/5min",
    )


def test_npz_loader_verifies_hash_and_feature_shape(tmp_path):
    path = tmp_path / "toy.npz"
    data = np.arange(24, dtype=float).reshape(4, 3, 2)
    np.savez(path, data=data)
    raw = load_pems_npz_feature(_provenance(path, sha256_file(path)), 1)
    assert raw.values_tn.shape == (4, 3)
    assert np.array_equal(raw.values_tn, data[:, :, 1])

@pytest.mark.parametrize("group_name", ["df", "speed"])
def test_dcrnn_loader_accepts_standard_dataframe_group_names(tmp_path, group_name, monkeypatch):
    path = tmp_path / f"{group_name}.h5"
    path.write_bytes(b"hash-locked placeholder")
    frame = types.SimpleNamespace(
        block0_values=np.arange(12, dtype=np.float32).reshape(4, 3),
        axis1=np.arange(4, dtype=np.int64),
        axis0=np.array([101, 102, 103], dtype=np.int64),
    )

    class FakeHandle:
        def __enter__(self):
            return types.SimpleNamespace(root=types.SimpleNamespace(**{group_name: frame}))

        def __exit__(self, exc_type, exc, traceback):
            return False

    monkeypatch.setitem(sys.modules, "tables", types.SimpleNamespace(open_file=lambda *_: FakeHandle()))
    raw = load_dcrnn_hdf5(_provenance(path, sha256_file(path)))
    assert raw.values_tn.shape == (4, 3)
    assert raw.sensor_ids == ["101", "102", "103"]


def test_causal_imputation_never_looks_forward():
    values = np.array([[1., np.nan], [np.nan, 5.], [7., np.nan], [9., 11.]])
    imputed = causal_impute_train_reference(values, train_end=2)
    assert np.allclose(imputed, [[1., 5.], [1., 5.], [7., 5.], [9., 11.]])


def test_primary_registry_rejects_unverified_dataset(tmp_path):
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"datasets": {"toy": {"status": "candidate"}}}))
    with pytest.raises(PermissionError):
        load_verified_registry_entry(registry, "toy")


def test_primary_registry_constructs_verified_provenance(tmp_path):
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"datasets": {"toy": {
        "status": "verified", "source_url": "https://example.org", "source_version": "v1",
        "raw_path": "raw.npy", "raw_sha256": "a" * 64,
        "graph_path": "", "graph_sha256": "", "feature_name": "speed", "units": "mph",
    }}}))
    provenance, entry = load_verified_registry_entry(registry, "toy")
    assert provenance.name == "toy"
    assert entry["status"] == "verified"



def test_metadata_weights_align_by_sensor_id_not_source_position():
    weights = align_positive_metadata_weights(
        ["b", "a", "c"], np.array([2.0, 1.0, 3.0]), ["a", "b", "c"]
    )
    assert np.allclose(weights, [1.0, 2.0, 3.0])


def test_metadata_weights_reject_missing_or_nonpositive_entries():
    with pytest.raises(ValueError):
        align_positive_metadata_weights(["a"], np.array([1.0]), ["a", "b"])
    with pytest.raises(ValueError):
        align_positive_metadata_weights(["a"], np.array([0.0]), ["a"])
