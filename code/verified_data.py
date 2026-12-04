"""Load raw benchmark arrays only when their provenance manifest verifies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import csv
import json

import numpy as np

from clean_support_pipeline import DatasetProvenance, sha256_file


@dataclass(frozen=True)
class RawSeries:
    values_tn: np.ndarray
    timestamps: np.ndarray | None
    sensor_ids: list[str] | None
    missing_policy: str


def load_verified_registry_entry(registry_path: str | Path, dataset_name: str) -> tuple[DatasetProvenance, dict]:
    """Load a primary dataset only after an explicit `verified` registry gate."""
    payload = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
    entry = payload.get("datasets", {}).get(dataset_name)
    if entry is None:
        raise KeyError(f"dataset not found in registry: {dataset_name}")
    if entry.get("status") != "verified":
        raise PermissionError(
            f"dataset {dataset_name} has status={entry.get('status')!r}; primary runs require status='verified'"
        )
    provenance = DatasetProvenance(
        name=dataset_name,
        source_url=entry["source_url"],
        source_version=entry["source_version"],
        raw_path=entry["raw_path"],
        raw_sha256=entry["raw_sha256"],
        graph_path=entry.get("graph_path", ""),
        graph_sha256=entry.get("graph_sha256", ""),
        feature_name=entry["feature_name"],
        units=entry["units"],
    )
    provenance.validate()
    return provenance, entry

def _verify_file(path: str | Path, expected_hash: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if actual != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_hash}, got {actual}")
    return path


def load_dcrnn_hdf5(provenance: DatasetProvenance, missing_policy: Literal["preserve", "zero_as_missing"] = "preserve") -> RawSeries:
    """Load a hash-locked DCRNN-style Pandas HDF5 dataframe.

    DCRNN-era releases use either ``/df`` or a named dataframe group such as
    ``/speed``. Both store the same Pandas block layout; accepting both avoids
    treating a verified archival mirror as a different data format.
    """
    provenance.validate()
    path = _verify_file(provenance.raw_path, provenance.raw_sha256)
    try:
        import tables
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("DCRNN HDF5 loading requires PyTables") from exc
    with tables.open_file(path, "r") as h5:
        group_name = "df" if hasattr(h5.root, "df") else "speed"
        if not hasattr(h5.root, group_name):
            raise ValueError("expected a DCRNN-style /df or /speed dataframe group")
        frame = getattr(h5.root, group_name)
        values = frame.block0_values[:].astype(np.float32)
        timestamps = frame.axis1[:]
        raw_ids = frame.axis0[:]
    sensor_ids = [item.decode() if isinstance(item, bytes) else str(item) for item in raw_ids]
    if missing_policy == "zero_as_missing":
        values = values.astype(np.float32, copy=True)
        values[values == 0] = np.nan
    elif missing_policy != "preserve":
        raise ValueError("unsupported missing policy")
    return RawSeries(values, timestamps, sensor_ids, missing_policy)


def load_dcrnn_csv(
    provenance: DatasetProvenance,
    missing_policy: Literal["preserve", "zero_as_missing"] = "preserve",
) -> RawSeries:
    """Load a hash-locked DCRNN-compatible CSV release."""
    provenance.validate()
    path = _verify_file(provenance.raw_path, provenance.raw_sha256)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows, None)
        if header is None or len(header) < 2 or header[0] != "":
            raise ValueError("expected DCRNN CSV with an empty timestamp header cell")
        sensor_ids = [str(item) for item in header[1:]]
        if len(set(sensor_ids)) != len(sensor_ids) or any(not item for item in sensor_ids):
            raise ValueError("CSV sensor IDs must be nonempty and unique")
        timestamps: list[str] = []
        values: list[list[float]] = []
        for row_number, row in enumerate(rows, start=2):
            if len(row) != len(header):
                raise ValueError(f"row {row_number} has {len(row)} fields; expected {len(header)}")
            timestamps.append(row[0])
            try:
                values.append([float(value) if value != "" else np.nan for value in row[1:]])
            except ValueError as exc:
                raise ValueError(f"non-numeric traffic value at row {row_number}") from exc
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(sensor_ids) or not timestamps:
        raise ValueError("CSV does not contain a nonempty (time, sensor) matrix")
    if missing_policy == "zero_as_missing":
        array[array == 0] = np.nan
    elif missing_policy != "preserve":
        raise ValueError("unsupported missing policy")
    return RawSeries(array, np.asarray(timestamps, dtype=str), sensor_ids, missing_policy)


def load_pems_npz_feature(
    provenance: DatasetProvenance,
    feature_index: int,
    missing_policy: Literal["preserve", "zero_as_missing"] = "preserve",
) -> RawSeries:
    """Load one named feature from a hash-locked (time,node,feature) NPZ."""
    provenance.validate()
    path = _verify_file(provenance.raw_path, provenance.raw_sha256)
    with np.load(path, allow_pickle=False) as archive:
        if "data" not in archive:
            raise ValueError("expected key 'data' in PeMS NPZ")
        data = archive["data"]
    if data.ndim != 3 or not 0 <= feature_index < data.shape[2]:
        raise ValueError("invalid expected PeMS array or feature index")
    values = data[:, :, feature_index].astype(np.float32)
    if missing_policy == "zero_as_missing":
        values[values == 0] = np.nan
    elif missing_policy != "preserve":
        raise ValueError("unsupported missing policy")
    return RawSeries(values, None, None, missing_policy)


def causal_impute_train_reference(values_tn: np.ndarray, train_end: int) -> np.ndarray:
    """Causally fill missing entries using past values, then training-column means.

    This is intentionally explicit: callers must record whether zero values were
    converted to missing before this step. It never uses future observations to
    fill an earlier missing point.
    """
    values = np.asarray(values_tn, dtype=np.float32).copy()
    if values.ndim != 2 or not 0 < train_end <= len(values):
        raise ValueError("invalid series or train_end")
    fill_values = np.nanmean(values[:train_end], axis=0)
    if not np.isfinite(fill_values).all():
        raise ValueError("a training sensor has no observed values")
    for time in range(len(values)):
        missing = ~np.isfinite(values[time])
        if not missing.any():
            continue
        if time == 0:
            values[time, missing] = fill_values[missing]
        else:
            values[time, missing] = values[time - 1, missing]
    return values




def align_positive_metadata_weights(
    metadata_sensor_ids: list[str],
    metadata_weights: np.ndarray,
    data_sensor_ids: list[str],
) -> np.ndarray:
    """Align positive metadata weights to the declared data-column order."""
    weights = np.asarray(metadata_weights, dtype=np.float64)
    if len(metadata_sensor_ids) != len(weights):
        raise ValueError("metadata IDs and weights must have the same length")
    mapping = {str(sensor_id): float(weight) for sensor_id, weight in zip(metadata_sensor_ids, weights)}
    if len(mapping) != len(metadata_sensor_ids):
        raise ValueError("metadata sensor IDs must be unique")
    missing = [sensor_id for sensor_id in data_sensor_ids if str(sensor_id) not in mapping]
    if missing:
        raise ValueError(f"metadata lacks data sensor IDs: {missing[:5]}")
    aligned = np.asarray([mapping[str(sensor_id)] for sensor_id in data_sensor_ids], dtype=np.float64)
    if not np.isfinite(aligned).all() or np.any(aligned <= 0):
        raise ValueError("metadata weights must be finite and positive")
    return aligned


def load_pems_bay_length_weights(entry: dict, data_sensor_ids: list[str]) -> np.ndarray:
    """Load hash-locked PeMS-Bay road-length weights in data-column order."""
    metadata_path = entry.get("metadata_path")
    metadata_sha256 = entry.get("metadata_sha256")
    if not metadata_path or not metadata_sha256:
        raise ValueError("PeMS-Bay length weighting requires metadata path and SHA-256")
    path = _verify_file(metadata_path, metadata_sha256)
    try:
        import tables
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PeMS-Bay metadata loading requires PyTables") from exc
    with tables.open_file(path, "r") as h5:
        if not hasattr(h5.root, "meta"):
            raise ValueError("expected a /meta dataframe group")
        meta = h5.root.meta
        items = [item.decode() if isinstance(item, bytes) else str(item) for item in meta.block0_items[:]]
        if "Length" not in items:
            raise ValueError("PeMS-Bay metadata block lacks Length")
        metadata_ids = [item.decode() if isinstance(item, bytes) else str(item) for item in meta.axis1[:]]
        values = meta.block0_values[:, items.index("Length")]
    return align_positive_metadata_weights(metadata_ids, values, data_sensor_ids)