"""Audit a pinned ASTGCN PEMS04 release before any registry change.

This provenance-only auditor never changes the primary dataset registry and
never launches an experiment. A candidate becomes eligible for a separate
registry review only after file identity, structure, and matching graph checks
all pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE = {
    "repository": "https://github.com/wanhuaiyu/ASTGCN",
    "commit": "86efe627f8d7a1d461be9446a3c9d0960c301d0b",
    "relative_path": "data/PEMS04/pems04.npz",
    "raw_url": (
        "https://raw.githubusercontent.com/wanhuaiyu/ASTGCN/"
        "86efe627f8d7a1d461be9446a3c9d0960c301d0b/data/PEMS04/pems04.npz"
    ),
    "git_blob_sha1": "a1a39eac4b86963b1ac22874fd1cc693eb642cd2",
    "expected_bytes": 32956284,
    "expected_shape": [16992, 307, 3],
    "declared_feature_order": ["flow", "occupancy", "speed"],
    "graph_relative_path": "data/PEMS04/distance.csv",
    "graph_git_blob_sha1": "2569623e29fa9685ae230246a20f31741ee6cf01",
    "graph_expected_bytes": 4852,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Return a Git SHA-1 object id without requiring a local checkout."""
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(candidate: Path, graph: Path, legacy: Path | None) -> dict:
    errors: list[str] = []
    payload: dict[str, object] = {
        "audit_type": "astgcn_pems04_pinned_release_provenance",
        "source": SOURCE,
        "candidate_path": str(candidate),
        "candidate_exists": candidate.exists(),
        "eligible_for_registry_review": False,
        "errors": errors,
    }
    if not candidate.exists():
        errors.append("candidate file is missing")
        return payload

    size = candidate.stat().st_size
    payload["candidate_bytes"] = size
    if size != SOURCE["expected_bytes"]:
        errors.append("candidate byte count does not match pinned ASTGCN tree")
        return payload

    payload["candidate_sha256"] = sha256(candidate)
    payload["candidate_git_blob_sha1"] = git_blob_sha1(candidate)
    if payload["candidate_git_blob_sha1"] != SOURCE["git_blob_sha1"]:
        errors.append("candidate Git blob SHA-1 does not match pinned ASTGCN tree")

    try:
        with np.load(candidate, allow_pickle=False) as archive:
            payload["npz_keys"] = sorted(archive.files)
            if archive.files != ["data"]:
                errors.append(f"unexpected npz keys: {archive.files}")
                return payload
            array = archive["data"]
    except Exception as exc:
        errors.append(f"failed to read npz: {type(exc).__name__}: {exc}")
        return payload

    payload["array_shape"] = list(array.shape)
    payload["array_dtype"] = str(array.dtype)
    if list(array.shape) != SOURCE["expected_shape"]:
        errors.append("array shape does not match pinned ASTGCN metadata")
    if not np.isfinite(array).all():
        errors.append("array contains non-finite values")
    payload["channel_summary"] = [
        {"minimum": float(array[..., index].min()), "maximum": float(array[..., index].max())}
        for index in range(array.shape[-1])
    ]

    payload["graph_path"] = str(graph)
    payload["graph_exists"] = graph.exists()
    if not graph.exists():
        errors.append("matching distance.csv graph file is missing")
    else:
        payload["graph_bytes"] = graph.stat().st_size
        payload["graph_git_blob_sha1"] = git_blob_sha1(graph)
        if payload["graph_bytes"] != SOURCE["graph_expected_bytes"]:
            errors.append("graph byte count does not match pinned ASTGCN tree")
        if payload["graph_git_blob_sha1"] != SOURCE["graph_git_blob_sha1"]:
            errors.append("graph Git blob SHA-1 does not match pinned ASTGCN tree")
        header = graph.read_text(encoding="utf-8").splitlines()[0].strip().lower()
        payload["graph_header"] = header
        if header != "from,to,cost":
            errors.append("unexpected distance.csv header")

    if legacy is not None:
        payload["legacy_path"] = str(legacy)
        payload["legacy_exists"] = legacy.exists()
        if legacy.exists():
            payload["byte_identical_to_legacy"] = sha256(legacy) == payload["candidate_sha256"]
        else:
            errors.append("declared legacy comparison file is missing")

    payload["eligible_for_registry_review"] = not errors
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--legacy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.candidate, args.graph, args.legacy)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["eligible_for_registry_review"] else 2


if __name__ == "__main__":
    raise SystemExit(main())