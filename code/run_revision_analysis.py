"""Result-gated analysis driver for the AAAI identification revision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analyze_common_support_crossed import analyze as analyze_common, load_rows
from analyze_capacity_sensitivity import analyze as analyze_capacity
from analyze_fixed_architecture_match import audit_fixed_architecture
from analyze_flow_operator_contrast import analyze as analyze_flow
from analyze_full_resolution_sanity import analyze_all as analyze_full_resolution
from analyze_multiset_fixed_task import analyze_multiset_fixed_task, load_records as load_fixed
from analyze_resource_audit import summarize_resource_audit
from analyze_scale_weighting_matrix import BASE_METRICS, POOLED_METRICS, analyze_matrix, plot_matrix
from audit_target_manifests import audit_manifest
from backfill_graph_diameter import backfill as backfill_graph_diameter
from experiment_manifest import primary_speed_cells, verify_cube
from functional_form_diagnostics import analyze_all as analyze_functional_forms
from plot_replicate_slopes import plot_replicate_slopes
from plot_revision_controls import plot_fixed_target_matrix, plot_fixed_target_trend_replicates
from plot_scale_diagnostics import plot_scale_diagnostics
from result_collection import load_result_records
from result_claim_gate import build_claim_decisions
from support_scale_audit import build_scale_audit
from revision_artifact_verifier import (
    COMMON_COARSE_SUPPORTS,
    FLOW_SUPPORTS,
    HIERARCHY_SEEDS,
    SPEED_CONTEXTS,
    SPEED_SLUGS,
    TRAINING_SEEDS,
    common_support_cells,
    fixed_target_cells,
    flow_cells,
    verify_family,
    _common_paths,
    _fixed_paths,
    _flow_paths,
)


PRIMARY_DIRECTORIES = {
    ("METR-LA", "dcrnn"): "formal_aggregation_metr_la_dcrnn",
    ("METR-LA", "gwn"): "formal_aggregation_metr_la_gwn",
    ("PeMS-Bay", "dcrnn"): "formal_aggregation_pems_bay_dcrnn",
    ("PeMS-Bay", "gwn"): "formal_aggregation_pems_bay_gwn",
}

FIXED_BOOTSTRAP_SEEDS = {
    ("METR-LA", "dcrnn"): 1800,
    ("METR-LA", "gwn"): 1801,
    ("PeMS-Bay", "dcrnn"): 1802,
    ("PeMS-Bay", "gwn"): 1803,
}
COMMON_BOOTSTRAP_SEEDS = {"METR-LA": 1900, "PeMS-Bay": 1901}
CAPACITY_CONFIGS = {
    "metr_la_dcrnn_h96": {
        "dataset": "METR-LA", "reference": "formal_aggregation_metr_la_dcrnn",
        "alternative": "capacity_sensitivity_metr_la_dcrnn_h96",
        "supports": (20, 80, 207), "random_seed": 1950,
    },
    "pems_bay_dcrnn_h96": {
        "dataset": "PeMS-Bay", "reference": "formal_aggregation_pems_bay_dcrnn",
        "alternative": "capacity_sensitivity_pems_bay_dcrnn_h96",
        "supports": (20, 80, 325), "random_seed": 1951,
    },
}
CAPACITY_PARTITION = "nested_agglomerative_j0.000_h0"
CAPACITY_SEEDS = (0, 1)


def require_complete(name: str, report: dict) -> None:
    if not report.get("valid"):
        raise RuntimeError(
            f"{name} gate failed: complete={report.get('complete_cells')}/"
            f"{report.get('expected_cells')}, missing={report.get('missing_count')}, "
            f"duplicates={report.get('duplicate_count', 0)}, malformed={report.get('malformed_count')}, "
            f"unexpected={report.get('unexpected_count', 0)}"
        )


def verify_all(results_root: Path, *, target_set_count: int = 8) -> dict:
    primary_dirs = [results_root / directory for directory in PRIMARY_DIRECTORIES.values()]
    result_files = [path for directory in primary_dirs for path in directory.glob("*.result.json")]
    primary = verify_cube(primary_speed_cells(), result_files)
    controls = {
        "fixed": verify_family("fixed", results_root, fixed_target_cells(target_set_count)),
        "flow": verify_family("flow", results_root, flow_cells()),
        "common": verify_family("common", results_root, common_support_cells()),
    }
    require_complete("primary", primary)
    for name, report in controls.items():
        require_complete(name, report)
    return {"primary": primary, "controls": controls}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(results_root: Path, admitted_files: list[Path]) -> dict:
    files = sorted(set(admitted_files))
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"admitted analysis source is not a regular file: {path}")
        path.resolve().relative_to(results_root.resolve())
    return {
        "results_root": "results",
        "selection_policy": "exact pre-registered result/history/audit sidecars and required manifests",
        "file_count": len(files),
        "files": [
            {"path": path.relative_to(results_root).as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in files
        ],
    }


def capacity_source_files(results_root: Path, config: dict) -> list[Path]:
    directory = results_root / config["alternative"]
    expected = [
        directory / (
            f"{config['dataset']}_{CAPACITY_PARTITION}_dcrnn_observed_"
            f"k{support}_seed{seed}.{suffix}.json"
        )
        for support in config["supports"] for seed in CAPACITY_SEEDS
        for suffix in ("result", "history", "audit")
    ]
    actual = {
        path for suffix in ("result", "history", "audit")
        for path in directory.glob(f"*.{suffix}.json")
    }
    if actual != set(expected):
        raise RuntimeError(
            f"capacity auxiliary source mismatch for {config['dataset']}: "
            f"missing={sorted(set(expected)-actual)} unexpected={sorted(actual-set(expected))}"
        )
    return expected


def run(results_root: Path, output_dir: Path, *, target_set_count: int = 8, bootstrap: int = 5_000, registry: Path | None = None, cached_artifacts: Path | None = None) -> dict:
    gate = verify_all(results_root, target_set_count=target_set_count)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_reports = [
        audit_manifest(
            results_root / "revision_manifests" / f"{slug}_target_sets.json",
            report_path=f"revision_manifests/{slug}_target_sets.json",
            minimum_sets=target_set_count,
            target_count=10,
        )
        for slug in ("metr_la", "pems_bay")
    ]
    target_manifest_audit = {
        "valid": all(report["valid"] for report in manifest_reports),
        "manifests": manifest_reports,
    }
    if not target_manifest_audit["valid"]:
        raise RuntimeError("fixed-target manifest diversity audit failed")
    _write(output_dir / "target_manifest_audit.json", target_manifest_audit)
    if cached_artifacts is not None:
        support_scale_payload = json.loads((cached_artifacts / "support_scale_audit.json").read_text(encoding="utf-8"))
        diameter_payload = json.loads((cached_artifacts / "graph_diameter_backfill.json").read_text(encoding="utf-8"))
    else:
        registry = registry or (Path(__file__).resolve().parent / "primary_dataset_registry.json")
        support_scale_payload = build_scale_audit(registry)
        diameter_payload = backfill_graph_diameter(results_root, registry, write=True)
    require_complete("support scales", support_scale_payload["verification"])
    gate["support_scales"] = support_scale_payload["verification"]
    _write(output_dir / "support_scale_audit.json", support_scale_payload)
    _write(output_dir / "completion_gate.json", gate)
    _write(output_dir / "graph_diameter_backfill.json", diameter_payload)

    primary_dirs = [results_root / directory for directory in PRIMARY_DIRECTORIES.values()]
    primary_records = [record for directory in primary_dirs for record in load_result_records(directory)]
    scale_payload = analyze_matrix(
        primary_records, scale_audit=support_scale_payload,
        n_bootstrap=bootstrap, random_seed=1701,
    )
    _write(output_dir / "scale_weighting_matrix.json", scale_payload)
    plot_matrix(scale_payload, output_dir / "scale_weighting_matrix.pdf")
    plot_scale_diagnostics(scale_payload, output_dir / "all_scale_diagnostics.pdf")
    plot_replicate_slopes(scale_payload, output_dir / "replicate_slope_distributions.pdf")
    _write(output_dir / "full_resolution_sanity.json", analyze_full_resolution(primary_dirs))
    for key, config in CAPACITY_CONFIGS.items():
        payload = analyze_capacity(
            results_root / config["reference"], results_root / config["alternative"],
            model="dcrnn", supports=list(config["supports"]),
            partition=CAPACITY_PARTITION, seeds=list(CAPACITY_SEEDS),
            bootstrap=bootstrap, random_seed=config["random_seed"],
        )
        _write(output_dir / f"capacity_{key}.json", payload)
    _write(
        output_dir / "functional_form_diagnostics.json",
        analyze_functional_forms(primary_records, metric="raw_mae_equal"),
    )

    fixed_outputs = {}
    for (dataset, model), directory_name in PRIMARY_DIRECTORIES.items():
        fixed_dir = results_root / f"revision_fixed_target_{SPEED_SLUGS[dataset]}_{model}"
        payload = analyze_multiset_fixed_task(
            load_fixed(fixed_dir, dataset=dataset, model=model),
            contexts=list(SPEED_CONTEXTS[dataset]),
            n_bootstrap=bootstrap,
            random_seed=FIXED_BOOTSTRAP_SEEDS[(dataset, model)],
        )
        key = f"{SPEED_SLUGS[dataset]}_{model}"
        fixed_outputs[key] = payload
        _write(output_dir / f"fixed_target_{key}.json", payload)
    plot_fixed_target_matrix(fixed_outputs, output_dir / "fixed_target_graph_controls.pdf")
    plot_fixed_target_trend_replicates(
        fixed_outputs, output_dir / "fixed_target_trend_replicates.pdf",
    )
    fixed_architecture = audit_fixed_architecture(results_root, target_set_count=target_set_count)
    if not fixed_architecture["valid"]:
        raise RuntimeError("fixed-target same-architecture parameter audit failed")
    _write(output_dir / "fixed_architecture_match.json", fixed_architecture)

    flow_partitions = list(dict.fromkeys(
        cell.partition_id for cell in flow_cells()
        if cell.aggregation == "sum"
        and cell.training_seed == TRAINING_SEEDS[0]
        and cell.support_count == FLOW_SUPPORTS[0]
    ))
    sum_records = load_result_records(results_root / "verified_pems04_flow_sum")
    mean_records = load_result_records(results_root / "verified_pems04_flow_mean")
    flow_outputs = {
        metric: analyze_flow(
            sum_records, mean_records, metric=metric,
            supports=list(FLOW_SUPPORTS), partitions=flow_partitions,
            seeds=list(TRAINING_SEEDS), n_bootstrap=bootstrap,
            random_seed=1850 + metric_index * 10,
        )
        for metric_index, metric in enumerate(BASE_METRICS + POOLED_METRICS)
    }
    _write(output_dir / "flow_operator_matrix.json", {
        "analysis_type": "matched_flow_operator_metric_matrix",
        "semantic_boundary": "detector total versus mean detector-flow intensity; no conservation claim",
        "metrics": flow_outputs,
    })

    common_outputs = {}
    for dataset in SPEED_CONTEXTS:
        cells = [cell for cell in common_support_cells() if cell.dataset == dataset]
        partitions = list(dict.fromkeys(cell.partition_id for cell in cells))
        directory = results_root / f"common_support_{SPEED_SLUGS[dataset]}_dcrnn"
        payload = analyze_common(
            load_rows(directory, dataset), list(COMMON_COARSE_SUPPORTS), partitions,
            list(TRAINING_SEEDS), n_bootstrap=bootstrap,
            random_seed=COMMON_BOOTSTRAP_SEEDS[dataset],
        )
        common_outputs[SPEED_SLUGS[dataset]] = payload
        _write(output_dir / f"common_support_{SPEED_SLUGS[dataset]}.json", payload)

    claim_decisions = build_claim_decisions(
        fixed_outputs,
        {"metrics": flow_outputs},
        common_outputs,
    )
    _write(output_dir / "claim_decisions.json", claim_decisions)

    resource_outputs = {}
    for (dataset, model), directory_name in PRIMARY_DIRECTORIES.items():
        key = f"{SPEED_SLUGS[dataset]}_{model}"
        allowed = {
            (cell.partition_id, cell.training_seed, cell.support_count)
            for cell in primary_speed_cells(datasets=(dataset,), models=(model,))
        }
        payload = summarize_resource_audit(
            results_root / directory_name, model=model, allowed_run_keys=allowed,
        )
        resource_outputs[key] = payload
        _write(output_dir / f"resource_{key}.json", payload)

    admitted_files: list[Path] = []
    for cell in primary_speed_cells():
        directory = results_root / PRIMARY_DIRECTORIES[(cell.dataset, cell.model_kind)]
        admitted_files.extend(
            directory / f"{cell.result_stem}.{suffix}.json"
            for suffix in ("result", "history", "audit")
        )
    for cell in fixed_target_cells(target_set_count):
        admitted_files.extend(_fixed_paths(results_root, cell))
    for cell in flow_cells():
        admitted_files.extend(_flow_paths(results_root, cell))
    for cell in common_support_cells():
        admitted_files.extend(_common_paths(results_root, cell))
    admitted_files.extend(
        results_root / "revision_manifests" / name
        for name in (
            "metr_la_target_sets.json",
            "pems_bay_target_sets.json",
            "primary_speed_5x5_manifest.json",
        )
    )
    for config in CAPACITY_CONFIGS.values():
        admitted_files.extend(capacity_source_files(results_root, config))
    sources = source_manifest(results_root, admitted_files)
    _write(output_dir / "analysis_source_manifest.json", sources)
    summary = {
        "status": "complete",
        "bootstrap_replicates": bootstrap,
        "primary_records": gate["primary"]["complete_cells"],
        "fixed_records": gate["controls"]["fixed"]["complete_cells"],
        "flow_records": gate["controls"]["flow"]["complete_cells"],
        "common_records": gate["controls"]["common"]["complete_cells"],
        "capacity_auxiliary_records": 12,
        "source_files_hashed": sources["file_count"],
        "target_manifest_audit_valid": target_manifest_audit["valid"],
        "outputs": sorted(path.name for path in output_dir.iterdir()),
    }
    _write(output_dir / "analysis_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-set-count", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--cached-artifacts", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(
        args.results_root, args.output_dir,
        target_set_count=args.target_set_count, bootstrap=args.bootstrap, registry=args.registry,
        cached_artifacts=args.cached_artifacts,
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
