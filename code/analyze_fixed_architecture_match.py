"""Audit exact parameter matching across fixed-target graph variants."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from revision_artifact_verifier import SPEED_SLUGS, fixed_target_cells

VARIANTS = {"observed", "identity", "shuffled", "graph_off"}


def audit_records(
    records: list[dict], *, target_set_count: int, expected_families: set[str] | None = None
) -> dict:
    index = {}
    duplicates = []
    for record in records:
        key = (
            record["dataset"], record["model_kind"], record["target_set_id"],
            int(record["training_seed"]), int(record["context_nodes"]),
            record["graph_variant"],
        )
        if key in index:
            duplicates.append(key)
        index[key] = record

    grouped = defaultdict(list)
    for key, record in index.items():
        grouped[key[:-1]].append(record)
    mismatch_groups = []
    invalid_metadata_groups = []
    family_groups = defaultdict(list)
    for group_key, group in sorted(grouped.items()):
        family = f"{SPEED_SLUGS[group_key[0]]}_{group_key[1]}"
        family_groups[family].append(group)
        variants = {record["graph_variant"] for record in group}
        total = {int(record["total_trainable_parameters"]) for record in group}
        node_dependent = {int(record["explicit_node_dependent_parameters"]) for record in group}
        batch_sizes = {int(record["profile_batch_size"]) for record in group}
        target_nodes = {tuple(int(node) for node in record.get("target_node_ids", [])) for record in group}
        context_node_ids = {tuple(int(node) for node in record.get("context_node_ids", [])) for record in group}
        seed_protocols = {str(record.get("seed_control_protocol", "")) for record in group}
        aggregations = {str(record.get("aggregation", "")) for record in group}
        metadata_valid = (
            total and min(total) > 0
            and node_dependent and min(node_dependent) >= 0
            and batch_sizes and min(batch_sizes) > 0
            and len(target_nodes) == 1 and len(next(iter(target_nodes))) == 10
            and len(context_node_ids) == 1 and len(next(iter(context_node_ids))) == group_key[4]
            and seed_protocols == {"explicit_v1"}
            and aggregations == {"none_fixed_fine_target"}
        )
        if not metadata_valid:
            invalid_metadata_groups.append({
                "dataset": group_key[0], "model_kind": group_key[1],
                "target_set_id": group_key[2], "training_seed": group_key[3],
                "context_nodes": group_key[4],
                "total_trainable_parameters": sorted(total),
                "explicit_node_dependent_parameters": sorted(node_dependent),
                "profile_batch_sizes": sorted(batch_sizes),
                "target_node_id_sets": [list(nodes) for nodes in sorted(target_nodes)],
                "context_node_id_sets": [list(nodes) for nodes in sorted(context_node_ids)],
                "seed_control_protocols": sorted(seed_protocols),
                "aggregations": sorted(aggregations),
            })
        if (
            variants != VARIANTS or len(total) != 1 or len(node_dependent) != 1 or len(batch_sizes) != 1
            or len(target_nodes) != 1 or len(context_node_ids) != 1
            or seed_protocols != {"explicit_v1"} or aggregations != {"none_fixed_fine_target"}
        ):
            mismatch_groups.append({
                "dataset": group_key[0], "model_kind": group_key[1],
                "target_set_id": group_key[2], "training_seed": group_key[3],
                "context_nodes": group_key[4], "variants": sorted(variants),
                "total_trainable_parameters": sorted(total),
                "explicit_node_dependent_parameters": sorted(node_dependent),
                "profile_batch_sizes": sorted(batch_sizes),
                "target_node_id_sets": [list(nodes) for nodes in sorted(target_nodes)],
                "context_node_id_sets": [list(nodes) for nodes in sorted(context_node_ids)],
                "seed_control_protocols": sorted(seed_protocols),
                "aggregations": sorted(aggregations),
            })

    expected_groups_per_family = target_set_count * 5 * 5
    family_summary = {}
    for family, groups in sorted(family_groups.items()):
        by_context = {}
        for group in groups:
            context = int(group[0]["context_nodes"])
            entry = by_context.setdefault(context, {"total": set(), "node_dependent": set(), "batch_size": set()})
            entry["total"].update(int(record["total_trainable_parameters"]) for record in group)
            entry["node_dependent"].update(int(record["explicit_node_dependent_parameters"]) for record in group)
            entry["batch_size"].update(int(record["profile_batch_size"]) for record in group)
        parameter_schedule = {
            str(context): {
                "total_trainable_parameter_values": sorted(values["total"]),
                "explicit_node_dependent_parameter_values": sorted(values["node_dependent"]),
                "profile_batch_size_values": sorted(values["batch_size"]),
                "constant_across_targets_seeds_and_variants": (
                    len(values["total"]) == 1
                    and len(values["node_dependent"]) == 1
                    and len(values["batch_size"]) == 1
                ),
            }
            for context, values in sorted(by_context.items())
        }
        family_summary[family] = {
            "paired_group_count": len(groups),
            "expected_paired_group_count": expected_groups_per_family,
            "parameter_schedule_by_context": parameter_schedule,
            "matched_within_every_context": all(
                item["constant_across_targets_seeds_and_variants"]
                for item in parameter_schedule.values()
            ),
        }
    expected_families = expected_families or {
        f"{slug}_{model}" for slug in SPEED_SLUGS.values() for model in ("dcrnn", "gwn")
    }
    valid = (
        not duplicates and not mismatch_groups and not invalid_metadata_groups
        and set(family_summary) == expected_families
        and all(item["paired_group_count"] == expected_groups_per_family for item in family_summary.values())
        and all(item["matched_within_every_context"] for item in family_summary.values())
    )
    return {
        "analysis_type": "fixed_target_same_architecture_parameter_audit",
        "target_set_count": target_set_count,
        "cell_count": len(index),
        "paired_group_count": len(grouped),
        "expected_cell_count": len(expected_families) * expected_groups_per_family * len(VARIANTS),
        "expected_paired_group_count": len(expected_families) * expected_groups_per_family,
        "duplicate_count": len(duplicates),
        "mismatch_count": len(mismatch_groups),
        "mismatch_groups": mismatch_groups,
        "invalid_metadata_count": len(invalid_metadata_groups),
        "invalid_metadata_groups": invalid_metadata_groups,
        "families": family_summary,
        "valid": valid,
        "claim_boundary": "Parameter equality establishes a same-architecture contrast, not equal graph compute or optimization difficulty.",
    }


def audit_fixed_architecture(
    results_root: Path, *, target_set_count: int = 8,
    datasets: tuple[str, ...] | None = None, models: tuple[str, ...] | None = None,
) -> dict:
    datasets = datasets or tuple(SPEED_SLUGS)
    models = models or ("dcrnn", "gwn")
    expected_families = {f"{SPEED_SLUGS[dataset]}_{model}" for dataset in datasets for model in models}
    records = []
    missing = []
    cells = [
        cell for cell in fixed_target_cells(target_set_count)
        if cell.dataset in datasets and cell.model_kind in models
    ]
    for cell in cells:
        directory = results_root / f"revision_fixed_target_{SPEED_SLUGS[cell.dataset]}_{cell.model_kind}"
        audit_path = directory / f"{cell.stem}.audit.json"
        result_path = directory / f"{cell.stem}.result.json"
        absent = [str(path) for path in (result_path, audit_path) if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        parameters = payload.get("parameters", {})
        profile = payload.get("profile", {})
        records.append({
            "dataset": cell.dataset, "model_kind": cell.model_kind,
            "target_set_id": cell.target_set_id, "training_seed": cell.training_seed,
            "context_nodes": cell.context_nodes, "graph_variant": cell.graph_variant,
            "total_trainable_parameters": parameters.get("total_trainable_parameters", -1),
            "explicit_node_dependent_parameters": parameters.get("explicit_node_dependent_parameters", -1),
            "profile_batch_size": profile.get("profile_batch_size", -1),
            "target_node_ids": result.get("target_node_ids", []),
            "context_node_ids": result.get("context_node_ids", []),
            "seed_control_protocol": result.get("seed_control_protocol", ""),
            "aggregation": result.get("aggregation", ""),
        })
    if missing:
        raise ValueError(f"fixed architecture audit missing {len(missing)} sidecars")
    return audit_records(
        records, target_set_count=target_set_count, expected_families=expected_families
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--target-set-count", type=int, default=8)
    parser.add_argument("--dataset", choices=tuple(SPEED_SLUGS))
    parser.add_argument("--model", choices=("dcrnn", "gwn"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.dataset) != bool(args.model):
        parser.error("--dataset and --model must be provided together")
    payload = audit_fixed_architecture(
        args.results_root, target_set_count=args.target_set_count,
        datasets=(args.dataset,) if args.dataset else None,
        models=(args.model,) if args.model else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()