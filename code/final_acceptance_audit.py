"""Audit the predeclared evidence threshold for the AAAI revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from result_claim_gate import build_claim_decisions
from render_submission_visuals import png_dimensions


EXPECTED_COUNTS = {"primary": 500, "fixed": 3200, "flow": 250, "common": 120}
EXPECTED_SOURCE_FILES = 12_309
MIN_CODE_TESTS = 275
MIN_PAPER_TESTS = 73
MIN_CITED_REFERENCES = 16
FIXED_FAMILIES = ("metr_la_dcrnn", "metr_la_gwn", "pems_bay_dcrnn", "pems_bay_gwn")
COMMON_FAMILIES = ("metr_la", "pems_bay")
EXPECTED_FIXED_BOOTSTRAP_SEEDS = dict(zip(FIXED_FAMILIES, range(1800, 1804)))
EXPECTED_COMMON_BOOTSTRAP_SEEDS = dict(zip(COMMON_FAMILIES, range(1900, 1902)))
PRIMARY_FAMILIES = {
    ("METR-LA", "dcrnn"), ("METR-LA", "gwn"),
    ("PeMS-Bay", "dcrnn"), ("PeMS-Bay", "gwn"),
}
FULL_RESOLUTION_SUPPORTS = {"METR-LA": 207, "PeMS-Bay": 325}
CAPACITY_CONFIGS = {
    "metr_la_dcrnn_h96": {"supports": [20, 80, 207], "random_seed": 1950},
    "pems_bay_dcrnn_h96": {"supports": [20, 80, 325], "random_seed": 1951},
}
RESOURCE_SUPPORTS = {
    "metr_la_dcrnn": {"20", "40", "80", "160", "207"},
    "metr_la_gwn": {"20", "40", "80", "160", "207"},
    "pems_bay_dcrnn": {"20", "40", "80", "160", "325"},
    "pems_bay_gwn": {"20", "40", "80", "160", "325"},
}
RESOURCE_FIELDS = {
    "total_trainable_parameters", "explicit_node_dependent_parameters",
    "forward_flops", "forward_wall_time_sec", "peak_cuda_memory_bytes",
    "graph_density_without_diagonal", "graph_mean_nonzero_degree",
    "graph_largest_component_diameter", "best_epoch", "stopped_epoch",
    "train_wall_time_sec", "train_validation_gap",
}


def read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def pytest_count(path: Path) -> int:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    matches = re.findall(r"(\d+) passed", text)
    return int(matches[-1]) if matches else 0

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def visual_render_valid(artifact_dir: Path, paper_dir: Path) -> tuple[bool, dict]:
    try:
        manifest = read(artifact_dir / "visual_render_manifest.json")
    except (FileNotFoundError, json.JSONDecodeError):
        return False, {"reason": "missing or invalid visual render manifest"}
    expected = {
        "paper": "main.pdf",
        "supplement": "supplement.pdf",
        "checklist": "ReproducibilityChecklist_filled.pdf",
    }
    records = manifest.get("documents", [])
    by_label = {item.get("label"): item for item in records if isinstance(item, dict)}
    valid = (
        manifest.get("status") == "all_submission_pages_rendered_for_manual_visual_qa"
        and int(manifest.get("dpi", 0)) >= 144
        and manifest.get("document_count") == 3
        and set(by_label) == set(expected)
    )
    rendered_root = artifact_dir / "rendered_pages"
    page_total = 0
    for label, pdf_name in expected.items():
        record = by_label.get(label, {})
        pdf = paper_dir / pdf_name
        pages = record.get("rendered_pages", [])
        valid = valid and record.get("pdf") == pdf_name and pdf.is_file()
        valid = valid and record.get("pdf_sha256") == (sha256(pdf) if pdf.is_file() else None)
        valid = valid and record.get("pdf_pages") == len(pages) and len(pages) > 0
        for index, page_record in enumerate(pages, start=1):
            raw_path = page_record.get("path", "")
            pure = PurePosixPath(str(raw_path).replace("\\", "/"))
            path_safe = bool(raw_path) and not pure.is_absolute() and ".." not in pure.parts
            page = rendered_root / pure
            valid = valid and path_safe and page.is_file() and page_record.get("page") == index
            if page.is_file():
                try:
                    width, height = png_dimensions(page)
                except ValueError:
                    valid = False
                else:
                    valid = valid and min(width, height) >= 800
                    valid = valid and page_record.get("width") == width and page_record.get("height") == height
                    valid = valid and page_record.get("sha256") == sha256(page)
            page_total += 1
        contact_record = record.get("contact_sheet", {})
        raw_contact = contact_record.get("path", "")
        pure_contact = PurePosixPath(str(raw_contact).replace("\\", "/"))
        contact_safe = bool(raw_contact) and not pure_contact.is_absolute() and ".." not in pure_contact.parts
        contact = rendered_root / pure_contact
        valid = valid and contact_safe and contact.is_file()
        if contact.is_file():
            try:
                width, height = png_dimensions(contact)
            except ValueError:
                valid = False
            else:
                valid = valid and contact_record.get("width") == width and contact_record.get("height") == height
                valid = valid and contact_record.get("sha256") == sha256(contact)
    return bool(valid), {"documents": len(by_label), "rendered_pages": page_total, "dpi": manifest.get("dpi")}


def finite_interval(payload: dict) -> bool:
    try:
        values = [float(payload[name]) for name in ("estimate", "ci_low", "ci_high")]
    except (KeyError, TypeError, ValueError):
        return False
    return all(math.isfinite(value) for value in values) and values[1] <= values[2]


def identified_curve_records_valid(
    payload: dict, expected_pairs: set[tuple[str, int]], expected_count: int,
) -> bool:
    slopes = payload.get("curve_slopes", [])
    records = payload.get("curve_records", [])
    if len(slopes) != expected_count or len(records) != expected_count:
        return False
    try:
        observed_pairs = {
            (str(record["partition_id"]), int(record["training_seed"]))
            for record in records
        }
        record_slopes = [float(record["slope"]) for record in records]
        numeric_slopes = [float(value) for value in slopes]
    except (KeyError, TypeError, ValueError):
        return False
    return (
        observed_pairs == expected_pairs
        and all(math.isfinite(value) for value in record_slopes + numeric_slopes)
        and all(
            math.isclose(record_value, array_value, rel_tol=1e-12, abs_tol=1e-12)
            for record_value, array_value in zip(record_slopes, numeric_slopes)
        )
    )


def identified_paired_records_valid(
    payload: dict, expected_pairs: set[tuple[str, int]], expected_count: int,
) -> bool:
    values = payload.get("paired_values", [])
    records = payload.get("paired_records", [])
    if len(values) != expected_count or len(records) != expected_count:
        return False
    try:
        observed_pairs = {
            (str(record["partition_id"]), int(record["training_seed"]))
            for record in records
        }
        numeric_values = [float(value) for value in values]
        numeric_records = [
            (
                float(record["direct_coarse_mae"]),
                float(record["fine_then_project_mae"]),
                float(record["direct_minus_fine_project"]),
                float(record["direct_over_fine_project"]),
            )
            for record in records
        ]
    except (KeyError, TypeError, ValueError):
        return False
    if observed_pairs != expected_pairs:
        return False
    for value, (direct, projected, difference, ratio) in zip(numeric_values, numeric_records):
        if not all(math.isfinite(item) for item in (value, direct, projected, difference, ratio)):
            return False
        if projected == 0:
            return False
        if not math.isclose(difference, direct - projected, rel_tol=1e-12, abs_tol=1e-12):
            return False
        if not math.isclose(value, difference, rel_tol=1e-12, abs_tol=1e-12):
            return False
        if not math.isclose(ratio, direct / projected, rel_tol=1e-12, abs_tol=1e-12):
            return False
    return True

def audit(artifact_dir: Path, paper_dir: Path) -> dict:
    checks: dict[str, dict] = {}
    errors: list[str] = []

    gate = read(artifact_dir / "completion_gate.json")
    observed_counts = {
        "primary": gate["primary"].get("complete_cells"),
        "fixed": gate["controls"]["fixed"].get("complete_cells"),
        "flow": gate["controls"]["flow"].get("complete_cells"),
        "common": gate["controls"]["common"].get("complete_cells"),
    }
    completion_valid = gate["primary"].get("valid") is True
    completion_valid &= all(report.get("valid") is True for report in gate["controls"].values())
    completion_valid &= observed_counts == EXPECTED_COUNTS
    checks["complete_preregistered_matrix"] = {
        "valid": completion_valid, "observed": observed_counts, "expected": EXPECTED_COUNTS,
    }
    if not completion_valid:
        errors.append("pre-registered result matrices are incomplete or invalid")

    fixed_valid = True
    fixed_details = {}
    fixed_payloads = {}
    for key in FIXED_FAMILIES:
        payload = read(artifact_dir / f"fixed_target_{key}.json")
        fixed_payloads[key] = payload
        valid = (
            len(payload.get("target_sets", [])) == 8
            and len(payload.get("training_seeds", [])) == 5
            and len(payload.get("contexts", [])) == 5
            and set(payload.get("contrasts", {})) == {"identity", "shuffled", "graph_off"}
        )
        valid &= payload.get("pair_count_per_context") == 40
        valid &= payload.get("complete_curve_count") == 40
        valid &= payload.get("bootstrap_unit") == "target set and training seed resampled as crossed factors"
        expected_contexts = {str(value) for value in payload.get("contexts", [])}
        expected_target_sets = {str(value) for value in payload.get("target_sets", [])}
        expected_seeds = {int(value) for value in payload.get("training_seeds", [])}
        expected_pairs = {
            (target_set, seed)
            for target_set in expected_target_sets for seed in expected_seeds
        }
        for contrast in payload.get("contrasts", {}).values():
            by_context = contrast.get("by_context", {})
            valid &= set(by_context) == expected_contexts
            valid &= all(
                len(item.get("pair_values", [])) == 40
                and len(item.get("paired_records", [])) == 40
                and {
                    (str(record.get("target_set_id")), int(record.get("training_seed", -1)))
                    for record in item.get("paired_records", [])
                } == expected_pairs
                and set(item.get("target_set_means", {})) == expected_target_sets
                and {int(seed) for seed in item.get("seed_means", {})} == expected_seeds
                and math.isfinite(float(item.get("mean_uplift", math.nan)))
                and math.isfinite(float(item.get("ci_low", math.nan)))
                and math.isfinite(float(item.get("ci_high", math.nan)))
                and float(item.get("ci_low", math.nan)) <= float(item.get("ci_high", math.nan))
                for item in by_context.values()
            )
            curves = contrast.get("per_target_set_context_curves", {})
            valid &= set(curves) == expected_target_sets and all(set(curve) == expected_contexts for curve in curves.values())
            trend = contrast.get("crossed_log_context_trend", {})
            valid &= finite_interval(trend)
            valid &= len(trend.get("per_target_seed_values", [])) == 40
            valid &= len(trend.get("paired_records", [])) == 40
            valid &= {
                (str(record.get("target_set_id")), int(record.get("training_seed", -1)))
                for record in trend.get("paired_records", [])
            } == expected_pairs
            valid &= set(trend.get("target_set_means", {})) == expected_target_sets
            valid &= {int(seed) for seed in trend.get("seed_means", {})} == expected_seeds
            valid &= len(trend.get("leave_one_target_set_out", [])) == 8
            valid &= len(trend.get("leave_one_seed_out", [])) == 5
            valid &= len(trend.get("leave_one_context_out", [])) == 5
        fixed_details[key] = valid
        fixed_valid &= valid
    checks["fixed_target_same_architecture_controls"] = {"valid": fixed_valid, "families": fixed_details}
    if not fixed_valid:
        errors.append("fixed-target crossed controls do not satisfy the 8x5x5 pairing contract")

    manifest_audit = read(artifact_dir / "target_manifest_audit.json")
    manifest_reports = manifest_audit.get("manifests", [])
    manifest_valid = (
        manifest_audit.get("valid") is True
        and len(manifest_reports) == 2
        and {report.get("dataset") for report in manifest_reports} == {"METR-LA", "PeMS-Bay"}
    )
    manifest_details = {}
    for report in manifest_reports:
        coverage = report.get("coverage", {})
        expected_set_ids = {f"stratified_{index:02d}" for index in range(8)}
        expected_bin_fields = {"degree_bins", "variability_bins", "graph_sector_bins"}
        per_set_coverage_valid = (
            set(coverage) == expected_set_ids
            and all(
                set(set_coverage) == expected_bin_fields
                and all(
                    sorted(int(value) for value in set_coverage[field]) == [0, 1, 2]
                    for field in expected_bin_fields
                )
                for set_coverage in coverage.values()
            )
        )
        global_bin_counts = report.get("global_bin_counts", {})
        global_bin_counts_valid = (
            set(global_bin_counts) == expected_bin_fields
            and all(
                set(counts) == {"0", "1", "2"}
                and all(int(counts[str(bin_index)]) > 0 for bin_index in (0, 1, 2))
                and sum(int(value) for value in counts.values()) == 80
                for counts in global_bin_counts.values()
            )
        )
        report_valid = (
            report.get("valid") is True
            and report.get("target_set_count") == 8
            and report.get("target_count_per_set") == 10
            and report.get("target_assignment_count") == 80
            and report.get("unique_target_set_count") == 8
            and report.get("unique_target_node_count", 0) >= 50
            and report.get("pairwise_overlap", {}).get("intersection_max", 99) <= 3
            and report.get("pairwise_overlap", {}).get("pair_count") == 28
            and report.get("maximum_target_node_reuse", 99) <= 4
            and per_set_coverage_valid
            and global_bin_counts_valid
        )
        manifest_valid &= report_valid
        manifest_details[str(report.get("dataset"))] = {
            "valid": report_valid,
            "unique_target_nodes": report.get("unique_target_node_count"),
            "maximum_pairwise_intersection": report.get("pairwise_overlap", {}).get("intersection_max"),
            "maximum_node_reuse": report.get("maximum_target_node_reuse"),
            "per_set_tertile_coverage": per_set_coverage_valid,
            "global_bin_counts": global_bin_counts_valid,
        }
    checks["fixed_target_manifest_diversity"] = {
        "valid": manifest_valid,
        "datasets": manifest_details,
    }
    if not manifest_valid:
        errors.append("fixed-target manifests do not prove the declared stratified target-set diversity")

    architecture = read(artifact_dir / "fixed_architecture_match.json")
    architecture_valid = (
        architecture.get("valid") is True
        and architecture.get("cell_count") == EXPECTED_COUNTS["fixed"]
        and architecture.get("paired_group_count") == EXPECTED_COUNTS["fixed"] // 4
        and architecture.get("mismatch_count") == 0
        and architecture.get("invalid_metadata_count") == 0
        and set(architecture.get("families", {})) == set(FIXED_FAMILIES)
        and all(
            family.get("matched_within_every_context") is True
            for family in architecture.get("families", {}).values()
        )
    )
    checks["fixed_target_parameter_match_audit"] = {
        "valid": architecture_valid,
        "cells": architecture.get("cell_count"),
        "paired_groups": architecture.get("paired_group_count"),
        "mismatches": architecture.get("mismatch_count"),
        "invalid_metadata": architecture.get("invalid_metadata_count"),
    }
    if not architecture_valid:
        errors.append("fixed-target graph variants are not proven parameter-matched within context")

    flow = read(artifact_dir / "flow_operator_matrix.json")
    flow_metrics = flow.get("metrics", {})
    flow_shapes = {key: value.get("cube_shape") for key, value in flow_metrics.items()}
    flow_valid = {"raw_mae_equal", "raw_mae_size_weighted"}.issubset(flow_metrics)
    for payload in flow_metrics.values():
        estimands = payload.get("estimand_definitions", {})
        partitions = [str(value) for value in payload.get("partitions", [])]
        seeds = [int(value) for value in payload.get("training_seeds", [])]
        expected_pairs = {(partition, seed) for partition in partitions for seed in seeds}
        flow_valid &= (
            payload.get("cube_shape") == [5, 5, 5]
            and len(payload.get("supports", [])) == 5
            and len(partitions) == 5
            and len(set(partitions)) == 5
            and len(seeds) == 5
            and len(set(seeds)) == 5
            and len(expected_pairs) == 25
            and "log(sum-target metric / mean-target metric)" in estimands.get(
                "paired_sum_minus_mean_slope", ""
            )
        )
        for name in ("sum_slope", "mean_slope", "paired_sum_minus_mean_slope"):
            inference = payload.get(name, {})
            flow_valid &= finite_interval(inference)
            flow_valid &= identified_curve_records_valid(inference, expected_pairs, 25)
            flow_valid &= len(inference.get("leave_one_hierarchy_out", [])) == 5
            flow_valid &= len(inference.get("leave_one_seed_out", [])) == 5
            flow_valid &= len(inference.get("leave_one_support_out", [])) == 5
    checks["matched_flow_operator_cube"] = {"valid": flow_valid, "cube_shapes": flow_shapes}
    if not flow_valid:
        errors.append("matched flow operator cube lacks complete identified curves or leave-one-out inference")

    common_details = {}
    common_payloads = {}
    for key in COMMON_FAMILIES:
        payload = read(artifact_dir / f"common_support_{key}.json")
        common_payloads[key] = payload
        supports = {str(value) for value in payload.get("support_counts", [])}
        partitions = [str(value) for value in payload.get("partition_ids", [])]
        seeds = [int(value) for value in payload.get("training_seeds", [])]
        expected_pairs = {(partition, seed) for partition in partitions for seed in seeds}
        effects = payload.get("paired_effect_by_support", {})
        estimands = payload.get("estimand_definitions", {})
        valid = (
            payload.get("complete_curve_count") == 15
            and len(partitions) == 3
            and len(set(partitions)) == 3
            and len(seeds) == 5
            and len(set(seeds)) == 5
            and len(expected_pairs) == 15
            and supports == {"20", "40", "80", "160"}
            and set(effects) == supports
            and "direct-coarse MAE / fine-then-project MAE" in estimands.get(
                "paired_ratio_slope", ""
            )
        )
        for effect in effects.values():
            try:
                interval = [float(effect[name]) for name in ("ci_low", "ci_high")]
                finite = all(math.isfinite(value) for value in interval) and interval[0] <= interval[1]
            except (KeyError, TypeError, ValueError):
                finite = False
            valid &= finite and identified_paired_records_valid(effect, expected_pairs, 15)
            valid &= len(effect.get("leave_one_hierarchy_out", [])) == 3
            valid &= len(effect.get("leave_one_seed_out", [])) == 5
        for name in ("direct_coarse_slope", "fine_then_project_slope", "paired_ratio_slope"):
            inference = payload.get(name, {})
            valid &= finite_interval(inference)
            valid &= identified_curve_records_valid(inference, expected_pairs, 15)
            valid &= len(inference.get("leave_one_hierarchy_out", [])) == 3
            valid &= len(inference.get("leave_one_seed_out", [])) == 5
            valid &= len(inference.get("leave_one_support_out", [])) == 4
        common_details[key] = valid
    common_valid = all(common_details.values())
    checks["common_support_paired_uncertainty"] = {"valid": common_valid, "families": common_details}
    if not common_valid:
        errors.append("common-support paired analysis lacks complete identified curves or leave-one-out inference")
    scale = read(artifact_dir / "scale_weighting_matrix.json")
    scale_families = scale.get("families", [])
    scale_seen = {(item.get("dataset"), item.get("model_kind")) for item in scale_families}
    scale_valid = len(scale_families) == 4 and scale_seen == PRIMARY_FAMILIES
    for family in scale_families:
        scale_valid &= family.get("curve_count") == 25
        metrics = family.get("metrics", {})
        for name in ("raw_mae_equal", "raw_mae_size_weighted", "model_minus_persistence_slope"):
            scale_valid &= finite_interval(metrics.get(name, {}))
    checks["primary_crossed_scale_matrix"] = {"valid": scale_valid, "families": sorted(map(str, scale_seen))}
    if not scale_valid:
        errors.append("primary scale/weighting matrix lacks four complete 5x5 crossed families")

    resource_details = {}
    for key, expected_supports in RESOURCE_SUPPORTS.items():
        payload = read(artifact_dir / f"resource_{key}.json")
        support_audit = payload.get("support_audit", {})
        valid = payload.get("source_result_count") == 125 and set(support_audit) == expected_supports
        for support in support_audit.values():
            fields = support.get("audit", {})
            valid &= support.get("run_count") == 25 and RESOURCE_FIELDS.issubset(fields)
            for field in RESOURCE_FIELDS:
                summary_field = fields.get(field, {})
                try:
                    mean = float(summary_field.get("mean"))
                except (TypeError, ValueError):
                    mean = float("nan")
                valid &= summary_field.get("n") == 25 and math.isfinite(mean)
        resource_details[key] = valid
    resource_valid = all(resource_details.values())
    checks["support_resource_optimization_audit"] = {"valid": resource_valid, "families": resource_details}
    if not resource_valid:
        errors.append("support resource/optimization summaries do not cover all four 5x5 primary families")

    sanity = read(artifact_dir / "full_resolution_sanity.json")
    sanity_rows = sanity.get("families", [])
    sanity_seen = {(row.get("dataset"), row.get("model_kind")) for row in sanity_rows}
    sanity_valid = (
        sanity.get("analysis_type") == "unperturbed_full_resolution_five_seed_sanity"
        and len(sanity_rows) == 4
        and sanity_seen == PRIMARY_FAMILIES
    )
    for row in sanity_rows:
        dataset = row.get("dataset")
        values = row.get("raw_mae_equal_by_seed", [])
        try:
            finite_values = len(values) == 5 and all(math.isfinite(float(value)) for value in values)
            finite_summary = all(
                math.isfinite(float(row.get(field, math.nan)))
                for field in ("mean", "std", "minimum", "maximum")
            )
        except (TypeError, ValueError):
            finite_values = finite_summary = False
        sanity_valid &= (
            dataset in FULL_RESOLUTION_SUPPORTS
            and row.get("support_count") == FULL_RESOLUTION_SUPPORTS.get(dataset)
            and row.get("training_seeds") == [0, 1, 2, 3, 4]
            and row.get("partition_id") == "nested_agglomerative_j0.000_h0"
            and finite_values and finite_summary
            and bool(row.get("evaluation_note"))
        )
    checks["full_resolution_five_seed_sanity"] = {
        "valid": bool(sanity_valid), "families": len(sanity_rows),
    }
    if not sanity_valid:
        errors.append("full-resolution sanity does not cover all four primary families with five valid seeds")

    capacity_details = {}
    capacity_valid = True
    for key, expected in CAPACITY_CONFIGS.items():
        payload = read(artifact_dir / f"capacity_{key}.json")
        valid = (
            payload.get("analysis_type") == "descriptive_paired_capacity_sensitivity"
            and payload.get("model") == "dcrnn"
            and payload.get("support_counts") == expected["supports"]
            and payload.get("partition_id") == "nested_agglomerative_j0.000_h0"
            and payload.get("training_seeds") == [0, 1]
            and int(payload.get("n_bootstrap", 0)) >= 5_000
            and payload.get("random_seed") == expected["random_seed"]
            and "selected-support capacity sensitivity" in payload.get("warning", "")
            and set(payload.get("support_results", {})) == {str(v) for v in expected["supports"]}
        )
        for support in payload.get("support_results", {}).values():
            for metric in ("raw_mae_equal", "persistence_relative_mae"):
                row = support.get(metric, {})
                try:
                    values = [float(row[field]) for field in (
                        "reference_mean", "alternative_mean", "alternative_minus_reference_mean",
                        "bootstrap_ci_low", "bootstrap_ci_high",
                    )]
                except (KeyError, TypeError, ValueError):
                    valid = False
                else:
                    valid &= all(math.isfinite(value) for value in values)
                    valid &= values[3] <= values[4]
        capacity_details[key] = valid
        capacity_valid &= valid
    checks["selected_capacity_sensitivity"] = {
        "valid": bool(capacity_valid), "families": capacity_details,
    }
    if not capacity_valid:
        errors.append("selected h=96 capacity sensitivity lacks complete paired provenance or inference")

    summary = read(artifact_dir / "analysis_summary.json")
    bootstrap_details = {
        "analysis_summary": summary.get("bootstrap_replicates", 0),
        "scale_weighting_matrix": scale.get("n_bootstrap", 0),
    }
    for key in FIXED_FAMILIES:
        bootstrap_details[f"fixed_target_{key}"] = read(
            artifact_dir / f"fixed_target_{key}.json"
        ).get("n_bootstrap", 0)
    for key in CAPACITY_CONFIGS:
        bootstrap_details[f"capacity_{key}"] = read(
            artifact_dir / f"capacity_{key}.json"
        ).get("n_bootstrap", 0)
    for metric, payload in flow.get("metrics", {}).items():
        bootstrap_details[f"flow_{metric}"] = payload.get("n_bootstrap", 0)
    for key in COMMON_FAMILIES:
        bootstrap_details[f"common_support_{key}"] = read(
            artifact_dir / f"common_support_{key}.json"
        ).get("n_bootstrap", 0)
    bootstrap_valid = bool(bootstrap_details) and all(
        count >= 5_000 for count in bootstrap_details.values()
    )
    checks["crossed_bootstrap_provenance"] = {
        "valid": bootstrap_valid, "replicates": bootstrap_details,
    }
    if not bootstrap_valid:
        errors.append("one or more final crossed analyses lack 5,000 recorded bootstrap replicates")
    seed_details = {
        "scale_weighting_matrix": scale.get("random_seed"),
        **{
            f"scale_family_{family.get('dataset')}_{family.get('model_kind')}": family.get("random_seed")
            for family in scale_families
        },
        **{
            f"fixed_target_{key}": payload.get("random_seed")
            for key, payload in fixed_payloads.items()
        },
        **{
            f"flow_{metric}": payload.get("random_seed")
            for metric, payload in flow_metrics.items()
        },
        **{
            f"common_support_{key}": payload.get("random_seed")
            for key, payload in common_payloads.items()
        },
    }
    seed_valid = bool(seed_details) and all(
        type(seed) is int and seed >= 0 for seed in seed_details.values()
    )
    for payload in flow_metrics.values():
        seed = payload.get("random_seed")
        if type(seed) is not int:
            seed_valid = False
            continue
        seed_valid &= payload.get("random_seeds") == {
            "sum": seed, "mean": seed + 1, "paired": seed + 2,
        }
    seed_valid &= all(
        seed_details.get(f"fixed_target_{key}") == expected
        for key, expected in EXPECTED_FIXED_BOOTSTRAP_SEEDS.items()
    )
    seed_valid &= all(
        seed_details.get(f"common_support_{key}") == expected
        for key, expected in EXPECTED_COMMON_BOOTSTRAP_SEEDS.items()
    )
    checks["deterministic_bootstrap_seed_provenance"] = {
        "valid": seed_valid, "seeds": seed_details,
    }
    if not seed_valid:
        errors.append("one or more crossed analyses lack replayable bootstrap seed provenance")
    decisions = read(artifact_dir / "claim_decisions.json")
    claim_recompute_error = None
    try:
        expected_decisions = build_claim_decisions(fixed_payloads, flow, common_payloads)
        claim_valid = decisions == expected_decisions
    except (KeyError, TypeError, ValueError) as exc:
        claim_valid = False
        claim_recompute_error = f"{type(exc).__name__}: {exc}"
    checks["predeclared_claim_policy"] = {
        "valid": claim_valid,
        "policy_version": decisions.get("policy_version"),
        "recomputed_exact_match": claim_valid,
        "recompute_error": claim_recompute_error,
    }
    if not claim_valid:
        errors.append("claim decisions do not exactly match the recomputed predeclared policy")

    source_manifest = read(artifact_dir / "analysis_source_manifest.json")
    provenance_valid = source_manifest.get("file_count") == EXPECTED_SOURCE_FILES
    provenance_valid &= len(source_manifest.get("files", [])) == source_manifest.get("file_count")
    provenance_valid &= all(len(item.get("sha256", "")) == 64 for item in source_manifest.get("files", []))
    paper_manifest = read(paper_dir / "paper_artifact_manifest.json")
    provenance_valid &= paper_manifest.get("status") == "materialized_from_verified_final_artifacts"
    checks["result_to_paper_provenance"] = {
        "valid": provenance_valid, "source_file_count": source_manifest.get("file_count", 0),
    }
    if not provenance_valid:
        errors.append("analysis or paper provenance manifest is invalid")
    archive_audit = read(artifact_dir / "anonymous_archive_audit.json")
    archive_path = artifact_dir / "code_and_data.zip"
    archive_clean = archive_audit.get("clean_room", {})
    archive_manifest = archive_audit.get("manifest", {})
    archive_valid = (
        archive_audit.get("valid") is True
        and archive_path.is_file()
        and archive_audit.get("archive_sha256") == sha256(archive_path)
        and archive_audit.get("archive_bytes") == archive_path.stat().st_size
        and archive_audit.get("archive_bytes", 0) <= archive_audit.get("max_archive_bytes", -1)
        and archive_manifest.get("analysis_source_file_count") == source_manifest.get("file_count")
        and archive_manifest.get("result_sidecar_file_count") == EXPECTED_SOURCE_FILES - 3
        and archive_manifest.get("required_manifest_file_count") == 3
        and archive_manifest.get("environment_file") == "ENVIRONMENT.md"
        and archive_manifest.get("requirements_file") == "requirements.txt"
        and not archive_audit.get("privacy_findings")
        and archive_clean.get("hashes_verified") == archive_audit.get("file_count") - 1
        and archive_clean.get("python_files_compiled", 0) > 0
        and archive_clean.get("shell_files_checked") == 4
        and archive_clean.get("result_verifier_valid") is True
        and archive_clean.get("paper_materialization_valid") is True
        and archive_clean.get("citation_integrity_valid") is True
    )
    checks["anonymous_archive_clean_room"] = {
        "valid": archive_valid,
        "archive_bytes": archive_audit.get("archive_bytes"),
        "files": archive_audit.get("file_count"),
        "analysis_sources": archive_manifest.get("analysis_source_file_count"),
        "result_sidecars": archive_manifest.get("result_sidecar_file_count"),
    }
    if not archive_valid:
        errors.append("anonymous code-and-data archive failed privacy, integrity, or clean-room gates")

    identification = (paper_dir / "tables" / "identification_estimands.tex").read_text(encoding="utf-8")
    identification_tokens = (
        "Held fixed", "Changed", "Identifies", "Does not establish",
        "Support curve", r"Delta_{\mathrm{support}}",
        "Fixed target", r"Delta_{\mathrm{graph},a}",
        "Common reporting support", r"Delta_{\mathrm{repr}}",
        "Target operator", "Operator-dependent slope contrast",
        "Evaluation weights", "Weighting-induced slope contrast",
        "Temporal baseline", "Relative temporal-difficulty contrast",
    )
    identification_valid = all(token in identification for token in identification_tokens)
    checks["explicit_identification_map"] = {
        "valid": identification_valid,
        "required_tokens": list(identification_tokens),
    }
    if not identification_valid:
        errors.append("identification map does not expose the required estimand boundaries")

    code_tests = pytest_count(artifact_dir / "code_pytest.log")
    paper_tests = pytest_count(artifact_dir / "paper_pytest.log")
    tests_valid = code_tests >= MIN_CODE_TESTS and paper_tests >= MIN_PAPER_TESTS
    checks["final_test_suites"] = {
        "valid": tests_valid, "code_passed": code_tests, "paper_passed": paper_tests,
        "minimum_code": MIN_CODE_TESTS, "minimum_paper": MIN_PAPER_TESTS,
    }
    if not tests_valid:
        errors.append("final code or paper test log does not report passing tests")

    readiness = read(artifact_dir / "final_submission_readiness.json")
    readiness_warnings = readiness.get("warnings", [])
    overflow_warnings = [
        warning for warning in readiness_warnings
        if "overflow" in str(warning.get("reason", "")).lower()
    ]
    submission_valid = (
        readiness.get("valid") is True
        and not readiness.get("errors")
        and not overflow_warnings
    )
    checks["submission_readiness"] = {
        "valid": submission_valid,
        "warnings": readiness_warnings,
        "overflow_warnings": overflow_warnings,
    }
    if not submission_valid:
        errors.append("final submission-readiness audit failed")

    visual_valid, visual_details = visual_render_valid(artifact_dir, paper_dir)
    checks["rendered_visual_qa_artifacts"] = {"valid": visual_valid, **visual_details}
    if not visual_valid:
        errors.append("final PDF visual-QA renders or hashes are incomplete or inconsistent")

    citation = read(artifact_dir / "final_citation_audit.json")
    citation_records = citation.get("verification_records", [])
    cited_count = int(citation.get("cited_key_count", 0))
    citation_paths = [citation.get("bib_path", ""), *citation.get("audited_tex_files", [])]
    citation_paths_safe = bool(citation_paths) and all(
        path
        and not PurePosixPath(path).is_absolute()
        and not PureWindowsPath(path).is_absolute()
        and ".." not in PurePosixPath(path.replace("\\", "/")).parts
        for path in citation_paths
    )
    citation_valid = (
        citation.get("valid") is True
        and not citation.get("errors")
        and citation_paths_safe
        and cited_count >= MIN_CITED_REFERENCES
        and len(citation.get("cited_keys", [])) == cited_count
        and len(citation_records) == cited_count
        and all(
            record.get("key") and record.get("title") and record.get("authoritative_url")
            for record in citation_records
        )
    )
    checks["final_citation_integrity"] = {
        "valid": citation_valid,
        "cited_references": cited_count,
        "minimum_cited_references": MIN_CITED_REFERENCES,
    }
    if not citation_valid:
        errors.append("final main-plus-supplement citation integrity audit failed")

    reviewer_priority_items = {
        "independent_replication_and_crossed_uncertainty": (
            scale_valid and fixed_valid and bootstrap_valid
        ),
        "multi_target_selection_robustness": fixed_valid and manifest_valid,
        "same_architecture_graph_ablations_for_both_backbones": (
            fixed_valid and architecture_valid
        ),
        "expanded_common_support_paired_control": common_valid,
        "physically_declared_flow_operator_sensitivity": flow_valid,
        "benchmark_fidelity_capacity_and_resource_audit": (
            sanity_valid and capacity_valid and resource_valid
        ),
        "narrow_traffic_benchmark_generality_boundary": (
            submission_valid and readiness.get("scope_valid") is True
        ),
    }
    reviewer_priority_valid = all(reviewer_priority_items.values())
    checks["reviewer_priority_coverage"] = {
        "valid": reviewer_priority_valid,
        "items": reviewer_priority_items,
    }
    if not reviewer_priority_valid:
        errors.append("one or more latest-review priority items lack direct accepted evidence")

    machine_valid = not errors and all(item["valid"] for item in checks.values())
    return {
        "audit_type": "aaai_revision_predeclared_acceptance",
        "machine_valid": machine_valid,
        "evidence_strength_gate": "weak_accept_or_above_candidate" if machine_valid else "not_met",
        "interpretation": (
            "The predeclared completeness, identification, uncertainty, provenance, and submission gates pass; "
            "this is an evidence-strength assessment, not a prediction of reviewer scores."
            if machine_valid else
            "At least one predeclared evidence or submission gate remains unsatisfied."
        ),
        "checks": checks,
        "errors": errors,
        "manual_gates_remaining": [
            "visual inspection of every final PDF page at normal zoom",
            "OpenReview author/topic/conflict metadata confirmation",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(args.artifact_dir, args.paper_dir)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["machine_valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
