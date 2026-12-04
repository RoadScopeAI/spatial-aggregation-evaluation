import hashlib
import json
import struct
from pathlib import Path

import pytest

from experiment_manifest import primary_speed_cells
from final_acceptance_audit import EXPECTED_SOURCE_FILES, audit
from result_claim_gate import build_claim_decisions
from revision_artifact_verifier import (
    _common_paths,
    common_support_cells,
    fixed_target_cells,
    flow_cells,
)
from run_revision_analysis import CAPACITY_CONFIGS, CAPACITY_SEEDS


def write(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_expected_source_file_count_matches_registered_matrix(tmp_path):
    common_files = {
        path
        for cell in common_support_cells()
        for path in _common_paths(tmp_path, cell)
    }
    capacity_files = sum(
        len(config["supports"]) * len(CAPACITY_SEEDS) * 3
        for config in CAPACITY_CONFIGS.values()
    )
    derived = (
        len(primary_speed_cells()) * 3
        + len(fixed_target_cells(8)) * 3
        + len(flow_cells()) * 3
        + len(common_files)
        + capacity_files
        + 3  # target-set and primary-speed manifests
    )
    assert derived == EXPECTED_SOURCE_FILES == 12_309


def inference(
    curve_count: int, partitions: list[int] | None = None,
    seeds: list[int] | None = None, support_count: int | None = None,
) -> dict:
    payload = {
        "estimate": 0.1, "ci_low": 0.05, "ci_high": 0.15,
        "curve_slopes": [0.1] * curve_count,
    }
    if partitions is not None and seeds is not None and support_count is not None:
        payload.update({
            "curve_records": [
                {"partition_id": partition, "training_seed": seed, "slope": 0.1}
                for partition in partitions for seed in seeds
            ],
            "leave_one_hierarchy_out": [0.1] * len(partitions),
            "leave_one_seed_out": [0.1] * len(seeds),
            "leave_one_support_out": [0.1] * support_count,
        })
    return payload

def fixed_contrast(contexts: list[int]) -> dict:
    target_sets = [f"set_{index}" for index in range(8)]
    seeds = list(range(5))
    paired_records = [
        {"target_set_id": target_set, "training_seed": seed}
        for target_set in target_sets for seed in seeds
    ]
    return {
        "by_context": {
            str(context): {
                "mean_uplift": 0.01,
                "ci_low": 0.0,
                "ci_high": 0.02,
                "pair_values": [0.01] * 40,
                "paired_records": paired_records,
                "target_set_means": {f"set_{index}": 0.01 for index in range(8)},
                "seed_means": {str(seed): 0.01 for seed in range(5)},
                "positive_pair_fraction": 1.0,
            }
            for context in contexts
        },
        "per_target_set_context_curves": {
            f"set_{index}": {str(context): 0.01 for context in contexts}
            for index in range(8)
        },
        "crossed_log_context_trend": {
            "estimate": 0.01,
            "ci_low": 0.0,
            "ci_high": 0.02,
            "per_target_seed_values": [0.01] * 40,
            "paired_records": paired_records,
            "target_set_means": {f"set_{index}": 0.01 for index in range(8)},
            "seed_means": {str(seed): 0.01 for seed in range(5)},
            "leave_one_target_set_out": [0.01] * 8,
            "leave_one_seed_out": [0.01] * 5,
            "leave_one_context_out": [0.01] * 5,
        },
    }


def resource_payload(supports: list[int]) -> dict:
    fields = (
        "total_trainable_parameters", "explicit_node_dependent_parameters",
        "forward_flops", "forward_wall_time_sec", "peak_cuda_memory_bytes",
        "graph_density_without_diagonal", "graph_mean_nonzero_degree",
        "graph_largest_component_diameter", "best_epoch", "stopped_epoch",
        "train_wall_time_sec", "train_validation_gap",
    )
    return {
        "source_result_count": 125,
        "support_audit": {
            str(support): {
                "run_count": 25,
                "audit": {name: {"n": 25, "mean": 1.0} for name in fields},
            }
            for support in supports
        },
    }


def fixture(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    paper = tmp_path / "paper"
    artifacts.mkdir()
    (paper / "tables").mkdir(parents=True)
    write(artifacts / "completion_gate.json", {
        "primary": {"valid": True, "complete_cells": 500},
        "controls": {
            "fixed": {"valid": True, "complete_cells": 3200},
            "flow": {"valid": True, "complete_cells": 250},
            "common": {"valid": True, "complete_cells": 120},
        },
    })
    fixed_contexts = [20, 40, 80, 160, 207]
    fixed = {
        "target_sets": [f"set_{index}" for index in range(8)], "training_seeds": list(range(5)),
        "contexts": fixed_contexts, "n_bootstrap": 5000, "random_seed": 1800,
        "bootstrap_unit": "target set and training seed resampled as crossed factors",
        "complete_curve_count": 40, "pair_count_per_context": 40,
        "contrasts": {
            name: fixed_contrast(fixed_contexts)
            for name in ("identity", "shuffled", "graph_off")
        },
    }
    fixed_payloads = {}
    for index, key in enumerate(("metr_la_dcrnn", "metr_la_gwn", "pems_bay_dcrnn", "pems_bay_gwn")):
        payload = json.loads(json.dumps(fixed))
        payload["random_seed"] = 1800 + index
        fixed_payloads[key] = payload
        write(artifacts / f"fixed_target_{key}.json", payload)
    manifest_report = lambda dataset, unique_nodes, max_overlap, max_reuse: {
        "dataset": dataset,
        "valid": True,
        "target_set_count": 8,
        "target_count_per_set": 10,
        "target_assignment_count": 80,
        "unique_target_set_count": 8,
        "unique_target_node_count": unique_nodes,
        "maximum_target_node_reuse": max_reuse,
        "pairwise_overlap": {"intersection_max": max_overlap, "pair_count": 28},
        "coverage": {
            f"stratified_{index:02d}": {
                field: [0, 1, 2]
                for field in ("degree_bins", "variability_bins", "graph_sector_bins")
            }
            for index in range(8)
        },
        "global_bin_counts": {
            field: {"0": 20, "1": 30, "2": 30}
            for field in ("degree_bins", "variability_bins", "graph_sector_bins")
        },
    }
    write(artifacts / "target_manifest_audit.json", {
        "valid": True,
        "manifests": [
            manifest_report("METR-LA", 60, 3, 4),
            manifest_report("PeMS-Bay", 68, 2, 3),
        ],
    })
    write(artifacts / "fixed_architecture_match.json", {
        "valid": True, "cell_count": 3200, "paired_group_count": 800,
        "mismatch_count": 0, "invalid_metadata_count": 0,
        "families": {
            key: {"matched_within_every_context": True}
            for key in ("metr_la_dcrnn", "metr_la_gwn", "pems_bay_dcrnn", "pems_bay_gwn")
        },
    })
    flow_partitions = list(range(5))
    flow_seeds = list(range(5))
    flow_metric = {
        "cube_shape": [5, 5, 5], "n_bootstrap": 5000, "random_seed": 1850,
        "random_seeds": {"sum": 1850, "mean": 1851, "paired": 1852},
        "supports": [20, 40, 80, 160, 307],
        "partitions": flow_partitions, "training_seeds": flow_seeds,
        "estimand_definitions": {
            "paired_sum_minus_mean_slope": "log(sum-target metric / mean-target metric)",
        },
        "sum_slope": inference(25, flow_partitions, flow_seeds, 5),
        "mean_slope": inference(25, flow_partitions, flow_seeds, 5),
        "paired_sum_minus_mean_slope": inference(25, flow_partitions, flow_seeds, 5),
    }
    flow_payload = {
        "metrics": {"raw_mae_equal": flow_metric, "raw_mae_size_weighted": flow_metric},
    }
    write(artifacts / "flow_operator_matrix.json", flow_payload)
    common_partitions = list(range(3))
    common_seeds = list(range(5))
    common_pairs = [
        {
            "partition_id": partition,
            "training_seed": seed,
            "direct_coarse_mae": 1.0,
            "fine_then_project_mae": 1.0,
            "direct_minus_fine_project": 0.0,
            "direct_over_fine_project": 1.0,
        }
        for partition in common_partitions for seed in common_seeds
    ]
    common = {
        "complete_curve_count": 15, "n_bootstrap": 5000, "random_seed": 1900,
        "support_counts": [20, 40, 80, 160],
        "partition_ids": common_partitions, "training_seeds": common_seeds,
        "estimand_definitions": {
            "paired_ratio_slope": "direct-coarse MAE / fine-then-project MAE",
        },
        "direct_coarse_slope": inference(15, common_partitions, common_seeds, 4),
        "fine_then_project_slope": inference(15, common_partitions, common_seeds, 4),
        "paired_ratio_slope": inference(15, common_partitions, common_seeds, 4),
        "paired_effect_by_support": {
            str(support): {
                "ci_low": -0.1, "ci_high": 0.1,
                "direct_minus_fine_project_mean": 0.0,
                "direct_over_fine_project_mean": 1.0,
                "leave_one_hierarchy_out": [0.0] * 3,
                "leave_one_seed_out": [0.0] * 5,
                "paired_values": [0.0] * 15,

                "paired_records": common_pairs,
            }
            for support in [20, 40, 80, 160]
        },
    }
    common_payloads = {}
    for index, key in enumerate(("metr_la", "pems_bay")):
        payload = json.loads(json.dumps(common))
        payload["random_seed"] = 1900 + index
        common_payloads[key] = payload
        write(artifacts / f"common_support_{key}.json", payload)
    scale_family = lambda dataset, model: {
        "dataset": dataset, "model_kind": model, "curve_count": 25,
        "random_seed": 1701,
        "metrics": {
            name: inference(25)
            for name in ("raw_mae_equal", "raw_mae_size_weighted", "model_minus_persistence_slope")
        },
    }
    write(artifacts / "scale_weighting_matrix.json", {
        "n_bootstrap": 5000, "random_seed": 1701,
        "families": [
            scale_family(dataset, model)
            for dataset in ("METR-LA", "PeMS-Bay") for model in ("dcrnn", "gwn")
        ],
    })
    for key, supports in {
        "metr_la_dcrnn": [20, 40, 80, 160, 207],
        "metr_la_gwn": [20, 40, 80, 160, 207],
        "pems_bay_dcrnn": [20, 40, 80, 160, 325],
        "pems_bay_gwn": [20, 40, 80, 160, 325],
    }.items():
        write(artifacts / f"resource_{key}.json", resource_payload(supports))
    write(artifacts / "full_resolution_sanity.json", {
        "analysis_type": "unperturbed_full_resolution_five_seed_sanity",
        "families": [
            {
                "dataset": dataset, "model_kind": model,
                "support_count": 207 if dataset == "METR-LA" else 325,
                "partition_id": "nested_agglomerative_j0.000_h0",
                "training_seeds": [0, 1, 2, 3, 4],
                "raw_mae_equal_by_seed": [1.0, 1.1, 1.2, 1.3, 1.4],
                "mean": 1.2, "std": 0.158, "minimum": 1.0, "maximum": 1.4,
                "evaluation_note": "Raw mph MAE over the declared forecast output.",
            }
            for dataset in ("METR-LA", "PeMS-Bay")
            for model in ("dcrnn", "gwn")
        ],
    })
    for key, supports, random_seed in (
        ("metr_la_dcrnn_h96", [20, 80, 207], 1950),
        ("pems_bay_dcrnn_h96", [20, 80, 325], 1951),
    ):
        write(artifacts / f"capacity_{key}.json", {
            "analysis_type": "descriptive_paired_capacity_sensitivity",
            "warning": "This is a selected-support capacity sensitivity, not tuning.",
            "model": "dcrnn", "support_counts": supports,
            "partition_id": "nested_agglomerative_j0.000_h0",
            "training_seeds": [0, 1], "n_bootstrap": 5000,
            "random_seed": random_seed,
            "support_results": {
                str(support): {
                    metric: {
                        "reference_mean": 1.0, "alternative_mean": 0.99,
                        "alternative_minus_reference_mean": -0.01,
                        "bootstrap_ci_low": -0.02, "bootstrap_ci_high": 0.0,
                    }
                    for metric in ("raw_mae_equal", "persistence_relative_mae")
                }
                for support in supports
            },
        })
    write(artifacts / "analysis_summary.json", {"bootstrap_replicates": 5000})
    write(artifacts / "claim_decisions.json", build_claim_decisions(
        fixed_payloads,
        flow_payload,
        common_payloads,
    ))
    write(artifacts / "analysis_source_manifest.json", {
        "file_count": 12_309, "files": [{"sha256": "a" * 64}] * 12_309,
    })
    archive = artifacts / "code_and_data.zip"
    archive.write_bytes(b"synthetic archive")
    write(artifacts / "anonymous_archive_audit.json", {
        "valid": True,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archive_bytes": archive.stat().st_size,
        "max_archive_bytes": 1024,
        "file_count": 11,
        "privacy_findings": [],
        "manifest": {
            "analysis_source_file_count": 12_309,
            "result_sidecar_file_count": 12_306,
            "required_manifest_file_count": 3,
            "environment_file": "ENVIRONMENT.md",
            "requirements_file": "requirements.txt",
        },
        "clean_room": {
            "hashes_verified": 10,
            "python_files_compiled": 4,
            "shell_files_checked": 4,
            "result_verifier_valid": True,
            "paper_materialization_valid": True,
            "citation_integrity_valid": True,
        },
    })
    write(paper / "paper_artifact_manifest.json", {
        "status": "materialized_from_verified_final_artifacts",
    })
    (paper / "tables" / "identification_estimands.tex").write_text(
        r"Held fixed Changed Identifies Does not establish "
        r"Support curve $\Delta_{\mathrm{support}}$ "
        r"Fixed target $\Delta_{\mathrm{graph},a}$ "
        r"Common reporting support $\Delta_{\mathrm{repr}}$ "
        r"Target operator Operator-dependent slope contrast "
        r"Evaluation weights Weighting-induced slope contrast "
        r"Temporal baseline Relative temporal-difficulty contrast",
        encoding="utf-8",
    )
    (artifacts / "code_pytest.log").write_text("275 passed", encoding="utf-8")
    (artifacts / "paper_pytest.log").write_text("73 passed", encoding="utf-8")
    citation_records = [
        {"key": f"ref{index}", "title": f"Verified reference {index}",
         "authoritative_url": f"https://publisher.example/ref{index}"}
        for index in range(16)
    ]
    write(artifacts / "final_citation_audit.json", {
        "valid": True,
        "errors": [],
        "cited_key_count": len(citation_records),
        "cited_keys": [record["key"] for record in citation_records],
        "verification_records": citation_records,
        "bib_path": "refs.bib",
        "audited_tex_files": ["main.tex", "supplement.tex", "tables/results.tex"],
    })
    write(artifacts / "final_submission_readiness.json", {
        "valid": True, "scope_valid": True, "errors": [], "warnings": [],
    })
    visual_root = artifacts / "rendered_pages"
    visual_documents = []
    for label, pdf_name in {
        "paper": "main.pdf", "supplement": "supplement.pdf",
        "checklist": "ReproducibilityChecklist_filled.pdf",
    }.items():
        pdf = paper / pdf_name
        pdf.write_bytes(("synthetic:" + pdf_name).encode())
        page = visual_root / label / "page-1.png"
        page.parent.mkdir(parents=True, exist_ok=True)
        png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 1224, 1584)
        page.write_bytes(png)
        contact = visual_root / f"{label}_contact_sheet.png"
        contact.write_bytes(png)
        visual_documents.append({
            "label": label, "pdf": pdf_name, "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
            "pdf_pages": 1,
            "rendered_pages": [{
                "page": 1, "path": f"{label}/page-1.png", "width": 1224, "height": 1584,
                "sha256": hashlib.sha256(page.read_bytes()).hexdigest(),
            }],
            "contact_sheet": {
                "path": f"{label}_contact_sheet.png", "width": 1224, "height": 1584,
                "sha256": hashlib.sha256(contact.read_bytes()).hexdigest(),
            },
        })
    write(artifacts / "visual_render_manifest.json", {
        "status": "all_submission_pages_rendered_for_manual_visual_qa",
        "dpi": 144, "document_count": 3, "documents": visual_documents,
    })
    return artifacts, paper


def test_acceptance_audit_passes_complete_predeclared_evidence(tmp_path):
    artifacts, paper = fixture(tmp_path)
    payload = audit(artifacts, paper)
    assert payload["machine_valid"]
    assert payload["evidence_strength_gate"] == "weak_accept_or_above_candidate"
    assert payload["checks"]["fixed_target_same_architecture_controls"]["valid"]
    assert payload["checks"]["fixed_target_parameter_match_audit"]["valid"]
    assert payload["checks"]["fixed_target_manifest_diversity"]["valid"]
    assert payload["checks"]["full_resolution_five_seed_sanity"]["valid"]
    assert payload["checks"]["selected_capacity_sensitivity"]["valid"]
    assert payload["checks"]["reviewer_priority_coverage"]["valid"]
    assert payload["checks"]["final_citation_integrity"]["valid"]
    assert all(payload["checks"]["reviewer_priority_coverage"]["items"].values())
    assert payload["manual_gates_remaining"]


def test_acceptance_rejects_tampered_visual_page(tmp_path):
    artifacts, paper = fixture(tmp_path)
    page = artifacts / "rendered_pages" / "paper" / "page-1.png"
    page.write_bytes(page.read_bytes() + b"tampered")
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["rendered_visual_qa_artifacts"]["valid"]


def test_acceptance_rejects_corrupt_visual_page_without_crashing(tmp_path):
    artifacts, paper = fixture(tmp_path)
    page = artifacts / "rendered_pages" / "paper" / "page-1.png"
    page.write_bytes(b"truncated")
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["rendered_visual_qa_artifacts"]["valid"]


def test_acceptance_rejects_incomplete_visual_manifest(tmp_path):
    artifacts, paper = fixture(tmp_path)
    manifest = json.loads((artifacts / "visual_render_manifest.json").read_text(encoding="utf-8"))
    manifest["documents"] = manifest["documents"][:-1]
    manifest["document_count"] = 2
    write(artifacts / "visual_render_manifest.json", manifest)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["rendered_visual_qa_artifacts"]["valid"]


def test_acceptance_rejects_vertical_overflow_warning(tmp_path):
    artifacts, paper = fixture(tmp_path)
    readiness = json.loads((artifacts / "final_submission_readiness.json").read_text())
    readiness["warnings"] = [{"file": "main.log", "reason": "vertical overflow: 1.5pt"}]
    write(artifacts / "final_submission_readiness.json", readiness)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["submission_readiness"]["valid"]
    assert payload["checks"]["submission_readiness"]["overflow_warnings"]

def test_acceptance_rejects_missing_bootstrap_seed_provenance(tmp_path):
    artifacts, paper = fixture(tmp_path)
    common = json.loads((artifacts / "common_support_metr_la.json").read_text(encoding="utf-8"))
    common.pop("random_seed")
    write(artifacts / "common_support_metr_la.json", common)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["deterministic_bootstrap_seed_provenance"]["valid"]

def test_acceptance_audit_rejects_incomplete_citation_provenance(tmp_path):
    artifacts, paper = fixture(tmp_path)
    citation = json.loads((artifacts / "final_citation_audit.json").read_text())
    citation["verification_records"][0].pop("authoritative_url")
    write(artifacts / "final_citation_audit.json", citation)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["final_citation_integrity"]["valid"]


WINDOWS_PRIVATE_PATH = "C:" + "\\private\\paper\\main.tex"

@pytest.mark.parametrize("unsafe_path", ["/private/paper/main.tex", WINDOWS_PRIVATE_PATH])
def test_acceptance_audit_rejects_absolute_citation_source_path(tmp_path, unsafe_path):
    artifacts, paper = fixture(tmp_path)
    citation = json.loads((artifacts / "final_citation_audit.json").read_text())
    citation["audited_tex_files"][0] = unsafe_path
    write(artifacts / "final_citation_audit.json", citation)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["final_citation_integrity"]["valid"]


def test_acceptance_audit_rejects_missing_fixed_target_cell(tmp_path):
    artifacts, paper = fixture(tmp_path)
    gate = json.loads((artifacts / "completion_gate.json").read_text())
    gate["controls"]["fixed"]["complete_cells"] = 3199
    write(artifacts / "completion_gate.json", gate)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert payload["evidence_strength_gate"] == "not_met"

    gate["controls"]["fixed"]["complete_cells"] = 3200
    write(artifacts / "completion_gate.json", gate)
    fixed = json.loads((artifacts / "fixed_target_metr_la_dcrnn.json").read_text())
    fixed["complete_curve_count"] = 39
    write(artifacts / "fixed_target_metr_la_dcrnn.json", fixed)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_same_architecture_controls"]["valid"]

def test_acceptance_audit_rejects_unproven_narrow_scope_boundary(tmp_path):
    artifacts, paper = fixture(tmp_path)
    readiness = json.loads((artifacts / "final_submission_readiness.json").read_text())
    readiness["scope_valid"] = False
    write(artifacts / "final_submission_readiness.json", readiness)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    coverage = payload["checks"]["reviewer_priority_coverage"]
    assert not coverage["valid"]
    assert not coverage["items"]["narrow_traffic_benchmark_generality_boundary"]


def test_acceptance_audit_rejects_parameter_mismatch(tmp_path):
    artifacts, paper = fixture(tmp_path)
    architecture = json.loads((artifacts / "fixed_architecture_match.json").read_text())
    architecture["valid"] = False
    architecture["mismatch_count"] = 1
    write(artifacts / "fixed_architecture_match.json", architecture)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_parameter_match_audit"]["valid"]

def test_acceptance_audit_rejects_archive_citation_reproduction_failure(tmp_path):
    artifacts, paper = fixture(tmp_path)
    archive = json.loads((artifacts / "anonymous_archive_audit.json").read_text())
    archive["clean_room"]["citation_integrity_valid"] = False
    write(artifacts / "anonymous_archive_audit.json", archive)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["anonymous_archive_clean_room"]["valid"]


def test_acceptance_audit_rejects_archive_privacy_failure(tmp_path):
    artifacts, paper = fixture(tmp_path)
    archive = json.loads((artifacts / "anonymous_archive_audit.json").read_text())
    archive["valid"] = False
    archive["privacy_findings"] = [{"rule": "private_host", "path": "code/x.py"}]
    write(artifacts / "anonymous_archive_audit.json", archive)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["anonymous_archive_clean_room"]["valid"]

def test_acceptance_audit_rejects_common_support_without_paired_uncertainty(tmp_path):
    artifacts, paper = fixture(tmp_path)
    common = json.loads((artifacts / "common_support_metr_la.json").read_text())
    del common["paired_effect_by_support"]["20"]["paired_values"]
    write(artifacts / "common_support_metr_la.json", common)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["common_support_paired_uncertainty"]["valid"]


def test_acceptance_audit_rejects_incomplete_resource_matrix(tmp_path):
    artifacts, paper = fixture(tmp_path)
    resource = json.loads((artifacts / "resource_pems_bay_gwn.json").read_text())
    del resource["support_audit"]["325"]["audit"]["forward_flops"]
    write(artifacts / "resource_pems_bay_gwn.json", resource)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["support_resource_optimization_audit"]["valid"]


@pytest.mark.parametrize("tamper", ["missing_seed", "wrong_support"])
def test_acceptance_audit_rejects_invalid_full_resolution_sanity(tmp_path, tamper):
    artifacts, paper = fixture(tmp_path)
    sanity_path = artifacts / "full_resolution_sanity.json"
    sanity = json.loads(sanity_path.read_text())
    if tamper == "missing_seed":
        sanity["families"][0]["training_seeds"] = [0, 1, 2, 3]
        sanity["families"][0]["raw_mae_equal_by_seed"] = [1.0, 1.1, 1.2, 1.3]
    else:
        sanity["families"][2]["support_count"] = 324
    write(sanity_path, sanity)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["full_resolution_five_seed_sanity"]["valid"]


@pytest.mark.parametrize("tamper", ["bootstrap", "support"])
def test_acceptance_audit_rejects_invalid_capacity_sensitivity(tmp_path, tamper):
    artifacts, paper = fixture(tmp_path)
    path = artifacts / "capacity_pems_bay_dcrnn_h96.json"
    capacity = json.loads(path.read_text())
    if tamper == "bootstrap":
        capacity["n_bootstrap"] = 4999
    else:
        capacity["support_counts"] = [20, 80, 324]
    write(path, capacity)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["selected_capacity_sensitivity"]["valid"]


def test_acceptance_audit_rejects_incomplete_crossed_scale_family(tmp_path):
    artifacts, paper = fixture(tmp_path)
    scale = json.loads((artifacts / "scale_weighting_matrix.json").read_text())
    scale["families"][0]["curve_count"] = 24
    write(artifacts / "scale_weighting_matrix.json", scale)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["primary_crossed_scale_matrix"]["valid"]


def test_clean_room_archive_is_machine_gate_not_manual_gate(tmp_path):
    artifacts, paper = fixture(tmp_path)
    payload = audit(artifacts, paper)
    assert payload["checks"]["anonymous_archive_clean_room"]["valid"]
    assert len(payload["manual_gates_remaining"]) == 2
    assert all("clean-room" not in item for item in payload["manual_gates_remaining"])

    archive_audit = json.loads((artifacts / "anonymous_archive_audit.json").read_text())
    archive_audit["manifest"].pop("environment_file")
    write(artifacts / "anonymous_archive_audit.json", archive_audit)
    tampered = audit(artifacts, paper)
    assert not tampered["checks"]["anonymous_archive_clean_room"]["valid"]

def test_acceptance_audit_rejects_narrow_test_logs(tmp_path):
    artifacts, paper = fixture(tmp_path)
    (artifacts / "code_pytest.log").write_text("1 passed", encoding="utf-8")
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["final_test_suites"]["valid"]


def test_acceptance_audit_rejects_insufficient_target_manifest_diversity(tmp_path):
    artifacts, paper = fixture(tmp_path)
    manifest = json.loads((artifacts / "target_manifest_audit.json").read_text())
    manifest["manifests"][0]["unique_target_node_count"] = 49
    write(artifacts / "target_manifest_audit.json", manifest)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_manifest_diversity"]["valid"]

def test_acceptance_audit_rejects_claimed_valid_manifest_without_per_set_tertile_coverage(tmp_path):
    artifacts, paper = fixture(tmp_path)
    manifest = json.loads((artifacts / "target_manifest_audit.json").read_text())
    manifest["manifests"][0]["coverage"]["stratified_03"]["degree_bins"] = [0, 1]
    write(artifacts / "target_manifest_audit.json", manifest)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_manifest_diversity"]["valid"]


def test_acceptance_audit_rejects_incomplete_identification_estimand_map(tmp_path):
    artifacts, paper = fixture(tmp_path)
    table = paper / "tables" / "identification_estimands.tex"
    table.write_text(table.read_text().replace(r"\Delta_{\mathrm{repr}}", "representation contrast"))
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["explicit_identification_map"]["valid"]


def test_acceptance_audit_rejects_missing_fixed_target_leave_one_inference(tmp_path):
    artifacts, paper = fixture(tmp_path)
    fixed = json.loads((artifacts / "fixed_target_metr_la_dcrnn.json").read_text())
    del fixed["contrasts"]["graph_off"]["crossed_log_context_trend"]["leave_one_target_set_out"]
    write(artifacts / "fixed_target_metr_la_dcrnn.json", fixed)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_same_architecture_controls"]["valid"]

def test_acceptance_audit_rejects_duplicated_fixed_target_pair_ids(tmp_path):
    artifacts, paper = fixture(tmp_path)
    fixed = json.loads((artifacts / "fixed_target_metr_la_dcrnn.json").read_text())
    records = fixed["contrasts"]["identity"]["by_context"]["20"]["paired_records"]
    records[0] = records[1]
    write(artifacts / "fixed_target_metr_la_dcrnn.json", fixed)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["fixed_target_same_architecture_controls"]["valid"]

def test_acceptance_audit_rejects_duplicated_flow_curve_ids(tmp_path):
    artifacts, paper = fixture(tmp_path)
    flow = json.loads((artifacts / "flow_operator_matrix.json").read_text())
    records = flow["metrics"]["raw_mae_equal"]["sum_slope"]["curve_records"]
    records[0] = records[1]
    write(artifacts / "flow_operator_matrix.json", flow)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["matched_flow_operator_cube"]["valid"]


def test_acceptance_audit_rejects_missing_flow_leave_one_inference(tmp_path):
    artifacts, paper = fixture(tmp_path)
    flow = json.loads((artifacts / "flow_operator_matrix.json").read_text())
    del flow["metrics"]["raw_mae_equal"]["paired_sum_minus_mean_slope"]["leave_one_seed_out"]
    write(artifacts / "flow_operator_matrix.json", flow)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["matched_flow_operator_cube"]["valid"]


def test_acceptance_audit_rejects_duplicated_common_support_pair_ids(tmp_path):
    artifacts, paper = fixture(tmp_path)
    common = json.loads((artifacts / "common_support_metr_la.json").read_text())
    records = common["paired_effect_by_support"]["20"]["paired_records"]
    records[0] = records[1]
    write(artifacts / "common_support_metr_la.json", common)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["common_support_paired_uncertainty"]["valid"]


def test_acceptance_audit_rejects_missing_common_leave_one_inference(tmp_path):
    artifacts, paper = fixture(tmp_path)
    common = json.loads((artifacts / "common_support_pems_bay.json").read_text())
    del common["paired_effect_by_support"]["20"]["leave_one_hierarchy_out"]
    write(artifacts / "common_support_pems_bay.json", common)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["common_support_paired_uncertainty"]["valid"]

def test_acceptance_audit_rejects_misaligned_flow_curve_values(tmp_path):
    artifacts, paper = fixture(tmp_path)
    flow = json.loads((artifacts / "flow_operator_matrix.json").read_text())
    flow["metrics"]["raw_mae_equal"]["sum_slope"]["curve_records"][0]["slope"] = 9.0
    write(artifacts / "flow_operator_matrix.json", flow)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["matched_flow_operator_cube"]["valid"]


def test_acceptance_audit_rejects_misaligned_common_pair_values(tmp_path):
    artifacts, paper = fixture(tmp_path)
    common = json.loads((artifacts / "common_support_metr_la.json").read_text())
    common["paired_effect_by_support"]["20"]["paired_records"][0]["direct_minus_fine_project"] = 1.0
    write(artifacts / "common_support_metr_la.json", common)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["common_support_paired_uncertainty"]["valid"]


@pytest.mark.parametrize(("filename", "replacement"), (
    ("fixed_target_pems_bay_dcrnn.json", 9999),
    ("common_support_pems_bay.json", 9999),
))
def test_acceptance_audit_rejects_tampered_declared_bootstrap_seed(
    tmp_path, filename, replacement,
):
    artifacts, paper = fixture(tmp_path)
    payload = json.loads((artifacts / filename).read_text())
    payload["random_seed"] = replacement
    write(artifacts / filename, payload)
    result = audit(artifacts, paper)
    assert not result["machine_valid"]
    assert not result["checks"]["deterministic_bootstrap_seed_provenance"]["valid"]

def test_acceptance_audit_rejects_tampered_claim_decision(tmp_path):
    artifacts, paper = fixture(tmp_path)
    decisions = json.loads((artifacts / "claim_decisions.json").read_text())
    contrast = decisions["fixed_target"]["metr_la_dcrnn"]["contrasts"]["graph_off"]
    contrast["trend_resolved"] = not contrast["trend_resolved"]
    write(artifacts / "claim_decisions.json", decisions)
    payload = audit(artifacts, paper)
    assert not payload["machine_valid"]
    assert not payload["checks"]["predeclared_claim_policy"]["valid"]
    assert not payload["checks"]["predeclared_claim_policy"]["recomputed_exact_match"]
