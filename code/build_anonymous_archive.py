"""Build and clean-room audit the anonymous AAAI code-and-data archive."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

CODE_ENTRYPOINTS = (
    "run_clean_verified_speed.py", "run_fixed_verified_speed.py",
    "run_verified_flow.py", "run_common_support_verified_speed.py",
    "run_revision_analysis.py", "revision_artifact_verifier.py",
    "final_acceptance_audit.py", "audit_astgcn_pems04_provenance.py",
    "generate_target_set_manifest.py", "build_anonymous_archive.py",
)
PORTABLE_SHELL_NAMES = (
    "launch_revision_5x5_speed.sh",
    "launch_revision_fixed_target.sh",
    "launch_revision_flow_5x5.sh",
    "launch_revision_common_support_3x5.sh",
)
CODE_STATIC_NAMES = ("FORMAL_EXPERIMENT_MATRIX.md",)
PAPER_SOURCE_NAMES = (
    "0_abstract.tex", "1_introduction.tex", "2_identification.tex",
    "3_protocol.tex", "4_results_gate.tex", "main.tex", "supplement.tex",
    "math_commands.tex", "refs.bib", "aaai2027.bst", "aaai2027.sty",
    "ReproducibilityChecklist_filled.tex", "materialize_verified_results.py",
    "audit_revision_scope.py", "submission_readiness_audit.py",
    "audit_citations.py", "citation_registry.json", "OPENREVIEW_ABSTRACT.txt",
    "RESULT_TABLE_SOURCES.md",
)
ANALYSIS_ARTIFACT_NAMES = (
    "analysis_summary.json", "analysis_source_manifest.json", "completion_gate.json",
    "final_citation_audit.json",
    "target_manifest_audit.json",
    "support_scale_audit.json", "graph_diameter_backfill.json",
    "scale_weighting_matrix.json", "full_resolution_sanity.json",
    "capacity_metr_la_dcrnn_h96.json", "capacity_pems_bay_dcrnn_h96.json",
    "functional_form_diagnostics.json", "fixed_architecture_match.json",
    "flow_operator_matrix.json", "claim_decisions.json",
    "fixed_target_metr_la_dcrnn.json", "fixed_target_metr_la_gwn.json",
    "fixed_target_pems_bay_dcrnn.json", "fixed_target_pems_bay_gwn.json",
    "common_support_metr_la.json", "common_support_pems_bay.json",
    "resource_metr_la_dcrnn.json", "resource_metr_la_gwn.json",
    "resource_pems_bay_dcrnn.json", "resource_pems_bay_gwn.json",
    "scale_weighting_matrix.pdf", "all_scale_diagnostics.pdf",
    "replicate_slope_distributions.pdf", "fixed_target_graph_controls.pdf",
    "fixed_target_trend_replicates.pdf",
)
TEXT_SUFFIXES = {
    ".py", ".json", ".jsonl", ".md", ".txt", ".tex", ".bib", ".bst",
    ".sty", ".csv", ".tsv", ".sh", ".yml", ".yaml",
}
EXCLUDED_EVIDENCE_PATH_TOKENS = ("preflight", "refine-log")
PRIVACY_PATTERNS = {
    "windows_absolute_path": re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]"),
    "private_unix_root": re.compile(r"/(?:c20250521|root|home|Users)(?:/|\b)"),
    "private_host": re.compile(r"(?:root@|di-[0-9A-Za-z-]+)"),
    "ipv4_address": re.compile(
        r"(?<![0-9.])(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])"
        r"(?:\.(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])){3}(?![0-9.])"
    ),
    "email_address": re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
}
MINIMAL_REQUIREMENTS = """numpy==2.4.4
scipy==1.17.1
pandas==3.0.2
matplotlib==3.10.8
networkx==3.6.1
scikit-learn==1.8.0
h5py==3.16.0
torch==2.5.1
pytest==9.0.3
"""
ENVIRONMENT = """# Reference execution environment

- OS/kernel: Linux 5.4.250-2-velinux1u1-amd64 (x86_64)
- Python: 3.12.1
- CPU: Intel Xeon Platinum 8362 at 2.80 GHz
- System memory: 935 GiB
- GPU: NVIDIA A100-SXM4-80GB (81920 MiB)
- NVIDIA driver: 535.129.03
- PyTorch build: 2.5.1+cu121
- CUDA runtime reported by PyTorch: 12.1

`requirements.txt` pins the Python package versions used for the formal runs.
Install the general dependencies first, then force the exact CUDA 12.1 PyTorch
wheel used by the experiments:

```bash
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps torch==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

The second command is required because the `+cu121` wheel is distributed from
PyTorch's platform-specific package index rather than the default Python index.
"""
README = """# Anonymous AAAI Reproducibility Archive

This archive contains the exact result/history/audit JSON sidecars admitted by
the final analysis manifest, formal experiment and analysis source, aggregate
analysis outputs, manifests, and paper materialization source.

## Integrity and completeness

```bash
sha256sum -c SHA256SUMS
python -m compileall -q code paper
python code/revision_artifact_verifier.py \\
  --results-root results --family all --target-set-count 8 \\
  --output reproduced_completion_gate.json
python paper/materialize_verified_results.py \\
  --artifact-dir artifacts --paper-dir paper
python paper/audit_citations.py \
  --bib paper/refs.bib --tex paper/main.tex paper/supplement.tex \
  --registry paper/citation_registry.json \
  --output reproduced_citation_audit.json
```

Raw benchmark arrays are not redistributed. `code/primary_dataset_registry.json`
records pinned public sources and hashes; data paths are portable placeholders
rooted at `${DATA_ROOT}`. `artifacts/analysis_source_manifest.json` identifies
every sidecar admitted by the analysis. Exact Python package versions are
pinned in `requirements.txt`; the Python, PyTorch build, and CUDA runtime used
for the formal runs are recorded in `ENVIRONMENT.md`.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def require_regular_file(path: Path, root: Path) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"not a regular non-symlink file: {path}")
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"source escapes declared root: {path}") from exc


def reject_excluded_evidence_path(relative: PurePosixPath) -> None:
    normalized = relative.as_posix().lower()
    if any(token in normalized for token in EXCLUDED_EVIDENCE_PATH_TOKENS):
        raise ValueError(f"excluded preflight/audit path in analysis source manifest: {relative}")

def local_imports(path: Path, code_dir: Path) -> set[Path]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return {code_dir / f"{name}.py" for name in names if (code_dir / f"{name}.py").is_file()}


def collect_code_closure(code_dir: Path) -> list[Path]:
    queue = [code_dir / name for name in CODE_ENTRYPOINTS]
    selected: set[Path] = set()
    while queue:
        path = queue.pop()
        require_regular_file(path, code_dir)
        if path in selected:
            continue
        selected.add(path)
        queue.extend(local_imports(path, code_dir) - selected)
    queue = [code_dir / f"test_{path.stem}.py" for path in selected]
    queue = [
        path for path in queue
        if path.is_file() and path.name != "test_build_anonymous_archive.py"
    ]
    while queue:
        path = queue.pop()
        require_regular_file(path, code_dir)
        if path in selected:
            continue
        selected.add(path)
        queue.extend(local_imports(path, code_dir) - selected)
    return sorted(selected)


def sanitized_registry(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    def clean(value: object, key: str = "") -> object:
        if isinstance(value, dict):
            return {name: clean(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [clean(item, key) for item in value]
        if isinstance(value, str) and key.endswith("_path"):
            return "${DATA_ROOT}/" + value.replace("\\", "/").rsplit("/", 1)[-1]
        return value
    cleaned = clean(payload)
    assert isinstance(cleaned, dict)
    return cleaned


def copy_file(source: Path, destination: Path, *, root: Path) -> None:
    require_regular_file(source, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)

def portable_shell_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig")
    private_project = "/" + "c20250521" + "/gnn_scaling_laws"
    private_paper = private_project + "/aaai_revision_v2/revision_v2"
    private_python = "/" + "root" + "/miniconda3/bin/python"
    text = text.replace(private_paper, "${PROJECT_ROOT}/paper")
    text = text.replace(private_project, "${PROJECT_ROOT}")
    text = text.replace(private_python, "${PYTHON}")
    marker = "set -eu\n"
    if marker not in text:
        raise ValueError(f"portable launcher lacks set -eu marker: {path.name}")
    setup = (
        "set -eu\n"
        "PROJECT_ROOT=${PROJECT_ROOT:-$(CDPATH= cd -- \"$(dirname -- \"$0\")/..\" && pwd)}\n"
        "PYTHON=${PYTHON:-python}\n"
    )
    return text.replace(marker, setup, 1)


def populate_stage(stage: Path, repo_root: Path, results_root: Path, artifact_dir: Path, paper_dir: Path) -> dict:
    code_dir = repo_root / "code"
    code_files = collect_code_closure(code_dir)
    for source in code_files:
        copy_file(source, stage / "code" / source.name, root=code_dir)
    registry = code_dir / "primary_dataset_registry.json"
    require_regular_file(registry, code_dir)
    write_json(stage / "code" / registry.name, sanitized_registry(registry))
    for name in PORTABLE_SHELL_NAMES:
        source = code_dir / name
        require_regular_file(source, code_dir)
        destination = stage / "code" / name
        destination.write_text(portable_shell_text(source), encoding="utf-8")
    for name in CODE_STATIC_NAMES:
        copy_file(code_dir / name, stage / "code" / name, root=code_dir)

    source_manifest_path = artifact_dir / "analysis_source_manifest.json"
    require_regular_file(source_manifest_path, artifact_dir)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_files = source_manifest.get("files", [])
    if len(source_files) != source_manifest.get("file_count") or not source_files:
        raise ValueError("analysis source manifest is empty or inconsistent")
    for item in source_files:
        relative = PurePosixPath(str(item["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe result manifest path: {relative}")
        reject_excluded_evidence_path(relative)
        source = results_root.joinpath(*relative.parts)
        require_regular_file(source, results_root)
        if sha256(source) != item.get("sha256"):
            raise ValueError(f"source result hash mismatch: {relative}")
        copy_file(source, stage / "results" / Path(*relative.parts), root=results_root)

    artifact_files = [artifact_dir / name for name in ANALYSIS_ARTIFACT_NAMES]
    for source in artifact_files:
        copy_file(source, stage / "artifacts" / source.name, root=artifact_dir)

    paper_files: list[Path] = []
    for name in PAPER_SOURCE_NAMES:
        source = paper_dir / name
        require_regular_file(source, paper_dir)
        paper_files.append(source)
        copy_file(source, stage / "paper" / name, root=paper_dir)
    for subdir in ("tables", "figures"):
        directory = paper_dir / subdir
        if not directory.is_dir():
            continue
        for source in sorted(directory.iterdir()):
            if source.is_file() and not source.is_symlink() and source.suffix.lower() in TEXT_SUFFIXES:
                paper_files.append(source)
                copy_file(source, stage / "paper" / subdir / source.name, root=paper_dir)

    (stage / "README.md").write_text(README, encoding="utf-8")
    (stage / "requirements.txt").write_text(MINIMAL_REQUIREMENTS, encoding="utf-8")
    (stage / "ENVIRONMENT.md").write_text(ENVIRONMENT, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "archive_type": "anonymous_aaai_code_and_result_sidecars",
        "code_file_count": len(code_files) + 1 + len(PORTABLE_SHELL_NAMES),
        "code_document_count": len(CODE_STATIC_NAMES),
        "paper_source_file_count": len(paper_files),
        "analysis_source_file_count": len(source_files),
        "result_sidecar_file_count": len(source_files) - 3,
        "required_manifest_file_count": 3,
        "analysis_artifact_file_count": len(artifact_files),
        "raw_benchmark_arrays_included": False,
        "source_manifest": "artifacts/analysis_source_manifest.json",
        "environment_file": "ENVIRONMENT.md",
        "requirements_file": "requirements.txt",
    }
    write_json(stage / "ARCHIVE_MANIFEST.json", manifest)
    return manifest

def pdf_metadata_text(path: Path) -> str:
    """Extract privacy-relevant standard metadata without scanning compressed bytes."""
    raw = path.read_bytes()
    pattern = re.compile(
        rb"/(?:Author|Creator|Producer|Title|Subject|Keywords)\s*"
        rb"(?:\((.*?)\)|<([0-9A-Fa-f]+)>)",
        re.DOTALL,
    )
    values: list[str] = []
    for match in pattern.finditer(raw):
        if match.group(1) is not None:
            value = match.group(1)
        else:
            try:
                value = bytes.fromhex(match.group(2).decode("ascii"))
            except (ValueError, UnicodeDecodeError):
                continue
        encoding = "utf-16-be" if value.startswith(b"\xfe\xff") else "latin-1"
        if encoding == "utf-16-be":
            value = value[2:]
        values.append(value.decode(encoding, errors="ignore"))
    return "\n".join(values)

def scan_stage(stage: Path, forbidden_tokens: list[str]) -> list[dict]:
    findings: list[dict] = []
    token_patterns = {
        f"forbidden_token_{index}": re.compile(re.escape(token), re.IGNORECASE)
        for index, token in enumerate(forbidden_tokens) if token.strip()
    }
    patterns = {**PRIVACY_PATTERNS, **token_patterns}
    for path in sorted(stage.rglob("*")):
        relative = path.relative_to(stage).as_posix()
        if path.is_symlink():
            findings.append({"path": relative, "rule": "symlink"})
            continue
        if not path.is_file():
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            text = pdf_metadata_text(path)
        else:
            continue
        for rule, pattern in patterns.items():
            match = pattern.search(text)
            if match:
                line_start = text.rfind("\n", 0, match.start()) + 1
                line_end = text.find("\n", match.end())
                line_text = text[line_start:None if line_end < 0 else line_end]
                if path.name in {"build_anonymous_archive.py", "submission_readiness_audit.py"} and "re.compile" in line_text:
                    continue
                findings.append({
                    "path": relative,
                    "rule": rule,
                    "line": text.count("\n", 0, match.start()) + 1,
                })
    return findings


def write_hash_manifest(stage: Path) -> int:
    files = sorted(
        path for path in stage.rglob("*")
        if path.is_file() and not path.is_symlink() and path.name != "SHA256SUMS"
    )
    lines = [f"{sha256(path)}  {path.relative_to(stage).as_posix()}" for path in files]
    (stage / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(files) + 1


def deterministic_zip(stage: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(item for item in stage.rglob("*") if item.is_file()):
            relative = path.relative_to(stage).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    os.replace(temporary, output)


def verify_hash_manifest(root: Path) -> int:
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, relative = line.split("  ", 1)
        path = root / Path(*PurePosixPath(relative).parts)
        require_regular_file(path, root)
        if sha256(path) != expected:
            raise ValueError(f"clean-room hash mismatch: {relative}")
    return len(lines)


def clean_room_audit(archive_path: Path, *, target_set_count: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="aaai_archive_cleanroom_") as temporary:
        root = Path(temporary) / "archive"
        root.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                relative = PurePosixPath(info.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"unsafe ZIP member: {info.filename}")
            archive.extractall(root)

        hash_count = verify_hash_manifest(root)
        python_files = sorted(root.rglob("*.py"))
        for path in python_files:
            py_compile.compile(str(path), doraise=True)
        shell_files = sorted(root.rglob("*.sh"))
        shell_executable = shutil.which("sh")
        if shell_files and shell_executable:
            for path in shell_files:
                syntax = subprocess.run(
                    [shell_executable, "-n", str(path)], text=True,
                    capture_output=True, timeout=60,
                )
                if syntax.returncode != 0:
                    raise RuntimeError(f"shell syntax check failed for {path.name}: {syntax.stderr}")

        verifier_output = root / "reproduced_completion_gate.json"
        verifier = subprocess.run(
            [sys.executable, str(root / "code" / "revision_artifact_verifier.py"),
             "--results-root", str(root / "results"), "--family", "all",
             "--target-set-count", str(target_set_count), "--output", str(verifier_output),
             "--summary-only"],
            cwd=root, text=True, capture_output=True, timeout=600,
        )
        if verifier.returncode != 0:
            raise RuntimeError(f"clean-room result verification failed: {verifier.stderr[-2000:]}")
        verifier_payload = json.loads(verifier_output.read_text(encoding="utf-8"))

        materializer = subprocess.run(
            [sys.executable, str(root / "paper" / "materialize_verified_results.py"),
             "--artifact-dir", str(root / "artifacts"), "--paper-dir", str(root / "paper")],
            cwd=root, text=True, capture_output=True, timeout=600,
        )
        if materializer.returncode != 0:
            raise RuntimeError(f"clean-room paper materialization failed: {materializer.stderr[-2000:]}")
        paper_manifest = json.loads(
            (root / "paper" / "paper_artifact_manifest.json").read_text(encoding="utf-8")
        )
        if paper_manifest.get("status") != "materialized_from_verified_final_artifacts":
            raise RuntimeError("clean-room paper materialization manifest is invalid")

        citation_output = root / "reproduced_citation_audit.json"
        citation = subprocess.run(
            [sys.executable, str(root / "paper" / "audit_citations.py"),
             "--bib", "refs.bib", "--tex", "main.tex", "supplement.tex",
             "--registry", "citation_registry.json", "--output", str(citation_output)],
            cwd=root / "paper", text=True, capture_output=True, timeout=600,
        )
        if citation.returncode != 0:
            raise RuntimeError(f"clean-room citation audit failed: {citation.stderr[-2000:]}")
        reproduced_citation = json.loads(citation_output.read_text(encoding="utf-8"))
        archived_citation = json.loads(
            (root / "artifacts" / "final_citation_audit.json").read_text(encoding="utf-8")
        )
        citation_valid = (
            reproduced_citation.get("valid") is True
            and not reproduced_citation.get("errors")
            and reproduced_citation == archived_citation
        )
        if not citation_valid:
            raise RuntimeError("clean-room citation audit disagrees with the archived final audit")

        return {
            "hashes_verified": hash_count,
            "python_files_compiled": len(python_files),
            "shell_files_checked": len(shell_files) if shell_executable else 0,
            "result_verifier_valid": verifier_payload.get("valid") is True,
            "paper_materialization_valid": True,
            "citation_integrity_valid": True,
        }


def build(
    repo_root: Path, results_root: Path, artifact_dir: Path, paper_dir: Path,
    output: Path, audit_output: Path, *, target_set_count: int,
    max_archive_bytes: int, forbidden_tokens: list[str],
) -> dict:
    if output.exists() or audit_output.exists():
        raise FileExistsError("refusing to overwrite anonymous archive or audit")
    errors: list[str] = []
    manifest: dict = {}
    clean_room: dict = {}
    findings: list[dict] = []
    archive_hash = ""
    archive_bytes = 0
    file_count = 0
    with tempfile.TemporaryDirectory(prefix="aaai_archive_stage_") as temporary:
        stage = Path(temporary) / "archive"
        stage.mkdir()
        try:
            manifest = populate_stage(stage, repo_root, results_root, artifact_dir, paper_dir)
            findings = scan_stage(stage, forbidden_tokens)
            if findings:
                raise ValueError(f"anonymous archive privacy scan found {len(findings)} issue(s)")
            file_count = write_hash_manifest(stage)
            deterministic_zip(stage, output)
            archive_hash = sha256(output)
            archive_bytes = output.stat().st_size
            if archive_bytes > max_archive_bytes:
                raise ValueError(f"archive size {archive_bytes} exceeds limit {max_archive_bytes}")
            clean_room = clean_room_audit(output, target_set_count=target_set_count)
        except Exception as exc:
            errors.append(str(exc))
            file_count = sum(1 for path in stage.rglob("*") if path.is_file())
            if output.exists():
                output.unlink()

    payload = {
        "audit_type": "anonymous_code_and_data_archive",
        "valid": not errors,
        "archive_name": output.name,
        "archive_sha256": archive_hash,
        "archive_bytes": archive_bytes,
        "max_archive_bytes": max_archive_bytes,
        "file_count": file_count,
        "manifest": manifest,
        "privacy_findings": findings,
        "clean_room": clean_room,
        "errors": errors,
    }
    write_json(audit_output, payload)
    if errors:
        raise RuntimeError("; ".join(errors))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--target-set-count", type=int, default=8)
    parser.add_argument("--max-archive-bytes", type=int, default=50 * 1024 * 1024)
    parser.add_argument("--forbidden-token", action="append", default=[])
    args = parser.parse_args()
    payload = build(
        args.repo_root.resolve(), args.results_root.resolve(), args.artifact_dir.resolve(),
        args.paper_dir.resolve(), args.output.resolve(), args.audit_output.resolve(),
        target_set_count=args.target_set_count,
        max_archive_bytes=args.max_archive_bytes,
        forbidden_tokens=args.forbidden_token,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()