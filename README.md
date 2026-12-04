# Spatial Aggregation Evaluation

[中文说明](README.zh-CN.md)

Code, verified results, and paper materials for **“Same Predictions, Different Slopes: Diagnosing Spatial Aggregation in Traffic ST-GNN Evaluation”** (AAAI-27).

**Authors:** Yiming Guo and Sijin Liu

**Corresponding author:** Sijin Liu (`sijingliu@tongji.edu.cn`)

## Overview

This repository separates two questions that a raw resolution–error curve cannot distinguish by itself:

1. How do target operators, reporting populations, and temporal difficulty change resolution–error slopes even when predictions remain identical?
2. Under a fixed prediction task, what is the conditional effect of observed spatial propagation as context expands?

It includes the original support-changing and fixed-target experiments, matched-record rescoring, multi-permutation controls, adaptive Graph WaveNet controls, and the graph-free context-aware baseline. The supplied result sidecars allow the numerical analyses to be checked without retraining.

## Supplementary material

- [Supplementary material](paper/supplement.pdf)

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Training, evaluation, analysis, plotting, and verification code |
| `code/extensions/` | Matched-record, permutation, adaptive-GWN, and graph-free extensions |
| `results/` | Result, history, audit JSON sidecars, and declared manifests |
| `artifacts/` | Aggregate numerical artifacts and the analysis source manifest |
| `artifacts/extensions/` | Summaries for the added robustness experiments |
| `paper/supplement.pdf` | Supplementary methods, experiments, tables, and figures |
| `ENVIRONMENT.md` | Reference hardware and software environment |
| `requirements.txt` | Python package versions used for the formal analyses |

Raw benchmark arrays, trained checkpoints, and large prediction arrays are not redistributed. Public data sources and expected SHA-256 hashes are pinned in `code/primary_dataset_registry.json`.

## Installation

Python 3.12 is recommended. Create and activate a virtual environment, then run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the exact CUDA 12.1 PyTorch build used in the formal GPU runs:

```bash
python -m pip install --force-reinstall --no-deps torch==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

A CPU is sufficient for result verification and small operator tests. GPU training requires a compatible PyTorch/CUDA installation.

## Data preparation

Download the original public releases rather than using repackaged data:

- **METR-LA:** [Zenodo record 5724362](https://doi.org/10.5281/zenodo.5724362), using `METR-LA.csv` and `adj_mx_METR-LA.pkl`.
- **PeMS-Bay:** [Zenodo record 4263971](https://doi.org/10.5281/zenodo.4263971), using `pems-bay.h5` and `adj_mx_bay.pkl`; `pems-bay-meta.h5` is needed only for the length-weighted sensitivity.
- **PeMS04 flow:** [ASTGCN data at the pinned commit](https://github.com/wanhuaiyu/ASTGCN/tree/86efe627f8d7a1d461be9446a3c9d0960c301d0b/data/PEMS04), using `PEMS04.npz` and `PEMS04.csv`.

Place all files in one directory and point `DATA_ROOT` to it:

```bash
export DATA_ROOT=/absolute/path/to/data
```

On Windows PowerShell:

```powershell
$env:DATA_ROOT = "C:\path\to\data"
```

The loaders verify file hashes and sensor order before training. Dataset licenses and terms remain with their original providers.

## Verify the supplied results

Run these commands from the repository root. They do not require the raw datasets or GPU training:

```bash
sha256sum -c SHA256SUMS
python -m compileall -q code
python code/revision_artifact_verifier.py \
  --results-root results --family all --target-set-count 8 \
  --output runs/completion_gate.json
python code/run_revision_analysis.py \
  --results-root results --output-dir runs/analysis \
  --cached-artifacts artifacts
pytest -q code
```

`runs/` is intentionally excluded from Git. The analysis reads the supplied result sidecars and writes fresh outputs without overwriting the verified artifacts.

Useful no-training extension checks include:

```bash
python code/extensions/materialize_raw_mae_uplift.py
python code/extensions/materialize_absolute_mae_intervals.py
python code/extensions/run_dcrnn_branch_audit.py
python code/extensions/run_normalization_audit.py
python code/extensions/run_graph_invariance_audit.py
```

## Training smoke test

After setting `DATA_ROOT`, a one-epoch METR-LA/DCRNN condition can be run with:

```bash
python code/run_clean_verified_speed.py \
  --registry code/primary_dataset_registry.json \
  --dataset METR-LA --supports 20 40 80 160 207 --k 20 \
  --model dcrnn --graph observed --seed 0 --hierarchy-seed 0 \
  --edge-weight-jitter 0 --hidden-dim 64 --max-epochs 1 --patience 1 \
  --batch-size 256 --device cuda --output-dir runs/smoke
```

Use `--device cpu` for a CPU-only smoke test. This command is a pipeline check, not a reproduction of the formal training budget.

## Re-run robustness experiments

The extension runners use repository-relative paths. `PYTHON` defaults to `python`, and `GPU_IDS` defaults to `0 1 2 3`; override either when needed:

```bash
export PYTHON=/path/to/python
export GPU_IDS="0 1"

bash code/extensions/run_common_timestamp_experiment.sh smoke
bash code/extensions/run_extension_cells.sh permutation-smoke
bash code/extensions/run_extension_cells.sh adaptive-smoke
bash code/extensions/run_extension_cells.sh graphfree-smoke
```

For the complete added experiments:

```bash
bash code/extensions/run_rebuttal_extensions.sh
bash code/extensions/run_graphfree_experiment.sh
```

The first command runs the 500-cell matched-record experiment and the permutation/adaptive extensions. Run it before the graph-free command because graph-free analysis also uses the adaptive-GWN outputs. These are full training workloads, not quick smoke tests.

## Reproducibility scope

The supplied JSON sidecars and manifests support independent verification of the reported scalar results and analyses. Exact retraining still requires the original public datasets, a compatible environment, and the declared compute budget. Numerical differences may arise from hardware, CUDA kernels, and library builds; all declared seeds, manifests, and crossed-factor analysis procedures are provided.

## License and citation

The code is released under the [MIT License](LICENSE). Paper files retain the copyright notice printed in the PDFs; the code license does not replace the paper or dataset licenses.

If you use this work, please cite the paper using the metadata in [CITATION.cff](CITATION.cff).

## Citation

Guo, Y., & Liu, S. (2027). Same predictions, different slopes: Diagnosing spatial aggregation in traffic ST-GNN evaluation. *Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)*.

The paper has been accepted to AAAI-27. Publication metadata will be updated after publication.

```bibtex
@inproceedings{guo2027same,
  author    = {Guo, Yiming and Liu, Sijin},
  title     = {Same Predictions, Different Slopes: Diagnosing Spatial Aggregation in Traffic {ST-GNN} Evaluation},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```
