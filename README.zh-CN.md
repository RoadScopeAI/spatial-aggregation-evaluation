# 空间聚合评估

[English README](README.md)

本仓库提供论文 **“Same Predictions, Different Slopes: Diagnosing Spatial Aggregation in Traffic ST-GNN Evaluation”**（AAAI-27）的代码、已验证结果与论文材料。

**作者：** Yiming Guo、Sijin Liu

**通讯作者：** Sijin Liu（`sijingliu@tongji.edu.cn`）

## 研究内容

原始分辨率—误差曲线无法单独区分以下两个问题，本仓库分别提供对应的识别与实验流程：

1. 当模型预测完全不变时，目标算子、报告总体和时间难度如何改变分辨率—误差斜率？
2. 在固定预测任务下，随着上下文扩展，激活观测空间传播分支会产生怎样的条件性影响？

仓库包括原始支持度变化实验、固定目标实验、统一记录重打分、多置换对照、自适应 Graph WaveNet 对照，以及无图上下文感知基线。随附的结果记录可用于在不重新训练的情况下核验数值分析。

## 补充材料

- [独立补充材料](paper/supplement.pdf)

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `code/` | 训练、评估、分析、绘图与完整性验证代码 |
| `code/extensions/` | 统一记录、多置换、自适应 GWN 和无图基线扩展实验 |
| `results/` | 结果、训练历史、审计 JSON 记录及实验清单 |
| `artifacts/` | 汇总数值结果与分析来源清单 |
| `artifacts/extensions/` | 新增鲁棒性实验的汇总结果 |
| `paper/supplement.pdf` | 补充方法、实验、表格与图件 |
| `ENVIRONMENT.md` | 正式实验的参考硬件与软件环境 |
| `requirements.txt` | 正式分析所使用的 Python 包版本 |

仓库不重新分发原始数据数组、训练检查点或大型预测数组。公开数据来源及预期 SHA-256 哈希记录在 `code/primary_dataset_registry.json` 中。

## 环境安装

推荐使用 Python 3.12。创建并激活虚拟环境后执行：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如需与正式 GPU 实验完全一致的 CUDA 12.1 PyTorch 构建：

```bash
python -m pip install --force-reinstall --no-deps torch==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

仅验证已有结果和运行小型算子测试时使用 CPU 即可；重新训练需要兼容的 PyTorch/CUDA 环境。

## 数据准备

请从原始公开渠道下载数据，不要使用来源不明的二次打包文件：

- **METR-LA：** [Zenodo 记录 5724362](https://doi.org/10.5281/zenodo.5724362)，需要 `METR-LA.csv` 和 `adj_mx_METR-LA.pkl`。
- **PeMS-Bay：** [Zenodo 记录 4263971](https://doi.org/10.5281/zenodo.4263971)，需要 `pems-bay.h5` 和 `adj_mx_bay.pkl`；仅长度加权敏感性分析需要 `pems-bay-meta.h5`。
- **PeMS04 流量：** [固定提交的 ASTGCN 数据目录](https://github.com/wanhuaiyu/ASTGCN/tree/86efe627f8d7a1d461be9446a3c9d0960c301d0b/data/PEMS04)，需要 `PEMS04.npz` 和 `PEMS04.csv`。

将文件放在同一目录，并设置 `DATA_ROOT`：

```bash
export DATA_ROOT=/absolute/path/to/data
```

Windows PowerShell：

```powershell
$env:DATA_ROOT = "C:\path\to\data"
```

数据加载器会在训练前核验文件哈希与传感器顺序。数据集的许可和使用条款仍由其原始提供方规定。

## 核验随附结果

在仓库根目录执行以下命令，无需原始数据或 GPU 训练：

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

`runs/` 已被 Git 忽略。分析过程读取随附结果记录并生成新结果，不会覆盖已验证材料。

可直接执行的扩展检查包括：

```bash
python code/extensions/materialize_raw_mae_uplift.py
python code/extensions/materialize_absolute_mae_intervals.py
python code/extensions/run_dcrnn_branch_audit.py
python code/extensions/run_normalization_audit.py
python code/extensions/run_graph_invariance_audit.py
```

## 训练冒烟测试

设置 `DATA_ROOT` 后，可运行一个一轮训练的 METR-LA/DCRNN 条件：

```bash
python code/run_clean_verified_speed.py \
  --registry code/primary_dataset_registry.json \
  --dataset METR-LA --supports 20 40 80 160 207 --k 20 \
  --model dcrnn --graph observed --seed 0 --hierarchy-seed 0 \
  --edge-weight-jitter 0 --hidden-dim 64 --max-epochs 1 --patience 1 \
  --batch-size 256 --device cuda --output-dir runs/smoke
```

没有 GPU 时使用 `--device cpu`。该命令仅验证实验流程，不代表正式实验的训练预算。

## 重跑新增鲁棒性实验

扩展脚本均使用仓库相对路径。`PYTHON` 默认为 `python`，`GPU_IDS` 默认为 `0 1 2 3`，可按环境覆盖：

```bash
export PYTHON=/path/to/python
export GPU_IDS="0 1"

bash code/extensions/run_common_timestamp_experiment.sh smoke
bash code/extensions/run_extension_cells.sh permutation-smoke
bash code/extensions/run_extension_cells.sh adaptive-smoke
bash code/extensions/run_extension_cells.sh graphfree-smoke
```

运行完整新增实验：

```bash
bash code/extensions/run_rebuttal_extensions.sh
bash code/extensions/run_graphfree_experiment.sh
```

第一条命令运行 500 单元统一记录实验以及置换、自适应 GWN 扩展。无图基线分析还依赖自适应 GWN 输出，因此应先完成第一条命令。以上均为完整训练任务，不是快速冒烟测试。

## 复现范围

随附 JSON 记录与实验清单支持独立核验论文中的标量结果和统计分析。精确重训仍需要原始公开数据、兼容环境和相应计算预算。硬件、CUDA 内核及依赖库差异可能造成数值差别；实验声明的随机种子、清单与交叉因素分析过程均已提供。

## 许可与引用

代码采用 [MIT License](LICENSE)。论文文件保留 PDF 中印刷的版权声明；代码许可不替代论文或数据集许可。

使用本仓库内容时，请按照 [CITATION.cff](CITATION.cff) 中的信息引用论文。

## 引用信息

Yiming Guo and Sijin Liu. *Same Predictions, Different Slopes: Diagnosing Spatial Aggregation in Traffic ST-GNN Evaluation*. Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27), 2027. Accepted for publication（已被 AAAI-27 录用）.

```bibtex
@inproceedings{guo2027same,
  author    = {Guo, Yiming and Liu, Sijin},
  title     = {Same Predictions, Different Slopes: Diagnosing Spatial Aggregation in Traffic {ST-GNN} Evaluation},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  note      = {Accepted for publication}
}
```
