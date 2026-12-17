# TICL-HGL

**Integrating Tabular In-Context Learning and Heterogeneous Graph Learning for Multi-Omics Classification**

[Chinese version](README_zh-CN.md)

TICL-HGL classifies samples using mRNA expression, DNA methylation (DNAm), and miRNA profiles. A frozen tabular model generates a class probability vector for each omics view. These probabilities modulate sample features before graph convolution and contribute directly to the final prediction.

This repository provides the **TICL-HGL main model**, eight ablation settings, and tools for analyzing fusion weights on ROSMAP, BRCA, LGG, and GBM. It includes the preprocessed data, fixed training and test splits, molecular feature adjacency matrices, and cached tabular predictions needed to run the model. The 13 comparison methods, CGGA transfer experiments, and biological analyses described in the paper use separate programs that are not included in this repository.

## Quick start

Run the following commands from the directory containing [TICL_HGL.py](TICL_HGL.py). The reference environment uses Python 3.11, PyTorch 2.11.0 (CUDA 12.8), NumPy 1.26.4, SciPy 1.14.1, and scikit-learn 1.8.0.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python TICL_HGL.py --dataset ROSMAP --seed 11 --mode full --device cuda
```

For CPU training, replace `cu128` with `cpu` in the first command and specify `--device cpu` when running the training script. See the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) for other CUDA versions. TICL-HGL uses PyTorch for graph operations. With the supplied caches, you can run the benchmarks without installing DGL, R, or TabICL.

To check the installation, run 1 pretraining update and 2 main training updates on the CPU. This short run writes its output to a separate directory and only checks that the pipeline runs successfully.

```bash
python TICL_HGL.py --dataset ROSMAP --seed 11 --mode full --device cpu --pretrain-updates 1 --updates 2 --output-root smoke
```

## Data

The [dataset directory](dataset/) contains four datasets with fixed training and test splits. Each matrix row represents a sample, and each column represents a molecular feature. Keep samples in the same order across all three omics views, the labels, and the cached predictions.

| Dataset | Classification task | Training samples | Test samples | Classes | mRNA features | DNAm features | miRNA features |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ROSMAP | Alzheimer’s disease status | 245 | 106 | 2 | 200 | 200 | 200 |
| BRCA | Breast cancer subtype | 612 | 263 | 5 | 1,000 | 1,000 | 503 |
| LGG | Glioma grade | 357 | 153 | 2 | 2,000 | 2,000 | 548 |
| GBM | Glioblastoma subtype | 219 | 55 | 4 | 3,613 | 1,500 | 534 |

Each dataset directory contains the files listed below. `N` denotes the number of samples in the corresponding training or test split, and `K` denotes the number of classes.

| Files | Contents |
| --- | --- |
| `1_tr.csv`, `2_tr.csv`, `3_tr.csv` and the corresponding `*_te.csv` files | Feature matrices without headers. Files 1, 2, and 3 correspond to mRNA, DNAm, and miRNA, respectively. |
| `labels_tr.csv`, `labels_te.csv` | One integer class label per row. Class labels start at 0. |
| `adjacency.npz` | Three precomputed feature adjacency matrices stored under `adj1`, `adj2`, and `adj3`. |
| `icl_probabilities.npz` | Predictions from the frozen TabICLv2 model, stored in the `train` and `test` arrays. Each array has shape `(N, 3, K)`. |
| `prior_seed{seed}.npz` | Gate inputs for the specified random seed. The two `*_prob` arrays each have shape `(N, 3, K)`, and the two `*_prior` arrays each have shape `(N, 3)`. |

ROSMAP and BRCA use the splits provided by [MOGONET](https://github.com/txWang/MOGONET). The archived LGG matrices come from the [CLCLSA](https://github.com/MIILab-MTU/CLCLSA) data release. The paper cites [MOAEAM](https://doi.org/10.1109/JBHI.2025.3628490) as the source of the GBM data.

## Reproduce the main results

The default `full` mode trains the graph model from random initialization for **500 pretraining updates followed by 1,201 main training updates**. The program evaluates the model after every main training update and does not use early stopping.

- Use `--data-root` to specify an alternative directory containing the four dataset subdirectories.
- For repeat runs, specify a new output directory with `--output-root`. The program will not overwrite an existing `probabilities.npy` file.
- Run `python TICL_HGL.py --help` to see all command-line options.

To run all 20 main-model experiments, execute the following Python code from the repository root. It runs the four datasets and five random seeds sequentially, starting a separate process for each combination.

```python
import subprocess
import sys

for dataset in ("ROSMAP", "BRCA", "LGG", "GBM"):
    for seed in (11, 22, 33, 44, 55):
        subprocess.run([
            sys.executable, "TICL_HGL.py", "--dataset", dataset,
            "--seed", str(seed), "--mode", "full", "--device", "cuda",
            "--output-root", "benchmark",
        ], check=True)
```

The table reports percentages as the mean ± sample standard deviation across five random seeds for each fixed split. To reproduce a row, read the four metrics from the five `RESULT.json` files for that dataset. Calculate the mean and sample standard deviation of each metric, using `ddof=1` for the standard deviation.

| Dataset | ACC | Macro-F1 | Weighted-F1 | AUC |
| --- | ---: | ---: | ---: | ---: |
| ROSMAP | 89.81 ± 0.79 | 89.81 ± 0.79 | 89.81 ± 0.79 | 93.04 ± 0.83 |
| BRCA | 89.51 ± 0.34 | 86.10 ± 1.07 | 89.61 ± 0.37 | 97.68 ± 0.11 |
| LGG | 85.75 ± 0.55 | 85.75 ± 0.55 | 85.75 ± 0.55 | 89.98 ± 0.50 |
| GBM | 90.18 ± 1.00 | 90.46 ± 1.21 | 90.12 ± 1.00 | 98.06 ± 0.66 |

## Output files

Each run writes its results to `<output-root>/<dataset>/seed<seed>/<mode>/`. The default output root is the `results/` directory alongside the training scripts.

For the final predictions, open `selected_predictions.npz`. The graph branch uses the first prediction head in `probabilities.npy`. The other two heads are used for diagnostics. The training script does not save model weights.

To check the settings used for a run, read the top-level fields in `RUN_CONFIG.json`. The nested `cfg` object retains legacy defaults such as `source_last` and `sparse`. The current training pipeline selects the model state based on test set metrics and uses dense graph operations in PyTorch.

## Ablation experiments

| Mode | Change relative to `full` |
| --- | --- |
| `without_icl` | Remove the input gates and exclude ICL probabilities from the final prediction. |
| `without_scorer` | Set the three scorer channels to zero while retaining the class probabilities for each view. |
| `without_graph` | Replace graph propagation with a multilayer perceptron (MLP) applied independently to each sample. |
| `without_fusion_evidence` | Concatenate the view embeddings and use a linear softmax classifier trained with cross-entropy in place of HCMAF and the evidential learning objective. |
| `no_input_guidance` | Set all guidance channels to zero while retaining the feature gates and equal-weight output fusion. |
| `shuffled_guidance` | Shuffle the guidance signals separately within the training and test splits. All three views share the same permutation within each split, and class probabilities and scorer signals move together. |
| `without_shortcut` | Retain input guidance and use only the graph branch for the final prediction. |
| `without_both` | Set the scorer channels to zero, retain the probability-guided gates, and use only the graph branch for the final prediction. |
