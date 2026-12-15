# CISGL

Replication package for *Beyond Proximity: Dual-Level Complementarity for Multi-Source Cross-Project Defect Prediction*.

## Setup

Experiments were run with Python 3.10.9 (`numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `threadpoolctl 3.7.0`).

```sh
git clone https://github.com/wuq85507-web/CISGL.git
cd CISGL
python -m pip install -r requirements.txt
```

Optional dependencies for specific baselines (`torch`, `imbalanced-learn`, and `weka.jar`) are listed in `Note.txt`.

## Datasets

All benchmark datasets used in the paper are included under `datasets/`.

| Benchmark | Projects | Metrics | Location |
|---|---:|---:|---|
| ReLink | 3 (`apache`, `safe`, `zxing`) | 26 | `datasets/ASCSA_25/ReLink/` |
| AEEEM | 5 (`equinox`, `jdt`, `lucene`, `mylyn`, `pde`) | 61 | `datasets/ASCSA_25/AEEEM/` |
| JIRA | 7 (`activemq-5.2.0` to `wicket-1.3.0.a-1`) | 65 | `datasets/ASCSA_25/JIRA/` |
| PROMISE | 7 (`ant-1.3` to `xalan-2.4`) | 20 | `datasets/ASCSA_25/PROMISE/` |
| Kamei | 3 (`bugzilla`, `columba`, `postgres`) | 14 | `datasets/ASCSA_25/Kamei/` |
| Cleaned NASA D'' | 12 (`CM1`, `JM1`, `KC1`, `KC3`, `MC1`, `MC2`, `MW1`, `PC1`–`PC5`) | 20 | `datasets/additional/NASA_D2/` |

The 25-project collection (ReLink, AEEEM, JIRA, PROMISE, Kamei) follows the public CPDP benchmark suite used in [Singh and Kumar (2026)](https://doi.org/10.1109/TSE.2026.3667334), and the 12 cleaned NASA D'' ARFF files are taken from the [cleaned NASA Defect Dataset](https://github.com/klainfo/NASADefectDataset/tree/9a25ad697a4f3177ea541392e9ed21005d5f7aa1) (Shepperd et al., 2013). Within each family, each project serves once as the unlabeled target while the remaining projects form the labeled source pool. `dataset_loader.py` loads all files directly, removes rows with missing or non-finite values, binarizes defect labels (`> 0 -> 1`), deduplicates identical metric vectors within each source project, and aligns the 12 NASA D'' ARFF files to their 20 shared metrics (`KC4` is excluded because its ARFF file is empty).

## Repository Structure

- `selection.py`, `graph_lr.py`, `graph_tuning.py`: core CISGL selection, target-graph logistic regression, and source-project LOPO tuning.
- `dataset_loader.py`, `run_experiment.py`: dataset loading and experiment runner.
- `experiments/`, `extensions/`: CISGL, ablations, competing baselines, alignment extensions, and RF/DT classifier extensions.
- `analysis/`, `analyze_*.py`: paired Wilcoxon/BH testing, Scott-Knott ESD grouping, and summary scripts.
- `datasets/`: all 25 main benchmark CSV files and 12 NASA D'' ARFF files.
- `results_data/`: saved target-level means, paired statistical tables, and selection records (see `results_data/data_notes.txt`).

## Run CISGL

Quick 1-seed check on ReLink:

```sh
python -m experiments.coverage_uncertainty_graph_lr --dataset ReLink --budget-frac 0.25 --seeds 0 --output-dir results/relink
```

Expected AUCs for seed 0: `0.7696` (`apache`), `0.8195` (`safe`), and `0.6661` (`zxing`).

Full 30-seed runs at 25% source retention for the 25 main benchmark projects (RQ1) and 12 NASA D'' projects (RQ4):

```sh
python -m experiments.coverage_uncertainty_graph_lr --dataset paper --budget-frac 0.25 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 --output-dir results/main
python -m experiments.coverage_uncertainty_graph_lr --dataset NASA_D2 --budget-frac 0.25 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 --output-dir results/nasa
```

Each run writes `per_run_metrics.csv` to its output directory. Target-level means can be compared with `results_data/RQ1_target_means.csv` and `results_data/NASA_target_means.csv`. See `Note.txt` for baseline commands and optional dependencies.
