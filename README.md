# CISGL

Replication package for *Beyond Proximity: Dual-Level Complementarity for Multi-Source Cross-Project Defect Prediction*.

## Environment and Setup

Experiments were run with Python 3.10.9 (`numpy 2.2.6`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `threadpoolctl 3.7.0`). Clone the repository and install the required packages:

```sh
git clone https://github.com/wuq85507-web/CISGL.git
cd CISGL
python -m pip install -r requirements.txt
```

Optional dependencies for specific baselines (`torch`, `imbalanced-learn`, and `weka.jar` for ASCSA and DSSDPP) are documented in `Note.txt`.

## Datasets

All benchmark datasets used in the study are included under `datasets/`.

| Benchmark | Projects | Metrics | Location | Source |
|---|---:|---:|---|---|
| ReLink | 3 (`apache`, `safe`, `zxing`) | 26 | `datasets/ASCSA_25/ReLink/` | [ASCSA benchmark](https://doi.org/10.1109/TSE.2026.3667334) |
| AEEEM | 5 (`equinox`, `jdt`, `lucene`, `mylyn`, `pde`) | 61 | `datasets/ASCSA_25/AEEEM/` | [ASCSA benchmark](https://doi.org/10.1109/TSE.2026.3667334) |
| JIRA | 7 (`activemq-5.2.0` to `wicket-1.3.0.a-1`) | 65 | `datasets/ASCSA_25/JIRA/` | [ASCSA benchmark](https://doi.org/10.1109/TSE.2026.3667334) |
| PROMISE | 7 (`ant-1.3` to `xalan-2.4`) | 20 | `datasets/ASCSA_25/PROMISE/` | [ASCSA benchmark](https://doi.org/10.1109/TSE.2026.3667334) |
| Kamei | 3 (`bugzilla`, `columba`, `postgres`) | 14 | `datasets/ASCSA_25/Kamei/` | [ASCSA benchmark](https://doi.org/10.1109/TSE.2026.3667334) |
| Cleaned NASA D'' | 12 (`CM1`, `JM1`, `KC1`, `KC3`, `MC1`, `MC2`, `MW1`, `PC1`–`PC5`) | 20 | `datasets/additional/NASA_D2/` | [NASA Defect Dataset](https://github.com/klainfo/NASADefectDataset/tree/9a25ad697a4f3177ea541392e9ed21005d5f7aa1) |

Within each family, each project serves once as the unlabeled target while the remaining projects form the labeled source pool. Preprocessing is handled automatically by `dataset_loader.py` (removing rows with missing or non-finite values, binarizing defect counts `> 0 -> 1`, deduplicating identical metric vectors within each source project while preserving target rows, and applying the signed-log transform). For NASA D'', run `python prepare_nasa_d2.py` before executing the NASA experiments; it aligns the 12 ARFF files to their 20 shared metrics and excludes `KC4` (whose ARFF file is empty).

## Repository Structure

- `selection.py`, `graph_lr.py`, `graph_tuning.py`: core CISGL complementary selection, target-graph logistic regression, and source-project LOPO tuning.
- `dataset_loader.py`, `prepare_nasa_d2.py`, `run_experiment.py`: dataset loading, NASA D'' preparation, and main experiment runner.
- `experiments/`: scripts for CISGL, component ablations, retention sweeps, node permutation, competing baselines, and post-selection alignment extensions.
- `extensions/mda/` and `extensions/classifier_extension/`: MDA baseline and RF/DT classifier-extension scripts.
- `analysis/` and `analyze_*.py`: Wilcoxon/BH paired testing, Scott–Knott ESD grouping, and summary scripts.
- `datasets/`: all 25 main benchmark CSV files and 12 NASA D'' ARFF files.
- `results_data/`: saved target-level means, paired statistical tables, run variability records, and selection logs (described in `results_data/data_notes.txt`).

## Reproducing the Experiments

Run a quick 1-seed check on ReLink to verify the installation:

```sh
python -m experiments.coverage_uncertainty_graph_lr --dataset ReLink --budget-frac 0.25 --seeds 0 --output-dir results/relink
```

Expected AUCs for seed 0: `0.7696` (`apache`), `0.8195` (`safe`), and `0.6661` (`zxing`).

To reproduce the 30-seed 25% retention runs for the 25 main benchmark projects (RQ1) and the 12 NASA D'' projects (RQ4):

```sh
python -m experiments.coverage_uncertainty_graph_lr --dataset paper --budget-frac 0.25 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 --output-dir results/main
python prepare_nasa_d2.py
python -m experiments.coverage_uncertainty_graph_lr --dataset NASA_D2 --budget-frac 0.25 --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 --output-dir results/nasa
```

Each run writes `per_run_metrics.csv` to its output directory. Target-level averages can be compared directly against `results_data/RQ1_target_means.csv` and `results_data/NASA_target_means.csv`. Additional baseline, ablation, and extension commands are listed in `Note.txt`.
