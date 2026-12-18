# tabfm-label-noise

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25398989.svg)](https://doi.org/10.5281/zenodo.25398989)

Code and results for the article *Tabular foundation models under structured label noise:
robustness, noisy-label detection and in-context cleaning* (submitted to PeerJ Computer Science).

TabPFN-2.5 and TabICLv2 are compared with CatBoost, XGBoost and Random Forest on 30 OpenML-CC18
datasets under symmetric, class-conditional and instance-dependent label noise (rates 0.05 to 0.30).
The study covers predictive performance and calibration (Experiment A), noisy-label detection from
out-of-fold probabilities (Experiment B), removal of flagged samples from the training set or context
(Experiment C) and computational cost (Experiment D).

## Repository layout

| Path | Contents |
|---|---|
| `notebook/tabfm_label_noise.ipynb` | Experiments A to C: configuration, dataset selection, noise injection, models, resumable job runner, statistics, figures and tables of Experiments A to C |
| `notebook/run_notebook.py` | Runs a notebook headless from top to bottom |
| `runtime/tabfm_runtime.ipynb` | Experiment D: fit and prediction time per fold on six datasets, clean labels |
| `runtime/run_notebook.py` | Same runner, for the runtime notebook |
| `environment.yml`, `requirements.txt` | Conda environment with pinned package versions |
| `results/dataset/selection.csv` | All OpenML-CC18 tasks with n, d, K, exclusion reason and whether they were selected |
| `results/model/versions.json` | Library versions, GPU and TabICLv2 checkpoint used in the main run |
| `results/output/results_predictive.csv` | One row per dataset, repetition, fold, noise condition, model and variant (balanced accuracy, accuracy, macro F1, log loss, ECE, Brier score, fit and prediction time) |
| `results/output/results_detection.csv` | One row per dataset, fold, noise condition and detector (AUROC, average precision, R-precision, confident-learning precision, recall and F1) |
| `results/output/*_dataset_level*.csv` | Means per dataset used by the statistical tests; `cleaning_gain_paired_dataset_level.csv` holds the cleaning gains |
| `results/output/tables/` | Article tables of Experiments A to C (`table_*.tex`, `.csv`) and the Friedman, mean-rank and Holm-corrected Wilcoxon results |
| `results/fig/` | Figures of Experiments A to C (`.pdf`, `.png` at 300 dpi) with the data behind each figure (`.csv`) |
| `results/runtime/` | Experiment D: `runtime_jobs.csv` (one row per dataset, fold and model), `hardware.json`, `check_vs_main_run.csv`, the runtime table and figure |
| `scripts/make_additional_figures.py` | Builds the additional per-dataset and detection figures and their statistics from the CSVs in `results/` |
| `results/figures_additional/` | Output of that script: four figures (`.pdf`, `.png`, `.csv`), `properties_vs_retention_gap_spearman.csv`, `advantage_clean_vs_noisy_wilcoxon.csv` and `detection_vs_cleaning_shortfall_spearman.csv` |
| `scripts/sensitivity_and_effect_sizes.py` | Repeats the balanced-accuracy tests with the related datasets (mfeat and pc groups) merged, removed or reduced to one member, and computes bootstrap confidence intervals and other effect sizes |
| `results/figures_additional/` (second part) | Output of that script: `sensitivity_*.csv`, `effect_sizes_bootstrap.csv`, `pairwise_wilcoxon_holm_all_conditions.csv`, `context_removed_by_cleaning.csv` and the article tables `table_effect_sizes.tex` (Table 5) and `table_sensitivity.tex` (Table 6) |
| `results/extra/E1/` | Experiment E1 as run: `E1_predictive.csv` (one row per dataset, fold, reference model, rate and model; kNN and random-forest references) and the notebook's summary tables |
| `scripts/analyse_E1_reference.py` | Recomputes the E1 tests from the raw rows (logistic-regression rows taken from repetition 0 of `results_predictive.csv`) and checks them against the notebook's tables |
| `results/figures_additional/E1/` | Output of that script: ranks, pooled comparisons, advantage, flip overlap, check file and the article table `table_reference_sensitivity.tex` (Table 7) |
| `results/extra/E3/` | Experiment E3 as run: `E3_predictive.csv` (tuned CatBoost and XGBoost, one row per dataset, fold, condition and model), `E3_tuning.csv` (selected setting, inner-CV balanced accuracy and search time per dataset and model) and the notebook's summary table |
| `scripts/analyse_E3_tuning.py` | Recomputes the E3 tests from the raw rows (foundation models and default trees taken from repetition 0 of `results_predictive.csv`) and checks them against the notebook's table |
| `results/figures_additional/E3/` | Output of that script: comparisons, tuning summary, advantage, check file, differences from the notebook, the same comparisons on the first fold alone (`E3_fold0_check.csv`, whose test rows were not used for tuning) and the article table `table_tuned_trees.tex` (Table 8) |
| `scripts/cleaned_trees_vs_foundation_models.py` | Compares the uncleaned foundation models with the tree ensembles cleaned with their own confident-learning flags (repetition 0, averaged over the four rates of a noise type, Wilcoxon with Holm over 6 pairs); writes `results/figures_additional/cleaned_trees_vs_foundation_models.csv` |
| `extra/tabfm_extra.ipynb` | Optional Experiment E: other reference models for instance-dependent noise, detection at fixed inspection budgets, tuned CatBoost and XGBoost (see `extra/README_extra.md`) |
| `SHA256SUMS` | Checksums of every file under `results/` |

The fit times in `results_predictive.csv` are not used in the article, because the CPU was shared with
another job during part of the main run. Computational cost is reported from Experiment D only.

## Tables and figures of the article

| Article | File in this repository |
|---|---|
| Table 2 | `results/output/tables/table_datasets` |
| Table 3 | `results/output/tables/table_mean_ranks` |
| Table 4 | `results/output/tables/table_wilcoxon` |
| Table 5 | `results/figures_additional/table_effect_sizes.tex` |
| Table 6 | `results/figures_additional/table_sensitivity.tex` |
| Table 7 | `results/figures_additional/E1/table_reference_sensitivity.tex` |
| Table 8 | `results/figures_additional/E3/table_tuned_trees.tex` |
| Table 9 | `results/output/tables/table_detection` |
| Table 10 | `results/output/tables/table_cleaning` |
| Table 11 | `results/runtime/output/tables/table_runtime` |
| Figure 2 | `results/fig/bacc_vs_rate` |
| Figure 3 | `results/fig/critical_difference_rho020` |
| Figure 4 | `results/figures_additional/advantage_clean_vs_noisy` |
| Figure 5 | `results/figures_additional/dataset_advantage_map` |
| Figure 6 | `results/fig/ece_vs_rate` |
| Figure 7 | `results/fig/detection_auroc` |
| Figure 8 | `results/figures_additional/cl_precision_recall_flagging` |
| Figure 9 | `results/fig/cleaning_gain` |
| Figure 10 | `results/runtime/fig/runtime` |
| Supplemental Figure S1 | `results/figures_additional/properties_vs_retention_gap` |

Table 1 (software versions) is taken from `results/model/versions.json`, with scipy and numpy from `requirements.txt` and Python from `results/runtime/output/hardware.json`. In the article, Tables 3, 9 and 10 list noise types and models in the order used elsewhere (None, Symmetric, Class-conditional, Instance-dependent; TabPFN-2.5, TabICLv2, CatBoost, XGBoost, Random Forest), and Table 10 is rounded to three decimals; the values are those of the files above. Figure 1 is the pipeline
diagram and has no data. Each figure has `.pdf`, `.png` (300 dpi) and `.csv` (the plotted values).

## Data

All datasets are downloaded from OpenML (benchmark suite OpenML-CC18, id 99) by the notebook. The selection
rule is 500 <= n <= 10,000, at most 500 features, at most 10 classes and at least 25 samples in the smallest
class; 50 tasks qualify and 30 are drawn with seed 2026, stratified into binary and multiclass tasks. The
resulting list is `results/dataset/selection.csv`. No data are redistributed in this repository.

## Reproducing the results

The experiments were run on Ubuntu under Windows Subsystem for Linux 2 with an NVIDIA RTX 4500 Ada GPU
(24 GB); see `results/model/versions.json` and `results/runtime/output/hardware.json`.

### 1. Environment

Install a CUDA build of PyTorch that matches your driver (https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/KMDR82/tabfm-label-noise.git
cd tabfm-label-noise
conda env create -f environment.yml
conda activate tabfm-noise
python -m ipykernel install --user --name tabfm-noise --display-name "tabfm-noise"
```

### 2. Access to TabPFN-2.5 weights

TabPFN-2.5 weights are gated and are not included here. Each user must accept the licence in their own
accounts:

1. Accept the Prior Labs licence at https://ux.priorlabs.ai and set your API key as `TABPFN_TOKEN`.
2. Accept the terms of https://huggingface.co/Prior-Labs/tabpfn_2_5 and log in with a read token
   (`hf auth login`).

See https://docs.priorlabs.ai/how-to-access-gated-models. TabICLv2 needs no account; its checkpoint
(`tabicl-classifier-v2-20260212.ckpt`) is downloaded from Hugging Face on first use.

### 3. Experiments A to C

The notebooks write into the folder given by `PEERJ_PROJECT_DIR`, which defaults to the repository
root (the parent of the notebook's folder). From the repository root:

```bash
cd notebook
PEERJ_SMOKE=1 python run_notebook.py tabfm_label_noise.ipynb smoke_executed.ipynb   # optional quick check
nohup python run_notebook.py tabfm_label_noise.ipynb full_executed.ipynb > full_run.log 2>&1 &
```

Outputs are written to `dataset/`, `model/`, `output/` and `fig/` in the repository folder; these folders
are ignored by git, so the archived results under `results/` are not overwritten. The run has 29,250
predictive jobs and is resumable: finished jobs are recorded in `output/done_jobs.csv` and skipped on
restart. If `PEERJ_DRIVE_ROOT` is set, outputs are also copied to that backup folder as they are written;
by default there is no backup.

The analysis cells were revised after the main run (paired baseline for the cleaning gain, Wilcoxon tests
for the detectors, figure labels). The code that runs the jobs is the code used for the reported results.

### 4. Additional figures

These figures are computed from the archived CSVs and need no GPU:

```bash
python scripts/make_additional_figures.py . results/figures_additional
```

The script uses the Inter font when it is installed and otherwise falls back to the default matplotlib font.

The sensitivity analysis for related datasets and the effect sizes (Tables 5 and 6 of the article) are also
computed from the archived CSVs; the first scenario must reproduce the published Friedman and pooled Wilcoxon
results, which the script checks:

```bash
python scripts/sensitivity_and_effect_sizes.py . results/figures_additional
```

### 5. Experiment D (computational cost)

Experiment D reads the datasets cached by the main notebook, so run it after step 3 (at least the dataset
selection and download cells). Keep the machine otherwise idle:

```bash
cd runtime
nohup python run_notebook.py tabfm_runtime.ipynb runtime_executed.ipynb > runtime_run.log 2>&1 &
```

It times 6 datasets x 5 folds x 5 models with clean labels and writes `runtime/output/` and `runtime/fig/`.

### 6. Experiment E (optional)

`extra/tabfm_extra.ipynb` adds three analyses on repetition 0 of the main design: instance-dependent noise with
a k-nearest-neighbour and a random-forest reference model (E1), per-row detection scores with precision and
recall at fixed inspection budgets (E2), and CatBoost and XGBoost tuned by random search (E3). It reads the
datasets cached by the main notebook. Run time, options and outputs are described in `extra/README_extra.md`.

E1 has been run; its rows are in `results/extra/E1/` and the article's Table 7 is recomputed with

```bash
python scripts/analyse_E1_reference.py . results/figures_additional/E1
```

E3 has also been run; its rows are in `results/extra/E3/` and the article's Table 8 is recomputed with

```bash
python scripts/analyse_E3_tuning.py . results/figures_additional/E3
```

The comparison of uncleaned foundation models with cleaned tree ensembles reported with Table 10 of the article is computed with

```bash
python scripts/cleaned_trees_vs_foundation_models.py . results/figures_additional
```

E2 has not been run.

## Citation

If you use this code or these results, please cite the article (details to be added on publication) and
the archived version of this repository on Zenodo, https://doi.org/10.5281/zenodo.25398989. See `CITATION.cff`.

## Licence

See `LICENSE`. TabPFN-2.5 and TabICLv2 are distributed under their own licences by their authors.
