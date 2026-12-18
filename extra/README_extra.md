# Additional experiments (Experiment E)

`tabfm_extra.ipynb` reuses the datasets, folds, seeds, preprocessing and model settings of
repetition 0 of the main run. Nothing is downloaded: the datasets and model weights cached by the
main notebook are read from the repository folder (`dataset/`, `model/`), so run the main notebook
first. Each part can be run alone with `PEERJ_PARTS`.

| Part | Question | What it runs (default) | Expected time* |
|---|---|---|---|
| E1 | Do the instance-dependent results depend on the logistic-regression reference model? | IDN with a kNN and a random-forest reference, rates 0.05-0.30, 5 models, 30 datasets x 5 folds (3,000 fits per reference) | about 2-2.5 h per reference, 4-5 h for both |
| E2 | How good are the detectors at a fixed inspection budget (top 5/10/20%)? | Inner 5-fold out-of-fold scores for 3 noise types at rate 0.20, 5 models, 30 datasets x 5 folds; per-row scores saved | about 6-8 h |
| E3 | Does the foundation-model advantage hold against tuned tree ensembles? | Random search (20 settings x 3 folds) for CatBoost and XGBoost per dataset on clean labels, then clean + 3 noise types at 0.20 | about 6-10 h |

*Estimated from the main run's fit and prediction times for the same work, on an RTX 4500 Ada
GPU and a 24-core CPU. E3 depends most on the settings that the search tries (more trees cost
more).

E1 and E3 were run for the article (Tables 7 and 8); E2 was not run.

## Run

From the repository root, after the main notebook has cached the datasets:

```bash
conda activate tabfm-noise
cd extra
PEERJ_PARTS=E1 nohup python run_notebook.py tabfm_extra.ipynb extra_E1_executed.ipynb > extra_E1.log 2>&1 &
```

All three parts, one after the other:

```bash
nohup python run_notebook.py tabfm_extra.ipynb extra_executed.ipynb > extra_run.log 2>&1 &
```

Useful options (environment variables): `PEERJ_E1_REFERENCES=knn` (one reference only),
`PEERJ_E2_RATES=0.1,0.2`, `PEERJ_E3_N_ITER=10`, `PEERJ_TASKS=11,31,9952` (a subset of datasets).

Check progress and errors:

```bash
ps aux | grep run_notebook | grep -v grep                  # empty when finished
wc -l output/E1_predictive.csv output/E2_budget.csv output/E3_predictive.csv
grep -i "error\|Traceback" extra_*.log | head
```

Complete files have 6,001 lines for E1 with both references (header + 30 x 5 x 2 x 4 x 5),
2,251 for E2 (header + 30 x 5 x 3 x 5) and 1,201 for E3 (header + 30 x 5 x 4 x 2).
An interrupted run resumes where it stopped: start the same command again.

## Outputs (under `extra/`)

- `output/E1_predictive.csv`, `output/tables/E1_friedman_ranks.csv`, `E1_pooled_wilcoxon_holm.csv`, `E1_flip_overlap.csv`
- `output/E2_budget.csv`, `output/E2_scores/task_*.parquet`, `output/tables/E2_budget_summary.csv`, `E2_check_vs_main_run.csv`, `fig/FE2_precision_recall_rho20.{png,pdf,csv}`
- `output/E3_tuning.csv`, `output/E3_predictive.csv`, `output/tables/E3_tuned_vs_default_and_fm.csv`

The archived outputs of E1 and E3 used in the article are in `results/extra/`.
