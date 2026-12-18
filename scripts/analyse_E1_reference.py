"""Experiment E1: sensitivity of the instance-dependent results to the reference model.

Recomputes, from the raw rows, the tests the extra notebook reported and adds
a few summaries for the article. No model is fitted here.

Inputs
  E1 rows   : E1_predictive.csv (kNN and RF reference, repetition 0)
  LR rows   : results_predictive.csv of the main run, noise_type instance_dependent,
              variant none, repetition 0 (same folds and seeds as E1)
Input files
  ROOT/results/output/results_predictive.csv, ROOT/results/extra/E1/E1_predictive.csv

Outputs (OUT, default ROOT/results/figures_additional/E1)
  E1_ranks_recomputed.csv      Friedman p and mean ranks per reference and rate (N = 30)
  E1_pooled_recomputed.csv     FM vs tree and TabICLv2 vs TabPFN-2.5, dataset means over the
                               four rates, Wilcoxon (zero_method="wilcox"), Holm over the six
                               FM-vs-tree pairs of a reference (FM-vs-FM reported separately)
  E1_advantage.csv             median over datasets of best FM minus best tree, per reference and rate
  E1_overlap.csv               median realised rate and Jaccard overlap of flipped rows with LR
  E1_check.csv                 comparison with the notebook's own tables (max abs difference)
  table_reference_sensitivity.tex  Table 7 of the article

Usage: python analyse_E1_reference.py [ROOT] [OUT]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
F_MAIN = ROOT / "results" / "output" / "results_predictive.csv"
E1_DIR = ROOT / "results" / "extra" / "E1"
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / "results" / "figures_additional" / "E1"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["tabpfn25", "tabiclv2", "catboost", "xgboost", "rf"]
FMS, TREES = ["tabpfn25", "tabiclv2"], ["catboost", "xgboost", "rf"]
NAME = {"tabpfn25": "TabPFN-2.5", "tabiclv2": "TabICLv2", "catboost": "CatBoost", "xgboost": "XGBoost", "rf": "Random Forest"}
REFS = ["lr", "knn", "rf"]
REFNAME = {"lr": "LR (main run)", "knn": "$k$NN", "rf": "Random forest"}
KEY = ["task_id", "fold", "reference", "noise_rate", "model"]


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


e1 = pd.read_csv(E1_DIR / "E1_predictive.csv").drop_duplicates(KEY, keep="last")
mn = pd.read_csv(F_MAIN)
mn = mn[(mn.noise_type == "instance_dependent") & (mn.variant == "none") & (mn.repeat == 0)
        & mn.task_id.isin(e1.task_id.unique())].assign(reference="lr")
assert len(e1) == 30 * 5 * 2 * 4 * 5, len(e1)
assert len(mn) == 30 * 5 * 4 * 5, len(mn)
rows = pd.concat([mn[KEY + ["balanced_accuracy"]], e1[KEY + ["balanced_accuracy"]]])
dsm = rows.groupby(["reference", "task_id", "noise_rate", "model"]).balanced_accuracy.mean().reset_index()
# round away summation-order noise (e.g. 0.9469999999999998 vs 0.9470000000000001) so equal means tie
dsm["balanced_accuracy"] = dsm.balanced_accuracy.round(10)

rank_rows, adv_rows = [], []
for ref in REFS:
    for rho in sorted(dsm.noise_rate.unique()):
        w = dsm[(dsm.reference == ref) & (dsm.noise_rate == rho)].pivot(
            index="task_id", columns="model", values="balanced_accuracy")[MODELS]
        assert len(w.dropna()) == 30
        R = (-w).rank(axis=1, method="average").mean()
        p = stats.friedmanchisquare(*[w[m].values for m in MODELS]).pvalue
        rank_rows.append(dict(reference=ref, noise_rate=rho, N=len(w), friedman_p=p,
                              **{f"rank_{m}": R[m] for m in MODELS},
                              **{f"median_{m}": w[m].median() for m in MODELS}))
        adv = w[FMS].max(axis=1) - w[TREES].max(axis=1)
        adv_rows.append(dict(reference=ref, noise_rate=rho, median_advantage=adv.median(),
                             fm_ahead=int((adv > 0).sum()), N=len(adv)))
ranks, advantage = pd.DataFrame(rank_rows), pd.DataFrame(adv_rows)

pool_rows = []
for ref in REFS:
    w = dsm[dsm.reference == ref].groupby(["task_id", "model"]).balanced_accuracy.mean().unstack()[MODELS]
    pairs = [(a, b) for a in FMS for b in TREES]
    ps = [stats.wilcoxon(w[a], w[b], zero_method="wilcox").pvalue for a, b in pairs]
    for (a, b), p, pa in zip(pairs, ps, holm(ps)):
        d = w[a] - w[b]
        pool_rows.append(dict(reference=ref, model_a=a, model_b=b, median_diff=d.median(), p=p, p_holm=pa,
                              wins=int((d > 0).sum()), N=len(d), family="fm_vs_tree"))
    d = w["tabiclv2"] - w["tabpfn25"]
    pool_rows.append(dict(reference=ref, model_a="tabiclv2", model_b="tabpfn25", median_diff=d.median(),
                          p=stats.wilcoxon(w["tabiclv2"], w["tabpfn25"], zero_method="wilcox").pvalue,
                          p_holm=np.nan, wins=int((d > 0).sum()), N=len(d), family="fm_vs_fm"))
pooled = pd.DataFrame(pool_rows)

ov = e1.groupby(["reference", "noise_rate"])[["realised_rate", "jaccard_with_lr"]].median().reset_index()
real_lr = None  # the main run does not store the realised rate per fold

# check against the notebook's tables
chk = []
nb_r = pd.read_csv(E1_DIR / "tables" / "E1_friedman_ranks.csv")
mr = ranks.merge(nb_r, on=["reference", "noise_rate"], suffixes=("", "_nb"))
for c in ["friedman_p"] + [f"rank_{m}" for m in MODELS] + [f"median_{m}" for m in MODELS]:
    chk.append(dict(table="E1_friedman_ranks", column=c, rows=len(mr), max_abs_diff=float((mr[c] - mr[c + "_nb"]).abs().max())))
nb_p = pd.read_csv(E1_DIR / "tables" / "E1_pooled_wilcoxon_holm.csv")
mp = pooled[pooled.family == "fm_vs_tree"].merge(nb_p, on=["reference", "model_a", "model_b"], suffixes=("", "_nb"))
for c in ["median_diff", "p", "p_holm", "wins"]:
    chk.append(dict(table="E1_pooled_wilcoxon_holm", column=c, rows=len(mp), max_abs_diff=float((mp[c] - mp[c + "_nb"]).abs().max())))
nb_o = pd.read_csv(E1_DIR / "tables" / "E1_flip_overlap.csv")
mo = ov.merge(nb_o, on=["reference", "noise_rate"], suffixes=("", "_nb"))
for c in ["realised_rate", "jaccard_with_lr"]:
    chk.append(dict(table="E1_flip_overlap", column=c, rows=len(mo), max_abs_diff=float((mo[c] - mo[c + "_nb"]).abs().max())))
chk = pd.DataFrame(chk)
# rounding can turn a floating-point near-tie into a tie: one dataset moves a mean rank by 1/60 (half of 1/30)
tol = np.where(chk.column.str.startswith("rank_"), 1 / 30 + 1e-9, np.where(chk.column == "friedman_p", 1e-3, 1e-9))
assert (chk.rows > 0).all() and (chk.max_abs_diff <= tol).all(), chk

ranks.to_csv(OUT / "E1_ranks_recomputed.csv", index=False)
pooled.to_csv(OUT / "E1_pooled_recomputed.csv", index=False)
advantage.to_csv(OUT / "E1_advantage.csv", index=False)
ov.to_csv(OUT / "E1_overlap.csv", index=False)
chk.to_csv(OUT / "E1_check.csv", index=False)

# ---------- LaTeX table ----------
def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"

L = []
L.append(r"\begin{tabular}{llcccccccc}")
L.append(r"\toprule")
L.append(r"\multicolumn{10}{l}{(a) Mean rank in balanced accuracy (1 = best) and Friedman test, $N=30$}\\")
L.append(r"\midrule")
L.append(r"Reference & $\rho$ & Jaccard & " + " & ".join({**NAME, "rf": "RF"}[m] for m in MODELS) + r" & Friedman $p$ & Adv.\\")
L.append(r"\midrule")
for ref in REFS:
    for i, rho in enumerate(sorted(ranks.noise_rate.unique())):
        r = ranks[(ranks.reference == ref) & (ranks.noise_rate == rho)].iloc[0]
        a = advantage[(advantage.reference == ref) & (advantage.noise_rate == rho)].iloc[0]
        jac = "--" if ref == "lr" else f"{ov[(ov.reference == ref) & (ov.noise_rate == rho)].jaccard_with_lr.iloc[0]:.2f}"
        rk = [r[f"rank_{m}"] for m in MODELS]; best = min(rk)
        cells = [(r"\textbf{%.2f}" % v) if v == best else f"{v:.2f}" for v in rk]
        L.append(f"{REFNAME[ref] if i == 0 else ''} & {rho:.2f} & {jac} & " + " & ".join(cells)
                 + f" & {fp(r.friedman_p)} & {a.median_advantage:+.3f}" + r"\\")
    if ref != REFS[-1]:
        L.append(r"\addlinespace")
L.append(r"\midrule")
L.append(r"\multicolumn{10}{l}{(b) Pooled over the four rates: median paired difference (Holm-adjusted $p$, datasets won of 30)}\\")
L.append(r"\midrule")
L.append(r"Comparison & & \multicolumn{2}{c}{LR (main run)} & \multicolumn{3}{c}{$k$NN} & \multicolumn{3}{c}{Random forest}\\")
L.append(r"\midrule")
for a, b in [(a, b) for a in FMS for b in TREES] + [("tabiclv2", "tabpfn25")]:
    cells = []
    for ref in REFS:
        r = pooled[(pooled.reference == ref) & (pooled.model_a == a) & (pooled.model_b == b)].iloc[0]
        pv = r.p if np.isnan(r.p_holm) else r.p_holm
        cells.append(f"{r.median_diff:+.3f} ({fp(pv)}, {r.wins})")
    L.append(f"{NAME[a]} vs {NAME[b]} & & \\multicolumn{{2}}{{c}}{{{cells[0]}}} & \\multicolumn{{3}}{{c}}{{{cells[1]}}} & \\multicolumn{{3}}{{c}}{{{cells[2]}}}" + r"\\")
L.append(r"\bottomrule")
L.append(r"\end{tabular}")
(OUT / "table_reference_sensitivity.tex").write_text("\n".join(L) + "\n")
print(chk.to_string(index=False))
print(ranks.round(3).to_string(index=False))
print(pooled.round(4).to_string(index=False))
print(advantage.round(4).to_string(index=False))
print(ov.round(3).to_string(index=False))
