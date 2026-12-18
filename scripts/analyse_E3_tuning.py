"""Experiment E3: foundation models against tuned CatBoost and XGBoost.

Recomputes, from the raw rows, the comparison the extra notebook reported and adds
tests of the tuning gain and a summary of the tuning itself. No model is fitted here.

Inputs
  E3 rows    : E3_predictive.csv (tuned CatBoost and XGBoost, repetition 0, five folds,
               clean data and rate 0.20 of the three noise types)
  E3 tuning  : E3_tuning.csv (selected setting, inner-CV balanced accuracy, search time)
  main rows  : results_predictive.csv of the main run, variant none, repetition 0, same folds
Input files
  ROOT/results/output/results_predictive.csv, ROOT/results/extra/E3/

Tests (dataset-level means over the five folds, N = 30, Wilcoxon signed-rank, zero_method="wilcox")
  * tuned vs default tree ensemble, per condition, Holm over the two models of a condition
  * each foundation model vs each tuned tree ensemble, per condition, Holm over the four pairs
    of a condition (the notebook's family; it plays the role of one noise type in Table 4)
  * reference: the same tests against the default CatBoost and XGBoost on the same folds
  * check: one Holm family over all 16 foundation-model-vs-tuned tests

Outputs (OUT, default ROOT/results/figures_additional/E3)
  E3_comparisons.csv, E3_tuning_summary.csv, E3_advantage.csv, E3_check.csv, E3_fold0_check.csv,
  table_tuned_trees.tex (Table 8 of the article)

Usage: python analyse_E3_tuning.py [ROOT] [OUT]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
F_MAIN = ROOT / "results" / "output" / "results_predictive.csv"
E3_DIR = ROOT / "results" / "extra" / "E3"
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / "results" / "figures_additional" / "E3"
OUT.mkdir(parents=True, exist_ok=True)

FMS, TUNED = ["tabpfn25", "tabiclv2"], ["catboost", "xgboost"]
NAME = {"tabpfn25": "TabPFN-2.5", "tabiclv2": "TabICLv2", "catboost": "CatBoost", "xgboost": "XGBoost",
        "catboost_tuned": "tuned CatBoost", "xgboost_tuned": "tuned XGBoost"}
CONDS = [("none", 0.0), ("symmetric", 0.2), ("class_conditional", 0.2), ("instance_dependent", 0.2)]
CNAME = {"none": "None", "symmetric": "Symmetric", "class_conditional": "Class-conditional",
         "instance_dependent": "Instance-dependent"}
KEY = ["task_id", "fold", "noise_type", "noise_rate", "model"]


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


e3 = pd.read_csv(E3_DIR / "E3_predictive.csv").drop_duplicates(KEY, keep="last")
assert len(e3) == 30 * 5 * 4 * 2, len(e3)
e3["model"] = e3.model + "_tuned"
mn = pd.read_csv(F_MAIN)
mn = mn[(mn.variant == "none") & (mn.repeat == 0) & mn.task_id.isin(e3.task_id.unique())]
rows = pd.concat([mn[KEY + ["balanced_accuracy"]], e3[KEY + ["balanced_accuracy"]]])

comp, adv = [], []
for nt, rho in CONDS:
    sub = rows[(rows.noise_type == nt) & np.isclose(rows.noise_rate, rho)]
    w = sub.groupby(["task_id", "model"]).balanced_accuracy.mean().unstack().round(10)
    w = w[FMS + TUNED + ["rf"] + [f"{m}_tuned" for m in TUNED]]
    assert len(w.dropna()) == 30, (nt, len(w.dropna()))
    block = []
    for m in TUNED:
        d = w[f"{m}_tuned"] - w[m]
        block.append(dict(family="tuning_gain", a=f"{m}_tuned", b=m, d=d))
    for a in FMS:
        for m in TUNED:
            block.append(dict(family="fm_vs_tuned", a=a, b=f"{m}_tuned", d=w[a] - w[f"{m}_tuned"]))
            block.append(dict(family="fm_vs_default", a=a, b=m, d=w[a] - w[m]))
    for fam in ["tuning_gain", "fm_vs_tuned", "fm_vs_default"]:
        bs = [b for b in block if b["family"] == fam]
        ps = [stats.wilcoxon(b["d"], zero_method="wilcox").pvalue for b in bs]
        for b, p, pa in zip(bs, ps, holm(ps)):
            comp.append(dict(noise_type=nt, noise_rate=rho, family=fam, model_a=b["a"], model_b=b["b"],
                             median_diff=b["d"].median(), mean_diff=b["d"].mean(), wins=int((b["d"] > 0).sum()),
                             losses=int((b["d"] < 0).sum()), N=len(b["d"]), p=p, p_holm=pa))
    best_fm = w[FMS].max(axis=1)
    best_tuned = w[[f"{m}_tuned" for m in TUNED]].max(axis=1)
    best_default = w[TUNED + ["rf"]].max(axis=1)
    best_tree_any = w[TUNED + ["rf"] + [f"{m}_tuned" for m in TUNED]].max(axis=1)
    adv.append(dict(noise_type=nt, noise_rate=rho,
                    adv_vs_default_trees=(best_fm - best_default).median(),
                    adv_vs_any_tree_incl_tuned=(best_fm - best_tree_any).median(),
                    fm_ahead_of_any_tree=int((best_fm > best_tree_any).sum()),
                    adv_vs_tuned_boosting=(best_fm - best_tuned).median(),
                    fm_ahead_of_tuned_boosting=int((best_fm > best_tuned).sum()), N=len(w)))
comp, adv = pd.DataFrame(comp), pd.DataFrame(adv)
g = comp.family == "fm_vs_tuned"
comp.loc[g, "p_holm_all16"] = holm(comp.loc[g, "p"].values)

tun = pd.read_csv(E3_DIR / "E3_tuning.csv")
tsum = tun.groupby("model").agg(n=("task_id", "size"), cv_nan=("cv_balanced_accuracy", lambda s: int(s.isna().sum())),
                                seconds_median=("seconds", "median"), seconds_min=("seconds", "min"),
                                seconds_max=("seconds", "max"), seconds_total_h=("seconds", lambda s: s.sum() / 3600))
par = pd.json_normalize(tun.params.map(json.loads))
par["model"] = tun.model
for m in TUNED:
    p = par[par.model == m].drop(columns="model").dropna(axis=1, how="all")
    for c in p.columns:
        tsum.loc[m, f"median_{c}"] = p[c].median()
tsum = tsum.reset_index()

# check against the notebook's table
nb = pd.read_csv(E3_DIR / "tables" / "E3_tuned_vs_default_and_fm.csv")
mine = comp.assign(comparison=comp.model_a + " vs " + comp.model_b)
mm = mine[mine.family != "fm_vs_default"].merge(nb, on=["noise_type", "noise_rate", "comparison"], suffixes=("", "_nb"))
chk = []
for c in ["median_diff", "wins", "N"]:
    chk.append(dict(column=c, rows=len(mm), max_abs_diff=float((mm[c] - mm[c + "_nb"]).abs().max())))
f = mm.family == "fm_vs_tuned"
for c in ["p", "p_holm"]:
    chk.append(dict(column=c + " (fm_vs_tuned)", rows=int(f.sum()),
                    max_abs_diff=float((mm.loc[f, c] - mm.loc[f, c + "_nb"]).abs().max())))
chk = pd.DataFrame(chk)
diffrows = mm[(mm.wins != mm.wins_nb) | ((mm.p - mm.p_nb).abs() > 1e-9)][["noise_type", "comparison", "median_diff", "wins", "wins_nb", "losses", "p", "p_nb", "p_holm", "p_holm_nb"]]
diffrows.to_csv(OUT / "E3_differences_from_notebook.csv", index=False)
print(diffrows.to_string(index=False))
assert len(mm) == len(nb) == 24 and (chk.max_abs_diff <= 1e-2).all(), chk

comp.to_csv(OUT / "E3_comparisons.csv", index=False)
tsum.to_csv(OUT / "E3_tuning_summary.csv", index=False)
adv.to_csv(OUT / "E3_advantage.csv", index=False)
chk.to_csv(OUT / "E3_check.csv", index=False)


# check of the overlap between tuning data and test folds: the search used the training part of
# fold 0, which contains the test rows of folds 1-4; fold 0's own test rows were not used.
f0 = []
for nt, rho in CONDS:
    sub = rows[(rows.noise_type == nt) & np.isclose(rows.noise_rate, rho) & (rows.fold == 0)]
    w0 = sub.set_index(["task_id", "model"]).balanced_accuracy.unstack().round(10)
    for fam, pairs in [("tuning_gain", [(f"{m}_tuned", m) for m in TUNED]),
                       ("fm_vs_tuned", [(a, f"{m}_tuned") for a in FMS for m in TUNED])]:
        ps = [stats.wilcoxon(w0[a] - w0[b], zero_method="wilcox").pvalue for a, b in pairs]
        for (a, b), pv, pa in zip(pairs, ps, holm(ps)):
            d = w0[a] - w0[b]
            f0.append(dict(noise_type=nt, noise_rate=rho, family=fam, model_a=a, model_b=b, folds="fold 0 only",
                           median_diff=d.median(), wins=int((d > 0).sum()), N=len(d), p=pv, p_holm=pa))
pd.DataFrame(f0).to_csv(OUT / "E3_fold0_check.csv", index=False)


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


L = [r"\begin{tabular}{lcccc}", r"\toprule",
     r" & None & Symmetric & Class-cond. & Inst.-dep.\\",
     r" & ($\rho=0$) & ($\rho=0.20$) & ($\rho=0.20$) & ($\rho=0.20$)\\", r"\midrule",
     r"\multicolumn{5}{l}{(a) Gain from tuning: tuned minus default (Holm-adjusted $p$, datasets improved of 30)}\\",
     r"\midrule"]
for m in TUNED:
    cells = []
    for nt, rho in CONDS:
        r = comp[(comp.noise_type == nt) & (comp.model_a == f"{m}_tuned")].iloc[0]
        cells.append(f"{r.median_diff:+.3f} ({fp(r.p_holm)}, {r.wins})".replace("-", "$-$"))
    L.append(f"{NAME[m]} & " + " & ".join(cells) + r"\\")
L += [r"\midrule",
      r"\multicolumn{5}{l}{(b) Foundation model minus tuned tree ensemble (Holm-adjusted $p$, datasets won of 30)}\\",
      r"\midrule"]
for a in FMS:
    for m in TUNED:
        cells = []
        for nt, rho in CONDS:
            r = comp[(comp.noise_type == nt) & (comp.model_a == a) & (comp.model_b == f"{m}_tuned")].iloc[0]
            pv = fp(r.p_holm)
            if r.p_holm < 0.05:
                pv = r"\textbf{" + pv + "}"
            cells.append(f"{r.median_diff:+.3f}".replace("-", "$-$") + f" ({pv}, {r.wins})")
        L.append(f"{NAME[a]} vs {NAME[m + '_tuned']} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "table_tuned_trees.tex").write_text("\n".join(L) + "\n")

pd.set_option("display.width", 250)
print(chk.to_string(index=False))
print(comp.round(4).to_string(index=False))
print(adv.round(4).to_string(index=False))
print(tsum.round(3).T.to_string())
