"""Uncleaned foundation models against tree ensembles cleaned with their own confident-learning flags.

Both are measured on the same folds of the first repetition. For each noise type the balanced accuracy
is averaged per dataset over the five folds and the four rates (rounded to 10 decimals), and each of
the 6 foundation-model-versus-cleaned-tree pairs is tested with the Wilcoxon signed-rank test
(zero_method="wilcox"), Holm over the 6 pairs of a noise type, as in the pooled comparison of the article.
Usage: python scripts/cleaned_trees_vs_foundation_models.py . results/figures_additional
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "figures_additional"
F = ROOT / "results" / "output" / "results_predictive.csv"
FMS, TREES = ["tabpfn25", "tabiclv2"], ["catboost", "xgboost", "rf"]


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); a = np.empty(m); r = 0.0
    for i, j in enumerate(o):
        r = max(r, (m - i) * p[j]); a[j] = min(1.0, r)
    return a


p = pd.read_csv(F)
p = p[(p.repeat == 0) & (p.noise_type != "none")]
fm = p[(p.variant == "none") & p.model.isin(FMS)]
tr = p[(p.variant == "clean_cl_own") & p.model.isin(TREES)]
assert len(fm) == 30 * 5 * 12 * 2 and len(tr) == 30 * 5 * 12 * 3, (len(fm), len(tr))
rows = []
for nt in ["symmetric", "class_conditional", "instance_dependent"]:
    w = pd.concat([fm[fm.noise_type == nt], tr[tr.noise_type == nt]]) \
        .groupby(["task_id", "model"]).balanced_accuracy.mean().unstack().round(10)
    assert len(w.dropna()) == 30
    blk = []
    for a in FMS:
        for b in TREES:
            d = w[a] - w[b]
            blk.append(dict(noise_type=nt, model_a=a, model_b=b + "_cleaned", median_diff=d.median(),
                            wins=int((d > 0).sum()), losses=int((d < 0).sum()), N=len(d),
                            p=stats.wilcoxon(d, zero_method="wilcox").pvalue))
    for b, pa in zip(blk, holm([b["p"] for b in blk])):
        b["p_holm"] = pa
    rows += blk
res = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
res.to_csv(OUT / "cleaned_trees_vs_foundation_models.csv", index=False)
print(res.round(4).to_string(index=False))
