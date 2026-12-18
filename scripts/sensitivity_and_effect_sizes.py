"""Related-dataset sensitivity analysis and effect sizes (no new model runs).

Reads the dataset-level means written by the main notebook and re-runs the
statistical tests of the paper on subsets of the 30 datasets in which the two
families of related OpenML datasets are reduced to one unit:

  mfeat family : mfeat-factors (12), mfeat-fourier (14), mfeat-karhunen (16), mfeat-pixel (146824)
  pc family    : pc1 (3918), pc3 (3903), pc4 (3902)

Scenarios
  full          all 30 datasets (must reproduce the published tables)
  family_mean   each family averaged into one unit (N = 25)
  keep_<a>_<b>  keep one member of each family, drop the others (12 choices, N = 25)
  drop_families drop both families completely (N = 23)

Tests repeated per scenario (balanced accuracy, variant "none"):
  * Friedman test and mean ranks per condition (13 conditions)
  * pairwise Wilcoxon signed-rank with Holm over the 10 pairs of a condition
  * pooled foundation-model-vs-tree Wilcoxon (Table 4): dataset means over the
    four noise rates, Holm over the 6 pairs of a noise type

Effect sizes (full N = 30): for every Table 4 pair and for TabICLv2 vs
TabPFN-2.5, the median and mean paired difference with percentile bootstrap
95% confidence intervals (10,000 resamples of datasets), the number of
datasets won/lost, and the matched-pairs rank-biserial correlation.

Usage:  python sensitivity_and_effect_sizes.py [ROOT] [OUT]
  ROOT defaults to the repository root; inputs are read from ROOT/results/output.
"""
import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent
F_DL = ROOT / "results" / "output" / "dataset_level_means.csv"
F_T3 = ROOT / "results" / "output" / "tables" / "table_wilcoxon.csv"
F_FR = ROOT / "results" / "output" / "tables" / "friedman.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "figures_additional"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["tabpfn25", "tabiclv2", "catboost", "xgboost", "rf"]
FMS, TREES = ["tabpfn25", "tabiclv2"], ["catboost", "xgboost", "rf"]
NOISE_TYPES = ["symmetric", "class_conditional", "instance_dependent"]
CONDS = [("none", 0.0)] + [(nt, r) for nt in NOISE_TYPES for r in (0.05, 0.1, 0.2, 0.3)]
MFEAT = [12, 14, 16, 146824]
PC = [3918, 3903, 3902]
B = 10_000
RNG = np.random.default_rng(20261215)


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * p[i]); adj[i] = min(1.0, running)
    return adj


def wilcox(a, b):
    try:
        return stats.wilcoxon(a, b, zero_method="wilcox").pvalue
    except ValueError:
        return 1.0


dl = pd.read_csv(F_DL)
dl = dl[dl.variant == "none"][["task_id", "model", "noise_type", "noise_rate", "balanced_accuracy"]]


def make_frame(scenario):
    """Return the dataset-level frame for a scenario, with an added 'unit' column."""
    f = dl.copy()
    if scenario == "full":
        f["unit"] = f.task_id.astype(str)
        return f
    if scenario == "drop_families":
        f = f[~f.task_id.isin(MFEAT + PC)].copy(); f["unit"] = f.task_id.astype(str)
        return f
    if scenario == "family_mean":
        fam = {t: "mfeat" for t in MFEAT} | {t: "pc" for t in PC}
        f["unit"] = f.task_id.map(lambda t: fam.get(t, str(t)))
        return (f.groupby(["unit", "model", "noise_type", "noise_rate"], as_index=False)
                .balanced_accuracy.mean())
    _, a, b = scenario.split("_")
    keep_a, keep_b = int(a), int(b)
    drop = [t for t in MFEAT if t != keep_a] + [t for t in PC if t != keep_b]
    f = f[~f.task_id.isin(drop)].copy(); f["unit"] = f.task_id.astype(str)
    return f


def wide(f, nt, rho):
    sub = f[(f.noise_type == nt) & np.isclose(f.noise_rate, rho)]
    return sub.pivot(index="unit", columns="model", values="balanced_accuracy")[MODELS].dropna()


def pooled(f, nt):
    sub = f[f.noise_type == nt]
    return sub.groupby(["unit", "model"]).balanced_accuracy.mean().unstack()[MODELS].dropna()


scenarios = ["full", "family_mean", "drop_families"] + [f"keep_{a}_{b}" for a, b in product(MFEAT, PC)]
fr_rows, pw_rows, t3_rows = [], [], []
for sc in scenarios:
    f = make_frame(sc)
    for nt, rho in CONDS:
        w = wide(f, nt, rho)
        R = (-w).rank(axis=1, method="average").mean()
        chi2, p = stats.friedmanchisquare(*[w[c].values for c in MODELS])
        fr_rows.append(dict(scenario=sc, noise_type=nt, noise_rate=rho, N=len(w), chi2=chi2, p=p,
                            **{f"rank_{m}": R[m] for m in MODELS}, best=R.idxmin()))
        pairs = list(combinations(MODELS, 2))
        ps = [wilcox(w[a], w[b]) for a, b in pairs]
        for (a, b), pv, pa in zip(pairs, ps, holm(ps)):
            pw_rows.append(dict(scenario=sc, noise_type=nt, noise_rate=rho, model_a=a, model_b=b,
                                median_diff=(w[a] - w[b]).median(), p=pv, p_holm=pa))
    for nt in NOISE_TYPES:
        w = pooled(f, nt)
        pairs = [(a, b) for a in FMS for b in TREES]
        ps = [wilcox(w[a], w[b]) for a, b in pairs]
        for (a, b), pv, pa in zip(pairs, ps, holm(ps)):
            t3_rows.append(dict(scenario=sc, noise_type=nt, model_a=a, model_b=b, N=len(w),
                                median_diff=(w[a] - w[b]).median(), p=pv, p_holm=pa))

fr = pd.DataFrame(fr_rows); pw = pd.DataFrame(pw_rows); t3 = pd.DataFrame(t3_rows)
fr.to_csv(OUT / "sensitivity_friedman_ranks.csv", index=False)
pw.to_csv(OUT / "sensitivity_pairwise_wilcoxon_holm.csv", index=False)
t3.to_csv(OUT / "sensitivity_pooled_wilcoxon.csv", index=False)

# --- sanity check: the full scenario must reproduce the published tables ---
pub3 = pd.read_csv(F_T3)
chk = t3[t3.scenario == "full"].merge(pub3, on=["noise_type", "model_a", "model_b"], suffixes=("", "_pub"))
assert len(chk) == 18 and np.allclose(chk.p_holm, chk.p_holm_pub) and np.allclose(chk.median_diff, chk.median_diff_pub)
pubf = pd.read_csv(F_FR); pubf = pubf[pubf.metric == "balanced_accuracy"]
chk2 = fr[fr.scenario == "full"].merge(pubf, on=["noise_type", "noise_rate"], suffixes=("", "_pub"))
assert len(chk2) == 13 and np.allclose(chk2.p, chk2.p_pub)

# --- per-scenario summary ---
fmtree = pw[((pw.model_a.isin(FMS)) & (pw.model_b.isin(TREES)))]
fmtree_sig = fmtree.assign(sig=(fmtree.p_holm < 0.05) & (fmtree.median_diff > 0))
icl_pfn = pw[(pw.model_a == "tabpfn25") & (pw.model_b == "tabiclv2")]
summ = []
for sc in scenarios:
    a = fr[fr.scenario == sc]; b = t3[t3.scenario == sc]; c = fmtree_sig[fmtree_sig.scenario == sc]
    d = icl_pfn[icl_pfn.scenario == sc]
    summ.append(dict(
        scenario=sc, N=int(a.N.iloc[0]),
        friedman_max_p=a.p.max(),
        tabiclv2_best_conditions=int((a.best == "tabiclv2").sum()),
        tabiclv2_rank_min=a.rank_tabiclv2.min(), tabiclv2_rank_max=a.rank_tabiclv2.max(),
        tabpfn25_second_conditions=int(a.apply(lambda r: sorted(MODELS, key=lambda m: r[f"rank_{m}"])[1] == "tabpfn25", axis=1).sum()),
        pooled_sig_pairs=int(((b.p_holm < 0.05) & (b.median_diff > 0)).sum()), pooled_pairs=len(b),
        pooled_max_p_holm=b.p_holm.max(),
        percond_fm_tree_sig=int(c.sig.sum()), percond_fm_tree_pairs=len(c),
        icl_vs_pfn_sig_conditions=int(((d.p_holm < 0.05) & (d.median_diff < 0)).sum()),
    ))
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "sensitivity_summary.csv", index=False)

# --- effect sizes and bootstrap CIs on the full data (N = 30) ---
def rank_biserial(d):
    d = d[d != 0]; r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_ci(d, fn):
    d = np.asarray(d); idx = RNG.integers(0, len(d), size=(B, len(d)))
    vals = fn(d[idx], axis=1)
    return np.percentile(vals, [2.5, 97.5])


f = make_frame("full")
es_rows = []
blocks = [("none", wide(f, "none", 0.0))] + [(nt, pooled(f, nt)) for nt in NOISE_TYPES]
for nt, w in blocks:
    pairs = [("tabiclv2", "tabpfn25")] + [(a, b) for a in FMS for b in TREES]
    for a, b in pairs:
        d = (w[a] - w[b]).values
        lo_md, hi_md = boot_ci(d, np.median); lo_mn, hi_mn = boot_ci(d, np.mean)
        es_rows.append(dict(block=nt, model_a=a, model_b=b, N=len(d),
                            median_diff=np.median(d), median_ci_lo=lo_md, median_ci_hi=hi_md,
                            mean_diff=d.mean(), mean_ci_lo=lo_mn, mean_ci_hi=hi_mn,
                            wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                            n_abs_ge_001=int((np.abs(d) >= 0.01).sum()),
                            rank_biserial=rank_biserial(d), p=wilcox(w[a], w[b])))
es = pd.DataFrame(es_rows)
es.to_csv(OUT / "effect_sizes_bootstrap.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(summ.to_string(index=False))
print(es.round(4).to_string(index=False))

# --- LaTeX tables for the article (Tables 5 and 6) ---
LAB = {"tabpfn25": "TabPFN-2.5", "tabiclv2": "TabICLv2", "catboost": "CatBoost",
       "xgboost": "XGBoost", "rf": "Random Forest"}
BLK = {"none": "None", "symmetric": "Symmetric", "class_conditional": "Class-conditional",
       "instance_dependent": "Instance-dependent"}


def f3(x):
    s = f"{x:.3f}"
    return "0.000" if s == "-0.000" else s


lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Noise & Comparison & Median $\Delta$ [95\% CI] & W/L & $r_{\mathrm{rb}}$ & $|\Delta|\ge0.01$ \\",
         r"\midrule"]
for i, (blk, g) in enumerate(es.groupby("block", sort=False)):
    if i: lines.append(r"\addlinespace")
    for _, r in g.iterrows():
        lines.append(f"{BLK[blk]} & {LAB[r.model_a]} vs {LAB[r.model_b]} & "
                     f"{f3(r.median_diff)} [{f3(r.median_ci_lo)}, {f3(r.median_ci_hi)}] & "
                     f"{r.wins}/{r.losses} & {r.rank_biserial:.2f} & {r.n_abs_ge_001} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "table_effect_sizes.tex").write_text("\n".join(lines) + "\n")


def row(label, s):
    return (f"{label} & {s.N.iloc[0]} & {s.friedman_max_p.max():.3f} & "
            f"{s.tabiclv2_best_conditions.min()} & {s.tabpfn25_second_conditions.min()} & "
            f"{s.pooled_sig_pairs.min()} & {s.pooled_max_p_holm.max():.3f} & "
            + (f"{s.percond_fm_tree_sig.iloc[0]}" if len(s) == 1 else
               f"{s.percond_fm_tree_sig.min()}--{s.percond_fm_tree_sig.max()}")
            + f" & {s.icl_vs_pfn_sig_conditions.min()} \\\\")


keep = summ[summ.scenario.str.startswith("keep_")]
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r"Datasets & $N$ & max $p_{\mathrm{F}}$ & ICL 1st & PFN 2nd & Pooled & max $p_{\mathrm{Holm}}$ & Per cond. & ICL$>$PFN \\",
         r" & & & (of 13) & (of 13) & (of 18) & & (of 78) & (of 13) \\", r"\midrule",
         row("All", summ[summ.scenario == "full"]),
         row("Family means", summ[summ.scenario == "family_mean"]),
         row("Families removed", summ[summ.scenario == "drop_families"]),
         row("One member per family (12 choices)", keep),
         r"\bottomrule", r"\end{tabular}"]
(OUT / "table_sensitivity.tex").write_text("\n".join(lines) + "\n")

# --- one Holm family over all 130 per-condition pairwise tests (full data) ---
g = pw[pw.scenario == "full"].copy()
g["p_holm_all130"] = holm(g.p.values)
g.to_csv(OUT / "pairwise_wilcoxon_holm_all_conditions.csv", index=False)
fm = g[g.model_a.isin(FMS) & g.model_b.isin(TREES)]
print("FM>tree significant, Holm within condition / over all 130:")
for a in FMS:
    s = fm[fm.model_a == a]
    print(" ", a, int(((s.p_holm < .05) & (s.median_diff > 0)).sum()), "/",
          int(((s.p_holm_all130 < .05) & (s.median_diff > 0)).sum()), "of", len(s))
ip = g[(g.model_a == "tabpfn25") & (g.model_b == "tabiclv2")]
print("  TabICLv2>TabPFN-2.5", int((ip.p_holm < .05).sum()), "/", int((ip.p_holm_all130 < .05).sum()), "of 13")
print("Pooled Table 4 tests with Holm over all 18:", holm(t3[t3.scenario == "full"].p.values).max())

# --- share of the training context removed by cleaning (all repeats of variant rows) ---
dl_all = pd.read_csv(F_DL)
pv = dl_all.pivot_table(index=["task_id", "model", "noise_type", "noise_rate"], columns="variant",
                        values="n_train_used")
pv["removed_cl"] = 1 - pv["clean_cl_own"] / pv["none"]
pv["removed_oracle"] = 1 - pv["clean_oracle"] / pv["none"]
ctx = (pv.reset_index().groupby(["noise_type", "noise_rate", "model"])[["removed_cl", "removed_oracle"]]
       .median().reset_index())
ctx.to_csv(OUT / "context_removed_by_cleaning.csv", index=False)
print(ctx.groupby(["noise_type", "noise_rate"])[["removed_cl", "removed_oracle"]].agg(["min", "max"]).round(3))
