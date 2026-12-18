"""Additional result figures (Figures 5, 6 and 8 and Supplemental Figure S1 of the article).

Every number is computed from the experiment CSVs in results/output/ (dataset-level
means over folds and repeats, or the paired first-repetition cleaning CSV).
Nothing is interpolated or smoothed. Each figure is saved as PNG and PDF (300 dpi)
with a CSV of exactly the values plotted.

Usage: python scripts/make_additional_figures.py . results/figures_additional
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "figures_additional"
OUT.mkdir(parents=True, exist_ok=True)
F_DL = ROOT / "results/output/dataset_level_means.csv"
F_T1 = ROOT / "results/output/tables/table_datasets.csv"
F_DET = ROOT / "results/output/results_detection.csv"
F_CLEAN = ROOT / "results/output/cleaning_gain_paired_dataset_level.csv"

plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 100,
                     "pdf.fonttype": 42, "mathtext.fontset": "custom", "mathtext.rm": "Inter",
                     "mathtext.it": "Inter:italic"})
COLORS = {"tabpfn25": "#1f5fa8", "tabiclv2": "#3fa1d8", "catboost": "#c4512d",
          "xgboost": "#e89a3c", "rf": "#6b8e23"}
MARKERS = {"tabpfn25": "o", "tabiclv2": "s", "catboost": "^", "xgboost": "v", "rf": "D"}
LABELS = {"tabpfn25": "TabPFN-2.5", "tabiclv2": "TabICLv2", "catboost": "CatBoost",
          "xgboost": "XGBoost", "rf": "Random Forest"}
MODELS = list(COLORS)
FMS, TREES = ["tabpfn25", "tabiclv2"], ["catboost", "xgboost", "rf"]
NT = ["symmetric", "class_conditional", "instance_dependent"]
NT_LAB = {"symmetric": "Symmetric", "class_conditional": "Class-conditional",
          "instance_dependent": "Instance-dependent"}
NT_COL = {"symmetric": "#33475b", "class_conditional": "#7b4f9d", "instance_dependent": "#1b7f79"}
RATES = [0.05, 0.1, 0.2, 0.3]
PANELS = "abcdef"


def panel(ax, i, y=-0.18):
    ax.text(0.5, y, f"({PANELS[i]})", transform=ax.transAxes, ha="center", va="top", fontsize=10)


def save(fig, name, data):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    data.to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)


dl = pd.read_csv(F_DL)
dl = dl[dl.variant == "none"].copy()
meta = pd.read_csv(F_T1)
meta = meta.merge(dl[(dl.noise_type == "none") & (dl.model == "rf")][["task_id", "n_train_used"]]
                  .rename(columns={"n_train_used": "n_train"}), on="task_id")  # mean training-fold size

# --------------------------------------------------------------- Figure 6: per-dataset advantage map
piv = dl.pivot_table(index=["task_id", "noise_type", "noise_rate"], columns="model",
                     values="balanced_accuracy").reset_index()
piv["best_fm"] = piv[FMS].max(axis=1)
piv["best_tree"] = piv[TREES].max(axis=1)
piv["adv"] = piv.best_fm - piv.best_tree
cols = [("none", 0.0)] + [(t, r) for t in NT for r in RATES]
order = meta.assign(cells=meta.n * meta.d).sort_values("cells").task_id.tolist()
M = np.full((len(order), len(cols)), np.nan)
for j, (t, r) in enumerate(cols):
    s = piv[(piv.noise_type == t) & np.isclose(piv.noise_rate, r)].set_index("task_id").adv
    M[:, j] = s.reindex(order).values
lim = np.nanmax(np.abs(M))
fig, ax = plt.subplots(figsize=(7.0, 7.6))
im = ax.imshow(M, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), interpolation="none")
names = meta.set_index("task_id").loc[order]
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{nm}  ({n}, {d}, {k})" for nm, n, d, k in
                    zip(names.name, names.n, names.d, names.K)], fontsize=6.6)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(["0"] + [f"{r:g}" for _ in NT for r in RATES], fontsize=7)
for b in (0.5, 4.5, 8.5):
    ax.axvline(b, color="white", lw=2.2)
for k, (lab, c) in enumerate([("Clean", 0)] + [(NT_LAB[t], 2.5 + 4 * i) for i, t in enumerate(NT)]):
    ax.text(c, -1.0, lab, ha="center", va="bottom", fontsize=7.5)
ax.set_xlabel(r"Noise rate $\rho$")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if abs(M[i, j]) >= 0.05:
            ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(M[i, j]) > 0.55 * lim else "#1f2933")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Better foundation model minus best tree ensemble\n(balanced accuracy)", fontsize=8)
cb.ax.tick_params(labelsize=7)
out = piv[["task_id", "noise_type", "noise_rate"] + MODELS + ["best_fm", "best_tree", "adv"]]
out = out.merge(meta[["task_id", "name", "n", "d", "K"]], on="task_id")
save(fig, "dataset_advantage_map", out)
n1_wins = out[out.noise_type != "none"].assign(win=lambda x: x.adv > 0).groupby("noise_type").win.sum()

# --------------------------------------------------------------- Supplemental Figure S1: dataset properties vs robustness gap
rr = dl[dl.noise_rate == 0.2].pivot_table(index=["task_id", "noise_type"], columns="model",
                                           values="bacc_rr").reset_index()
rr["gap"] = rr[FMS].mean(axis=1) - rr[TREES].mean(axis=1)
rr = rr.merge(meta, on="task_id")
props = [("n_train", r"Training instances $n_{\mathrm{train}}$", [500, 1000, 2000, 5000]),
         ("d", r"Features $d$", [5, 10, 50, 100, 500]), ("K", r"Classes $K$", None),
         ("imbalance_ratio", "Imbalance ratio", [1, 2, 5, 10, 20])]
fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.1), sharey=True)
stats = []
for i, (p, lab, ticks) in enumerate(props):
    ax = axes[i]
    ax.axhline(0, color="#8a96a3", lw=0.7, ls="--")
    for t in NT:
        s = rr[rr.noise_type == t]
        x = s[p].values.astype(float)
        if p == "K":
            x = x + {"symmetric": -0.18, "class_conditional": 0, "instance_dependent": 0.18}[t]
        rho_s, pv = spearmanr(s[p], s.gap)
        stats.append(dict(property=p, noise_type=t, spearman_rho=rho_s, p_value=pv, n=len(s)))
        ax.scatter(x, s.gap, s=15, color=NT_COL[t], marker={"symmetric": "o", "class_conditional": "s",
                   "instance_dependent": "^"}[t], alpha=0.85, lw=0, label=NT_LAB[t])
    if ticks:
        ax.set_xscale("log"); ax.set_xticks(ticks); ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
    else:
        ax.set_xticks(sorted(meta.K.unique()))
    ax.set_xlabel(lab, fontsize=8)
    ax.tick_params(labelsize=7.5)
    panel(ax, i, -0.25)
stt = pd.DataFrame(stats)
m = len(stt); o = stt.p_value.sort_values().index
adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * stt.p_value.loc[o].values))
stt.loc[o, "p_holm"] = adj
for i, (p, _, _) in enumerate(props):
    lines = [rf"$r_s$ {r.spearman_rho:+.2f}" + ("*" if r.p_holm < 0.05 else "")
             for r in stt[stt.property == p].itertuples()]
    for k, (t, l) in enumerate(zip(NT, lines)):
        axes[i].text(0.03 + 0.32 * k, 1.04, l, transform=axes[i].transAxes, fontsize=6.4,
                     color=NT_COL[t], ha="left", va="bottom")
axes[0].set_ylabel("Retention gap at $\\rho$ = 0.20\n(FM mean minus tree mean)", fontsize=8)
axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
fig.subplots_adjust(wspace=0.12)
save(fig, "properties_vs_retention_gap",
     rr[["task_id", "name", "noise_type", "n_train", "d", "K", "imbalance_ratio"] + MODELS + ["gap"]])
stt.to_csv(OUT / "properties_vs_retention_gap_spearman.csv", index=False)

# --------------------------------------------------------------- Figure 8: CL precision-recall trajectories
detf = pd.read_csv(F_DET)
detf["flag_ratio"] = detf.cl_n_flagged / detf.n_flipped
detd = detf.groupby(["task_id", "model", "noise_type", "noise_rate"], as_index=False)[
    ["cl_precision", "cl_recall", "cl_f1", "flag_ratio", "auroc"]].mean()
q = detd.groupby(["model", "noise_type", "noise_rate"]).agg(
    precision_med=("cl_precision", "median"), recall_med=("cl_recall", "median"),
    f1_med=("cl_f1", "median"), flag_ratio_med=("flag_ratio", "median"),
    flag_ratio_q1=("flag_ratio", lambda v: v.quantile(0.25)),
    flag_ratio_q3=("flag_ratio", lambda v: v.quantile(0.75))).reset_index()
fig, axes = plt.subplots(2, 3, figsize=(8.4, 6.0))
ff = np.linspace(0.01, 1, 400)
for i, t in enumerate(NT):
    ax = axes[0, i]
    for f1 in (0.5, 0.6, 0.7, 0.8):  # iso-F1 reference curves (analytic, not data)
        rec = f1 * ff / (2 * ff - f1)
        ok = (rec > 0) & (rec <= 1) & (2 * ff > f1)
        ax.plot(rec[ok], ff[ok], color="#c3cbd4", lw=0.6, zorder=0)
        ax.text(1.0, f1 / (2 - f1) + 0.005, f"F1 = {f1:g}", fontsize=5.5, color="#8a96a3", ha="right", va="bottom")
    for m in MODELS:
        s = q[(q.model == m) & (q.noise_type == t)].sort_values("noise_rate")
        ax.plot(s.recall_med, s.precision_med, color=COLORS[m], lw=1.1, zorder=2)
        ax.scatter(s.recall_med, s.precision_med, s=8 + 80 * s.noise_rate, marker=MARKERS[m],
                   color=COLORS[m], zorder=3, lw=0, label=LABELS[m])
    ax.set_xlim(0.3, 1.0); ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("CL recall", fontsize=8)
    if i == 0:
        ax.set_ylabel("CL precision", fontsize=8)
    ax.tick_params(labelsize=7.5)
    panel(ax, i, -0.25)
    ax2 = axes[1, i]
    ax2.axhline(1, color="#8a96a3", lw=0.7, ls="--")
    for m in MODELS:
        s = q[(q.model == m) & (q.noise_type == t)].sort_values("noise_rate")
        x = np.arange(len(RATES)) + (MODELS.index(m) - 2) * 0.09
        ax2.errorbar(x, s.flag_ratio_med, yerr=[s.flag_ratio_med - s.flag_ratio_q1, s.flag_ratio_q3 - s.flag_ratio_med],
                     color=COLORS[m], marker=MARKERS[m], ms=4, lw=1.0, capsize=0, elinewidth=0.7)
    ax2.set_xticks(range(len(RATES))); ax2.set_xticklabels([f"{r:g}" for r in RATES], fontsize=7.5)
    ax2.set_xlabel(r"Noise rate $\rho$", fontsize=8)
    if i == 0:
        ax2.set_ylabel("Flagged / injected flips", fontsize=8)
    ax2.tick_params(labelsize=7.5)
    panel(ax2, i + 3, -0.25)
ymax = max(a.get_ylim()[1] for a in axes[1]); [a.set_ylim(0, ymax) for a in axes[1]]
h, l = axes[0, 2].get_legend_handles_labels()
for r in RATES:
    h.append(plt.scatter([], [], s=8 + 80 * r, color="#8a96a3", lw=0)); l.append(rf"$\rho$ = {r:.2f}")
fig.legend(h, l, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.99, 0.5), markerscale=1.3)
fig.subplots_adjust(hspace=0.55, wspace=0.28)
save(fig, "cl_precision_recall_flagging", q)

# --------------------------------------------------------------- Figure 5: clean advantage vs advantage under noise
base = piv[piv.noise_type == "none"].set_index("task_id").adv.rename("adv_clean")
n4 = piv[np.isclose(piv.noise_rate, 0.2)][["task_id", "noise_type", "best_fm", "best_tree", "adv"]] \
    .rename(columns={"adv": "adv_rho020"}).merge(base, on="task_id").merge(meta[["task_id", "name"]], on="task_id")
n4["shift"] = n4.adv_rho020 - n4.adv_clean
fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.95), sharex=True, sharey=True)
lo = min(n4.adv_clean.min(), n4.adv_rho020.min()) - 0.03
hi = max(n4.adv_clean.max(), n4.adv_rho020.max()) + 0.03
st = []
for i, t in enumerate(NT):
    ax = axes[i]
    s4 = n4[n4.noise_type == t]
    ax.plot([lo, hi], [lo, hi], color="#8a96a3", lw=0.7, ls="--", zorder=0)
    ax.axhline(0, color="#c3cbd4", lw=0.6, zorder=0); ax.axvline(0, color="#c3cbd4", lw=0.6, zorder=0)
    up = s4["shift"] > 0
    ax.scatter(s4.adv_clean[up], s4.adv_rho020[up], s=18, color=NT_COL[t], lw=0, label="Gap widens")
    ax.scatter(s4.adv_clean[~up], s4.adv_rho020[~up], s=18, facecolor="white", edgecolor=NT_COL[t], lw=0.9,
               label="Gap narrows")
    w = wilcoxon(s4.adv_rho020, s4.adv_clean)
    st.append(dict(noise_type=t, n=len(s4), n_widen=int(up.sum()), median_shift=s4["shift"].median(),
                   wilcoxon_W=w.statistic, p_value=w.pvalue))
    ax.text(0.04, 0.96, f"widens in {int(up.sum())}/30\nmedian shift {s4['shift'].median():+.3f}\nWilcoxon p = {w.pvalue:.3f}",
            transform=ax.transAxes, fontsize=6.6, va="top", color="#1f2933")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Advantage on clean data", fontsize=8)
    ax.tick_params(labelsize=7.5)
    panel(ax, i, -0.26)
axes[0].set_ylabel(r"Advantage at $\rho$ = 0.20", fontsize=8)
hh = [plt.scatter([], [], s=18, color="#52606d", lw=0),
      plt.scatter([], [], s=18, facecolor="white", edgecolor="#52606d", lw=0.9)]
axes[-1].legend(hh, ["Gap widens", "Gap narrows"], frameon=False, fontsize=7, loc="center left",
                bbox_to_anchor=(1.02, 0.5))
fig.subplots_adjust(wspace=0.12)
save(fig, "advantage_clean_vs_noisy", n4)
st = pd.DataFrame(st)
o4 = st.p_value.sort_values().index
st.loc[o4, "p_holm"] = np.minimum(1, np.maximum.accumulate((len(st) - np.arange(len(st))) * st.p_value.loc[o4].values))
st.to_csv(OUT / "advantage_clean_vs_noisy_wilcoxon.csv", index=False)

# --------------------------------------------------------------- no figure: detection quality vs cleaning shortfall
# shortfall = oracle cleaning gain minus own-detector (CL) cleaning gain, repetition 0, paired baseline;
# detection quality = CL F1 of the same model's detector, repetition 0; both averaged over the four rates per dataset.
cg = pd.read_csv(F_CLEAN).pivot_table(index=["task_id", "model", "noise_type", "noise_rate"],
                                      columns="variant", values="delta_bacc").reset_index()
cg["shortfall"] = cg.clean_oracle - cg.clean_cl_own
f1 = detf[detf.repeat == 0].groupby(["task_id", "model", "noise_type", "noise_rate"], as_index=False).cl_f1.mean()
n6 = cg.merge(f1, on=["task_id", "model", "noise_type", "noise_rate"]) \
    .groupby(["task_id", "model", "noise_type"], as_index=False)[["cl_f1", "shortfall"]].mean()
s6 = []
for (mo, t), g6 in n6.groupby(["model", "noise_type"]):
    r6, p6 = spearmanr(g6.cl_f1, g6.shortfall)
    s6.append(dict(model=mo, noise_type=t, n=len(g6), spearman_rho=r6, p_value=p6))
s6 = pd.DataFrame(s6)
o6 = s6.p_value.sort_values().index
s6.loc[o6, "p_holm"] = np.minimum(1, np.maximum.accumulate((len(s6) - np.arange(len(s6))) * s6.p_value.loc[o6].values))
s6.to_csv(OUT / "detection_vs_cleaning_shortfall_spearman.csv", index=False)
print("wins of best FM over best tree per noise type (of 120 cells):"); print(n1_wins)
print(pd.read_csv(OUT / "properties_vs_retention_gap_spearman.csv").round(3).to_string())
print(st.round(4).to_string())
print(s6.round(3).to_string())
