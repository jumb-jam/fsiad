"""Figures and numbers for the FS-IAD report.

Inputs: eval.csv (final run), positional_diag.csv (parsed diagnostics log).
Outputs: vector PDFs in <out>/figs and numbers.txt with every value quoted in the report.
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EVAL, DIAG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})
C = {"base": "#8c8c8c", "bank": "#2b6cb0", "lin": "#c05621", "mlp": "#2f855a", "pos": "#6b46c1"}
ABBR = {"bottle": "bot", "cable": "cab", "capsule": "cap", "carpet": "car", "grid": "gri",
        "hazelnut": "haz", "leather": "lea", "metal_nut": "met", "pill": "pil", "screw": "scr",
        "tile": "til", "toothbrush": "too", "transistor": "tra", "wood": "woo", "zipper": "zip"}

e = pd.read_csv(EVAL)
e["px_aupro"] *= 100
lines = []


def mean_tab(kd, subset="all", by=("category",)):
    x = e[(e.kd == kd) & (e.subset == subset)]
    return x.groupby(list(by) + ["method"]).px_aupro.mean().unstack()


k0tab, k1tab = mean_tab(0), mean_tab(1)
seen, held = mean_tab(1, "seen"), mean_tab(1, "heldout")

# ---------------------------------------------------------------- Fig 2: gains vs headroom
head = 100 - k0tab["baseline"]
bank_seen = seen["fixed_bank"] - seen["baseline"]
adapter = k0tab["linear"] - k0tab["fusion"]
rho = lambda a, b: pd.Series(a).corr(pd.Series(b), method="spearman")
lines.append(f"spearman headroom vs bank_seen {rho(head, bank_seen):.2f}, vs adapter(lin-fus,kd0) {rho(head, adapter):.2f}")

fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9))
for ax, y, col, title in [(axes[0], bank_seen, C["bank"], "(a) Defect bank, seen type"),
                          (axes[1], adapter, C["lin"], "(b) Linear adapter, $k_d{=}0$")]:
    ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=0)
    ax.scatter(head, y, s=10, color=col, zorder=3, linewidths=0)
    for c in head.index:
        dx, dy = 0.6, 0.0
        crowded = {"carpet", "capsule", "bottle", "grid", "hazelnut", "pill", "leather"}
        keep = {"(a)": {"pill"}, "(b)": {"leather"}}[title[:3]]
        if c in crowded - keep:
            continue                                   # crowded low-headroom corner: unlabeled
        ax.annotate(ABBR[c], (head[c], y[c]), xytext=(head[c] + dx, y[c] + dy), fontsize=6,
                    va="center", color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 30]); ax.set_xticklabels(["2", "5", "10", "30"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(1.7, 45)
    ax.set_title(title, loc="left")
axes[0].set_ylabel(r"$\Delta$ AU-PRO")
axes[0].set_yscale("symlog", linthresh=1); axes[0].set_yticks([0, 1, 5, 15]); axes[0].set_yticklabels(["0", "1", "5", "15"])
fig.supxlabel("Headroom: 100 $-$ baseline AU-PRO (log scale)", fontsize=8, y=0.02)
fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT}/figs/headroom.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: positional per defect type
d = pd.read_csv(DIAG)
d2 = d[d.k0 == 2]
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.15), gridspec_kw={"width_ratios": [4, 8]})
for ax, cat in [(axes[0], "transistor"), (axes[1], "cable")]:
    t = d2[(d2.category == cat) & d2.subset.str.startswith("type:")].pivot_table(
        index="subset", columns="variant", values="aupro")
    t.index = [s.split(":", 1)[1].replace("_insulation", "_ins.").replace("_", " ") for s in t.index]
    x = np.arange(len(t)); w = 0.27
    ax.bar(x - w, t["rot"], w, color=C["base"], label="Baseline")
    ax.bar(x, t["pos_r2"], w, color=C["pos"], alpha=0.45, label="Positional only")
    ax.bar(x + w, t["m90_g0.5"], w, color=C["pos"], label="Baseline + margin term")
    ax.set_xticks(x); ax.set_xticklabels(t.index, rotation=55, ha="right", fontsize=6)
    ax.set_ylim(30, 100); ax.set_title(cat.capitalize(), loc="left")
axes[0].set_ylabel("AU-PRO")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.89))
fig.savefig(f"{OUT}/figs/positional_types.pdf"); plt.close(fig)

# ---------------------------------------------------------------- numbers for the text and tables
lines.append("\nkd=1 all, per category:\n" + k1tab[["baseline", "fixed_bank", "fusion", "linear", "mlp"]].round(1).to_string())
lines.append("means kd1: " + k1tab.mean().round(2).to_string().replace("\n", "; "))
lines.append("means kd0: " + k0tab.mean().round(2).to_string().replace("\n", "; "))
lines.append("\nkd0 adapter gain (vs fusion):\n" + k0tab[["linear", "mlp"]].sub(k0tab["fusion"], axis=0).round(2).to_string())
lines.append("\nsoft-min cost kd0 (fusion - baseline):\n" + (k0tab["fusion"] - k0tab["baseline"]).round(2).sort_values().to_string())
lines.append("\nseen bank gain:\n" + bank_seen.round(2).sort_values().to_string())
lines.append("\nheld bank gain:\n" + (held["fixed_bank"] - held["baseline"]).round(2).sort_values().to_string())
sd = e[(e.kd == 0) & (e.subset == "all") & (e.method == "baseline")].groupby("category").px_aupro.std()
lines.append(f"\nbaseline seed std: median {sd.median():.2f}, max {sd.max():.2f} ({sd.idxmax()})")
p = e[(e.kd == 0) & (e.subset == "all") & e.method.isin(["linear", "fusion"])].pivot_table(
    index=["category", "seed"], columns="method", values="px_aupro")
lines.append(f"linear>fusion per support: {(p.linear > p.fusion).sum()}/{len(p)}")
t = e[(e.kd == 1) & (e.subset == "seen")].groupby(["category", "seen_type", "method"]).px_aupro.mean().unstack()
g = t.fixed_bank - t.baseline
lines.append(f"seen types improved by bank: {(g > 0).sum()}/{len(g)}; worst {g.min():.2f}; top:\n" + g.sort_values().tail(6).round(1).to_string())
for m in ["img_auroc", "px_auroc", "px_f1max", "px_ap", "px_aupro"]:
    x = e[(e.kd == 1) & (e.subset == "seen")].groupby(["category", "method"])[m].mean().unstack()
    s = 100 if m != "px_aupro" else 1
    lines.append(f"bank-baseline seen {m}: {((x.fixed_bank - x.baseline) * s).mean():.2f}")
ms = ["baseline", "fixed_bank", "fusion", "linear", "mlp"]
lines.append(f"oracle best-of-5 kd1 {k1tab[ms].max(axis=1).mean():.2f} vs linear {k1tab.linear.mean():.2f}")
# transistor per seen type (all subset)
tt = e[(e.subset == "all") & (e.kd == 1) & (e.category == "transistor")].groupby(["seen_type", "method"]).px_aupro.mean().unstack()
lines.append("\ntransistor kd1 by seen type:\n" + tt[["baseline", "fixed_bank", "linear", "mlp"]].round(1).to_string())
sc = e[(e.subset == "all") & (e.kd == 0) & (e.category == "screw")].groupby(["seed", "method"]).px_aupro.mean().unstack()
lines.append("\nscrew kd0 by seed:\n" + sc[["baseline", "fusion", "linear", "mlp"]].round(1).to_string())
open(f"{OUT}/numbers.txt", "w").write("\n".join(lines))
print("\n".join(lines[:3]))
