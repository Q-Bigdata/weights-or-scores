"""Redraw Figures 2-5 from the tables written by 02_analysis.py.

Usage:  python code/03_figures.py --out out
Reads <out>/tables_rev2/*.csv and writes <out>/figures/fig{2,3,4,5}_*.png.
Figure 1 is a schematic drawn in TikZ (figures/fig1_schematic.tex in the LaTeX source).
The plots use the archived data. Long axis labels wrap across two lines. The code uses plain
matplotlib settings for fonts and spines, so typography can differ slightly.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out"); args = ap.parse_args()
OUT = os.path.abspath(args.out); TB = os.path.join(OUT, "tables_rev2"); FG = os.path.join(OUT, "figures"); os.makedirs(FG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42})
def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")
CH = ["s", "w", "c", "u", "f"]; names = ["Score", "Weight", "Criterion", "Uncertainty", "Frame"]; keys = CH
y = np.arange(5)[::-1]
T1n = pd.read_csv(os.path.join(TB, "T1_supply_prevalence_pos_vs_matched.csv")); T1r = pd.read_csv(os.path.join(TB, "T1r_supply_prevalence_pos_vs_random.csv"))
T2s = pd.read_csv(os.path.join(TB, "T2b_supply_robustness.csv")); TD = pd.read_csv(os.path.join(TB, "T3_demand_shares.csv"))
TV = pd.read_csv(os.path.join(TB, "T3b_demand_by_view.csv")); ctab = pd.read_csv(os.path.join(TB, "T4_concordance_counts.csv"), index_col=0)
TT = pd.read_csv(os.path.join(TB, "T4b_transmission.csv"))

# Figure 2: channels targeted by first replies
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.06), layout="constrained")
Pn = T1n.set_index("channel").loc[keys]; Pr = T1r.set_index("channel").loc[keys]
series = [("Persuasive", Pn.pos, Pn.pos_lo, Pn.pos_hi, 0.18, dict(marker="o", mfc="#222222", mec="#222222"), "#222222"),
          ("Matched loser", Pn.neg, Pn.neg_lo, Pn.neg_hi, 0.0, dict(marker="o", mfc="white", mec="#555555"), "#555555"),
          ("Random unmatched loser", Pr.neg, Pr.neg_lo, Pr.neg_hi, -0.18, dict(marker="s", mfc="white", mec="#8A8A8A"), "#8A8A8A")]
for lab, m, lo, hi, off, mk, col in series:
    a1.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="none", ecolor=col, elinewidth=0.9, capsize=0)
    a1.plot(m, y + off, ls="none", ms=4.5, label=lab, **mk)
a1.set_yticks(y, names); a1.set_xlim(0, 0.8); a1.set_xlabel("Share of first replies using the channel")
a1.xaxis.grid(True, color="#E5E5E5", lw=0.6); a1.set_axisbelow(True)
a2.axvline(0, color="#6B6B6B", lw=0.8, zorder=0)
for T_, off, mk, col in ((Pn, 0.1, dict(marker="o", mfc="white", mec="#555555"), "#555555"), (Pr, -0.1, dict(marker="s", mfc="white", mec="#8A8A8A"), "#8A8A8A")):
    a2.errorbar(T_["diff"] * 100, y + off, xerr=[(T_["diff"] - T_.diff_lo) * 100, (T_.diff_hi - T_["diff"]) * 100], fmt="none", ecolor=col, elinewidth=0.9, capsize=0)
    a2.plot(T_["diff"] * 100, y + off, ls="none", ms=4.5, **mk)
a2.set_xlim(-10, 20); a2.set_xlabel("Persuasive minus loser\n(percentage points)")
a2.xaxis.grid(True, color="#E5E5E5", lw=0.6); a2.set_axisbelow(True); a2.tick_params(axis="y", length=0)
panel_letter(a1, "a"); panel_letter(a2, "b", dx=-0.05); fig.legend(loc="outside lower center", ncols=3); a1.set_ylim(-0.6, 4.6)
fig.savefig(os.path.join(FG, "fig2_prevalence.png")); plt.close(fig)

# Figure 3: odds ratios across samples
specs = [("All pairs, channels + controls", "All pairs (498)", "o", "#222222", "#222222"),
         ("Loser's first reply before award", "Loser before award (393)", "o", "white", "#222222"),
         ("Word-count ratio < 1.5", "Word counts within 1.5x (204)", "^", "#6B6B6B", "#6B6B6B"),
         ("One pair per winning account", "One pair per winner (392)", "D", "white", "#6B6B6B"),
         ("Versus random unmatched loser", "Versus random loser (477)", "s", "white", "#8A8A8A")]
fig, ax = plt.subplots(figsize=(6.2, 3.0), layout="constrained"); offs = np.linspace(0.28, -0.28, len(specs))
for (key, lab_, mk, fc, ec), off in zip(specs, offs):
    d_ = T2s[T2s.model == key].set_index("term").loc[keys]
    ax.errorbar(d_.OR, y + off, xerr=[d_.OR - d_.lo, d_.hi - d_.OR], fmt="none", ecolor=ec, elinewidth=0.8, capsize=0)
    ax.plot(d_.OR, y + off, ls="none", marker=mk, mfc=fc, mec=ec, ms=4.2, label=lab_)
ax.axvline(1, color="#6B6B6B", lw=0.8, zorder=0)
ax.set_xscale("log"); ax.set_xlim(0.15, 5); ax.xaxis.set_major_locator(mt.FixedLocator([0.2, 0.5, 1, 2, 5])); ax.xaxis.set_major_formatter(mt.FixedFormatter(["0.2", "0.5", "1", "2", "5"]))
ax.xaxis.set_minor_formatter(mt.NullFormatter()); ax.set_yticks(y, names); ax.set_ylim(-0.6, 4.6); ax.set_xlabel("Odds ratio for receiving the delta (log scale)")
ax.xaxis.grid(True, color="#E5E5E5", lw=0.6); ax.set_axisbelow(True); fig.legend(loc="outside lower center", ncols=3)
fig.savefig(os.path.join(FG, "fig3_odds_ratios.png")); plt.close(fig)

# Figure 4: reported channels
COL = {"Score": "#222222", "Weight": "#6B6B6B", "Criterion": "#A6A6A6", "Uncertainty": "white", "Frame": "#D9D9D9"}
HAT = {"Score": None, "Weight": None, "Criterion": None, "Uncertainty": "///", "Frame": "..."}
TDi = TD.set_index("item")
rows_ = [("reported s", "Score"), ("reported w", "Weight"), ("reported c", "Criterion"), ("reported u", "Uncertainty"), ("reported f", "Frame"),
         ("score only", "Score only"), ("criterion, strict novelty", "Criterion, explicit novelty")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.9), gridspec_kw=dict(width_ratios=[1, 1.2]), layout="constrained")
yy = np.array([7, 6, 5, 4, 3, 1.5, 0.5])
for (k, lab), yv in zip(rows_, yy):
    r = TDi.loc[k]; mk = "o" if yv > 2 else "D"
    a1.errorbar(r.share * 100, yv, xerr=[[(r.share - r.lo) * 100], [(r.hi - r.share) * 100]], fmt=mk, ms=4.8, color="#222222", mfc="#222222" if yv > 2 else "white", elinewidth=0.9, capsize=0)
a1.set_yticks(yy, [l for _, l in rows_]); a1.set_ylim(0, 7.6); a1.set_xlim(0, 60); a1.axhline(2.25, color="#BBBBBB", lw=0.6)
a1.set_xlabel("Share of classifiable deltas (%)"); a1.xaxis.grid(True, color="#E5E5E5", lw=0.6); a1.set_axisbelow(True)
topics = ["empirical", "mixed", "normative"]; yb = np.array([2, 1, 0]); TVi = TV.set_index("view").loc[topics]
left = np.zeros(3)
for ch, nm_ in zip(CH, names):
    v = TVi["pri_" + ch].values * 100
    a2.barh(yb, v, left=left, color=COL[nm_], hatch=HAT[nm_], edgecolor="#222222" if nm_ == "Uncertainty" else "white", lw=0.6, height=0.62, label=nm_)
    for i, (l, w_) in enumerate(zip(left, v)):
        if w_ >= 9:
            a2.text(l + w_ / 2, yb[i], f"{w_:.0f}", ha="center", va="center", fontsize=7, color="white" if nm_ in ("Score", "Weight") else "black",
                    bbox=dict(boxstyle="square,pad=0.1", fc=COL[nm_], ec="none") if HAT[nm_] else None)
    left += v
a2.set_yticks(yb, [f"{t.capitalize()}\n(n = {int(TVi.at[t,'n'])})" for t in topics]); a2.set_xlim(0, 100)
a2.set_xlabel("Primary reported channel (%)"); a2.tick_params(axis="y", length=0); a2.spines["left"].set_visible(False)
panel_letter(a1, "a", dx=-0.55); panel_letter(a2, "b", dx=-0.24)
h, l = a2.get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=5)
fig.savefig(os.path.join(FG, "fig4_reported.png")); plt.close(fig)

# Figure 5: targeted versus reported primary channel
ct = ctab.loc[CH, CH]; ct.index = names; ct.columns = names; rowpct = ct.div(ct.sum(axis=1), axis=0) * 100
cmap = mpl.colormaps["cividis"]; labs = ["Persuasive reply", "Matched loser,\nsame delta", "Random loser,\nsame delta"]; sel_ = TT.iloc[[0, 1, 3]]; yk = np.array([2, 1, 0])
fig, (ax, axk) = plt.subplots(1, 2, figsize=(6.05, 3.1), gridspec_kw=dict(width_ratios=[1.45, 1]), layout="constrained")
im = ax.imshow(rowpct.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
for i in range(5):
    for j in range(5):
        v = rowpct.values[i, j]; rgba = cmap(v / 100); lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
        ax.text(j, i, f"{v:.0f}%\n({ct.values[i,j]})", ha="center", va="center", fontsize=7, color="black" if lum > 0.45 else "white")
ax.set_xticks(range(5), names, rotation=30, ha="right"); ax.set_yticks(range(5), [f"{n} ({ct.loc[n].sum()})" for n in names])
ax.set_xlabel("Primary channel reported"); ax.set_ylabel("Primary channel targeted"); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02); cb.set_label("Row percentage"); cb.set_ticks([0, 25, 50, 75, 100])
axk.errorbar(sel_.kappa, yk, xerr=[sel_.kappa - sel_.k_lo, sel_.k_hi - sel_.kappa], fmt="o", ms=5, color="#222222", mfc="#222222", elinewidth=0.9, capsize=0)
axk.axvline(0, color="#6B6B6B", lw=0.8, zorder=0); axk.set_yticks(yk, labs); axk.set_ylim(-0.6, 2.6); axk.set_xlim(-0.1, 0.4)
axk.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4], ["−0.1", "0", "0.1", "0.2", "0.3", "0.4"])
axk.set_xlabel("Cohen's kappa,\ntargeted vs reported"); axk.xaxis.grid(True, color="#E5E5E5", lw=0.6); axk.set_axisbelow(True)
panel_letter(ax, "a", dx=-0.5, dy=1.04); panel_letter(axk, "b", dx=-0.5, dy=1.04)
fig.savefig(os.path.join(FG, "fig5_concordance.png")); plt.close(fig)
print("Figures written to", FG)
