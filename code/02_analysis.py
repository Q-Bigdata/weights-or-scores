"""Regenerate the empirical tables from the frozen codes and recorded linkage checks.

Usage:  python code/02_analysis.py --out out
Inputs: data/ (identifiers, first-reply features, machine codes, item maps, batch positions).
Outputs: <out>/tables_rev2/*.csv and <out>/latex_tables/*.tex.
Optional: if <out>/texts/posts.csv exists (written by 00_rebuild_texts.py from the public
corpus), the illustrative-codes table (Table EC.5) is
also produced. It needs the post titles in the separate corpus.

The primary models preserve the original seeds. Linked analyses use the path restriction.
bootstrap resampling of prevalences and shares uses numpy's default_rng(5000) in the order
below; agreement statistics use a separate default_rng(5001).
"""
import argparse, json, os, re, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out")
args = ap.parse_args()
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("WEIGHTS_DATA", os.path.join(PKG, "data"))
OUT = os.path.abspath(args.out)
TB = os.path.join(OUT, "tables_rev2"); LT = os.path.join(OUT, "latex_tables")
os.makedirs(TB, exist_ok=True); os.makedirs(LT, exist_ok=True)
CH = ["s", "w", "c", "u", "f"]
names = ["Score", "Weight", "Criterion", "Uncertainty", "Frame"]
NM = dict(zip(CH, names))

# ---------------------------------------------------------------- data
A = pd.read_csv(os.path.join(DATA, "pairs.csv"))
A["pos_user"] = A["winner_account"]            # hashed account identifier
mA = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_A.csv"))
mB = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_B.csv"))
mC = pd.read_csv(os.path.join(DATA, "item_maps", "itemmap_C.csv"))
cod = lambda f: pd.read_csv(os.path.join(DATA, "coding", f)).rename(columns={"id": "item"})
a4 = cod("cmv-a4.csv").merge(mA, on="item", how="left")
b3 = cod("cmv-b3.csv").merge(mB, on="item", how="left")
c2 = cod("cmv-c2.csv").merge(mC, on="item", how="left")
b3r = cod("cmv-b3-rel.csv"); c2r = cod("cmv-c2-rel.csv")
oldA = pd.read_csv(os.path.join(DATA, "coding_first_version", "replies_opus.csv"))
oldB = pd.read_csv(os.path.join(DATA, "coding_first_version", "deltas_opus.csv"))
RF = pd.read_csv(os.path.join(DATA, "first_reply_features.csv"))
S = a4.merge(RF, on=["pair", "side", "utt"], how="left")
assert S.wc.notna().all()
for ch in CH:
    S[ch] = (S[ch] == "yes").astype(int)

# ---------------------------------------------------------------- supply side: conditional logit
S["lw"] = np.log(S.wc.clip(lower=1)); S["ll"] = np.log1p(S.links); S["lq"] = np.log1p(S.quotes)
S["lt"] = np.log1p(S.mins.clip(lower=0))
for ch in CH:
    S["p_" + ch] = (S.p == ch).astype(int)

def wide(sideB="neg"):
    a = S[S.side == "pos"].set_index("pair"); b = S[S.side == sideB].set_index("pair")
    idx = a.index.intersection(b.index)
    return a.loc[idx], b.loc[idx]

def clogit(pairs, cols, sideB="neg"):
    a, b = wide(sideB); a = a.loc[pairs]; b = b.loc[pairs]
    X = pd.concat([a[cols], b[cols]]); y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    g = np.r_[np.arange(len(a)), np.arange(len(b))]
    return ConditionalLogit(y, X.astype(float), groups=g).fit(disp=0, method="bfgs", maxiter=500)

def ortab(m):
    ci = np.exp(m.conf_int())
    return pd.DataFrame({"OR": np.exp(m.params), "lo": ci[0], "hi": ci[1], "p": m.pvalues})

lr = lambda big, small, df: (2 * (big.llf - small.llf), stats.chi2.sf(2 * (big.llf - small.llf), df))
a, b = wide("neg"); allp = a.index
CTRL = ["lw", "ll", "lq", "lt"]; PRI = ["p_w", "p_c", "p_u", "p_f"]
res = {}
for nm, cols in (("1 channels", CH), ("2 controls", CTRL), ("3 ch+ctrl", CH + CTRL), ("4 primary+ctrl", PRI + CTRL)):
    res[nm] = clogit(allp, cols)
pd.concat({k: ortab(m) for k, m in res.items()}).to_csv(os.path.join(TB, "T2_supply_clogit.csv"))

# ---------------------------------------------------------------- supply side: prevalences and McNemar
B = 5000; rngb = np.random.default_rng(5000)

def prev_table(sideB):
    a, b = wide(sideB); n = len(a); out = []
    idx = rngb.integers(0, n, (B, n))
    for ch in CH + ["n_ch"]:
        xa = (a[CH].sum(1) if ch == "n_ch" else a[ch]).values.astype(float)
        xb = (b[CH].sum(1) if ch == "n_ch" else b[ch]).values.astype(float)
        d = xa - xb; bd = d[idx].mean(1); ba = xa[idx].mean(1); bb = xb[idx].mean(1)
        row = dict(channel=ch, n=n, pos=xa.mean(), neg=xb.mean(), pos_lo=np.percentile(ba, 2.5), pos_hi=np.percentile(ba, 97.5),
                   neg_lo=np.percentile(bb, 2.5), neg_hi=np.percentile(bb, 97.5), diff=d.mean(), diff_lo=np.percentile(bd, 2.5),
                   diff_hi=np.percentile(bd, 97.5))
        if ch != "n_ch":
            n10 = int(((xa == 1) & (xb == 0)).sum()); n01 = int(((xa == 0) & (xb == 1)).sum()); nd = n10 + n01
            p = stats.binomtest(n10, nd, 0.5).pvalue if nd > 0 else 1.0
            crit = [k for k in range(nd + 1) if stats.binomtest(k, nd, 0.5).pvalue <= 0.05]
            kup = min(k for k in crit if k > nd / 2)
            def power(q): return stats.binom.sf(kup - 1, nd, q) + stats.binom.cdf(nd - kup, nd, q)
            qs = np.linspace(0.5, 0.99, 4901); q80 = next(q for q in qs if power(q) >= 0.8)
            row.update(n10=n10, n01=n01, mcnemar_p=p, OR_disc=(n10 / n01 if n01 else np.inf), MDOR80=q80 / (1 - q80))
        out.append(row)
    T = pd.DataFrame(out); m = T.channel != "n_ch"
    T.loc[m, "holm_p"] = multipletests(T.loc[m, "mcnemar_p"], method="holm")[1]
    return T

T1n = prev_table("neg"); T1r = prev_table("rand")
T1n.to_csv(os.path.join(TB, "T1_supply_prevalence_pos_vs_matched.csv"), index=False)
T1r.to_csv(os.path.join(TB, "T1r_supply_prevalence_pos_vs_random.csv"), index=False)

# ---------------------------------------------------------------- supply side: robustness
a, b = wide("neg")
rows = []

def addrow(label, pairs, cols, sideB="neg", keep=CH):
    m = clogit(pairs, cols, sideB); t = ortab(m)
    others = [c for c in cols if c not in CH]
    small = clogit(pairs, others, sideB) if any(c in CH for c in cols) and len(others) > 0 else None
    lrs = lr(m, small, len([c for c in cols if c in CH])) if small is not None else (np.nan, np.nan)
    for k in keep:
        if k in t.index:
            rows.append(dict(model=label, n=len(pairs), term=k, OR=t.at[k, "OR"], lo=t.at[k, "lo"], hi=t.at[k, "hi"],
                             p=t.at[k, "p"], LR=lrs[0], LR_p=lrs[1]))
    return m

addrow("All pairs, channels + controls", allp, CH + CTRL)
addrow("All pairs, no links control", allp, CH + ["lw", "lq", "lt"])
addrow("All pairs, no arrival-time control", allp, CH + ["lw", "ll", "lq"])
pre = b.index[b.pre_award.values]; addrow("Loser's first reply before award", pre, CH + CTRL)
ar, rr = wide("rand"); addrow("Versus random unmatched loser", ar.index, CH + CTRL, "rand")
for k in (1.25, 1.5, 2.0, 2.5):
    num, den = k.as_integer_ratio()
    keep = np.maximum(a.wc, b.wc) * den < np.minimum(a.wc, b.wc) * num
    pp = allp[keep.values]
    addrow(f"Word-count ratio < {k}", pp, CH + ["ll", "lq", "lt"] + (["lw"] if k >= 2 else []))
win_user = A.set_index("pair").pos_user
ap_sorted = pd.Index(sorted(allp))
fu = pd.Series(win_user.loc[ap_sorted].values, index=ap_sorted); onep = pd.Index(fu[~fu.duplicated()].index)
addrow("One pair per winning account", onep, CH + CTRL)
# Sensitivity only. Keep the original all-replies benchmark above.
auto = set(pd.read_csv(os.path.join(DATA, "automoderator_exclusions.csv")).pair)
assert len(auto) == 5 and auto.issubset(ar.index)
cleaned = ar.index[~ar.index.isin(auto)]
chi, pv = lr(clogit(cleaned, CH+CTRL, "rand"), clogit(cleaned, CTRL, "rand"), 5)
pd.DataFrame([dict(n=len(cleaned), LR=chi, df=5, p=pv)]).to_csv(os.path.join(TB, "EC_excluding_automoderator.csv"), index=False)
T2s = pd.DataFrame(rows); T2s.to_csv(os.path.join(TB, "T2b_supply_robustness.csv"), index=False)
# continuous interaction: score x |delta log words|
a2, b2 = a.copy(), b.copy(); dl = np.abs(a.lw - b.lw).values
a2["s_x_dl"] = a2["s"] * dl; b2["s_x_dl"] = b2["s"] * dl
X = pd.concat([a2[CH + CTRL + ["s_x_dl"]], b2[CH + CTRL + ["s_x_dl"]]]); y = np.r_[np.ones(len(a2)), np.zeros(len(b2))]
g = np.r_[np.arange(len(a2)), np.arange(len(b2))]
mI = ConditionalLogit(y, X.astype(float), groups=g).fit(disp=0, method="bfgs", maxiter=500)
ortab(mI).loc[["s", "s_x_dl"]].to_csv(os.path.join(TB, "T2d_score_length_interaction.csv"))
# column (4) without the four pairs whose matched reply makes no substantive argument
cols4 = ["p_w", "p_c", "p_u", "p_f", "lw", "ll", "lq", "lt"]; ctr = ["lw", "ll", "lq", "lt"]
a_, b_ = wide("neg"); keepn = b_.index[b_["p"] != "none"]
def summ(pairs):
    m = clogit(pairs, cols4); m0 = clogit(pairs, ctr); lrv = 2 * (m.llf - m0.llf); ci = np.exp(m.conf_int())
    out = {k: (round(float(np.exp(m.params[k])), 2), round(float(ci.loc[k, 0]), 2), round(float(ci.loc[k, 1]), 2)) for k in ["p_w", "p_c", "p_u", "p_f"]}
    return len(pairs), out, round(lrv, 2), round(stats.chi2.sf(lrv, 4), 3)
rows_ = []
for lab, (n, o, lrv, p) in (("all", summ(a_.index)), ("excluding_none", summ(keepn))):
    for k, v in o.items():
        rows_.append(dict(sample=lab, n_pairs=n, term=k, OR=v[0], lo=v[1], hi=v[2], joint_LR=lrv, joint_p=p))
pd.DataFrame(rows_).to_csv(os.path.join(TB, "T2c_col4_excluding_none.csv"), index=False)

# ---------------------------------------------------------------- demand side
D = b3.merge(c2[["pair", "t"]], on="pair").copy()
for ch in CH:
    D[ch] = (D[ch] == "yes").astype(int)
D["cls"] = D.p.isin(CH); D["n_ch"] = D[CH].sum(1); D["s_only"] = (D.s == 1) & (D.n_ch == 1)
E = D[D.cls].copy(); nE = len(E)
bootE = rngb.integers(0, nE, (B, nE))
def share(x):
    x = np.asarray(x, float); bs = x[bootE].mean(1); return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
rows = []
for ch in CH:
    m, lo, hi = share(E[ch]); rows.append(dict(item="reported " + ch, share=m, lo=lo, hi=hi, count=int(E[ch].sum())))
for ch in CH:
    m, lo, hi = share(E.p == ch); rows.append(dict(item="primary " + ch, share=m, lo=lo, hi=hi, count=int((E.p == ch).sum())))
m, lo, hi = share(E.s_only); rows.append(dict(item="score only", share=m, lo=lo, hi=hi, count=int(E.s_only.sum())))
m, lo, hi = share(E.n_ch >= 2); rows.append(dict(item="two or more channels", share=m, lo=lo, hi=hi, count=int((E.n_ch >= 2).sum())))
strictC = (E.c == 1) & (E.nov == "yes") & (E.prior != "yes")
m, lo, hi = share(strictC); rows.append(dict(item="criterion, strict novelty", share=m, lo=lo, hi=hi, count=int(strictC.sum())))
TD = pd.DataFrame(rows); TD.to_csv(os.path.join(TB, "T3_demand_shares.csv"), index=False)
nU = int((~D.cls).sum()); so = int(E.s_only.sum()); noF = E[E.f == 0]
x_ = E[E.d != "unclear"]
full_tab = [[int(((x_.d == "full") & x_.s_only).sum()), int(((x_.d != "full") & x_.s_only).sum())],
            [int(((x_.d == "full") & ~x_.s_only).sum()), int(((x_.d != "full") & ~x_.s_only).sum())]]
OR_full, p_full = stats.fisher_exact(full_tab)
pd.DataFrame([dict(score_only_full=full_tab[0][0], score_only_n=sum(full_tab[0]), other_full=full_tab[1][0], other_n=sum(full_tab[1]),
                   fisher_OR=OR_full, fisher_p=p_full, bound_lo=so / 498, bound_hi=(so + nU) / 498,
                   score_only_without_frame=noF.s_only.mean(), n_without_frame=len(noF))]).to_csv(os.path.join(TB, "T3f_degree_and_bounds.csv"), index=False)
rows = []
for vt in ("all", "empirical", "mixed", "normative"):
    sub = E if vt == "all" else E[E.t == vt]; r = dict(view=vt, n=len(sub))
    for ch in CH: r["rep_" + ch] = sub[ch].mean()
    for ch in CH: r["pri_" + ch] = (sub.p == ch).mean()
    r["score_only"] = sub.s_only.mean(); r["strictC"] = ((sub.c == 1) & (sub.nov == "yes") & (sub.prior != "yes")).mean()
    rows.append(r)
TV = pd.DataFrame(rows)
ct = pd.crosstab(E.t, E.p); chi = stats.chi2_contingency(ct)
fis = []
for ch in CH + ["s_only"]:
    x = E[ch].astype(bool) if ch != "s_only" else E.s_only; nm = E.t == "normative"
    tab = [[int((x & nm).sum()), int((~x & nm).sum())], [int((x & ~nm).sum()), int((~x & ~nm).sum())]]
    fis.append(dict(ch=ch, norm=x[nm].mean(), other=x[~nm].mean(), p=stats.fisher_exact(tab)[1]))
F_ = pd.DataFrame(fis); F_["holm"] = multipletests(F_.p, method="holm")[1]
fe = []
for ch in CH + ["s_only"]:
    x = E[ch].astype(bool) if ch != "s_only" else E.s_only; s1 = E.t == "empirical"; s2 = E.t == "normative"
    tab = [[int((x & s1).sum()), int((~x & s1).sum())], [int((x & s2).sum()), int((~x & s2).sum())]]
    fe.append(dict(ch=ch, emp=x[s1].mean(), norm=x[s2].mean(), p=stats.fisher_exact(tab)[1]))
FE = pd.DataFrame(fe); FE["holm"] = multipletests(FE.p, method="holm")[1]
TV.to_csv(os.path.join(TB, "T3b_demand_by_view.csv"), index=False)
F_.to_csv(os.path.join(TB, "T3c_normative_vs_other_tests.csv"), index=False)
FE.to_csv(os.path.join(TB, "T3d_empirical_vs_normative_tests.csv"), index=False)
pd.DataFrame([dict(chi2=chi[0], dof=chi[2], p=chi[1])]).to_csv(os.path.join(TB, "T3g_primary_by_view_chi2.csv"), index=False)
# unclassifiable by view type; co-occurrence of channels
Dd = D.copy(); Dd["uncl"] = Dd.p.isin(["unresolved", "none"])
tab = pd.crosstab(Dd.t, Dd.uncl); chi2u, pvu, dofu, _ = stats.chi2_contingency(tab.values)
out = pd.DataFrame({"view": tab.index, "n": tab.sum(1).values, "unclassifiable": tab[True].values,
                    "share": (tab[True] / tab.sum(1)).round(4).values}); out["chi2"] = round(chi2u, 2); out["p"] = round(pvu, 3)
out.to_csv(os.path.join(TB, "T3e_unclassifiable_by_view.csv"), index=False)
cls = Dd[Dd.p.isin(CH)].copy()
pd.DataFrame([[int(((cls[x] == 1) & (cls[y] == 1)).sum()) for y in CH] for x in CH], index=CH, columns=CH).to_csv(os.path.join(TB, "EC_cooccurrence_reported.csv"))
pd.DataFrame([[int(((a_[x] == 1) & (a_[y] == 1)).sum()) for y in CH] for x in CH], index=CH, columns=CH).to_csv(os.path.join(TB, "EC_cooccurrence_targeted_persuasive.csv"))
cls[CH].apply(lambda r: "+".join([c for c in CH if r[c] == 1]) or "none", axis=1).value_counts(sort=False).sort_values(ascending=False, kind="stable").rename("count").to_csv(os.path.join(TB, "EC_reported_combinations.csv"))

# ---------------------------------------------------------------- transmission (agreement statistics use rnga)
rnga = np.random.default_rng(5001)
# Require the selected explanation to lie on the winning path for linked analyses.
link_exclusions = set(pd.read_csv(os.path.join(DATA, "path_exclusions.csv")).pair)
assert len(link_exclusions) == 5 and link_exclusions.issubset(allp)
Ep = E.loc[~E.pair.isin(link_exclusions)].set_index("pair")
assert len(Ep) == 421
# Use the original seed for agreement. Preserve the stream position for all
# unrelated repeat-coding intervals by advancing over the original four draws.
rnglinks = np.random.default_rng(5001)
for original_source in (a, b, ar, rr):
    old_n = len(pd.Index(E.pair).intersection(original_source.index))
    rnga.integers(0, old_n, (5000, old_n))
a, b = wide("neg"); ar, rr = wide("rand")
def kappa_draws(x, y, indices):
    """Evaluate the same bootstrap draws using category counts."""
    labels = sorted(set(x) | set(y))
    table = {key: n for n, key in enumerate(labels)}
    a, b = (np.array([table[v] for v in q]) for q in (x, y))
    out = []
    for rows in np.array_split(indices, 25):
        u, v = a[rows], b[rows]
        obs = (u == v).mean(axis=1)
        chance = sum((u == i).mean(axis=1) * (v == i).mean(axis=1)
                     for i in range(len(labels)))
        out.extend(np.divide(obs - chance, 1 - chance, where=chance != 1,
                             out=np.full(len(rows), np.nan)))
    return np.asarray(out)


def concord(rep, src, label):
    idx = rep.index.intersection(src.index); r = rep.loc[idx, "p"]; s_ = src.loc[idx, "p"]
    agree = (r == s_).mean(); k = cohen_kappa_score(s_, r)
    cats = sorted(set(r) | set(s_)); pr = r.value_counts(normalize=True).reindex(cats, fill_value=0)
    ps = s_.value_counts(normalize=True).reindex(cats, fill_value=0); pe = (pr * ps).sum()
    n = len(idx); bi = rnglinks.integers(0, n, (5000, n)); rv = r.values; sv = s_.values
    ks = kappa_draws(sv, rv, bi); ag = [(sv[i] == rv[i]).mean() for i in bi]
    return dict(source=label, n=n, agree=agree, agree_lo=np.percentile(ag, 2.5), agree_hi=np.percentile(ag, 97.5), chance=pe,
                kappa=k, k_lo=np.percentile(ks, 2.5), k_hi=np.percentile(ks, 97.5))
TT = pd.DataFrame([concord(Ep, a, "persuasive first reply"), concord(Ep, b, "matched loser first reply (same delta)"),
                   concord(Ep, ar, "persuasive (pairs with random loser)"), concord(Ep, rr, "random loser first reply (same delta)")])
idx = Ep.index.intersection(a.index); ctab = pd.crosstab(a.loc[idx, "p"], Ep.loc[idx, "p"])
ctab.to_csv(os.path.join(TB, "T4_concordance_counts.csv"))
mr = []
for ch in CH:
    for nm_, src in (("persuasive", a), ("matched loser", b)):
        x = src.loc[idx, ch].values; y_ = Ep.loc[idx, ch].values
        tab = np.array([[((x == 1) & (y_ == 1)).sum(), ((x == 1) & (y_ == 0)).sum()], [((x == 0) & (y_ == 1)).sum(), ((x == 0) & (y_ == 0)).sum()]])
        orr, pp = stats.fisher_exact(tab)
        lo, hi = np.exp(np.log(orr) + np.array([-1.96, 1.96]) * np.sqrt((1 / (tab + 0.5)).sum())) if np.isfinite(orr) and orr > 0 else (np.nan, np.nan)
        mr.append(dict(channel=ch, source=nm_, OR=orr, lo=lo, hi=hi, p=pp, both=int(tab[0, 0])))
MR = pd.DataFrame(mr)
TT.to_csv(os.path.join(TB, "T4b_transmission.csv"), index=False); MR.to_csv(os.path.join(TB, "T4c_transmission_by_channel.csv"), index=False)
sc = (a.loc[idx, "p"] == "s") & (Ep.loc[idx, "p"] == "c"); ru = Ep.loc[idx, "u"] == 1
pd.DataFrame([dict(s_to_c=int(sc.sum()), s_to_c_with_c_flag=int((sc & (a.loc[idx, "c"] == 1)).sum()), reported_u=int(ru.sum()),
                   reported_u_reply_u_flag=int((ru & (a.loc[idx, "u"] == 1)).sum()), reported_u_reply_primary_s=int((ru & (a.loc[idx, "p"] == "s")).sum()))]).to_csv(os.path.join(TB, "T4d_transmission_counts.csv"), index=False)

# ---------------------------------------------------------------- moderation by view type
vt = c2.set_index("pair").t
def clogit_X(pairs, cols, extra=None, sideB="neg"):
    a, b = wide(sideB); a = a.loc[pairs].copy(); b = b.loc[pairs].copy()
    if extra:
        for d_ in (a, b): extra(d_)
    X = pd.concat([a[cols], b[cols]]); y = np.r_[np.ones(len(a)), np.zeros(len(b))]; g = np.r_[np.arange(len(a)), np.arange(len(b))]
    return ConditionalLogit(y, X.astype(float), groups=g).fit(disp=0, method="bfgs", maxiter=1000)
def add_int(d_):
    nm_ = (vt.loc[d_.index] == "normative").astype(int).values
    for ch in CH: d_[ch + "_x_norm"] = d_[ch] * nm_
cols = CH + [ch + "_x_norm" for ch in CH] + CTRL
mM = clogit_X(allp, cols, add_int); base = res["3 ch+ctrl"]; LRm = lr(mM, base, 5)
pr = mM.params; cv = mM.cov_params(); lin = {}
for ch in CH:
    est = pr[ch] + pr[ch + "_x_norm"]; se = np.sqrt(cv.at[ch, ch] + cv.at[ch + "_x_norm", ch + "_x_norm"] + 2 * cv.at[ch, ch + "_x_norm"])
    lin[ch] = (np.exp(est), np.exp(est - 1.96 * se), np.exp(est + 1.96 * se))
def add_int3(d_):
    t_ = vt.loc[d_.index].values
    for ch in CH:
        d_[ch + "_x_mixed"] = d_[ch] * (t_ == "mixed"); d_[ch + "_x_norm"] = d_[ch] * (t_ == "normative")
cols3 = CH + [ch + "_x_mixed" for ch in CH] + [ch + "_x_norm" for ch in CH] + CTRL
m3 = clogit_X(allp, cols3, add_int3); LR3 = lr(m3, base, 10)
ortab(mM).to_csv(os.path.join(TB, "T5_moderation.csv"))
pd.DataFrame(lin, index=["OR", "lo", "hi"]).T.to_csv(os.path.join(TB, "T5b_normative_channel_OR.csv"))
pd.DataFrame([dict(test="normative interactions", LR=LRm[0], p=LRm[1]), dict(test="mixed and normative interactions", LR=LR3[0], p=LR3[1])]).to_csv(os.path.join(TB, "T5c_moderation_tests.csv"), index=False)

# ---------------------------------------------------------------- repeatability (second coder) and first-version comparison
def ac1(x, y):
    cats = sorted(set(x) | set(y)); q = len(cats); x = np.asarray(x); y = np.asarray(y)
    pa = (x == y).mean(); pi = np.array([((x == c).mean() + (y == c).mean()) / 2 for c in cats]); pe = (pi * (1 - pi)).sum() / (q - 1)
    return (pa - pe) / (1 - pe)
def pabak(x, y):
    q = len(sorted(set(x) | set(y))); pa = (np.asarray(x) == np.asarray(y)).mean(); return (q * pa - 1) / (q - 1)
def agree_row(x, y, label, binary=False):
    x = np.asarray(x); y = np.asarray(y); n = len(x); bi = rnga.integers(0, n, (5000, n))
    ks = kappa_draws(x, y, bi)
    r = dict(field=label, n=n, pct=(x == y).mean(), kappa=cohen_kappa_score(x, y), k_lo=np.nanpercentile(ks, 2.5),
             k_hi=np.nanpercentile(ks, 97.5), AC1=ac1(x, y), PABAK=pabak(x, y))
    if binary:
        a_1 = ((x == 1) & (y == 1)).sum(); b_1 = ((x == 1) & (y == 0)).sum(); c_1 = ((x == 0) & (y == 1)).sum(); d_1 = ((x == 0) & (y == 0)).sum()
        r.update(pos_agree=2 * a_1 / (2 * a_1 + b_1 + c_1) if (2 * a_1 + b_1 + c_1) else np.nan, neg_agree=2 * d_1 / (2 * d_1 + b_1 + c_1),
                 prev_x=x.mean(), prev_y=y.mean())
    return r
br = b3r.copy()
for ch in CH: br[ch] = (br[ch] == "yes").astype(int)
bo = b3.set_index("item").loc[br.item].reset_index()
for ch in CH: bo[ch] = (bo[ch] == "yes").astype(int)
rows = []
for ch in CH: rows.append(agree_row(bo[ch], br[ch], "B' " + ch, True))
rows.append(agree_row(bo.p, br.p, "B' primary (7 categories)"))
for fld in ("d", "nov"): rows.append(agree_row(bo[fld], br[fld], "B' " + fld))
so_o = ((bo.s == 1) & (bo[CH].sum(1) == 1) & bo.p.isin(CH)).astype(int); so_r = ((br.s == 1) & (br[CH].sum(1) == 1) & br.p.isin(CH)).astype(int)
rows.append(agree_row(so_o, so_r, "B' score-only", True))
cl_o = bo.p.isin(CH).astype(int); cl_r = br.p.isin(CH).astype(int); rows.append(agree_row(cl_o, cl_r, "B' classifiable", True))
co = c2.set_index("item").loc[c2r.item].reset_index(); rows.append(agree_row(co.t, c2r.t, "C view type"))
REL = pd.DataFrame(rows); REL.to_csv(os.path.join(TB, "T6_repeatability_opus_sonnet.csv"), index=False)
pd.crosstab(bo.p, br.p).to_csv(os.path.join(TB, "T6b_confusion_primary_Bprime.csv")); pd.crosstab(co.t, c2r.t).to_csv(os.path.join(TB, "T6c_confusion_viewtype.csv"))
oB = oldB[oldB.pair.isin(D.pair)].set_index("pair"); nB = D.set_index("pair").loc[oB.index]
rows = []
for ch in CH:
    rows.append(agree_row((oB[ch] == "yes").astype(int).values, nB[ch].values, "old B vs B' " + ch, True))
pB = oB.p.where(oB.p.isin(CH), "none"); rows.append(agree_row(pB.values, nB.p.values, "old B vs B' primary"))
rows.append(agree_row(oB.t.values, nB.t.values, "old t (Task B) vs C view type"))
OC = pd.DataFrame(rows)
oA = oldA[oldA.pair.isin(A.pair)].copy(); Ai = A.set_index("pair"); rows = []
for side in ("pos", "neg"):
    o = oA[oA.side == side].set_index("pair"); turns = Ai.loc[o.index, "n_%s_turns" % side]; o = o[turns.values == 1]
    n_ = S[(S.side == side)].set_index("pair").loc[o.index]
    for ch in CH:
        rows.append(agree_row((o[ch] == "yes").astype(int).values, n_[ch].values, f"old A vs A' {side} single-comment {ch}", True))
OA = pd.DataFrame(rows); pd.concat([OC, OA]).to_csv(os.path.join(TB, "EC_old_vs_new_coding.csv"), index=False)
ql = []
for job, df_ in (("A'", a4), ("B'", b3), ("C", c2), ("B' second coder", b3r), ("C second coder", c2r), ("first version Task A", oldA)):
    n_words = df_.quote.fillna("").str.split().str.len()
    ql.append(dict(task=job, n=len(df_), share_4_to_10_words=((n_words >= 4) & (n_words <= 10)).mean(), missing=int(df_.quote.isna().sum())))
pd.DataFrame(ql).to_csv(os.path.join(TB, "EC_quote_lengths.csv"), index=False)

# ---------------------------------------------------------------- position within batch
BP = pd.read_csv(os.path.join(DATA, "batch_positions.csv"))
out = []
for job, df_, fields in (("cmv-a4", S, CH), ("cmv-b3", D, CH),
                         ("cmv-c2", c2.assign(norm=(c2.t == "normative").astype(int), emp=(c2.t == "empirical").astype(int)), ["norm", "emp"])):
    pos = BP[BP.job == job].set_index("item"); dd = df_.copy()
    dd["rel"] = [pos.at[i, "position"] / max(pos.at[i, "batch_size"] - 1, 1) for i in dd.item]
    for f_ in fields:
        m = sm.Logit(dd[f_].astype(float), sm.add_constant(dd[["rel"]].astype(float))).fit(disp=0)
        out.append(dict(job=job, field=f_, n=len(dd), OR_first_to_last=np.exp(m.params["rel"]), p=m.pvalues["rel"]))
POS = pd.DataFrame(out); POS["holm"] = multipletests(POS.p, method="holm")[1]; POS.to_csv(os.path.join(TB, "EC_position_in_part.csv"), index=False)

# ---------------------------------------------------------------- descriptives
a, b = wide("neg"); ar, rr = wide("rand")
desc = [("First-reply words, median: persuasive", a.wc.median()), ("First-reply words, median: matched loser", b.wc.median()),
        ("First-reply words, median: random loser", rr.wc.median()),
        ("Persuasive longer than matched loser (share of pairs)", (a.wc.values > b.wc.values).mean()),
        ("Persuasive longer than random loser (share)", (ar.wc.values > rr.wc.values).mean()),
        ("Distinct links, mean: persuasive", a.links.mean()), ("Distinct links, mean: matched loser", b.links.mean()),
        ("Distinct links, mean: random loser", rr.links.mean()),
        ("Minutes from first comment, median: persuasive", a.mins.median()), ("Minutes from first comment, median: matched loser", b.mins.median()),
        ("Minutes from first comment, median: random loser", rr.mins.median()),
        ("Persuasive posted before matched loser (share)", (a.mins.values < b.mins.values).mean()),
        ("Matched loser posted before the award (share)", b.pre_award.mean()),
        ("Delta comment words, median", A.delta_words.median()), ("Delta comments classifiable (share)", D.cls.mean()),
        ("View type normative (share)", (c2.t == "normative").mean()), ("View type empirical (share)", (c2.t == "empirical").mean()),
        ("View type mixed (share)", (c2.t == "mixed").mean()),
        ("Pairs with a random loser", len(rr)), ("Eligible random losers per pair, median", A.n_eligible.median())]
pd.DataFrame(desc, columns=["statistic", "value"]).to_csv(os.path.join(TB, "T0_descriptives.csv"), index=False)
q4 = lambda x: [round(pd.Series(x).astype(float).median()), round(pd.Series(x).astype(float).quantile(.25)), round(pd.Series(x).astype(float).quantile(.75)), round(pd.Series(x).astype(float).quantile(.9))]
lens = [("post (cleaned)",) + tuple(q4(A.wc_pre)), ("persuasive first reply",) + tuple(q4(a.wc)), ("matched losing first reply",) + tuple(q4(b.wc)),
        ("random unmatched losing reply",) + tuple(q4(rr.wc)), ("delta comment",) + tuple(q4(A.delta_words)),
        ("winning path comments",) + tuple(q4(A.n_pos_turns)), ("matched path comments",) + tuple(q4(A.n_neg_turns))]
pd.DataFrame(lens, columns=["text", "median", "q25", "q75", "p90"]).to_csv(os.path.join(TB, "EC_length_distributions.csv"), index=False)

# ---------------------------------------------------------------- LaTeX tables
def f2(x): return f"{x:.2f}"
def orci(o, l, h): return f"{o:.2f} [{l:.2f}, {h:.2f}]"
def pc(x, d=1): return f"{100*x:.{d}f}"
def fp(p): return "$<0.001$" if p < 0.001 else f"{p:.3f}"
R_ = REL.set_index("field")
L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", r" & Percent agreement & Cohen's $\kappa$ [95\% CI] & AC1 & PABAK & Positive agreement \\", r"\midrule",
     r"\multicolumn{6}{@{}l}{\emph{Task B$'$: channels reported in delta comments} ($n=100$)}\\"]
for ch in CH:
    r = R_.loc["B' " + ch]; L.append(fr"\quad {NM[ch]} & {pc(r.pct,0)} & {f2(r.kappa)} [{f2(r.k_lo)}, {f2(r.k_hi)}] & {f2(r.AC1)} & {f2(r.PABAK)} & {f2(r.pos_agree)} \\")
for k, lab in (("B' primary (7 categories)", "Primary channel (seven categories)"), ("B' score-only", "Score channel only"), ("B' classifiable", "Reason classifiable"),
               ("B' d", "Degree of change"), ("B' nov", "Explicit novelty")):
    r = R_.loc[k]; pa = f2(r.pos_agree) if pd.notna(r.get("pos_agree", np.nan)) else "--"
    L.append(fr"\quad {lab} & {pc(r.pct,0)} & {f2(r.kappa)} [{f2(r.k_lo)}, {f2(r.k_hi)}] & {f2(r.AC1)} & {f2(r.PABAK)} & {pa} \\")
r = R_.loc["C view type"]
L += [r"\multicolumn{6}{@{}l}{\emph{Task C: type of view} ($n=100$)}\\", fr"\quad View type (three categories) & {pc(r.pct,0)} & {f2(r.kappa)} [{f2(r.k_lo)}, {f2(r.k_hi)}] & {f2(r.AC1)} & {f2(r.PABAK)} & -- \\", r"\bottomrule", r"\end{tabular}"]
open(f"{LT}/tab_reliability.tex", "w").write("\n".join(L) + "\n")
cols_ = [("1 channels", "(1) Channels"), ("2 controls", "(2) Controls"), ("3 ch+ctrl", "(3) Channels + controls"), ("4 primary+ctrl", "(4) Primary + controls")]
terms = [("s", "Score"), ("w", "Weight"), ("c", "Criterion"), ("u", "Uncertainty"), ("f", "Frame"), ("lw", "log(words)"), ("ll", r"log(1 + distinct links)"),
         ("lq", r"log(1 + quoted lines)"), ("lt", r"log(1 + minutes after first comment)")]
pmap = {"p_w": "w", "p_c": "c", "p_u": "u", "p_f": "f"}
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", " & " + " & ".join(c[1] for c in cols_) + r" \\", r"\midrule"]
for t, lab in terms:
    cells = []
    for k, _ in cols_:
        o = ortab(res[k]); o.index = [pmap.get(i, i) for i in o.index]
        if k == "4 primary+ctrl" and t == "s": cells.append("(reference)")
        elif t in o.index: cells.append(orci(o.at[t, "OR"], o.at[t, "lo"], o.at[t, "hi"]))
        else: cells.append("")
    L.append(lab + " & " + " & ".join(cells) + r" \\")
L.append(r"\midrule")
L.append("Log likelihood & " + " & ".join(f"${res[k].llf:.2f}$" for k, _ in cols_) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{LT}/tab_clogit.tex", "w").write("\n".join(L) + "\n")
l1 = 2 * (res["1 channels"].llf + len(allp) * np.log(2)); l3 = lr(res["3 ch+ctrl"], res["2 controls"], 5); l4 = lr(res["4 primary+ctrl"], res["2 controls"], 4)
pd.DataFrame([dict(test="col1 vs null", LR=l1, df=5, p=stats.chi2.sf(l1, 5)), dict(test="col3 vs col2", LR=l3[0], df=5, p=l3[1]),
              dict(test="col4 vs col2", LR=l4[0], df=4, p=l4[1])]).to_csv(os.path.join(TB, "T2e_clogit_LR_tests.csv"), index=False)
TVi = TV.set_index("view")
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r" & All & Empirical & Mixed & Normative \\",
     " & " + " & ".join(fr"($n={int(TVi.at[v,'n'])}$)" for v in ("all", "empirical", "mixed", "normative")) + r" \\", r"\midrule",
     r"\multicolumn{5}{@{}l}{\emph{Channel reported (\%, several may be)}}\\"]
for ch in CH: L.append(fr"\quad {NM[ch]} & " + " & ".join(pc(TVi.at[v, 'rep_' + ch]) for v in ("all", "empirical", "mixed", "normative")) + r" \\")
L.append(r"\multicolumn{5}{@{}l}{\emph{Primary channel (\%)}}\\")
for ch in CH: L.append(fr"\quad {NM[ch]} & " + " & ".join(pc(TVi.at[v, 'pri_' + ch]) for v in ("all", "empirical", "mixed", "normative")) + r" \\")
L.append(r"\multicolumn{5}{@{}l}{\emph{Composite codes (\%)}}\\")
L.append(r"\quad Score channel only & " + " & ".join(pc(TVi.at[v, 'score_only']) for v in ("all", "empirical", "mixed", "normative")) + r" \\")
L.append(r"\quad Criterion with explicit novelty & " + " & ".join(pc(TVi.at[v, 'strictC']) for v in ("all", "empirical", "mixed", "normative")) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{LT}/tab_reported.tex", "w").write("\n".join(L) + "\n")
L = [r"\begin{tabular}{@{}lcccrrccc@{}}", r"\toprule", r"Channel & Persuasive (\%) & Loser (\%) & Difference, pp [95\% CI] & $n_{10}$ & $n_{01}$ & Exact $p$ & Holm $p$ & MDOR \\", r"\midrule"]
for lab, T_ in (("Persuasive versus matched loser (498 pairs)", T1n), ("Persuasive versus random unmatched loser (477 pairs)", T1r)):
    L.append(fr"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{lab}}}}}\\")
    for _, r in T_[T_.channel != "n_ch"].iterrows():
        L.append(fr"\quad {NM[r.channel]} & {pc(r.pos)} & {pc(r.neg)} & {100*r['diff']:+.1f} [{100*r.diff_lo:.1f}, {100*r.diff_hi:.1f}] & {int(r.n10)} & {int(r.n01)} & {fp(r.mcnemar_p)} & {fp(r.holm_p)} & {r.MDOR80:.2f} \\")
    r = T_[T_.channel == "n_ch"].iloc[0]; L.append(fr"\quad Channels per reply (mean) & {r.pos:.2f} & {r.neg:.2f} & {r['diff']:+.2f} [{r.diff_lo:.2f}, {r.diff_hi:.2f}] & & & & & \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_mcnemar.tex", "w").write("\n".join(L) + "\n")
order = ["All pairs, channels + controls", "All pairs, no links control", "All pairs, no arrival-time control", "Loser's first reply before award", "Versus random unmatched loser",
         "Word-count ratio < 1.25", "Word-count ratio < 1.5", "Word-count ratio < 2.0", "Word-count ratio < 2.5", "One pair per winning account"]
lab = {"All pairs, channels + controls": "All pairs (Table 3, col.\\ 3)", "All pairs, no links control": "All pairs, without links control",
       "All pairs, no arrival-time control": "All pairs, without arrival-time control", "Loser's first reply before award": "Matched loser posted before the award",
       "Versus random unmatched loser": "Versus random unmatched loser", "Word-count ratio < 1.25": r"Word-count ratio $<1.25$", "Word-count ratio < 1.5": r"Word-count ratio $<1.5$",
       "Word-count ratio < 2.0": r"Word-count ratio $<2$", "Word-count ratio < 2.5": r"Word-count ratio $<2.5$", "One pair per winning account": "One pair per winning account"}
L = [r"\begin{tabular}{@{}lrcccccc@{}}", r"\toprule", r"Sample & Pairs & Score & Weight & Criterion & Uncertainty & Frame & LR $p$ \\", r"\midrule"]
for m in order:
    d_ = T2s[T2s.model == m].set_index("term")
    L.append(f"{lab[m]} & {int(d_.n.iloc[0])} & " + " & ".join(orci(d_.at[c, 'OR'], d_.at[c, 'lo'], d_.at[c, 'hi']) for c in CH) + f" & {d_.LR_p.iloc[0]:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_robust.tex", "w").write("\n".join(L) + "\n")
pt = pd.DataFrame({sd: S[S.side == sd].p.value_counts(normalize=True) for sd in ("pos", "neg", "rand")}).fillna(0).reindex(CH + ["none"]).fillna(0)
L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule", r" & Score & Weight & Criterion & Uncertainty & Frame & None \\", r"\midrule"]
for sd, lb, n in (("pos", "Persuasive first replies", 498), ("neg", "Matched losing first replies", 498), ("rand", "Random unmatched losing first replies", 477)):
    L.append(f"{lb} ($n={n}$) & " + " & ".join(pc(pt.at[c, sd]) for c in CH + ["none"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_primary_targeted.tex", "w").write("\n".join(L) + "\n")
nN = int((D.p == "none").sum()); nUR = int((D.p == "unresolved").sum())
L = [r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Quantity & Value \\", r"\midrule"]
for a_1, b_1 in (("Delta comments", 498), ("No reason given (none)", nN), ("Reason not classifiable without the reply (unresolved)", nUR), ("Classifiable", nE)):
    L.append(f"{a_1} & {b_1} \\\\")
L.append(r"\midrule")
L.append(fr"Score only, share of classifiable (\%) & {pc(E.s_only.mean())} \\")
L.append(fr"Score only, bounds over all 498 deltas (\%) & {pc(so/498)}--{pc((so+nU)/498)} \\")
L.append(fr"Score only, among classifiable without frame (\%) & {pc(noF.s_only.mean())} ({int(noF.s_only.sum())}/{len(noF)}) \\")
L.append(fr"Two or more channels reported (\%) & {pc((E.n_ch>=2).mean())} \\")
for dg in ("full", "partial", "unclear"):
    sub = E[E.d == dg]; L.append(fr"Score only among `{dg}' changes (\%) & {pc(sub.s_only.mean())} ({int(sub.s_only.sum())}/{len(sub)}) \\")
L.append(r"\midrule")
uk = E.loc[E.u == 1, "uk"].value_counts(); wk = E.loc[E.w == 1, "wk"].value_counts(); ck = E.loc[E.c == 1, "ck"].value_counts()
prr = E.loc[E.c == 1, "prior"].value_counts(); nv = E.loc[E.c == 1, "nov"].value_counts()
L.append(fr"Uncertainty reports: doubt / gap & {uk.get('doubt',0)} / {uk.get('gap',0)} \\")
L.append(fr"Weight reports: re-rank / drop & {wk.get('rerank',0)} / {wk.get('drop',0)} \\")
L.append(fr"Criterion reports: consequence / objective / unclear & {ck.get('consequence',0)} / {ck.get('objective',0)} / {ck.get('unclear',0)} \\")
L.append(fr"Criterion reports: mentioned in the post / not mentioned & {prr.get('yes',0)} / {prr.get('no',0)} \\")
L.append(fr"Criterion reports: explicit novelty / no explicit novelty & {nv.get('yes',0)} / {nv.get('no',0)} \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_demand_detail.tex", "w").write("\n".join(L) + "\n")
NM2 = dict(NM); NM2["s_only"] = "Score only"
L = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule", r" & \multicolumn{4}{c}{Normative vs.\ other views} & \multicolumn{4}{c}{Empirical vs.\ normative views} \\",
     r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"Reported & Normative & Other & Fisher $p$ & Holm $p$ & Empirical & Normative & Fisher $p$ & Holm $p$ \\", r"\midrule"]
Fi = F_.set_index("ch"); Fe = FE.set_index("ch")
for ch in CH + ["s_only"]:
    L.append(f"{NM2[ch]} & {pc(Fi.at[ch,'norm'])} & {pc(Fi.at[ch,'other'])} & {fp(Fi.at[ch,'p'])} & {fp(Fi.at[ch,'holm'])} & {pc(Fe.at[ch,'emp'])} & {pc(Fe.at[ch,'norm'])} & {fp(Fe.at[ch,'p'])} & {fp(Fe.at[ch,'holm'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_tests_view.tex", "w").write("\n".join(L) + "\n")
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r" & \multicolumn{2}{c}{Persuasive first reply} & \multicolumn{2}{c}{Matched losing first reply} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Channel & Odds ratio [95\% CI] & Fisher $p$ & Odds ratio [95\% CI] & Fisher $p$ \\", r"\midrule"]
for ch in CH:
    x1 = MR[(MR.channel == ch) & (MR.source == "persuasive")].iloc[0]; x2 = MR[(MR.channel == ch) & (MR.source == "matched loser")].iloc[0]
    L.append(f"{NM[ch]} & {orci(x1.OR,x1.lo,x1.hi)} & {fp(x1.p)} & {orci(x2.OR,x2.lo,x2.hi)} & {fp(x2.p)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_transmission.tex", "w").write("\n".join(L) + "\n")
mo = ortab(mM)
L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Channel & Empirical or mixed view & Interaction with normative view & Normative view (combined) \\", r"\midrule"]
for ch in CH:
    L.append(f"{NM[ch]} & {orci(mo.at[ch,'OR'],mo.at[ch,'lo'],mo.at[ch,'hi'])} & {orci(mo.at[ch+'_x_norm','OR'],mo.at[ch+'_x_norm','lo'],mo.at[ch+'_x_norm','hi'])} & {orci(*lin[ch])} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_moderation.tex", "w").write("\n".join(L) + "\n")
OCi = pd.concat([OC, OA]).set_index("field")
L = [r"\begin{tabular}{@{}lrccc@{}}", r"\toprule", r"Comparison & $n$ & Percent agreement & Cohen's $\kappa$ & Prevalence: original / revised (\%) \\", r"\midrule",
     r"\multicolumn{5}{@{}l}{\emph{Original Task B (reply shown, truncated) vs.\ Task B$'$ (reply hidden, full text)}}\\"]
for ch in CH:
    r = OCi.loc["old B vs B' " + ch]; L.append(fr"\quad {NM[ch]} & {int(r.n)} & {pc(r.pct)} & {f2(r.kappa)} & {pc(r.prev_x)} / {pc(r.prev_y)} \\")
r = OCi.loc["old B vs B' primary"]; L.append(fr"\quad Primary channel & {int(r.n)} & {pc(r.pct)} & {f2(r.kappa)} & \\")
r = OCi.loc["old t (Task B) vs C view type"]; L.append(fr"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Original view type (coded in Task B) vs.\ Task C (post only)}}}}\\")
L.append(fr"\quad View type & {int(r.n)} & {pc(r.pct)} & {f2(r.kappa)} & \\")
for side, lb in (("pos", "persuasive"), ("neg", "matched losing")):
    L.append(fr"\multicolumn{{5}}{{@{{}}l}}{{\emph{{Original Task A vs.\ Task A$'$, single-comment {lb} paths}}}}\\")
    for ch in CH:
        r = OCi.loc[f"old A vs A' {side} single-comment {ch}"]; L.append(fr"\quad {NM[ch]} & {int(r.n)} & {pc(r.pct)} & {f2(r.kappa)} & {pc(r.prev_x)} / {pc(r.prev_y)} \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_oldnew.tex", "w").write("\n".join(L) + "\n")
L = [r"\begin{tabular}{@{}llrcc@{}}", r"\toprule", r"Task & Code & Items & Odds ratio, last vs.\ first position & Holm $p$ \\", r"\midrule"]
jl = {"cmv-a4": "A$'$", "cmv-b3": "B$'$", "cmv-c2": "C"}; fl = dict(NM); fl.update(norm="Normative view", emp="Empirical view")
for _, r in POS.iterrows(): L.append(f"{jl[r.job]} & {fl[r.field]} & {int(r.n)} & {r.OR_first_to_last:.2f} & {r.holm:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_position.tex", "w").write("\n".join(L) + "\n")
L = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r" & Opus 5.5 & Sonnet 5.6 \\", r"\midrule", r"\multicolumn{3}{@{}l}{\emph{Task B$'$: share of 100 delta comments (\%)}}\\"]
for ch in CH: L.append(fr"\quad {NM[ch]} reported & {pc(bo[ch].mean())} & {pc(br[ch].mean())} \\")
for cat, lb in (("unresolved", "Primary: unresolved"), ("none", "Primary: none")): L.append(fr"\quad {lb} & {pc((bo.p==cat).mean())} & {pc((br.p==cat).mean())} \\")
L.append(fr"\quad Score only (share of classifiable) & {pc(so_o[cl_o.astype(bool)].mean())} & {pc(so_r[cl_r.astype(bool)].mean())} \\")
L.append(r"\multicolumn{3}{@{}l}{\emph{Task C: share of 100 posts (\%)}}\\")
for t in ("empirical", "mixed", "normative"): L.append(fr"\quad {t.capitalize()} & {pc((co.t==t).mean())} & {pc((c2r.t==t).mean())} \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_prev_coder.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- optional: needs texts rebuilt from the public corpus
TX = os.path.join(OUT, "texts", "posts.csv")
if os.path.exists(TX):
    titles = pd.read_csv(TX).set_index("pair").title
    agree = bo.set_index("item")[["p"]].join(br.set_index("item")[["p"]], rsuffix="_son"); agree = agree[agree.p == agree.p_son]
    agree = agree[~agree.index.isin(b3.loc[b3.pair.isin(link_exclusions), "item"])]
    Bq = b3.set_index("item"); Aq = S[S.side == "pos"].set_index("pair"); ex = []
    for ch in CH:
        cand = [i for i in agree.index if agree.at[i, "p"] == ch]
        cand = sorted(cand, key=lambda i: (Aq.at[Bq.at[i, "pair"], "p"] != ch, len(titles[Bq.at[i, "pair"]])))
        i = cand[0]; pr_ = Bq.at[i, "pair"]
        ex.append(dict(channel=NM[ch], title=titles[pr_], reply_p=NM.get(Aq.at[pr_, "p"], Aq.at[pr_, "p"]), reply_quote=Aq.at[pr_, "quote"], delta_quote=Bq.at[i, "quote"],
                       sub=dict(s="", w=f"wk={Bq.at[i,'wk']}", c=f"ck={Bq.at[i,'ck']}, nov={Bq.at[i,'nov']}", u=f"uk={Bq.at[i,'uk']}", f="")[ch], degree=Bq.at[i, "d"]))
    cand = [i for i in agree.index if agree.at[i, "p"] == "c" and Aq.at[Bq.at[i, "pair"], "p"] == "s"]
    i = sorted(cand, key=lambda i: len(titles[Bq.at[i, "pair"]]))[0]; pr_ = Bq.at[i, "pair"]
    ex.append(dict(channel="Criterion (reply targets score)", title=titles[pr_], reply_p="Score", reply_quote=Aq.at[pr_, "quote"], delta_quote=Bq.at[i, "quote"],
                   sub=f"ck={Bq.at[i,'ck']}, nov={Bq.at[i,'nov']}", degree=Bq.at[i, "d"]))
    EX = pd.DataFrame(ex); EX.to_csv(os.path.join(TB, "EC_examples.csv"), index=False)
    def esc(t):
        t = str(t).replace("**", "")
        for x1, x2 in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_")): t = t.replace(x1, x2)
        return re.sub(r'"([^"]*)"', r"``\1''", t)
    L = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.13\textwidth}>{\raggedright\arraybackslash}p{0.205\textwidth}>{\raggedright\arraybackslash}p{0.25\textwidth}>{\raggedright\arraybackslash}p{0.25\textwidth}>{\raggedright\arraybackslash}p{0.112\textwidth}@{}}",
         r"\toprule", r"Reported channel & Title of the original post & Persuasive first reply: primary channel and quotation & Delta comment: quotation & Subcodes, degree \\", r"\midrule"]
    for _, r in EX.iterrows():
        sub = esc(r["sub"]).replace("ck=", "").replace("wk=", "").replace("uk=", "").replace("nov=no", "no explicit novelty").replace("nov=yes", "explicit novelty")
        L.append(f"{esc(r.channel)} & {esc(r.title)} & {esc(r.reply_p)}: ``{esc(r.reply_quote)}'' & ``{esc(r.delta_quote)}'' & {sub}{'; ' if sub else ''}{r.degree} \\\\ \\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]; open(f"{LT}/ec_examples.tex", "w").write("\n".join(L) + "\n")
    print("Table EC.5 written from rebuilt texts.")
else:
    print("texts/posts.csv not found: Table EC.5 (illustrative codes) skipped; run code/00_rebuild_texts.py first.")
print("Tables written to", OUT)
