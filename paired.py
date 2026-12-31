"""Re-estimate paired contrasts using the frozen labels. Input is the data directory."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest, norm, chi2, chi2_contingency, fisher_exact

CH = list("swcuf")
CTRL = ["lw", "ll", "lq", "lt"]
PR = ["p_"+c for c in CH[1:]]


def fit(matrix):
    """Paired conditional likelihood using one oriented difference per post."""
    x = np.asarray(matrix, float)
    assert np.linalg.matrix_rank(x) == x.shape[1]
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        p = expit(x @ beta)
        info = x.T @ ((p * (1-p))[:, None] * x)
        step = np.linalg.solve(info, x.T @ (1-p))
        beta += step
        if np.max(abs(step)) < 1e-10:
            break
    else:
        raise ValueError("Fit failed to converge")
    se = np.sqrt(np.linalg.inv(info).diagonal())
    table = {}
    for key, b, s in zip(matrix.columns, beta, se):
        table[key] = [*np.exp([b, b-1.959963985*s, b+1.959963985*s]), 2*norm.sf(abs(b/s))]
    return dict(n=len(x), ll=-np.logaddexp(0, -x@beta).sum(), terms=table)


def holm(p):
    order = np.argsort(p)
    return np.minimum(1, np.maximum.accumulate(np.array(p)[order] *
                      np.arange(len(p), 0, -1)))[np.argsort(order)].tolist()


def get_codes(data, letter, suffix=""):
    key = {"A":"a4", "B":"b3", "C":"c2"}[letter]
    codes = pd.read_csv(data / f"coding/cmv-{key}{suffix}.csv", keep_default_na=False)
    mapping = pd.read_csv(data / f"item_maps/itemmap_{letter}.csv")
    out = codes.merge(mapping, left_on="id", right_on="item", validate="1:1")
    assert len(out) == len(codes)
    if letter != "C":
        assert out[CH].isin(["yes", "no"]).all().all()
        for c in CH:
            out[c] = out[c].eq("yes").astype(int)
            out["p_"+c] = out.p.eq(c).astype(int)
    return out


def paired_agreement(target, win, other, rng):
    t, w, z = (np.array(x) for x in (target, win, other))
    n = len(t)
    # Joint resampling, including identical draws for both comparisons.
    def measure(k):
        a, b, c = t[k], w[k], z[k]
        def single(s):
            observed = (a == s).mean(axis=1)
            expected = sum((a == h).mean(axis=1)*(s == h).mean(axis=1) for h in CH)
            return observed, (observed-expected)/(1-expected)
        x, u = single(b)
        y, v = single(c)
        return np.column_stack([x, y, x-y, u, v, u-v])
    est = measure(np.arange(n)[None, :])[0]
    draws = np.vstack([measure(rng.integers(n, size=(100, n))) for _ in range(50)])
    return dict(n=n, estimate=est.tolist(), ci=np.quantile(draws,[.025,.975],axis=0).T.tolist())


def estimate(data):
    rng = np.random.default_rng(60226)
    ids = pd.read_csv(data/"pairs.csv").set_index("pair", verify_integrity=True).sort_index()
    assert ids.root.nunique() == len(ids) == 498
    feat = pd.read_csv(data/"first_reply_features.csv")
    a = get_codes(data,"A").merge(feat, on=["pair","side","utt"],validate="1:1")
    assert len(a) == 1473
    for c, raw in zip(CTRL, ("wc","links","quotes","mins")):
        a[c] = np.log(a[raw].clip(lower=1)) if raw == "wc" else np.log1p(a[raw].clip(lower=0))
    win, neg, arb = (a[a.side == s].set_index("pair",verify_integrity=True).sort_index()
                     for s in ("pos","neg","rand"))
    b = get_codes(data,"B").set_index("pair",verify_integrity=True).sort_index()
    t = get_codes(data,"C").set_index("pair",verify_integrity=True).sort_index().t
    for df in [win,neg,b,t]:
        assert df.index.equals(ids.index)
    assert len(arb)==477 and neg.pre_award.sum()==393
    columns = CH+CTRL+PR
    diff = win[columns]-neg[columns]
    models = {}
    def add(name, d, cols, base=None):
        f = fit(d[cols])
        if base:
            lr = 2*(f['ll'] - fit(d[base])['ll'])
            f['LR'] = [lr,chi2.sf(lr, len(cols)-len(base))]
        models[name] = f
    add("channels",diff,CH)
    add("controls",diff,CTRL)
    add("adjusted",diff,CH+CTRL,CTRL)
    add("primary",diff,PR+CTRL,CTRL)
    add("drop_none",diff.loc[neg.p!="none"],PR+CTRL,CTRL)
    for removed in ["ll","lt"]:
        keep = [c for c in CTRL if c != removed]
        add("without_"+removed,diff,CH+keep,keep)
    add("pre",diff.loc[neg.pre_award],CH+CTRL,CTRL)
    add("random",win.loc[arb.index,columns]-arb[columns],CH+CTRL,CTRL)
    for col in ["winner_account","op_account","loser_account"]:
        add(col,diff.loc[~ids[col].duplicated()],CH+CTRL,CTRL)
    for cutoff in [1.25,1.5,2.,2.5]:
        keep = CTRL[1:] if cutoff<2 else CTRL
        # An open interval should exclude exact ties even after floating-point transforms.
        top = np.maximum(win.wc, neg.wc).astype("int64")
        bottom = np.minimum(win.wc, neg.wc).astype("int64")
        numerator, denominator = cutoff.as_integer_ratio()
        strict = top * denominator < bottom * numerator
        legacy = np.exp(diff.lw.abs()) < cutoff
        add(str(cutoff), diff.loc[strict], CH+keep, keep)
        add("frozen_"+str(cutoff), diff.loc[legacy], CH+keep, keep)
    diff["score_length"] = diff.s*diff.lw.abs()
    add("interaction",diff,CH+CTRL+["score_length"],CH+CTRL)
    cols = CH+CTRL
    for v in ["normative","mixed"]:
        for c in CH:
            diff[c+v] = diff[c]*t.eq(v)
        cols = cols + [c+v for c in CH]
        add("add_"+v,diff,cols,CH+CTRL)
    prevalence = {}
    for other,name in [(neg,"matched"),(arb,"random")]:
        table = {}
        for c in CH:
            z = win.loc[other.index,c]-other[c]
            count = int(z.ne(0).sum())
            plus = int((z==1).sum())
            table[c] = [plus,count-plus,z.mean(),binomtest(plus,count).pvalue]
        prevalence[name] = [table,holm([v[-1] for v in table.values()])]
    e = b[b.p.isin(CH)].copy()
    e["only"] = e.s.eq(1) & e[CH].sum(axis=1).eq(1)
    e["strict"] = e.c.eq(1) & e.nov.eq("yes") & e.prior.ne("yes")
    z = (e.s-e.c).to_numpy()
    gap = z[rng.integers(len(e),size=(5000,len(e)))].mean(axis=1)
    def counts(d):
        return {c:int(d[c].sum()) for c in CH+["only","strict"]} | {"n":len(d)}
    demand = {"all":counts(e), "unknown":len(b)-len(e),
              "gap":[z.mean(),*np.quantile(gap,[.025,.975])],
              "types":{v:counts(e[t.loc[e.index]==v]) for v in t.unique()},
              "primary_view":list(map(float,chi2_contingency(pd.crosstab(t.loc[e.index],e.p))[:2])),
              "missing_view":list(map(float,chi2_contingency(pd.crosstab(t,b.p.isin(CH)))[:2]))}
    normed = t.loc[e.index].eq("normative")
    demand["norm_other_holm"] = holm([fisher_exact(pd.crosstab(normed,e[c]))[1] for c in CH+["only"]])
    excluded = set(pd.read_csv(data/"path_exclusions.csv").pair)
    paired = {}
    for name,other in [("matched",neg),("random",arb),("pre",neg.loc[neg.pre_award])]:
        keep = e.index.intersection(other.index).difference(excluded, sort=False)
        paired[name] = paired_agreement(e.loc[keep,"p"],win.loc[keep,"p"],other.loc[keep,"p"],rng)
    return dict(models=models, discordant=prevalence, demand=demand, paired=paired)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    print(json.dumps(estimate(ap.parse_args().data),indent=2,allow_nan=False))
