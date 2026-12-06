"""Paired comparisons for the extension experiments (new information, retraining, horizon).

Prints and saves results/extension_summary.csv: pooled AUC, mean block AUC and the paired
week-block bootstrap difference against the matching baseline run on identical test hours.
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import roc_auc_score
from btcml.stats import boot


def fn(m):
    return m.replace(" ", "_").replace("(", "").replace(")", "")


def load(tags, m):
    ps = [f"results/{t}/{fn(m)}_pred.parquet" for t in tags]
    ps = [p for p in ps if os.path.exists(p)]
    if not ps:
        return None
    return pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True)


def blockauc(d):
    q = pd.to_datetime(d.timestamp_utc, utc=True).dt.tz_convert(None).dt.to_period("Q")
    a = d.groupby(q).apply(lambda g: roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan)
    return a.mean(), (a > 0.5).sum(), len(a)


EXPS = [  # (experiment, label, baseline tags, new tags, period filter)
    ("New information 2021-26", "+ funding, ETH", ["dev_FX", "oos_FX"], ["ext_FXDE"], "2021-01-01"),
    ("New information 2023-26", "+ funding, ETH, open interest", ["oos_FX"], ["oos_FXDEO"], "2023-01-01"),
    ("Training window 2023-26", "expanding (all history since 2017)", ["oos_FX"], ["oos_expand"], "2023-01-01"),
    ("Retraining frequency 2023-26", "monthly re-tune and refit", ["oos_FX"], ["oos_monthly"], "2023-01-01"),
]
MODELS = ["Logit L2 (ridge)", "Extra trees", "Random forest", "XGBoost", "CatBoost", "MLP 1x"]
rows = []
for exp, lab, bt, nt, start in EXPS:
    for m in MODELS:
        b, n = load(bt, m), load(nt, m)
        if b is None or n is None:
            continue
        b = b[pd.to_datetime(b.timestamp_utc, utc=True) >= pd.Timestamp(start, tz="UTC")]
        common = np.intersect1d(b.row, n.row)
        b, n = b[b.row.isin(common)], n[n.row.isin(common)]
        P = pd.concat([b.assign(model="base"), n.assign(model="new")])
        r = boot(P, ["base", "new"], ref="base", B=300).set_index("model")
        bb, nb = blockauc(b), blockauc(n)
        rows.append(dict(experiment=exp, variant=lab, model=m, n=len(common), base_auc=r.loc["base", "auc"],
                         new_auc=r.loc["new", "auc"], d_auc=r.loc["new", "d_auc"], d_lo=r.loc["new", "d_auc_lo"],
                         d_hi=r.loc["new", "d_auc_hi"], base_blk=bb[0], new_blk=nb[0], new_win=f"{nb[1]}/{nb[2]}",
                         base_win=f"{bb[1]}/{bb[2]}"))
# horizon sweep
for h in [1, 4, 24, 72, 168]:
    for m in ["Logit L2 (ridge)", "Extra trees"]:
        d = load(["dev_FX", "oos_FX"] if h == 24 else [f"dev_h{h}", f"oos_h{h}"], m)
        if d is None:
            continue
        for per, lo, hi in [("dev", "2019-01-01", "2022-12-01"), ("oos", "2023-01-01", "2027-01-01")]:
            g = d[(pd.to_datetime(d.timestamp_utc, utc=True) >= pd.Timestamp(lo, tz="UTC")) & (pd.to_datetime(d.timestamp_utc, utc=True) < pd.Timestamp(hi, tz="UTC"))]
            if g.empty:
                continue
            bl = blockauc(g)
            r = boot(g.assign(model="x"), ["x"], B=300).iloc[0]
            rows.append(dict(experiment="Horizon", variant=f"{h}h", model=m, period=per, n=len(g), new_auc=r.auc,
                             d_lo=r.auc_lo, d_hi=r.auc_hi, new_blk=bl[0], new_win=f"{bl[1]}/{bl[2]}"))
S = pd.DataFrame(rows)
S.to_csv("results/extension_summary.csv", index=False)
pd.set_option("display.width", 250)
print(S.round(3).to_string(index=False))
