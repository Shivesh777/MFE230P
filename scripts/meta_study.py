"""Does the change-point detector help a meta-labeling (trust) gate?

For fold k the gate is trained on the primary model's *out-of-sample* predictions
from all earlier folds (expanding), with meta-label = 1{primary sign correct}.
Gate = random forest (150 trees, 30% row subsample, min leaf 100). Gate inputs:
  base : p, |p-0.5|, vol_24h, px_vs_30d, vol_ratio_24_168
  +CP  : base + the five N1/NR change-point columns
  +noise: base + five i.i.d. N(0,1) columns (placebo for 'more columns')
Scored on fold k: gate AUC for correctness, accuracy among the top-c% most trusted.
"""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from btcml.data import load_dataset
from btcml.changepoint import add_cp_features, CP_COLS

tags = sys.argv[1].split(",")  # e.g. dev_FX,oos_FX
primaries = ["XGBoost", "Logit L2 (ridge)", "Random forest", "CatBoost", "MLP 1x"]
f = add_cp_features(load_dataset("binance"), "raw/detector_varied_10000.pt")
rng = np.random.default_rng(0)
noise = rng.standard_normal((len(f), 5))
BASE = ["vol_24h", "px_vs_30d", "vol_ratio_24_168"]
rows, cov_rows = [], []
for prim in primaries:
    fn = prim.replace(" ", "_").replace("(", "").replace(")", "")
    P = pd.concat([pd.read_parquet(f"results/{t}/{fn}_pred.parquet").assign(period=t) for t in tags])
    P = P.sort_values("timestamp_utc").reset_index(drop=True)
    P["blk"] = P.period + "_" + P.fold.astype(str)
    blocks = list(dict.fromkeys(P.blk))
    P["correct"] = ((P.p > 0.5) == (P.y == 1)).astype(int)
    G = pd.DataFrame({"p": P.p, "margin": (P.p - 0.5).abs()})
    for c in BASE + CP_COLS:
        G[c] = f[c].values[P.row.values]
    for j in range(5):
        G[f"noise{j}"] = noise[P.row.values, j]
    sets = {"base": ["p", "margin"] + BASE, "+CP": ["p", "margin"] + BASE + CP_COLS,
            "+noise": ["p", "margin"] + BASE + [f"noise{j}" for j in range(5)]}
    for b_i, b in enumerate(blocks):
        if b_i < 4:
            continue
        te = np.where(P.blk == b)[0]
        t0 = P.timestamp_utc.iloc[te[0]]
        trn = np.where((P.blk.isin(blocks[:b_i])) & (P.timestamp_utc + pd.Timedelta(hours=24) < t0))[0]
        yt = P.correct.values[te]
        for name, cols in sets.items():
            rf = RandomForestClassifier(150, min_samples_leaf=100, max_features=0.5, max_samples=0.3, n_jobs=1, random_state=0)
            rf.fit(G[cols].values[trn], P.correct.values[trn])
            q = rf.predict_proba(G[cols].values[te])[:, 1]
            rows.append(dict(primary=prim, block=b, period=P.period.iloc[te[0]], gate=name, n=len(te),
                             gate_auc=roc_auc_score(yt, q) if len(set(yt)) > 1 else np.nan, base_acc=yt.mean()))
            order = np.argsort(-q)
            for c in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                k = max(1, int(round(c * len(te))))
                cov_rows.append(dict(primary=prim, block=b, period=P.period.iloc[te[0]], gate=name, coverage=c,
                                     n_acc=k, acc=yt[order[:k]].mean()))
    print(prim, flush=True)
os.makedirs("results/meta", exist_ok=True)
pd.DataFrame(rows).to_csv("results/meta/gate_auc.csv", index=False)
pd.DataFrame(cov_rows).to_csv("results/meta/coverage.csv", index=False)
