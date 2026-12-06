"""Complexity (bias-variance) curves: fit on the inner-train block, score train / validation / test.

One hyperparameter is swept per model with all others fixed. Folds: every other
development fold (8 folds), so this is a diagnostic, not a selection procedure.
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from btcml.data import load_dataset, walk_forward, FX
from btcml.models import SPECS, TorchNet, _logloss
from btcml.run import Prep

which = sys.argv[1]
f = load_dataset("binance")
folds = walk_forward(f, "2019-01-01", "2022-12-01")[::2]
CAT = ["hour", "dow"]
GRIDS = {
    "Decision tree": ("max_depth", [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30], dict(min_samples_leaf=1)),
    "Random forest": ("min_samples_leaf", [1, 3, 10, 30, 100, 300, 1000, 3000], dict(max_depth=None, max_features=0.33, n_estimators=200)),
    "kNN": ("k", [1, 5, 15, 50, 150, 500, 1500, 4000], dict(weights="uniform")),
    "Logit L2 (ridge)": ("C", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100], dict(penalty="l2")),
    "RBF SVM": ("gamma", [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0], dict(C=1.0)),
    "MLP 1x": ("width", [2, 4, 8, 16, 32, 64, 128, 256], dict(dropout=0.0, wd=1e-6, lr=1e-3, epochs=40, patience=1000)),
    "MLP 3x": ("width", [2, 4, 8, 16, 32, 64, 128, 256], dict(dropout=0.0, wd=1e-6, lr=1e-3, epochs=40, patience=1000)),
}
rows = []
if which in GRIDS:
    pname, grid, fixed = GRIDS[which]
    fam, kind, build, _, _ = SPECS[which]
    for fo in folds:
        P = Prep(kind, FX, CAT).fit(f.iloc[fo.train_idx])
        X = {s: P.transform(f.iloc[i]) for s, i in [("train", fo.train_idx), ("val", fo.val_idx), ("test", fo.test_idx)]}
        Y = {s: f.y.values[i].astype(int) for s, i in [("train", fo.train_idx), ("val", fo.val_idx), ("test", fo.test_idx)]}
        for v in grid:
            p = dict(fixed); p[pname] = v
            m = build(p)
            m.fit(X["train"], Y["train"]) if not isinstance(m, TorchNet) else m.fit(X["train"], Y["train"])
            if which == "RBF SVM":  # rank by the raw margin (Platt scaling can flip its sign)
                sc = {s: 1 / (1 + np.exp(-m.decision_function(X[s]))) for s in X}
            else:
                sc = {s: m.predict_proba(X[s])[:, 1] for s in X}
            for s in X:
                rows.append(dict(model=which, param=pname, value=v, fold=fo.k, split=s,
                                 auc=roc_auc_score(Y[s], sc[s]), logloss=_logloss(Y[s], sc[s])))
        print(which, fo.k, flush=True)
elif which == "XGBoost":  # boosting-round curves at two depths
    import xgboost as xgb
    for fo in folds:
        P = Prep("tree", FX, CAT).fit(f.iloc[fo.train_idx])
        X = {s: P.transform(f.iloc[i]) for s, i in [("train", fo.train_idx), ("val", fo.val_idx), ("test", fo.test_idx)]}
        Y = {s: f.y.values[i].astype(int) for s, i in [("train", fo.train_idx), ("val", fo.val_idx), ("test", fo.test_idx)]}
        for depth in [2, 6]:
            m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=depth, subsample=0.8,
                                  colsample_bytree=0.8, tree_method="hist", n_jobs=1, eval_metric=["logloss", "auc"])
            m.fit(X["train"], Y["train"], eval_set=[(X[s], Y[s]) for s in ["train", "val", "test"]], verbose=False)
            ev = m.evals_result()
            for j, s in enumerate(["train", "val", "test"]):
                ll, au = ev[f"validation_{j}"]["logloss"], ev[f"validation_{j}"]["auc"]
                for r in [1, 5, 10, 25, 50, 100, 150, 200, 300, 400, 500, 650, 800, 1000]:
                    rows.append(dict(model=f"XGBoost depth {depth}", param="rounds", value=r, fold=fo.k, split=s,
                                     auc=au[r - 1], logloss=ll[r - 1]))
        print(which, fo.k, flush=True)
os.makedirs("results/complexity", exist_ok=True)
pd.DataFrame(rows).to_csv(f"results/complexity/{which.replace(' ', '_')}.csv", index=False)
