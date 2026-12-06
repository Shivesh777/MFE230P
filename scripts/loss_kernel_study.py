"""Loss-function, label-definition and SVM-kernel experiments on the development folds.

All variants are fit on the inner-train block, use the validation block for the
single tuned knob / early stopping / Platt calibration, and are scored on test.
(Train-only fits: no refit, so numbers are comparable within this study only.)
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import roc_auc_score
from btcml.data import load_dataset, walk_forward, FX
from btcml.models import TorchNet, _logloss
from btcml.run import Prep, metrics

part = sys.argv[1]
f = load_dataset("binance")
folds = walk_forward(f, "2019-01-01", "2022-12-01")
CAT = ["hour", "dow"]
rows, preds = [], []


def platt(sv, yv, st):
    cal = LogisticRegression(C=1e6).fit(sv[:, None], yv)
    return cal.predict_proba(st[:, None])[:, 1]


def record(study, variant, fo, yt, pt, extra=None):
    m = metrics(yt, pt)
    rows.append(dict(study=study, variant=variant, fold=fo.k, **m, **(extra or {})))
    preds.append(pd.DataFrame(dict(study=study, variant=variant, fold=fo.k, row=fo.test_idx, y=yt, p=pt)))


for fo in folds:
    tr, va, te = fo.train_idx, fo.val_idx, fo.test_idx
    ytr, yv, yt = (f.y.values[i].astype(int) for i in (tr, va, te))
    rs = np.std(f.fwd_ret.values[tr])
    rtr, rv = f.fwd_ret.values[tr] / rs, f.fwd_ret.values[va] / rs
    Ps = Prep("scaled", FX, CAT).fit(f.iloc[tr])
    Xtr, Xv, Xt = Ps.transform(f.iloc[tr]), Ps.transform(f.iloc[va]), Ps.transform(f.iloc[te])
    if part == "linear":
        # 1) linear model, five surrogate losses (alpha tuned on validation)
        for loss in ["log_loss", "modified_huber", "hinge", "squared_hinge", "perceptron"]:
            best = None
            for a in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
                m = SGDClassifier(loss=loss, alpha=a, max_iter=50, tol=None, random_state=0, average=True).fit(Xtr, ytr)
                sv = m.decision_function(Xv)
                ll = _logloss(yv, platt(sv, yv, sv))
                if best is None or ll < best[0]:
                    best = (ll, a, m)
            record("Linear: surrogate loss", loss, fo, yt, platt(best[2].decision_function(Xv), yv, best[2].decision_function(Xt)),
                   dict(alpha=best[1]))
        # 2) class weights and the paper's |r|>1% fitting filter, ridge logit
        for name, kw, keep in [("unweighted", {}, None), ("class-balanced", dict(class_weight="balanced"), None),
                               ("fit only |r|>1%", {}, 0.01)]:
            msk = np.ones(len(tr), bool) if keep is None else np.abs(f.fwd_ret.values[tr]) > keep
            best = None
            for C in [1e-4, 1e-3, 1e-2, 1e-1, 1]:
                m = LogisticRegression(C=C, max_iter=2000, **kw).fit(Xtr[msk], ytr[msk])
                ll = _logloss(yv, m.predict_proba(Xv)[:, 1])
                if best is None or ll < best[0]:
                    best = (ll, C, m)
            record("Ridge logit: weighting / label filter", name, fo, yt, best[2].predict_proba(Xt)[:, 1])
        # 3) classification vs regression of the return (ridge), then sign
        from sklearn.linear_model import Ridge
        best = None
        for a in [1, 10, 100, 1e3, 1e4, 1e5]:
            m = Ridge(alpha=a).fit(Xtr, rtr)
            sv = m.predict(Xv)
            ll = _logloss(yv, platt(sv, yv, sv))
            if best is None or ll < best[0]:
                best = (ll, a, m)
        record("Classify direction vs regress return", "ridge regression on return", fo, yt,
               platt(best[2].predict(Xv), yv, best[2].predict(Xt)))
    elif part == "mlp":
        for loss in ["bce", "focal", "hinge", "mse_ret"]:
            m = TorchNet(layers=1, width=32, dropout=0.2, wd=1e-3, lr=1e-3, epochs=60, patience=8, loss=loss)
            m.fit(Xtr, ytr, rtr, Xv, yv, rv)
            sv, st = m.decision_function(Xv), m.decision_function(Xt)
            pt = m.predict_proba(Xt)[:, 1] if loss == "bce" else platt(sv, yv, st)
            record("MLP 1x32: training loss", loss, fo, yt, pt, dict(epochs=m.best_epoch))
    elif part == "xgb":
        import xgboost as xgb
        Pt = Prep("tree", FX, CAT).fit(f.iloc[tr])
        Ttr, Tv, Tt = Pt.transform(f.iloc[tr]), Pt.transform(f.iloc[va]), Pt.transform(f.iloc[te])
        base = dict(n_estimators=3000, learning_rate=0.02, max_depth=3, subsample=0.8, colsample_bytree=0.7,
                    min_child_weight=20, tree_method="hist", n_jobs=1, early_stopping_rounds=100)
        for name, obj, target in [("binary:logistic (log loss)", "binary:logistic", "y"),
                                  ("reg:squarederror on return", "reg:squarederror", "r"),
                                  ("reg:pseudohuber on return", "reg:pseudohubererror", "r"),
                                  ("binary:hinge", "binary:hinge", "y")]:
            if target == "y":
                m = xgb.XGBClassifier(objective=obj, **base).fit(Ttr, ytr, eval_set=[(Tv, yv)], verbose=False) if obj != "binary:hinge" else \
                    xgb.XGBRegressor(objective=obj, **base).fit(Ttr, ytr, eval_set=[(Tv, yv)], verbose=False)
            else:
                m = xgb.XGBRegressor(objective=obj, **base).fit(Ttr, rtr, eval_set=[(Tv, rv)], verbose=False)
            if obj == "binary:logistic":
                pt = m.predict_proba(Tt)[:, 1]
            else:
                pt = platt(m.predict(Tv, output_margin=True) if obj == "binary:hinge" else m.predict(Tv), yv,
                           m.predict(Tt, output_margin=True) if obj == "binary:hinge" else m.predict(Tt))
            record("XGBoost: objective", name, fo, yt, pt, dict(rounds=int(m.best_iteration) + 1))
    elif part == "kernels":
        sub = np.arange(len(tr))
        for kern, grid in [("linear", [dict(C=c) for c in [1e-4, 1e-3, 1e-2, 1e-1]]),
                           ("poly (degree 2)", [dict(C=c, degree=2, gamma=g) for c in [0.01, 0.1, 1] for g in [0.003, 0.01, 0.03]]),
                           ("poly (degree 3)", [dict(C=c, degree=3, gamma=g) for c in [0.01, 0.1, 1] for g in [0.003, 0.01, 0.03]]),
                           ("rbf", [dict(C=c, gamma=g) for c in [0.1, 1, 10] for g in [0.003, 0.01, 0.03, 0.1]]),
                           ("sigmoid", [dict(C=c, gamma=g) for c in [0.01, 0.1, 1] for g in [0.001, 0.003, 0.01]])]:
            best = None
            for p in grid:
                m = LinearSVC(C=p["C"], max_iter=20000).fit(Xtr, ytr) if kern == "linear" else \
                    SVC(kernel=kern.split()[0], cache_size=1000, max_iter=200000, **p).fit(Xtr, ytr)
                sv = m.decision_function(Xv)
                ll = _logloss(yv, platt(sv, yv, sv))
                if best is None or ll < best[0]:
                    best = (ll, p, m)
            m = best[2]
            record("SVM kernel", kern, fo, yt, platt(m.decision_function(Xv), yv, m.decision_function(Xt)),
                   dict(params=json.dumps(best[1]), n_sv=int(getattr(m, "n_support_", np.array([0])).sum())))
    print(part, fo.k, flush=True)
os.makedirs("results/losses", exist_ok=True)
pd.DataFrame(rows).to_csv(f"results/losses/{part}.csv", index=False)
pd.concat(preds).to_parquet(f"results/losses/{part}_pred.parquet")
