"""Walk-forward runner: tune on inner validation, refit on train+val, score the test block."""
from __future__ import annotations

import json
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

from .models import HINGE_LIKE, SPECS, TREE_BOOST, TorchNet, _logloss


# ---------------------------------------------------------------- preprocessing
class Prep:
    def __init__(self, kind, num, cat):
        self.kind, self.num, self.cat = kind, num, cat

    def fit(self, X):
        Z = X[self.num].astype(float)
        self.med = Z.median()
        if self.kind == "scaled":
            self.lo, self.hi = Z.quantile(0.005), Z.quantile(0.995)
            Zc = Z.fillna(self.med).clip(self.lo, self.hi, axis=1)
            self.mu, self.sd = Zc.mean(), Zc.std().replace(0, 1)
        return self

    def transform(self, X):
        Z = X[self.num].astype(float).fillna(self.med)
        if self.kind == "scaled":
            Z = (Z.clip(self.lo, self.hi, axis=1) - self.mu) / self.sd
            parts = [Z.to_numpy()]
            for c in self.cat:
                n = 24 if c == "hour" else (7 if c == "dow" else int(X[c].max()) + 1)
                parts.append(np.eye(n)[X[c].astype(int).clip(0, n - 1).to_numpy()])
            return np.hstack(parts).astype(np.float32)
        out = Z.copy()
        for c in self.cat:
            out[c] = X[c].astype(int).astype(str) if self.kind == "cat" else X[c].astype(int)
        return out


def metrics(y, p):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    yhat = (p > 0.5).astype(int)
    return dict(auc=roc_auc_score(y, p), logloss=_logloss(y, p), acc=accuracy_score(y, yhat),
                ba=balanced_accuracy_score(y, yhat), brier=brier_score_loss(y, p), up_rate=yhat.mean())


# ---------------------------------------------------------------- fit helpers
def _fit(name, params, Xtr, ytr, Xv=None, yv=None, rtr=None, rv=None, cat_idx=None):
    spec = SPECS[name]
    m = spec[2](params)
    if name in TREE_BOOST and Xv is not None and params.get("es", 50):
        if name == "XGBoost":
            m.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
        elif name == "LightGBM":
            import lightgbm as lgb
            m.fit(Xtr, ytr, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(50, verbose=False)])
        else:
            m.fit(Xtr, ytr, eval_set=(Xv, yv), cat_features=cat_idx)
    elif name == "XGBoost":
        m.set_params(early_stopping_rounds=None)
        m.fit(Xtr, ytr, verbose=False)
    elif name.startswith("CatBoost"):
        m.fit(Xtr, ytr, cat_features=cat_idx)
    elif isinstance(m, TorchNet):
        m.fit(Xtr, ytr, rtr, Xv, yv, rv)
    else:
        m.fit(Xtr, ytr)
    return m


def _best_iter(name, m):
    if name == "XGBoost":
        return int(m.best_iteration) + 1
    if name == "LightGBM":
        return int(m.best_iteration_ or m.n_estimators)
    if name.startswith("CatBoost"):
        return int(m.get_best_iteration()) + 1
    return None


def _score(m, X):
    if hasattr(m, "predict_proba") and not isinstance(m, (type(None),)):
        try:
            return m.predict_proba(X)[:, 1]
        except Exception:
            pass
    return m.decision_function(X)


def _raw(name, m, X):
    return m.decision_function(X) if name in HINGE_LIKE else _score(m, X)


def run_model(name, f, folds, num, cat=("hour", "dow"), n_trials=25, tuned=True, seed=0,
              filt=None, log=print, fixed_params=None, cv=1, val_frac=0.2):
    """Return (test predictions frame, per-fold diagnostics frame)."""
    family, kind, build, space, default = SPECS[name]
    cat = list(cat)
    preds, diag = [], []
    for fo in folds:
        t0 = time.time()
        tr, va, full, te = fo.train_idx, fo.val_idx, fo.full_idx, fo.test_idx
        if filt is not None:  # e.g. drop |r|<=1% from *fitting* rows only (paper's choice)
            tr = tr[np.abs(f.fwd_ret.values[tr]) > filt]
            full = full[np.abs(f.fwd_ret.values[full]) > filt]
        P = Prep(kind, num, cat).fit(f.iloc[tr])
        Xtr, Xv = P.transform(f.iloc[tr]), P.transform(f.iloc[va])
        ytr, yv = f.y.values[tr].astype(int), f.y.values[va].astype(int)
        rs = np.nanstd(f.fwd_ret.values[tr])
        rtr, rv = f.fwd_ret.values[tr] / rs, f.fwd_ret.values[va] / rs
        cat_idx = [len(num) + i for i in range(len(cat))] if kind == "cat" else None
        splits = [(Xtr, ytr, Xv, yv, rtr, rv)]
        if cv > 1:  # extra earlier validation blocks inside the training window (purged)
            splits = []
            fullv = np.r_[tr, va]
            ts = f.timestamp_utc
            n = len(fullv)
            for j in range(cv):
                lo_, hi_ = int(n * (1 - val_frac * (cv - j))), int(n * (1 - val_frac * (cv - j - 1)))
                vb = fullv[lo_:hi_]
                tcut = ts.iloc[vb[0]]
                tb = fullv[:lo_][(f.label_end.iloc[fullv[:lo_]] < tcut).values]
                if filt is not None:
                    tb = tb[np.abs(f.fwd_ret.values[tb]) > filt]
                Pj = Prep(kind, num, cat).fit(f.iloc[tb])
                rsj = np.nanstd(f.fwd_ret.values[tb])
                splits.append((Pj.transform(f.iloc[tb]), f.y.values[tb].astype(int), Pj.transform(f.iloc[vb]),
                               f.y.values[vb].astype(int), f.fwd_ret.values[tb] / rsj, f.fwd_ret.values[vb] / rsj))

        def objective(trial):
            p = dict(space(trial)) if space else dict(default)
            lls, aucs, its = [], [], []
            for (a_X, a_y, b_X, b_y, a_r, b_r) in splits:
                m = _fit(name, p, a_X, a_y, b_X, b_y, a_r, b_r, cat_idx)
                s = _raw(name, m, b_X)
                if name in HINGE_LIKE:
                    cal = LogisticRegression(C=1e6).fit(s[:, None], b_y)
                    lls.append(_logloss(b_y, cal.predict_proba(s[:, None])[:, 1]))
                else:
                    lls.append(_logloss(b_y, s))
                aucs.append(roc_auc_score(b_y, s))
                its.append(_best_iter(name, m) or getattr(m, "best_epoch", None))
            trial.set_user_attr("auc", aucs[-1])
            trial.set_user_attr("iter", its[-1])
            return float(np.mean(lls))

        if fixed_params is not None:
            best = dict(fixed_params)
        elif tuned and space is not None:
            st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed + fo.k))
            st.optimize(objective, n_trials=n_trials)
            best = dict(space(optuna.trial.FixedTrial(st.best_params)))
            val_ll, val_auc = st.best_value, st.best_trial.user_attrs["auc"]
            it = st.best_trial.user_attrs.get("iter")
        else:
            best = dict(default)
        if fixed_params is not None or not (tuned and space is not None):
            m = _fit(name, best, Xtr, ytr, Xv if name in TREE_BOOST or name.startswith("MLP") else None, yv, rtr, rv, cat_idx)
            s = _raw(name, m, Xv)
            val_auc = roc_auc_score(yv, s)
            val_ll = _logloss(yv, s) if name not in HINGE_LIKE else np.nan
            it = _best_iter(name, m) if best.get("es", 50) else None
            it = it or getattr(m, "best_epoch", None)
        # Platt map for hinge-type models (fit on validation decision values of the train-only model)
        if name in HINGE_LIKE:
            m0 = _fit(name, best, Xtr, ytr)
            cal = LogisticRegression(C=1e6).fit(_raw(name, m0, Xv)[:, None], yv)
        # refit on train+val
        P2 = Prep(kind, num, cat).fit(f.iloc[full])
        Xf, Xte = P2.transform(f.iloc[full]), P2.transform(f.iloc[te])
        yf = f.y.values[full].astype(int)
        rf = f.fwd_ret.values[full] / np.nanstd(f.fwd_ret.values[full])
        bf = dict(best)
        scale = len(full) / max(len(tr), 1)
        if name in TREE_BOOST and it:
            bf["n_estimators"] = max(10, int(round(it * scale)))
            bf["es"] = None
        if name.startswith("MLP"):
            m = TorchNet(layers=int(name[4]), n_epochs_fixed=max(1, int(round((it or 10) * scale))),
                         **{k: v for k, v in best.items() if k not in ("epochs", "patience")})
            m.fit(Xf, yf, rf)
        else:
            m = _fit(name, bf, Xf, yf, cat_idx=cat_idx)
        if name in HINGE_LIKE:
            pt = cal.predict_proba(_raw(name, m, Xte)[:, None])[:, 1]
            ptr = cal.predict_proba(_raw(name, m, Xf)[:, None])[:, 1]
        else:
            pt, ptr = _score(m, Xte), _score(m, Xf)
        yt = f.y.values[te].astype(int)
        mt = metrics(yt, pt)
        mtr = metrics(yf, ptr)
        diag.append(dict(model=name, fold=fo.k, test_start=str(fo.test_start.date()), n_train=len(full),
                         train_auc=mtr["auc"], train_logloss=mtr["logloss"], val_auc=val_auc, val_logloss=val_ll,
                         test_auc=mt["auc"], test_logloss=mt["logloss"], test_acc=mt["acc"], test_ba=mt["ba"],
                         best_iter=it, params=json.dumps({k: (v if not isinstance(v, (np.floating,)) else float(v))
                                                          for k, v in best.items()}, default=str),
                         secs=time.time() - t0))
        preds.append(pd.DataFrame(dict(model=name, fold=fo.k, row=te, timestamp_utc=f.timestamp_utc.values[te],
                                       y=yt, fwd_ret=f.fwd_ret.values[te], p=pt)))
        log(f"{name:20s} fold {fo.k:2d} test_auc {mt['auc']:.4f} ll {mt['logloss']:.4f} acc {mt['acc']:.4f} "
            f"train_auc {mtr['auc']:.3f} val_auc {val_auc:.3f} ({time.time() - t0:.0f}s)")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(diag)
