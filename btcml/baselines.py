"""Classical / unsupervised baselines run on the same walk-forward folds.

* Majority     : constant = training up-rate (AUC 0.5 by construction)
* Momentum     : logistic regression on the trailing 24h return only
* AR(p)        : Box-Jenkins autoregression on hourly log returns (p by AIC),
                 iterated 24 steps ahead; P(up) = Phi(mean / sd) of the 24h sum
* Kalman LLT   : local-linear-trend state-space model on log price, noise
                 variances by MLE on the training window, filtered causally;
                 P(up) = Phi(24 * slope / predictive sd)
* k-means      : clusters on standardised features (k tuned on validation);
                 P(up | cluster) = smoothed training frequency in the cluster
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from .models import _logloss
from .run import Prep, metrics


def _pack(name, f, fo, p, diag_extra, ptr=None, ytr=None):
    te = fo.test_idx
    yt = f.y.values[te].astype(int)
    mt = metrics(yt, p)
    d = dict(model=name, fold=fo.k, test_start=str(fo.test_start.date()), n_train=len(fo.full_idx),
             test_auc=mt["auc"], test_logloss=mt["logloss"], test_acc=mt["acc"], test_ba=mt["ba"], **diag_extra)
    if ptr is not None:
        mtr = metrics(ytr, ptr)
        d.update(train_auc=mtr["auc"], train_logloss=mtr["logloss"])
    pr = pd.DataFrame(dict(model=name, fold=fo.k, row=te, timestamp_utc=f.timestamp_utc.values[te], y=yt,
                           fwd_ret=f.fwd_ret.values[te], p=p))
    return pr, d


def majority(f, folds):
    out = []
    for fo in folds:
        q = f.y.values[fo.full_idx].mean()
        out.append(_pack("Majority (always up)", f, fo, np.full(len(fo.test_idx), q), {},
                         np.full(len(fo.full_idx), q), f.y.values[fo.full_idx].astype(int)))
    return out


def momentum(f, folds):
    out = []
    for fo in folds:
        x = f.ret_24h.values
        m = LogisticRegression().fit(x[fo.full_idx, None], f.y.values[fo.full_idx].astype(int))
        out.append(_pack("Momentum (24h return)", f, fo, m.predict_proba(x[fo.test_idx, None])[:, 1], {},
                         m.predict_proba(x[fo.full_idx, None])[:, 1], f.y.values[fo.full_idx].astype(int)))
    return out


def _ar_forecast(r, coef, const, p, h=24):
    """Vectorised h-step AR(p) forecast of sum_{j=1..h} r_{t+j}, given r up to t."""
    n = len(r)
    lags = np.stack([np.r_[np.full(k, np.nan), r[:n - k]] for k in range(p)], axis=1)  # lag0..lag(p-1)
    state = lags.copy()
    total = np.zeros(n)
    for _ in range(h):
        nxt = const + state @ coef
        total += nxt
        state = np.c_[nxt, state[:, :-1]]
    return total


def ar_model(f, folds, orders=(1, 2, 3, 6, 12, 24)):
    from statsmodels.tsa.ar_model import AutoReg
    lr = np.log(f.close).diff().values
    out = []
    for fo in folds:
        i0, i1 = fo.full_idx.min(), fo.full_idx.max()
        y = lr[i0:i1 + 1]
        y = y[np.isfinite(y)]
        best = None
        for p in orders:
            res = AutoReg(y, lags=p, trend="c").fit()
            if best is None or res.aic < best[0]:
                best = (res.aic, p, res)
        _, p, res = best
        const, coef = res.params[0], res.params[1:]
        # psi-weights for the variance of the 24h sum of future shocks
        psi = np.zeros(24)
        psi[0] = 1
        for j in range(1, 24):
            psi[j] = sum(coef[k] * psi[j - 1 - k] for k in range(min(p, j)))
        sd = np.sqrt(res.sigma2 * np.sum(np.cumsum(psi[::-1]) ** 2))
        mu = _ar_forecast(np.nan_to_num(lr), coef, const, p)
        pt, ptr = norm.cdf(mu[fo.test_idx] / sd), norm.cdf(mu[fo.full_idx] / sd)
        out.append(_pack("AR(p) Box-Jenkins", f, fo, pt, dict(params=f'{{"p": {p}}}'), ptr,
                         f.y.values[fo.full_idx].astype(int)))
    return out


def kalman_llt(f, folds):
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    lp = np.log(f.close.values)
    out = []
    for fo in folds:
        i0, i1 = fo.full_idx.min(), fo.full_idx.max()
        y = lp[i0:i1 + 1]
        mod = UnobservedComponents(y - y[0], level="local linear trend")
        res = mod.fit(disp=False, maxiter=200)
        j1 = fo.test_idx.max()
        allres = res.apply(lp[i0:j1 + 1] - y[0])
        st = allres.filtered_state  # level, slope
        cov = allres.filtered_state_cov
        slope = st[1]
        s2_lvl, s2_slp = res.params[1], res.params[2]  # sigma2.level, sigma2.trend
        h = 24
        # var of level_{t+h}-level_t  ~ h^2 var(slope) + h s2_lvl + s2_slp*h^3/3
        var = h * h * cov[1, 1, :] + h * s2_lvl + s2_slp * h ** 3 / 3
        z = h * slope / np.sqrt(var)
        pall = norm.cdf(z)
        pt, ptr = pall[fo.test_idx - i0], pall[fo.full_idx - i0]
        out.append(_pack("Kalman local trend", f, fo, pt, {}, ptr, f.y.values[fo.full_idx].astype(int)))
    return out


def kmeans_clf(f, folds, num, ks=(2, 3, 4, 6, 8, 12, 16, 24, 32, 48)):
    out = []
    for fo in folds:
        P = Prep("scaled", num, []).fit(f.iloc[fo.train_idx])
        Xtr, Xv = P.transform(f.iloc[fo.train_idx]), P.transform(f.iloc[fo.val_idx])
        ytr, yv = f.y.values[fo.train_idx], f.y.values[fo.val_idx]
        best = None
        for k in ks:
            km = KMeans(k, n_init=4, random_state=0).fit(Xtr)
            rate = _rates(km.labels_, ytr, k)
            ll = _logloss(yv, rate[km.predict(Xv)])
            if best is None or ll < best[0]:
                best = (ll, k)
        k = best[1]
        P2 = Prep("scaled", num, []).fit(f.iloc[fo.full_idx])
        Xf, Xte = P2.transform(f.iloc[fo.full_idx]), P2.transform(f.iloc[fo.test_idx])
        km = KMeans(k, n_init=4, random_state=0).fit(Xf)
        rate = _rates(km.labels_, f.y.values[fo.full_idx], k)
        out.append(_pack("k-means regimes", f, fo, rate[km.predict(Xte)], dict(params=f'{{"k": {k}}}', val_logloss=best[0]),
                         rate[km.labels_], f.y.values[fo.full_idx].astype(int)))
    return out


def _rates(lab, y, k, prior=50):
    base = y.mean()
    return np.array([(y[lab == c].sum() + prior * base) / ((lab == c).sum() + prior) for c in range(k)])
