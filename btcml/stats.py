"""Pooled metrics with week-block bootstrap confidence intervals.

Hourly decisions with 24h labels overlap heavily, so i.i.d. resampling would
understate uncertainty. We resample whole calendar weeks (blocks of ~168 rows).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .models import _logloss


def _fast_auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def week_blocks(ts):
    t = pd.to_datetime(ts)
    return ((t - t.min()).dt.days // 7).to_numpy()


def boot(df, models, ref=None, B=1000, seed=0):
    """df: long frame with model, timestamp_utc, y, p (same rows per model)."""
    piv = df.pivot_table(index="timestamp_utc", columns="model", values="p")
    y = df.drop_duplicates("timestamp_utc").set_index("timestamp_utc").y.reindex(piv.index).to_numpy().astype(int)
    blk = week_blocks(pd.Series(piv.index))
    groups = [np.where(blk == b)[0] for b in np.unique(blk)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]
    out = []
    for m in models:
        s = piv[m].to_numpy()
        auc = roc_auc_score(y, s)
        ll = _logloss(y, s)
        acc = np.mean((s > 0.5) == y)
        a_b = np.array([_fast_auc(y[d], s[d]) for d in draws])
        acc_b = np.array([np.mean((s[d] > 0.5) == y[d]) for d in draws])
        row = dict(model=m, auc=auc, auc_lo=np.percentile(a_b, 2.5), auc_hi=np.percentile(a_b, 97.5),
                   auc_p_gt_half=np.mean(a_b <= 0.5), logloss=ll, acc=acc,
                   acc_lo=np.percentile(acc_b, 2.5), acc_hi=np.percentile(acc_b, 97.5), n=len(y))
        if ref is not None and m != ref and ref in piv.columns:
            r = piv[ref].to_numpy()
            d_b = a_b - np.array([_fast_auc(y[d], r[d]) for d in draws])
            row.update(d_auc=auc - roc_auc_score(y, r), d_auc_lo=np.percentile(d_b, 2.5),
                       d_auc_hi=np.percentile(d_b, 97.5))
        out.append(row)
    return pd.DataFrame(out)
