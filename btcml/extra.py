"""Extra information sets (public Binance archive), merged causally onto the hourly BTC grid.

DER : perpetual-futures funding rate (8-hourly prints, available from 2020-01)
      funding_last, funding_3d (mean of last 9 prints), funding_z_30d
ETH : ETHUSDT spot 1h: eth_ret_24h, eth_ret_1h, ethbtc_ret_24h (log change of ETH/BTC)
OI  : futures metrics (5-minute, from 2021-12): open-interest change over 24h and 168h,
      account long/short ratio (log), taker long/short volume ratio (24h mean, log)
Every value is the last one published at or before the bar close t (merge_asof, backward).
"""
from __future__ import annotations

import glob
import io
import os
import zipfile

import numpy as np
import pandas as pd

from .data import RAW, HORIZON_H

DER = ["funding_last", "funding_3d", "funding_z_30d"]
ETH = ["eth_ret_1h", "eth_ret_24h", "ethbtc_ret_24h"]
OI = ["oi_chg_24h", "oi_chg_168h", "ls_ratio_log", "taker_ls_24h"]


def _read(files, **kw):
    out = []
    for f in files:
        with zipfile.ZipFile(f) as z:
            out.append(pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), **kw))
    return pd.concat(out, ignore_index=True)


def _asof(f, d, cols):
    d = d.sort_values("ts").dropna(subset=["ts"])
    d = d.assign(ts=d.ts.astype("datetime64[us, UTC]"))
    left = f[["timestamp_utc"]].reset_index()
    left["timestamp_utc"] = left.timestamp_utc.astype("datetime64[us, UTC]")
    m = pd.merge_asof(left, d[["ts"] + cols], left_on="timestamp_utc",
                      right_on="ts", direction="backward")
    return m.set_index("index")[cols]


def add_extra(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    # funding
    fu = _read(sorted(glob.glob(os.path.join(RAW, "funding", "*.zip"))))
    fu["ts"] = pd.to_datetime(fu.calc_time.astype("int64"), unit="ms", utc=True)
    fu = fu.sort_values("ts").drop_duplicates("ts")
    fu["funding_last"] = fu.last_funding_rate.astype(float)
    fu["funding_3d"] = fu.funding_last.rolling(9).mean()
    fu["funding_z_30d"] = (fu.funding_last - fu.funding_last.rolling(90).mean()) / fu.funding_last.rolling(90).std()
    f[DER] = _asof(f, fu, DER).reindex(f.index).values
    # ETH
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "qv", "n", "tb", "tq", "ig"]
    e = _read(sorted(glob.glob(os.path.join(RAW, "eth", "*.zip"))) + sorted(glob.glob(os.path.join(RAW, "eth", "daily", "*.zip"))),
              header=None, names=cols)
    e = e[pd.to_numeric(e.open_time, errors="coerce").notna()]
    ot = e.open_time.astype("int64")
    ot = np.where(ot > 10**14, ot // 1000, ot)
    e["ts"] = pd.to_datetime(ot, unit="ms", utc=True) + pd.Timedelta(hours=1)
    e = e.drop_duplicates("ts").set_index("ts").sort_index()
    ec = e.close.astype(float)
    e.index = e.index.astype("datetime64[us, UTC]")
    ec = e.close.astype(float).reindex(pd.DatetimeIndex(f.timestamp_utc.astype("datetime64[us, UTC]")))  # same clock grid; missing hours stay NaN
    le = np.log(ec.values)
    lb = np.log(f.close.values)
    s = pd.Series(le)
    f["eth_ret_1h"] = s.diff().values
    f["eth_ret_24h"] = s.diff(24).values
    f["ethbtc_ret_24h"] = (pd.Series(le - lb)).diff(24).values
    # futures metrics
    mf = sorted(glob.glob(os.path.join(RAW, "metrics", "*.zip")))
    if mf:
        m = _read(mf)
        m["ts"] = pd.to_datetime(m.create_time, utc=True)
        m = m.sort_values("ts").drop_duplicates("ts")
        for c in ["sum_open_interest", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]:
            m[c] = pd.to_numeric(m[c], errors="coerce")
        g = _asof(f, m, ["sum_open_interest", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]).reindex(f.index)
        lo = np.log(g.sum_open_interest)
        f["oi_chg_24h"] = lo.diff(24).values
        f["oi_chg_168h"] = lo.diff(168).values
        f["ls_ratio_log"] = np.log(g.count_long_short_ratio).values
        f["taker_ls_24h"] = np.log(g.sum_taker_long_short_vol_ratio).rolling(24).mean().values
    return f.replace([np.inf, -np.inf], np.nan)


def relabel(f: pd.DataFrame, h: int) -> pd.DataFrame:
    """Same features, label = sign of the h-hour-ahead return (clock-matched)."""
    f = f.copy()
    nxt = pd.Series(f.close.values, index=f.timestamp_utc)
    tgt = f.timestamp_utc + pd.Timedelta(hours=h)
    fwd = nxt.reindex(tgt).values
    f["fwd_ret"] = fwd / f.close.values - 1
    f["label_end"] = tgt
    f["y"] = (f.fwd_ret > 0).astype(float)
    f.loc[f.fwd_ret.isna(), "y"] = np.nan
    return f
