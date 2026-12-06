"""Data loading, feature construction and walk-forward folds.

Everything here is causal: every feature at decision time t uses only bars that
closed at or before t. The label looks 24 hours ahead and is matched by clock
time, not by row count, so gaps in the data never shift the horizon.
"""
from __future__ import annotations

import glob
import io
import os
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
HORIZON_H = 24

# The nine features used in the original paper (thesis set).
F9 = ["price", "ma7_25h", "ma25_99h", "ma7d_25d", "ret_1h", "ret_3h",
      "vol_12h", "zscore_24h", "accel_3h"]
# Stationary version of F9: raw price replaced by its log-distance to the 30-day mean.
F9S = ["px_vs_30d"] + F9[1:]
# Extended, all-stationary feature set (returns, trend, volatility, range, flow).
FX = ["ret_1h", "ret_3h", "ret_6h", "ret_12h", "ret_24h", "ret_72h", "ret_168h",
      "ma7_25h", "ma25_99h", "ma7d_25d", "px_vs_30d", "zscore_24h", "accel_3h",
      "vol_12h", "vol_24h", "vol_168h", "vol_ratio_24_168", "range_24h",
      "rsi_14", "eff_24h", "dd_168h", "skew_72h",
      "logvol_z_168", "taker_buy_ratio_24h", "trades_z_168"]
CAT = ["hour", "dow"]


def load_binance(root: str = RAW) -> pd.DataFrame:
    """Binance BTCUSDT 1h spot klines from data.binance.vision (monthly + daily zips)."""
    files = sorted(glob.glob(os.path.join(root, "binance", "*.zip"))) + \
        sorted(glob.glob(os.path.join(root, "binance", "daily", "*.zip")))
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
    frames = []
    for f in files:
        with zipfile.ZipFile(f) as z:
            raw = z.read(z.namelist()[0])
        d = pd.read_csv(io.BytesIO(raw), header=None, names=cols)
        if not np.issubdtype(d.open_time.dtype, np.number):  # some files have a header
            d = d[pd.to_numeric(d.open_time, errors="coerce").notna()].astype(float)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    ot = d.open_time.astype("int64")
    ot = np.where(ot > 10**14, ot // 1000, ot)  # 2025+ files are in microseconds
    d["timestamp_utc"] = pd.to_datetime(ot, unit="ms", utc=True) + pd.Timedelta(hours=1)  # bar close
    d = d.drop_duplicates("timestamp_utc").sort_values("timestamp_utc").reset_index(drop=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_base"]:
        d[c] = d[c].astype(float)
    d = d[(d.close > 0) & (d.volume > 0)].reset_index(drop=True)  # drop exchange-halt bars
    return d[["timestamp_utc", "open", "high", "low", "close", "volume", "quote_volume",
              "trades", "taker_base"]]


def load_kucoin(path: str) -> pd.DataFrame:
    """The paper's original KuCoin BTC/USDT hourly series (no trade counts / taker flow)."""
    d = pd.read_parquet(path)
    d = d[["timestamp_utc", "open", "high", "low", "close", "volume"]].copy()
    d["quote_volume"] = d.volume * d.close
    d["trades"] = np.nan
    d["taker_base"] = np.nan
    return d.sort_values("timestamp_utc").reset_index(drop=True)


def _rsi(p: pd.Series, n: int = 14) -> pd.Series:
    diff = p.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + 1e-12))


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    p = d.close.astype(float)
    lp = np.log(p)
    r = p.pct_change()
    lr = lp.diff()
    ma = {w: p.rolling(w).mean() for w in [7, 24, 25, 99, 168, 600, 720]}
    f = pd.DataFrame(index=d.index)
    f["timestamp_utc"] = d.timestamp_utc
    f["close"] = p
    # thesis nine
    f["price"] = p
    f["ma7_25h"] = (ma[7] - ma[25]) / p
    f["ma25_99h"] = (ma[25] - ma[99]) / p
    f["ma7d_25d"] = (ma[168] - ma[600]) / p
    f["ret_1h"] = r
    f["ret_3h"] = p.pct_change(3)
    f["vol_12h"] = r.rolling(12).std()
    f["zscore_24h"] = (p - ma[24]) / p.rolling(24).std()
    f["accel_3h"] = p.diff().diff(3)
    # extended
    for h in [6, 12, 24, 72, 168]:
        f[f"ret_{h}h"] = lp.diff(h)
    f["px_vs_30d"] = lp - np.log(ma[720])
    f["vol_24h"] = lr.rolling(24).std()
    f["vol_168h"] = lr.rolling(168).std()
    f["vol_ratio_24_168"] = np.log(f.vol_24h / f.vol_168h)
    f["range_24h"] = np.log(d.high.rolling(24).max() / d.low.rolling(24).min())
    f["rsi_14"] = _rsi(p, 14)
    f["eff_24h"] = (p - p.shift(24)).abs() / (p.diff().abs().rolling(24).sum() + 1e-12)
    f["dd_168h"] = lp - np.log(p.rolling(168).max())
    f["skew_72h"] = lr.rolling(72).skew()
    lv = np.log(d.quote_volume.replace(0, np.nan))
    f["logvol_z_168"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
    tb = (d.taker_base.rolling(24).sum() / d.volume.rolling(24).sum())
    f["taker_buy_ratio_24h"] = tb - 0.5
    lt = np.log(d.trades.replace(0, np.nan))
    f["trades_z_168"] = (lt - lt.rolling(168).mean()) / lt.rolling(168).std()
    f["hour"] = d.timestamp_utc.dt.hour
    f["dow"] = d.timestamp_utc.dt.dayofweek
    f = f.replace([np.inf, -np.inf], np.nan)
    # label: same clock time next day, matched by timestamp
    nxt = pd.Series(p.values, index=d.timestamp_utc)
    target_ts = d.timestamp_utc + pd.Timedelta(hours=HORIZON_H)
    fwd = nxt.reindex(target_ts).values
    f["fwd_ret"] = fwd / p.values - 1
    f["label_end"] = pd.Series(target_ts.values, index=d.index).dt.tz_localize("UTC") if target_ts.dt.tz is None else target_ts
    f["y"] = (f.fwd_ret > 0).astype(float)
    f.loc[f.fwd_ret.isna(), "y"] = np.nan
    return f


@dataclass
class Fold:
    k: int
    train_idx: np.ndarray   # model fitting (inner train)
    val_idx: np.ndarray     # inner validation: tuning, early stopping, calibration
    full_idx: np.ndarray    # train+val, used for the final refit
    test_idx: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward(f: pd.DataFrame, test_start: str, test_end: str, step_months: int = 3,
                 train_days: int | None = 365, val_frac: float = 0.2,
                 min_train_rows: int = 2000, required: list[str] | None = None) -> list[Fold]:
    """Rolling (or expanding if train_days is None) walk-forward folds with purging.

    A training row is usable for a fold only if its label is fully known before the
    first test decision (label_end < test_start). The same purge separates the inner
    train and validation blocks, so no 24-hour label straddles a boundary.
    """
    ok = f.y.notna() & f[required if required is not None else FX + F9].notna().all(axis=1)
    ts = f.timestamp_utc
    starts = pd.date_range(pd.Timestamp(test_start, tz="UTC"), pd.Timestamp(test_end, tz="UTC"),
                           freq=f"{step_months}MS")
    folds = []
    for k, s in enumerate(starts):
        e = min(s + pd.DateOffset(months=step_months), pd.Timestamp(test_end, tz="UTC"))
        test = np.where(ok & (ts >= s) & (ts < e))[0]
        lo = s - pd.Timedelta(days=train_days) if train_days else ts.min()
        full = np.where(ok & (ts >= lo) & (f.label_end < s))[0]
        if len(full) < min_train_rows or len(test) == 0:
            continue
        cut = ts.iloc[full[int(len(full) * (1 - val_frac))]]
        val = full[(ts.iloc[full] >= cut).values]
        tr = full[(f.label_end.iloc[full] < cut).values]
        folds.append(Fold(k, tr, val, full, test, s, e))
    return folds


def load_dataset(source: str = "binance") -> pd.DataFrame:
    cache = os.path.join(ROOT, "cache", f"features_{source}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    if source == "binance":
        d = load_binance()
    else:
        d = load_kucoin(os.path.join(RAW, "kucoin_btc_usdt_hourly.parquet"))
    f = build_features(d)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    f.to_parquet(cache)
    return f


def paper_folds(f: pd.DataFrame, path: str, val_frac: float = 0.2, required=None) -> list[Fold]:
    """The original paper's four sliding outer folds (~80/20, ~50% overlap), read from its archive."""
    b = pd.read_csv(path)
    ts = f.timestamp_utc
    ok = f.y.notna() & f[required or F9].notna().all(axis=1)
    out = []
    for k, r in b.iterrows():
        s, e = pd.Timestamp(r.test_start), pd.Timestamp(r.test_end)
        full = np.where(ok & (ts >= pd.Timestamp(r.train_start)) & (ts <= pd.Timestamp(r.train_end)) & (f.label_end < s))[0]
        test = np.where(ok & (ts >= s) & (ts <= e))[0]
        cut = ts.iloc[full[int(len(full) * (1 - val_frac))]]
        val = full[(ts.iloc[full] >= cut).values]
        tr = full[(f.label_end.iloc[full] < cut).values]
        out.append(Fold(k, tr, val, full, test, s, e))
    return out
