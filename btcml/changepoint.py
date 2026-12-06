"""Neural change-point (N1/NR) features, re-implemented from the original bundle.

The detector is the frozen 65-32-32-1 MLP trained only on synthetic windows
(profile varied_10000). We re-score it on any hourly series: score_t uses the
last 32 simple returns ending at t. NR adds four descriptors of the segment
since the last alarm (hysteresis high=0.8 / low=0.4, min spacing 10 bars,
segment capped at 120 returns, 20-return fallback before the first alarm).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

CP_COLS = ["nn_change_score", "nn_segment_cumulative_return", "nn_segment_volatility",
           "nn_segment_duration", "nn_segment_efficiency"]


def encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    z = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)
    return np.concatenate([z, np.log1p(z * z), np.log(x.std(axis=1, keepdims=True) + 1e-8)], axis=1)


def load_detector(path: str) -> nn.Module:
    state = torch.load(path, weights_only=False, map_location="cpu")
    L, H = state["config"]["length"], state["config"]["hidden"]
    m = nn.Sequential(nn.Linear(2 * L + 1, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))
    m.load_state_dict(state["state"])
    m.eval()
    return m


def scores(close: pd.Series, model: nn.Module, length: int = 32) -> np.ndarray:
    r = close.pct_change().to_numpy()
    out = np.full(len(r), np.nan)
    idx = np.arange(length, len(r))  # window r[i-31..i] needs r[1..]
    win = np.stack([r[i - length + 1:i + 1] for i in idx])
    good = np.isfinite(win).all(axis=1)
    with torch.no_grad():
        logits = model(torch.tensor(encode(win[good]))).numpy().ravel()
    out[idx[good]] = 1 / (1 + np.exp(-logits))
    return out


def segments(close: pd.Series, s: np.ndarray, high=.8, low=.4, min_spacing=10,
             max_bars=120, fallback=20) -> pd.DataFrame:
    p = close.to_numpy(float)
    armed, last_alarm, last_break = True, -10**9, None
    rows = np.zeros((len(p), 4))
    for i in range(len(p)):
        sc = s[i]
        if np.isfinite(sc):
            if sc <= low:
                armed = True
            if armed and sc >= high and i - last_alarm >= min_spacing:
                last_alarm, armed, last_break = i, False, i
        b = max(0, i - fallback) if last_break is None else max(last_break, i - max_bars)
        seg = p[b:i + 1]
        n = len(seg) - 1
        if n < 1:
            rows[i] = [0, 0, n, 0]
            continue
        lr = np.diff(np.log(seg))
        rows[i] = [lr.sum(), lr.std(ddof=1) if n > 1 else 0.0, n,
                   abs(seg[-1] - seg[0]) / (np.abs(np.diff(seg)).sum() + 1e-12)]
    return pd.DataFrame(rows, columns=CP_COLS[1:])


def add_cp_features(f: pd.DataFrame, checkpoint: str) -> pd.DataFrame:
    m = load_detector(checkpoint)
    s = scores(f.close, m)
    seg = segments(f.close, s)
    f = f.copy()
    f["nn_change_score"] = s
    for c in CP_COLS[1:]:
        f[c] = seg[c].to_numpy()
    return f
