# nifty_ml.src.features.py
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .config import get_config
from .data import load_data

SESSION_MINUTES = 375  # 09:15 -> 15:29
OPEN_MIN = 9 * 60 + 15


def build_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """All features use only data up to and including bar t (trailing windows only)."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    d = pd.Series(df.index.normalize(), index=df.index)  # trading day of each bar
    first_bar = d.ne(d.shift(1))

    logc = np.log(c)
    r1 = logc.diff()
    r1_intra = r1.where(~first_bar)  # exclude overnight jump from vol features

    f = pd.DataFrame(index=df.index)

    # 1. returns
    for k in (1, 2, 3, 5, 10, 15, 30, 60):
        f[f"ret_{k}"] = logc.diff(k)

    # 2. candle shape
    rng = (h - l).replace(0, np.nan)
    f["body"] = (c - o) / o
    f["upper_wick"] = (h - np.maximum(o, c)) / c
    f["lower_wick"] = (np.minimum(o, c) - l) / c
    f["range_pct"] = (h - l) / c
    f["close_pos"] = (c - l) / rng

    # 3. volatility
    for w in (5, 15, 30, 60):
        f[f"vol_{w}"] = r1_intra.rolling(w, min_periods=max(2, w // 2)).std()
    f["vol_ratio_5_30"] = f["vol_5"] / f["vol_30"]
    f["vol_ratio_15_60"] = f["vol_15"] / f["vol_60"]
    hl2 = np.log(h / l) ** 2
    for w in (15, 60):
        f[f"parkinson_{w}"] = np.sqrt(hl2.rolling(w, min_periods=w // 2).mean() / (4 * np.log(2)))

    # 4. trend / momentum
    emas = {s: c.ewm(span=s, adjust=False).mean() for s in (10, 12, 26, 30, 60, 120)}
    for s in (10, 30, 60, 120):
        f[f"c_ema_{s}"] = c / emas[s] - 1
    f["ema_10_30"] = emas[10] / emas[30] - 1
    macd = emas[12] - emas[26]
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - macd_sig) / c

    delta = c.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = 100 * avg_gain / (avg_gain + avg_loss)

    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std().replace(0, np.nan)
    f["boll_z_20"] = (c - ma20) / sd20

    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k_14"] = (c - lo14) / (hi14 - lo14).replace(0, np.nan)

    for w in (30, 60):
        f[f"dist_hi_{w}"] = c / h.rolling(w).max() - 1
        f[f"dist_lo_{w}"] = c / l.rolling(w).min() - 1

    # 5. day context
    day_open = o.groupby(d).transform("first")
    day_hi = h.groupby(d).cummax()
    day_lo = l.groupby(d).cummin()
    f["ret_since_open"] = c / day_open - 1
    f["dist_day_high"] = c / day_hi - 1
    f["dist_day_low"] = c / day_lo - 1
    f["day_range_so_far"] = (day_hi - day_lo) / day_open

    day_close = c.groupby(d).last()
    day_hi_full = h.groupby(d).max()
    day_lo_full = l.groupby(d).min()
    prev_close = d.map(day_close.shift(1))
    prev_day_ret = d.map(day_close.pct_change().shift(1))
    prev_day_range = d.map(((day_hi_full - day_lo_full) / day_close).shift(1))
    f["gap_open"] = day_open / prev_close - 1
    f["ret_from_prev_close"] = c / prev_close - 1
    f["prev_day_ret"] = prev_day_ret
    f["prev_day_range"] = prev_day_range

    # 6. time
    mod = df.index.hour * 60 + df.index.minute - OPEN_MIN
    f["min_of_day"] = mod
    f["min_to_close"] = (SESSION_MINUTES - 1) - mod
    f["tod_sin"] = np.sin(2 * np.pi * mod / SESSION_MINUTES)
    f["tod_cos"] = np.cos(2 * np.pi * mod / SESSION_MINUTES)
    f["dow"] = df.index.dayofweek

    f = f.replace([np.inf, -np.inf], np.nan).astype("float32")
    if verbose:
        print(f"[features] built {f.shape[1]} features x {len(f):,} rows")
    return f


def check_no_lookahead(df: pd.DataFrame) -> bool:
    """Features for early rows must not change when future rows are removed."""
    cut = len(df) * 2 // 3
    full = build_features(df, verbose=False).iloc[:cut]
    part = build_features(df.iloc[:cut], verbose=False)
    bad = []
    for col in full.columns:
        a, b = full[col].to_numpy(), part[col].to_numpy()
        if not np.allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True):
            bad.append(col)
    if bad:
        print(f"[features] LOOKAHEAD LEAK in: {bad}")
        return False
    print(f"[features] lookahead test PASSED ({full.shape[1]} features, {cut:,} rows compared)")
    return True


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    data = load_data(cfg, verbose=False)
    feats = build_features(data)

    nan_pct = feats.isna().mean().sort_values(ascending=False) * 100
    print("\n[features] top NaN % (warm-up rows):")
    print(nan_pct.head(8).round(2).to_string())
    print(f"\n[features] rows with any NaN: {feats.isna().any(axis=1).mean():.2%}")
    print("\n[features] sample stats:")
    print(feats[["ret_5", "vol_15", "rsi_14", "ret_since_open", "gap_open"]].describe().round(5).to_string())

    ok = check_no_lookahead(data)
    sys.exit(0 if ok else 1)