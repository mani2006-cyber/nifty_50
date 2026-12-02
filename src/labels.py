# nifty_ml.src.labels.py
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .config import Config, get_config
from .data import load_data


def build_labels(df: pd.DataFrame, cfg: Config, verbose: bool = True) -> pd.DataFrame:
    """ret_{h}: forward log return close[t] -> close[t+h], same day only.
    y_{h}: 1 if ret>0, 0 if ret<0, NaN if no label (day end, tie, or inside dead zone)."""
    c = df["close"]
    day = pd.Series(df.index.normalize(), index=df.index)
    thr = cfg.label_dead_zone_bps / 1e4

    out = pd.DataFrame(index=df.index)
    for h in cfg.horizons:
        fut = c.shift(-h)
        same_day = day.shift(-h) == day
        ret = np.log(fut / c).where(same_day)
        y = (ret > 0).astype("float32").where(ret.abs() > thr)
        out[f"ret_{h}"] = ret.astype("float32")
        out[f"y_{h}"] = y
        if verbose:
            v = y.dropna()
            print(f"[labels] h={h:>2}: labeled {len(v):>9,} / {len(y):,} | "
                  f"up={v.mean():.4f} | mean|ret|={ret.abs().mean() * 1e4:.2f} bps")
    return out


def self_test(df: pd.DataFrame, labels: pd.DataFrame, cfg: Config) -> bool:
    ok = True
    rng = np.random.default_rng(0)
    c = df["close"].to_numpy()
    days = df.index.normalize().to_numpy()

    for h in cfg.horizons:
        y = labels[f"y_{h}"].to_numpy()
        valid_idx = np.flatnonzero(~np.isnan(y))
        pick = rng.choice(valid_idx, size=min(2000, len(valid_idx)), replace=False)

        # 1. manual recompute
        manual = (c[pick + h] > c[pick]).astype(float)
        if not np.array_equal(manual, y[pick]):
            print(f"[labels] FAIL h={h}: label mismatch vs manual recompute")
            ok = False

        # 2. no label crosses a day
        if not np.all(days[pick + h] == days[pick]):
            print(f"[labels] FAIL h={h}: label crosses a day boundary")
            ok = False

        # 3. last h bars of each day must be unlabeled
        last_idx = np.flatnonzero(days[:-1] != days[1:])  # last bar of each day (except final)
        for k in range(h):
            idx = last_idx - k
            idx = idx[idx >= 0]
            if not np.all(np.isnan(y[idx])):
                print(f"[labels] FAIL h={h}: labels present in last {h} bars of a day")
                ok = False
                break

    if ok:
        print("[labels] self-test PASSED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    data = load_data(cfg, verbose=False)
    labels = build_labels(data, cfg)
    ok = self_test(data, labels, cfg)
    print("\n", labels.dropna().head(3))
    sys.exit(0 if ok else 1)