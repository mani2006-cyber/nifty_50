# nifty_ml.src.data.py
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .config import Config, get_config

PRICE_COLS = ["open", "high", "low", "close"]
MIN_BARS_PER_DAY = 100  # drops partial/special sessions


def load_data(cfg: Config, verbose: bool = True) -> pd.DataFrame:
    log = print if verbose else (lambda *a, **k: None)

    # 1. read + parse
    df = pd.read_csv(cfg.data_path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    n0 = len(df)
    log(f"[data] raw rows: {n0:,}")

    df = df.dropna(subset=["date"])
    for c in PRICE_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 2. sort + dedupe
    df = df.sort_values("date")
    n = len(df)
    df = df.drop_duplicates(subset="date", keep="last")
    log(f"[data] duplicate timestamps dropped: {n - len(df):,}")

    # 3. volume: drop if useless
    if "volume" in df.columns:
        if df["volume"].fillna(0).nunique() <= 1:
            df = df.drop(columns="volume")
            log("[data] volume is constant -> dropped")
        else:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)

    # 4. bad bars
    n = len(df)
    ok = df[PRICE_COLS].notna().all(axis=1) & (df[PRICE_COLS] > 0).all(axis=1)
    ok &= df["high"] >= df[["open", "close", "low"]].max(axis=1)
    ok &= df["low"] <= df[["open", "close", "high"]].min(axis=1)
    df = df[ok]
    log(f"[data] invalid OHLC bars dropped: {n - len(df):,}")

    df = df.set_index("date")

    # 5. session filter
    n = len(df)
    df = df.between_time(cfg.session_start, cfg.session_end)
    log(f"[data] outside-session bars dropped: {n - len(df):,}")

    # 6. drop partial days
    n = len(df)
    bars_per_day = df.groupby(df.index.normalize()).size()
    good_days = bars_per_day[bars_per_day >= MIN_BARS_PER_DAY].index
    df = df[df.index.normalize().isin(good_days)]
    log(f"[data] bars dropped from partial days: {n - len(df):,} "
        f"({len(bars_per_day) - len(good_days)} days)")

    # 7. report
    bpd = df.groupby(df.index.normalize()).size()
    log(f"[data] final rows: {len(df):,} (kept {len(df) / n0:.1%} of raw)")
    log(f"[data] range: {df.index.min()} -> {df.index.max()}")
    log(f"[data] trading days: {len(bpd):,} | bars/day min/median/max: "
        f"{bpd.min()}/{int(bpd.median())}/{bpd.max()}")
    log(f"[data] close min/max: {df['close'].min():.2f} / {df['close'].max():.2f}")

    assert df.index.is_monotonic_increasing and df.index.is_unique
    return df


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    data = load_data(cfg)
    print(data.head(3))
    print(data.tail(3))
    print(data.dtypes)