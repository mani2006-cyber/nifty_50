# nifty_ml.src.backtest.py
from __future__ import annotations

import sys
import argparse

import numpy as np
import pandas as pd

from .config import Config, get_config
from .data import load_data
from .features import build_features

THRESHOLDS = [0.50, 0.52, 0.54, 0.55, 0.56, 0.58, 0.60]
COSTS = [0.0, 0.5, 1.0, 2.0]
VOL_OK = None   # bool array aligned to data rows; None = no volatility filter
TAG = ""        # output file suffix


def simulate(pos: np.ndarray, side: np.ndarray, close: np.ndarray,
             day_code: np.ndarray, h: int, d: int):
    """Non-overlapping trades. Entry at bar pos+d close, exit h bars later, same day only.
    Returns (entry_positions, gross_bps)."""
    n = len(close)
    ent = pos + d
    ex = ent + h
    ok = ex < n
    pos, side, ent, ex = pos[ok], side[ok], ent[ok], ex[ok]
    ok = day_code[ex] == day_code[pos]
    pos, side, ent, ex = pos[ok], side[ok], ent[ok], ex[ok]

    keep, free = [], -1
    for i in range(len(ent)):
        if ent[i] >= free:
            keep.append(i)
            free = ex[i]
    if not keep:
        return np.array([], dtype=int), np.array([])
    k = np.array(keep, dtype=int)
    gross = side[k] * np.log(close[ex[k]] / close[ent[k]]) * 1e4
    return ent[k], gross


def stats(ent: np.ndarray, gross: np.ndarray, day_code: np.ndarray,
          all_days: np.ndarray, cost: float) -> dict:
    n = len(gross)
    if n == 0:
        return dict(trades=0, per_day=0.0, hit=np.nan, gross_bps=np.nan, net_bps=np.nan,
                    breakeven_cost=np.nan, sharpe=np.nan)
    net = gross - 2 * cost
    daily = pd.Series(net).groupby(day_code[ent]).sum().reindex(all_days, fill_value=0.0)
    sd = daily.std()
    sharpe = float(daily.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan
    return dict(trades=n, per_day=n / len(all_days), hit=float((net > 0).mean()),
                gross_bps=float(gross.mean()), net_bps=float(net.mean()),
                breakeven_cost=float(gross.mean() / 2), sharpe=sharpe)


def run_block(preds: pd.DataFrame, data: pd.DataFrame, day_code: np.ndarray,
              close: np.ndarray, h: int, label: str, cfg: Config, model: str,
              out, rows: list) -> None:
    pos_all = data.index.get_indexer(preds.index)
    p = preds[f"p_{model}"].to_numpy()
    all_days = np.unique(day_code[pos_all])
    out(f"\n=== h={h} | {label} | model={model} | bars={len(preds):,} | days={len(all_days)} ===")

    def trades_for(thr: float, d: int):
        long_ = p > thr
        short = p < 1 - thr
        m = long_ | short
        if VOL_OK is not None:
            m = m & VOL_OK[pos_all]
        side = np.where(long_, 1.0, -1.0)[m]
        return simulate(pos_all[m], side, close, day_code, h, d)

    def tbl(records: list, key: str) -> pd.DataFrame:
        df = pd.DataFrame(records).set_index(key)
        return df.round(3)

    # 1. threshold sweep (delay 1, cfg cost)
    recs = []
    for thr in THRESHOLDS:
        ent, g = trades_for(thr, 1)
        r = stats(ent, g, day_code, all_days, cfg.cost_bps_per_side)
        recs.append(dict(thr=thr, **r))
        rows.append(dict(horizon=h, block=label, table="threshold", thr=thr, delay=1,
                         cost=cfg.cost_bps_per_side, **r))
    out(f"\nthreshold sweep (delay=1, cost={cfg.cost_bps_per_side} bps/side):")
    out(tbl(recs, "thr").to_string())

    # 2. delay comparison at cfg threshold
    thr = cfg.prob_threshold
    recs = []
    for d in (0, 1, 2):
        ent, g = trades_for(thr, d)
        r = stats(ent, g, day_code, all_days, cfg.cost_bps_per_side)
        recs.append(dict(delay=d, **r))
        rows.append(dict(horizon=h, block=label, table="delay", thr=thr, delay=d,
                         cost=cfg.cost_bps_per_side, **r))
    out(f"\nexecution delay (thr={thr}, cost={cfg.cost_bps_per_side} bps/side):")
    out(tbl(recs, "delay").to_string())

    # 3. cost sweep
    ent, g = trades_for(thr, 1)
    recs = []
    for c in COSTS:
        r = stats(ent, g, day_code, all_days, c)
        recs.append(dict(cost=c, **r))
        rows.append(dict(horizon=h, block=label, table="cost", thr=thr, delay=1, **{**r, "cost": c}))
    out(f"\ncost sweep (thr={thr}, delay=1):")
    out(tbl(recs, "cost").to_string())

    if len(g) and len(g) < 30:
        out("  ! fewer than 30 trades - numbers are not meaningful")


def main(cfg: Config, model: str) -> None:
    lines, rows = [], []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    data = load_data(cfg, verbose=False)
    close = data["close"].to_numpy()
    day_code, _ = pd.factorize(data.index.normalize())

    found = False
    for h in cfg.horizons:
        path = cfg.out_dir / f"preds_h{h}.parquet"
        if not path.exists():
            out(f"[backtest] missing {path.name} - run src.train first")
            continue
        found = True
        preds = pd.read_parquet(path)
        wf = preds[preds["split"] != "holdout"]
        ho = preds[preds["split"] == "holdout"]
        if len(wf):
            run_block(wf, data, day_code, close, h, "walk-forward folds", cfg, model, out, rows)
        if len(ho):
            run_block(ho, data, day_code, close, h, "HOLDOUT", cfg, model, out, rows)

    if found:
        out("\nNotes: gross/net are mean bps per trade; breakeven_cost = max cost per side "
            "that keeps net >= 0; sharpe is annualised from daily PnL (idle days = 0). "
            "Choose thresholds on walk-forward folds only, then check the holdout once.")
        pd.DataFrame(rows).to_csv(cfg.out_dir / "backtest.csv", index=False)
        (cfg.out_dir / "backtest.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nSaved: {cfg.out_dir / 'backtest.csv'}")


def main(cfg: Config, model: str, vol_q: float = 0.0) -> None:
    global VOL_OK, TAG
    lines, rows = [], []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    data = load_data(cfg, verbose=False)
    close = data["close"].to_numpy()
    day_code, _ = pd.factorize(data.index.normalize())

    VOL_OK, TAG = None, ""
    if vol_q > 0:
        vol = build_features(data, verbose=False)["vol_30"].astype("float64")
        cut = vol.rolling(7500, min_periods=1500).quantile(1 - vol_q)
        VOL_OK = (vol >= cut).to_numpy()
        TAG = f"_vol{int(round(vol_q * 100))}"
        out(f"[backtest] volatility filter ON: top {vol_q:.0%} of vol_30 vs trailing 7,500 bars "
            f"({VOL_OK.mean():.1%} of bars pass)")

    found = False
    for h in cfg.horizons:
        path = cfg.out_dir / f"preds_h{h}.parquet"
        if not path.exists():
            out(f"[backtest] missing {path.name} - run src.train first")
            continue
        found = True
        preds = pd.read_parquet(path)
        wf = preds[preds["split"] != "holdout"]
        ho = preds[preds["split"] == "holdout"]
        if len(wf):
            run_block(wf, data, day_code, close, h, "walk-forward folds", cfg, model, out, rows)
        if len(ho):
            run_block(ho, data, day_code, close, h, "HOLDOUT", cfg, model, out, rows)

    if found:
        out("\nNotes: gross/net are mean bps per trade; breakeven_cost = max cost per side "
            "that keeps net >= 0; sharpe is annualised from daily PnL (idle days = 0). "
            "Choose thresholds on walk-forward folds only, then check the holdout once.")
        pd.DataFrame(rows).to_csv(cfg.out_dir / f"backtest{TAG}.csv", index=False)
        (cfg.out_dir / f"backtest{TAG}.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nSaved: {cfg.out_dir / f'backtest{TAG}.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--logreg", action="store_true", help="use logreg predictions instead of lgb")
    ap.add_argument("--vol-q", type=float, default=0.0,
                    help="trade only the top fraction of volatile bars, e.g. 0.2 = top 20%%")
    a = ap.parse_args()
    main(get_config(a.mode), "logreg" if a.logreg else "lgb", a.vol_q)