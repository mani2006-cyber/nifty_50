# nifty_ml.src.evaluate.py
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import Config, get_config

MODELS = ["lgb", "logreg"]


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _day_groups(index: pd.DatetimeIndex) -> list:
    codes, _ = pd.factorize(index.normalize())
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    return np.split(order, np.cumsum(counts)[:-1])


def _ci(a: np.ndarray) -> tuple:
    return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))


def eval_block(df: pd.DataFrame, h: int, label: str, n_boot: int, seed: int, out) -> None:
    y = df["y"].to_numpy()
    groups = _day_groups(df.index)
    nd = len(groups)
    out(f"\n=== h={h} | {label} | rows={len(df):,} | days={nd} ===")

    # 1. day-block bootstrap
    rng = np.random.default_rng(seed)
    P = {m: df[f"p_{m}"].to_numpy() for m in MODELS}
    aucs = {m: [] for m in MODELS}
    accs = {m: [] for m in MODELS}
    for _ in range(n_boot):
        pick = rng.integers(0, nd, nd)
        idx = np.concatenate([groups[i] for i in pick])
        yb = y[idx]
        for m in MODELS:
            pb = P[m][idx]
            aucs[m].append(fast_auc(yb, pb))
            accs[m].append(float(((pb > 0.5) == (yb == 1)).mean()))

    out(f"{'model':<8}{'AUC':>8}  {'95% CI':<17}{'ACC':>8}  {'95% CI':<17}verdict")
    for m in MODELS:
        auc, acc = fast_auc(y, P[m]), float(((P[m] > 0.5) == (y == 1)).mean())
        alo, ahi = _ci(np.array(aucs[m]))
        clo, chi = _ci(np.array(accs[m]))
        verdict = "above chance" if alo > 0.5 else "NOT distinguishable from chance"
        out(f"{m:<8}{auc:>8.4f}  [{alo:.4f},{ahi:.4f}]  {acc:>8.4f}  [{clo:.4f},{chi:.4f}]  {verdict}")

    # 2. deciles (lgb)
    p = P["lgb"]
    try:
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    except ValueError:
        bins = np.zeros(len(p), dtype=int)
    t = pd.DataFrame({"bin": bins, "p": p, "y": y, "ret_bps": df["ret"].to_numpy() * 1e4})
    dec = t.groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"),
                               up_frac=("y", "mean"), mean_ret_bps=("ret_bps", "mean"))
    out("\nlgb deciles (low prob -> high prob):")
    out(dec.round(4).to_string())
    if len(dec) > 1:
        out(f"top-minus-bottom mean ret: {dec['mean_ret_bps'].iloc[-1] - dec['mean_ret_bps'].iloc[0]:+.3f} bps | "
            f"Spearman(decile, ret) = {dec['mean_ret_bps'].reset_index(drop=True).corr(pd.Series(range(len(dec))), method='spearman'):+.2f}")

    # 3. time of day (lgb)
    mod = (df.index.hour * 60 + df.index.minute - (9 * 60 + 15)).to_numpy()
    out("\nlgb AUC by time of day:")
    for name, mask in [("open  (0-30m)", mod < 30),
                       ("mid   (30-345m)", (mod >= 30) & (mod < 345)),
                       ("close (345m+)", mod >= 345)]:
        if mask.sum() > 100:
            out(f"  {name:<16} n={int(mask.sum()):>9,}  AUC={fast_auc(y[mask], p[mask]):.4f}")

    # 4. stability over time (lgb)
    span_days = (df.index.max() - df.index.min()).days
    freq, tag = ("Y", "year") if span_days > 400 else ("M", "month")
    per = df.index.to_period(freq)
    rows = []
    for k in pd.unique(per):
        mask = np.asarray(per == k)
        if mask.sum() > 200:
            rows.append((str(k), int(mask.sum()), fast_auc(y[mask], p[mask])))
    if rows:
        out(f"\nlgb AUC per {tag}:")
        for k, n, a in rows:
            out(f"  {k:<8} n={n:>9,}  AUC={a:.4f}")
        pos = sum(a > 0.5 for _, _, a in rows)
        out(f"  periods with AUC>0.5: {pos}/{len(rows)}")


def main(cfg: Config, n_boot: int) -> None:
    lines = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    found = False
    for h in cfg.horizons:
        path = cfg.out_dir / f"preds_h{h}.parquet"
        if not path.exists():
            out(f"[evaluate] missing {path.name} - run src.train first")
            continue
        found = True
        preds = pd.read_parquet(path)
        wf = preds[preds["split"] != "holdout"]
        if len(wf):
            eval_block(wf, h, "walk-forward folds", n_boot, cfg.seed, out)
        ho = preds[preds["split"] == "holdout"]
        if len(ho):
            eval_block(ho, h, "HOLDOUT", n_boot, cfg.seed, out)

    if found:
        out("\nNote: 'above chance' means statistically separable from 0.5 AUC, "
            "NOT that it is profitable after costs. See src.backtest next.")
        (cfg.out_dir / "evaluation.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"\nSaved: {cfg.out_dir / 'evaluation.txt'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    main(cfg, n_boot=200 if mode == "small" else 300)