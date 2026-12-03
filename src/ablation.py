# nifty_ml.src.ablation.py
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import Config, get_config
from .cv import make_splits
from .data import load_data
from .features import build_features
from .labels import build_labels
from .train import _fit_lgb

warnings.filterwarnings("ignore")

GROUPS = {
    "ret": ["ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_15", "ret_30", "ret_60"],
    "candle": ["body", "upper_wick", "lower_wick", "range_pct", "close_pos"],
    "vol": ["vol_5", "vol_15", "vol_30", "vol_60", "vol_ratio_5_30", "vol_ratio_15_60",
            "parkinson_15", "parkinson_60"],
    "trend": ["c_ema_10", "c_ema_30", "c_ema_60", "c_ema_120", "ema_10_30", "macd", "macd_hist",
              "rsi_14", "boll_z_20", "stoch_k_14", "dist_hi_30", "dist_hi_60", "dist_lo_30",
              "dist_lo_60"],
    "day": ["ret_since_open", "dist_day_high", "dist_day_low", "day_range_so_far", "gap_open",
            "ret_from_prev_close", "prev_day_ret", "prev_day_range"],
    "time": ["min_of_day", "min_to_close", "tod_sin", "tod_cos", "dow"],
}


def make_variants(all_cols: list) -> dict:
    flat = sum(GROUPS.values(), [])
    if set(flat) != set(all_cols) or len(flat) != len(set(flat)):
        raise ValueError(f"GROUPS mismatch. missing={set(all_cols) - set(flat)} "
                         f"extra={set(flat) - set(all_cols)}")

    def drop(*names):
        rm = set(sum((GROUPS[n] for n in names), []))
        return [c for c in all_cols if c not in rm]

    def only(*names):
        keep = set(sum((GROUPS[n] for n in names), []))
        return [c for c in all_cols if c in keep]

    v = {"all": list(all_cols)}
    for n in GROUPS:
        v[f"drop_{n}"] = drop(n)
    v["drop_day_time"] = drop("day", "time")      # technical features only
    v["only_time"] = only("time")
    v["only_day_time"] = only("day", "time")
    return v


def run(cfg: Config, horizons: list) -> pd.DataFrame:
    data = load_data(cfg, verbose=False)
    feats = build_features(data)
    labels = build_labels(data, cfg, verbose=False)
    folds = make_splits(data.index, cfg)["folds"]

    all_cols = list(feats.columns)
    col_idx = {c: i for i, c in enumerate(all_cols)}
    X_all = feats.to_numpy(dtype="float32")
    variants = make_variants(all_cols)

    rows = []
    for h in horizons:
        y = labels[f"y_{h}"].to_numpy()
        valid = ~np.isnan(y)
        print(f"\n===== ablation h={h} | {len(folds)} folds | {len(variants)} variants =====")
        for name, cols in variants.items():
            Xv = X_all[:, [col_idx[c] for c in cols]]
            t0 = time.time()
            aucs = []
            for sp in folds:
                tr = sp.train[valid[sp.train]]
                te = sp.test[valid[sp.test]]
                model = _fit_lgb(Xv, y, tr, cfg, cols)
                p = model.predict(Xv[te], num_iteration=model.best_iteration)
                aucs.append(float(roc_auc_score(y[te], p)))
            rows.append(dict(horizon=h, variant=name, n_feat=len(cols),
                             auc=float(np.mean(aucs)), secs=time.time() - t0,
                             **{f"f{i + 1}": a for i, a in enumerate(aucs)}))
            print(f"h={h} {name:<14} n_feat={len(cols):>2} auc={np.mean(aucs):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, cfg: Config) -> None:
    lines = []
    for h, g in df.groupby("horizon"):
        fcols = [c for c in g.columns if c.startswith("f") and c[1:].isdigit()]
        base = g[g["variant"] == "all"].iloc[0]
        t = g.copy()
        t["delta_vs_all"] = t["auc"] - base["auc"]
        t["folds_worse"] = [int((r[fcols].astype(float).values < base[fcols].astype(float).values).sum())
                            for _, r in t.iterrows()]
        t = t.sort_values("auc", ascending=False)[["variant", "n_feat", "auc", "delta_vs_all", "folds_worse"]]
        lines.append(f"\n--- h={h} ablation (mean walk-forward AUC; folds_worse = folds where "
                     f"AUC < 'all' out of {len(fcols)}) ---")
        lines.append(t.round(4).to_string(index=False))
    lines.append("\nRead: a large negative delta for drop_X (worse in most folds) means group X carries signal. "
                 "A high AUC for only_day_time means the edge is mostly calendar/time-of-day effects.")
    text = "\n".join(lines)
    print(text)
    df.to_csv(cfg.out_dir / "ablation.csv", index=False)
    (cfg.out_dir / "ablation.txt").write_text(text, encoding="utf-8")
    print(f"\nSaved: {cfg.out_dir / 'ablation.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--h", type=int, nargs="+", default=None, help="horizons, default = primary (5)")
    a = ap.parse_args()
    cfg = get_config(a.mode)
    res = run(cfg, a.h or [cfg.primary_horizon])
    summarize(res, cfg)