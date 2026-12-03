# nifty_ml.src.improve.py
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from .config import Config, get_config
from .cv import make_splits
from .data import load_data
from .evaluate import _day_groups, fast_auc
from .features import build_features
from .final_train import ROUNDS
from .labels import build_labels
from .train import _device

warnings.filterwarnings("ignore")
OPEN_MIN = 9 * 60 + 15


# ---------------------------------------------------------------- new features
def build_extra(df: pd.DataFrame) -> pd.DataFrame:
    """Trailing-only extra features (no future data)."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    d = pd.Series(df.index.normalize(), index=df.index)
    first_bar = d.ne(d.shift(1))
    logc = np.log(c)
    r1 = logc.diff()
    r1i = r1.where(~first_bar)
    vol30 = r1i.rolling(30, min_periods=15).std().replace(0, np.nan)

    f = pd.DataFrame(index=df.index)

    # 1. volatility-scaled returns (comparable across calm and wild regimes)
    for k in (1, 5, 15, 30, 60):
        f[f"zret_{k}"] = logc.diff(k) / (vol30 * np.sqrt(k))

    # 2. individual lagged 1-minute z-returns (the raw short-term memory)
    z1 = r1i / vol30
    for k in range(1, 11):
        f[f"z1_lag{k}"] = z1.shift(k - 1)

    # 3. previous-day levels and multi-day context (all shifted by one day)
    day_close = c.groupby(d).last()
    day_hi = h.groupby(d).max()
    day_lo = l.groupby(d).min()
    prev_hi = d.map(day_hi.shift(1))
    prev_lo = d.map(day_lo.shift(1))
    prev_close = d.map(day_close.shift(1))
    f["dist_prev_hi"] = c / prev_hi - 1
    f["dist_prev_lo"] = c / prev_lo - 1
    f["pos_in_prev_range"] = (c - prev_lo) / (prev_hi - prev_lo).replace(0, np.nan)
    dret = np.log(day_close).diff()
    f["ret_5d"] = d.map(np.log(day_close).diff(5).shift(1))
    f["ret_20d"] = d.map(np.log(day_close).diff(20).shift(1))
    f["vol_20d"] = d.map(dret.rolling(20, min_periods=10).std().shift(1))
    f["c_vs_prev_close_z"] = (c / prev_close - 1) / f["vol_20d"]

    # 4. intraday seasonality: mean 1-min return at this minute over PREVIOUS days only
    mod = df.index.hour * 60 + df.index.minute - OPEN_MIN
    r1f = r1i.fillna(0.0)
    g = r1f.groupby(mod)
    cnt = g.cumcount()
    prev_mean = (g.cumsum() - r1f) / cnt.replace(0, np.nan)
    f["season_mean_1m"] = prev_mean.rolling(15, min_periods=5).sum() * 1e4  # next-15-min-ish drift prior

    return f.replace([np.inf, -np.inf], np.nan).astype("float32")


def check_extra_no_lookahead(df: pd.DataFrame) -> bool:
    cut = len(df) * 2 // 3
    full = build_extra(df).iloc[:cut]
    part = build_extra(df.iloc[:cut])
    bad = [c for c in full.columns
           if not np.allclose(full[c].to_numpy(), part[c].to_numpy(), rtol=1e-3, atol=1e-5, equal_nan=True)]
    if bad:
        print(f"[improve] LOOKAHEAD LEAK in extra features: {bad}")
        return False
    print(f"[improve] extra-feature lookahead test PASSED ({full.shape[1]} features)")
    return True


# ---------------------------------------------------------------- model
def fit_predict(X, y, tr, te, cfg: Config, cols, device, h, seeds, weights=None):
    import xgboost as xgb
    rounds = 100 if cfg.mode == "small" else ROUNDS[h]
    dtr = xgb.DMatrix(X[tr], label=y[tr], weight=weights, feature_names=cols)
    dte = xgb.DMatrix(X[te], feature_names=cols)
    ps = []
    for s in range(seeds):
        params = dict(objective="binary:logistic", eta=0.03, max_depth=6, min_child_weight=100,
                      subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0, tree_method="hist",
                      device=device, seed=cfg.seed + s)
        ps.append(xgb.train(params, dtr, num_boost_round=rounds).predict(dte))
    return np.mean(ps, axis=0)


def recency_weights(days: np.ndarray, half_life_years: float) -> np.ndarray:
    age = (days.max() - days) / np.timedelta64(1, "D") / 365.25
    return (0.5 ** (age / half_life_years)).astype("float32")


# ---------------------------------------------------------------- main
def main(cfg: Config, horizons, seeds: int, half_life: float, n_boot: int) -> None:
    data = load_data(cfg, verbose=False)
    base = build_features(data)
    if not check_extra_no_lookahead(data):
        raise SystemExit("stop: fix leakage first")
    extra = build_extra(data)
    labels = build_labels(data, cfg, verbose=False)
    splits = make_splits(data.index, cfg)
    folds = splits["folds"]            # holdout is NOT touched here
    device = _device()
    days = data.index.normalize().to_numpy()

    sets = {
        "base": (base.columns.tolist(), False),
        "feat": (base.columns.tolist() + extra.columns.tolist(), False),
        "rec": (base.columns.tolist(), True),
        "feat_rec": (base.columns.tolist() + extra.columns.tolist(), True),
    }
    allf = pd.concat([base, extra], axis=1)
    print(f"[improve] device={device} seeds={seeds} half_life={half_life}y horizons={horizons} (folds only)")

    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    summary = []
    for h in horizons:
        y_full = labels[f"y_{h}"].to_numpy()
        valid = ~np.isnan(y_full)
        frames = []
        print(f"\n===== horizon h={h} =====")
        for sp in folds:
            tr, te = sp.train[valid[sp.train]], sp.test[valid[sp.test]]
            out = pd.DataFrame({"split": sp.name, "y": y_full[te]}, index=data.index[te])
            for name, (cols, use_w) in sets.items():
                X = allf[cols].to_numpy(dtype="float32")
                w = recency_weights(days[tr], half_life) if use_w else None
                out[f"p_{name}"] = fit_predict(X, y_full, tr, te, cfg, cols, device, h, seeds, w)
            frames.append(out)
            print(f"  {sp.name}: " + " | ".join(f"{n}={fast_auc(out['y'].to_numpy(), out[f'p_{n}'].to_numpy()):.4f}"
                                                  for n in sets) + f"  ({time.time() - t0:.0f}s)", flush=True)
        P = pd.concat(frames)
        P.to_parquet(cfg.out_dir / f"preds_imp_h{h}.parquet")

        y = P["y"].to_numpy()
        groups = _day_groups(P.index)
        nd = len(groups)
        pb = {n: P[f"p_{n}"].to_numpy() for n in sets}
        diffs = {n: [] for n in sets if n != "base"}
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, nd, nd)])
            ab = fast_auc(y[idx], pb["base"][idx])
            for n in diffs:
                diffs[n].append(fast_auc(y[idx], pb[n][idx]) - ab)
        a0 = fast_auc(y, pb["base"])
        print(f"\n  pooled AUC base={a0:.4f}")
        for n in diffs:
            g = fast_auc(y, pb[n]) - a0
            lo, hi = np.nanpercentile(diffs[n], [2.5, 97.5])
            keep = lo > 0 and g >= 0.002
            summary.append(dict(horizon=h, variant=n, auc=a0 + g, gain=g, ci_lo=lo, ci_hi=hi,
                                verdict="KEEP" if keep else "no clear gain"))
            print(f"  {n:<9} AUC={a0 + g:.4f} gain={g:+.4f} [{lo:+.4f},{hi:+.4f}] -> {'KEEP' if keep else 'no clear gain'}")

        # confident-subset accuracy for the best variant (coverage fixed, not tuned)
        best = max(sets, key=lambda n: fast_auc(y, pb[n]))
        p = pb[best]
        conf = np.abs(p - 0.5)
        print(f"\n  confident-subset accuracy, variant={best} (pooled walk-forward folds)")
        print(f"  {'coverage':>9} {'n':>8} {'accuracy':>9} {'95% CI':>17}")
        for cov in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02):
            m = conf >= np.quantile(conf, 1 - cov)
            acc = ((p[m] > 0.5) == (y[m] == 1)).mean()
            se = np.sqrt(acc * (1 - acc) / m.sum()) * 3   # x3: inflate for minute-level autocorrelation
            print(f"  {cov:>9.0%} {m.sum():>8,} {acc:>9.4f} [{acc - 1.96 * se:.4f},{acc + 1.96 * se:.4f}]")

    pd.DataFrame(summary).to_csv(cfg.out_dir / "improve_summary.csv", index=False)
    print(f"\nSaved: {cfg.out_dir / 'improve_summary.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--half-life", type=float, default=2.0, help="recency half-life in years")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    cfg = get_config(a.mode)
    main(cfg, a.horizons, a.seeds, a.half_life, a.boot)