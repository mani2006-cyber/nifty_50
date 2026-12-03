# nifty_ml.src.dl_data.py
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config, get_config
from .cv import make_splits, report
from .data import load_data
from .features import build_features
from .labels import build_labels

SEQ_LEN = 60
DL_HORIZONS = [1, 5, 15]
SESSION_MINUTES = 375
OPEN_MIN = 9 * 60 + 15
SEQ_COLS = ["r1_z", "range_rel", "close_pos", "body_rel", "tod_sin", "tod_cos"]
STATIC_COLS = ["ret_since_open", "dist_day_high", "dist_day_low", "day_range_so_far", "gap_open",
               "ret_from_prev_close", "prev_day_ret", "prev_day_range",
               "min_of_day", "min_to_close", "tod_sin", "tod_cos", "dow"]


@dataclass
class DLData:
    index: pd.DatetimeIndex
    seq: np.ndarray         # (N, 6)  per-bar features
    static: np.ndarray      # (N, 13) day-context features, standardized
    day_start: np.ndarray   # (N,)    position of the first bar of each sample's day
    y: np.ndarray           # (N, H)  1/0, NaN where unlabeled
    ret: np.ndarray         # (N, H)  forward log return
    horizons: list
    splits: dict
    stats: tuple            # (mean, std) used to standardize static features


def build_seq(df: pd.DataFrame) -> np.ndarray:
    """Per-bar features. Every normaliser uses only PAST bars (shifted by one)."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    day = pd.Series(df.index.normalize(), index=df.index)
    first = day.ne(day.shift(1))

    r1 = np.log(c).diff().where(~first)                       # intraday return (no overnight jump)
    sd = r1.rolling(375, min_periods=60).std().shift(1)
    r1_z = (r1 / sd.replace(0, np.nan)).clip(-8, 8)

    rg = np.log(h / l)
    rg_mean = rg.rolling(375, min_periods=60).mean().shift(1)
    range_rel = (rg / rg_mean.replace(0, np.nan)).clip(0, 8)

    span = (h - l).replace(0, np.nan)
    close_pos = (c - l) / span - 0.5
    body_rel = ((c - o) / span).clip(-1, 1)

    mod = np.asarray(df.index.hour * 60 + df.index.minute - OPEN_MIN)
    out = pd.DataFrame({
        "r1_z": r1_z, "range_rel": range_rel.fillna(1.0), "close_pos": close_pos, "body_rel": body_rel,
        "tod_sin": np.sin(2 * np.pi * mod / SESSION_MINUTES),
        "tod_cos": np.cos(2 * np.pi * mod / SESSION_MINUTES),
    }, index=df.index)[SEQ_COLS]
    return out.fillna(0.0).to_numpy(dtype="float32")


def build_arrays(df: pd.DataFrame, stats=None):
    seq = build_seq(df)
    feats = build_features(df, verbose=False)
    st = feats[STATIC_COLS].to_numpy(dtype="float64")
    if stats is None:
        n_fit = max(1000, int(0.14 * len(df)))               # inside every training set
        mu = np.nanmean(st[:n_fit], axis=0)
        sd = np.nanstd(st[:n_fit], axis=0)
        sd[sd < 1e-12] = 1.0
        stats = (mu, sd)
    mu, sd = stats
    st = np.clip(np.nan_to_num((st - mu) / sd, nan=0.0), -10, 10).astype("float32")

    codes, _ = pd.factorize(df.index.normalize())
    first_pos = np.r_[0, np.flatnonzero(np.diff(codes) != 0) + 1]
    day_start = first_pos[codes].astype(np.int64)
    return seq, st, day_start, stats


def make_windows(seq: np.ndarray, day_start: np.ndarray, idx: np.ndarray, L: int = SEQ_LEN) -> np.ndarray:
    """(len(idx), L, F+1): the last L bars ending at idx. Bars of earlier days are zeroed;
    the last channel is a valid mask (1 = bar belongs to the same day)."""
    pos = idx[:, None] + np.arange(-L + 1, 1)[None, :]
    valid = pos >= day_start[idx][:, None]
    pos = np.clip(pos, 0, len(seq) - 1)
    w = seq[pos] * valid[..., None]
    return np.concatenate([w, valid[..., None].astype(np.float32)], axis=-1).astype(np.float32)


def build_dl_data(cfg: Config, df: pd.DataFrame | None = None) -> DLData:
    assert all(h in cfg.horizons for h in DL_HORIZONS), "config.horizons must include 1, 5, 15"
    if df is None:
        df = load_data(cfg, verbose=False)
    seq, static, day_start, stats = build_arrays(df)
    labels = build_labels(df, cfg, verbose=False)
    y = np.stack([labels[f"y_{h}"].to_numpy() for h in DL_HORIZONS], axis=1).astype("float32")
    ret = np.stack([labels[f"ret_{h}"].to_numpy() for h in DL_HORIZONS], axis=1).astype("float32")
    splits = make_splits(df.index, cfg)
    return DLData(df.index, seq, static, day_start, y, ret, list(DL_HORIZONS), splits, stats)


def self_test(df: pd.DataFrame, d: DLData) -> bool:
    ok = True
    rng = np.random.default_rng(0)
    N = len(df)

    # 1. no look-ahead: arrays for early rows must not change when later rows are removed
    cut = N * 2 // 3
    seq_p, st_p, ds_p, _ = build_arrays(df.iloc[:cut], stats=d.stats)
    for name, a, b in [("seq", d.seq[:cut], seq_p), ("static", d.static[:cut], st_p)]:
        if not np.allclose(a, b, rtol=1e-4, atol=1e-5, equal_nan=True):
            print(f"[dl_data] FAIL: look-ahead in {name} features")
            ok = False
    if not np.array_equal(d.day_start[:cut], ds_p):
        print("[dl_data] FAIL: day_start changes with future rows")
        ok = False

    # 2. windows contain only past bars of the same day
    idx = rng.choice(np.arange(SEQ_LEN, N), size=min(2000, N - SEQ_LEN), replace=False)
    W = make_windows(d.seq, d.day_start, idx)
    n_valid = np.minimum(SEQ_LEN, idx - d.day_start[idx] + 1)
    if not np.array_equal(W[..., -1].sum(axis=1).astype(int), n_valid):
        print("[dl_data] FAIL: valid-mask count mismatch")
        ok = False
    for i in rng.choice(len(idx), size=min(300, len(idx)), replace=False):
        t, nv = idx[i], n_valid[i]
        if not np.allclose(W[i, SEQ_LEN - nv:, :-1], d.seq[t - nv + 1: t + 1]):
            print("[dl_data] FAIL: window content mismatch")
            ok = False
            break
        if nv < SEQ_LEN and np.abs(W[i, : SEQ_LEN - nv, :]).max() > 0:
            print("[dl_data] FAIL: previous-day bars not zeroed")
            ok = False
            break

    # 3. labels match a manual recompute
    c = df["close"].to_numpy()
    for j, h in enumerate(d.horizons):
        pos = np.flatnonzero(~np.isnan(d.y[:, j]))
        pick = rng.choice(pos, size=min(2000, len(pos)), replace=False)
        if not np.array_equal((c[pick + h] > c[pick]).astype("float32"), d.y[pick, j]):
            print(f"[dl_data] FAIL: label mismatch h={h}")
            ok = False

    if ok:
        print("[dl_data] self-test PASSED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    df = load_data(cfg, verbose=False)
    d = build_dl_data(cfg, df)

    N = len(df)
    print(f"[dl_data] rows={N:,} | seq {d.seq.shape} | static {d.static.shape} | "
          f"y {d.y.shape} | memory {(d.seq.nbytes + d.static.nbytes + d.y.nbytes + d.ret.nbytes) / 1e6:.0f} MB")
    full_win = (np.arange(N) - d.day_start + 1 >= SEQ_LEN).mean()
    print(f"[dl_data] samples with a full {SEQ_LEN}-bar same-day window: {full_win:.1%}")
    print("\n[dl_data] per-bar feature mean/std:")
    print(pd.DataFrame({"mean": d.seq.mean(0), "std": d.seq.std(0)}, index=SEQ_COLS).round(3).to_string())
    n_fit = max(1000, int(0.14 * N))
    print("\n[dl_data] static features (standardized on first 14%): mean/std over all rows")
    print(pd.DataFrame({"mean": d.static.mean(0), "std": d.static.std(0)},
                       index=STATIC_COLS).round(3).to_string())
    print("\n[dl_data] labels:")
    for j, h in enumerate(d.horizons):
        v = d.y[:, j][~np.isnan(d.y[:, j])]
        print(f"  h={h:>2}: labeled {len(v):,} | up={v.mean():.4f}")
    report(d.splits, d.index)
    print()
    sys.exit(0 if self_test(df, d) else 1)