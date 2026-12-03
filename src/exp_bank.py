# nifty_ml.src.exp_bank.py
from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ON_KAGGLE, ROOT, Config, get_config
from .cv import make_splits
from .data import load_data
from .evaluate import _day_groups, fast_auc
from .features import build_features
from .labels import build_labels
from .train import _device, _fit_xgb

warnings.filterwarnings("ignore")
BANK_FILE = "NIFTY BANK_minute.csv"


def find_bank() -> Path:
    env = os.environ.get("BANK_DATA_PATH")
    if env:
        return Path(env)
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(BANK_FILE))
        if hits:
            return hits[0]
        raise FileNotFoundError(f"{BANK_FILE} not found under /kaggle/input. Attach the dataset.")
    return ROOT / "data" / BANK_FILE


def load_bank(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    print(f"[bank] {path.name}: {len(df):,} rows | {df.index.min()} -> {df.index.max()}")
    return df[["close"]]


def synth_bank(data: pd.DataFrame) -> pd.DataFrame:
    """FAKE data, only to smoke-test the code path locally."""
    rng = np.random.default_rng(0)
    c = data["close"] * np.exp(np.cumsum(rng.normal(0, 3e-4, len(data))))
    print("[bank] SYNTHETIC bank series - smoke test only, results are meaningless")
    return pd.DataFrame({"close": c}, index=data.index)


def build_cross(data: pd.DataFrame, bank: pd.DataFrame) -> pd.DataFrame:
    """All features use only data up to and including bar t."""
    idx = data.index
    bc = bank["close"].reindex(idx).ffill(limit=3)
    day = pd.Series(idx.normalize(), index=idx)
    lb, ln = np.log(bc), np.log(data["close"])

    f = pd.DataFrame(index=idx)
    for k in (1, 2, 3, 5, 10, 15, 30, 60):
        f[f"bank_ret_{k}"] = lb.diff(k)
    for k in (1, 5, 15, 60):
        f[f"rel_{k}"] = lb.diff(k) - ln.diff(k)
    ratio = lb - ln
    mu = ratio.rolling(375, min_periods=100).mean()
    sd = ratio.rolling(375, min_periods=100).std().replace(0, np.nan)
    f["ratio_z_375"] = (ratio - mu) / sd
    f["bank_ret_since_first"] = bc / bc.groupby(day).transform("first") - 1
    return f.replace([np.inf, -np.inf], np.nan).astype("float32")


def check_cross_lookahead(data: pd.DataFrame, bank: pd.DataFrame) -> bool:
    cut = len(data) * 2 // 3
    full = build_cross(data, bank).iloc[:cut]
    part = build_cross(data.iloc[:cut], bank)
    bad = [c for c in full.columns
           if not np.allclose(full[c].to_numpy(), part[c].to_numpy(), rtol=1e-4, atol=1e-6, equal_nan=True)]
    if bad:
        print(f"[bank] LOOKAHEAD LEAK in: {bad}")
        return False
    print(f"[bank] lookahead test PASSED ({full.shape[1]} features)")
    return True


def run(cfg: Config, horizons: list, synthetic: bool, n_boot: int = 300) -> pd.DataFrame:
    data = load_data(cfg, verbose=False)
    base = build_features(data)
    labels = build_labels(data, cfg, verbose=False)
    folds = make_splits(data.index, cfg)["folds"]

    bank = synth_bank(data) if synthetic else load_bank(find_bank())
    if not check_cross_lookahead(data, bank):
        raise SystemExit(1)
    cross = build_cross(data, bank)
    has = cross["bank_ret_60"].notna().to_numpy()
    print(f"[bank] usable bars: {has.sum():,} / {len(has):,} | "
          f"{data.index[has].min()} -> {data.index[has].max()}")

    XA = base.to_numpy(dtype="float32")
    colsA = list(base.columns)
    XB = np.hstack([XA, cross.to_numpy(dtype="float32")])
    colsB = colsA + list(cross.columns)
    device = _device()
    print(f"[bank] device={device}")

    small = cfg.mode == "small"
    min_te, min_tr = (3000, 3000) if small else (20000, 50000)
    rng = np.random.default_rng(cfg.seed)
    rows = []

    for h in horizons:
        y = labels[f"y_{h}"].to_numpy()
        ok = ~np.isnan(y) & has
        ys, pAs, pBs, ts = [], [], [], []
        used, aA, aB = [], [], []
        last_model = None
        print(f"\n===== h={h} =====")
        for sp in folds:
            tr, te = sp.train[ok[sp.train]], sp.test[ok[sp.test]]
            if len(te) < min_te or len(tr) < min_tr:
                print(f"  {sp.name}: skipped (train={len(tr):,}, test={len(te):,})")
                continue
            _, pA = _fit_xgb(XA, y, tr, te, cfg, colsA, device)
            mB, pB = _fit_xgb(XB, y, tr, te, cfg, colsB, device)
            last_model = mB
            a, b = fast_auc(y[te], pA), fast_auc(y[te], pB)
            aA.append(a); aB.append(b); used.append(sp.name)
            ys.append(y[te]); pAs.append(pA); pBs.append(pB); ts.append(data.index[te])
            print(f"  {sp.name}: n={len(te):,} | A={a:.4f} B={b:.4f} delta={b - a:+.4f}", flush=True)
        if not used:
            print("  no usable folds")
            continue

        yy, pA, pB = np.concatenate(ys), np.concatenate(pAs), np.concatenate(pBs)
        groups = _day_groups(pd.DatetimeIndex(np.concatenate([t.values for t in ts])))
        nd = len(groups)
        deltas = []
        for _ in range(n_boot):
            idx = np.concatenate([groups[i] for i in rng.integers(0, nd, nd)])
            deltas.append(fast_auc(yy[idx], pB[idx]) - fast_auc(yy[idx], pA[idx]))
        lo, hi = np.nanpercentile(deltas, [2.5, 97.5])
        dA, dB = fast_auc(yy, pA), fast_auc(yy, pB)
        verdict = "KEEP (CI>0 and >=+0.003)" if (lo > 0 and dB - dA >= 0.003) else "no clear gain"
        print(f"  folds={used} | pooled AUC A={dA:.4f} B={dB:.4f} delta={dB - dA:+.4f} "
              f"95% CI [{lo:+.4f},{hi:+.4f}] -> {verdict}")

        imp = pd.Series(last_model.get_score(importance_type="gain")).reindex(colsB).fillna(0.0)
        imp = (imp / imp.sum()).loc[list(cross.columns)].sort_values(ascending=False)
        print("  top cross features (last fold, share of gain):",
              ", ".join(f"{k}={v:.3f}" for k, v in imp.head(5).items()))
        rows.append(dict(horizon=h, folds=len(used), n_test=len(yy), auc_A=dA, auc_B=dB,
                         delta=dB - dA, ci_lo=lo, ci_hi=hi, verdict=verdict))

    res = pd.DataFrame(rows)
    res.to_csv(cfg.out_dir / "exp_bank.csv", index=False)
    print("\n--- summary ---")
    print(res.round(4).to_string(index=False))
    print(f"\nSaved: {cfg.out_dir / 'exp_bank.csv'}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--h", type=int, nargs="+", default=[1, 5, 15])
    ap.add_argument("--synthetic", action="store_true", help="fake bank series for a local smoke test")
    a = ap.parse_args()
    run(get_config(a.mode), a.h, a.synthetic)