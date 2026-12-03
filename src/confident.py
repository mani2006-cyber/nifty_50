# nifty_ml.src.confident.py
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import get_config
from .evaluate import _day_groups

COVERAGES = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02)


def _stats(y, p, ret, cut, index, rng, n_boot):
    m = np.abs(p - 0.5) >= cut
    if m.sum() < 200:
        return None
    yy, pp, rr, idx = y[m], p[m], ret[m], index[m]
    hit = ((pp > 0.5) == (yy == 1)).astype(float)
    gross = np.where(pp > 0.5, 1.0, -1.0) * rr * 1e4
    groups = _day_groups(idx)
    nd = len(groups)
    accs = []
    for _ in range(n_boot):
        s = np.concatenate([groups[i] for i in rng.integers(0, nd, nd)])
        accs.append(hit[s].mean())
    lo, hi = np.nanpercentile(accs, [2.5, 97.5])
    return dict(n=int(m.sum()), cover=m.mean(), acc=hit.mean(), lo=lo, hi=hi, gross_bps=np.nanmean(gross))


def main(cfg, horizons, n_boot):
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for h in horizons:
        path = cfg.out_dir / f"preds_h{h}.parquet"
        if not path.exists():
            print(f"[confident] h={h}: {path.name} missing - run: python -m src.final_train full --final --seeds 3")
            continue
        P = pd.read_parquet(path).dropna(subset=["y", "p_lgb", "ret"])
        wf, ho = P[P["split"] != "holdout"], P[P["split"] == "holdout"]
        if ho.empty:
            print(f"[confident] h={h}: no holdout rows in preds (run final_train with --final)")
            continue
        conf_wf = np.abs(wf["p_lgb"].to_numpy() - 0.5)
        print(f"\n===== h={h} | cutoffs fixed on walk-forward folds, then applied to the holdout =====")
        print(f"{'target cov':>10} {'cutoff':>8} | {'folds acc [95% CI]':>26} {'cov':>6} | "
              f"{'HOLDOUT acc [95% CI]':>28} {'cov':>6} {'n':>8} {'gross bps':>10}")
        for cov in COVERAGES:
            cut = 0.0 if cov >= 1.0 else float(np.quantile(conf_wf, 1 - cov))
            a = _stats(wf["y"].to_numpy(), wf["p_lgb"].to_numpy(), wf["ret"].to_numpy(), cut, wf.index, rng, n_boot)
            b = _stats(ho["y"].to_numpy(), ho["p_lgb"].to_numpy(), ho["ret"].to_numpy(), cut, ho.index, rng, n_boot)
            if a is None or b is None:
                print(f"{cov:>10.0%} {cut:>8.4f} | too few rows")
                continue
            print(f"{cov:>10.0%} {cut:>8.4f} | {a['acc']:.4f} [{a['lo']:.4f},{a['hi']:.4f}] {a['cover']:>6.1%} | "
                  f"{b['acc']:.4f} [{b['lo']:.4f},{b['hi']:.4f}] {b['cover']:>6.1%} {b['n']:>8,} {b['gross_bps']:>10.2f}")
            rows.append(dict(horizon=h, target_cov=cov, cutoff=cut,
                             **{f"wf_{k}": v for k, v in a.items()}, **{f"ho_{k}": v for k, v in b.items()}))
    pd.DataFrame(rows).to_csv(cfg.out_dir / "confident.csv", index=False)
    print(f"\nSaved: {cfg.out_dir / 'confident.csv'}")
    print("Note: gross bps is per selected bar, before costs; overlapping bars are not independent trades.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--horizons", type=int, nargs="+", default=[5, 15])
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    main(get_config(a.mode), a.horizons, a.boot)