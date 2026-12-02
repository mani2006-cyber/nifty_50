# nifty_ml.run.py
from __future__ import annotations

import argparse
import sys
import time

sys.dont_write_bytecode = True

from src import backtest, evaluate
from src.config import get_config
from src.cv import make_splits, report
from src.cv import self_test as cv_test
from src.data import load_data
from src.features import build_features, check_no_lookahead
from src.labels import build_labels
from src.labels import self_test as labels_test
from src.train import run_training, summarize


def step(title: str):
    print(f"\n{'=' * 70}\n>> {title}\n{'=' * 70}")
    return time.time()


def done(t0: float) -> None:
    print(f"[time] {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["small", "full"], default="small")
    ap.add_argument("--final", action="store_true", help="also evaluate the untouched holdout")
    ap.add_argument("--skip-checks", action="store_true", help="skip leakage/consistency tests")
    ap.add_argument("--boot", type=int, default=200, help="bootstrap samples in evaluate")
    ap.add_argument("--model", choices=["lgb", "logreg"], default="lgb", help="model used in backtest")
    args = ap.parse_args()

    t_all = time.time()
    cfg = get_config(args.mode)
    print(f"mode={cfg.mode} | data={cfg.data_path} | out={cfg.out_dir}")

    t = step("1/6 data")
    data = load_data(cfg)
    done(t)

    if not args.skip_checks:
        t = step("2/6 safety checks")
        ok = check_no_lookahead(data)
        labels = build_labels(data, cfg, verbose=False)
        ok &= labels_test(data, labels, cfg)
        splits = make_splits(data.index, cfg)
        report(splits, data.index)
        ok &= cv_test(splits, data.index, cfg)
        done(t)
        if not ok:
            print("\nSafety check FAILED - stopping.")
            sys.exit(1)
    else:
        print("\n[skip] safety checks")

    t = step("3/6 train (baselines + LightGBM, walk-forward)" + (" + HOLDOUT" if args.final else ""))
    res = run_training(cfg, final=args.final)
    summarize(res)
    done(t)

    t = step("4/6 evaluate")
    evaluate.main(cfg, n_boot=args.boot)
    done(t)

    t = step("5/6 backtest")
    backtest.main(cfg, args.model)
    done(t)

    t = step("6/6 summary")
    print(f"Outputs in: {cfg.out_dir}")
    for f in sorted(cfg.out_dir.iterdir()):
        print(f"  {f.name:<32}{f.stat().st_size / 1024:>10,.0f} KB")
    print(f"\n[total time] {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()