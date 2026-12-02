# nifty_ml.src.cv.py
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config, get_config
from .data import load_data


@dataclass
class Split:
    name: str
    train: np.ndarray  # integer row positions
    test: np.ndarray


def make_splits(index: pd.DatetimeIndex, cfg: Config) -> dict:
    """Returns {"folds": [Split,...], "final": Split}. Positions refer to rows of the full frame."""
    assert index.is_monotonic_increasing
    codes, uniq = pd.factorize(index.normalize())  # day id per row, ascending
    n_days, n_rows = len(uniq), len(index)

    def span(day_ids: np.ndarray) -> tuple[int, int]:
        s = int(np.searchsorted(codes, day_ids[0], side="left"))
        e = int(np.searchsorted(codes, day_ids[-1], side="right"))
        return s, e

    n_hold = max(1, int(np.ceil(n_days * cfg.final_holdout_frac)))
    dev_days = np.arange(n_days - n_hold)
    hold_days = np.arange(n_days - n_hold, n_days)
    chunks = np.array_split(dev_days, cfg.n_folds + 1)

    folds = []
    for k in range(cfg.n_folds):
        te_s, te_e = span(chunks[k + 1])
        tr_end = te_s - cfg.purge_bars
        folds.append(Split(f"fold{k + 1}", np.arange(0, tr_end), np.arange(te_s, te_e)))

    h_s, _ = span(hold_days)
    final = Split("holdout", np.arange(0, h_s - cfg.purge_bars), np.arange(h_s, n_rows))
    return {"folds": folds, "final": final}


def self_test(splits: dict, index: pd.DatetimeIndex, cfg: Config) -> bool:
    ok = True
    allsp = splits["folds"] + [splits["final"]]

    for s in allsp:
        if len(s.train) == 0 or len(s.test) == 0:
            print(f"[cv] FAIL {s.name}: empty split")
            ok = False
            continue
        if s.train.max() >= s.test.min():
            print(f"[cv] FAIL {s.name}: train overlaps/after test")
            ok = False
        if s.test.min() - s.train.max() <= cfg.purge_bars:
            print(f"[cv] FAIL {s.name}: purge gap too small")
            ok = False
        if index[s.test[0]].normalize() == index[s.train[-1]].normalize():
            print(f"[cv] FAIL {s.name}: train and test share a day")
            ok = False

    # test blocks in order, non-overlapping
    for a, b in zip(allsp[:-1], allsp[1:]):
        if a.test.max() >= b.test.min():
            print(f"[cv] FAIL: test blocks {a.name} / {b.name} overlap or out of order")
            ok = False

    # holdout never inside any fold's train or test
    hold_start = splits["final"].test.min()
    for s in splits["folds"]:
        if s.test.max() >= hold_start or s.train.max() >= hold_start:
            print(f"[cv] FAIL: {s.name} touches the holdout")
            ok = False

    if ok:
        print("[cv] self-test PASSED")
    return ok


def report(splits: dict, index: pd.DatetimeIndex) -> None:
    print(f"\n{'split':<9}{'train rows':>12}  {'train range':<25}{'test rows':>10}  test range")
    for s in splits["folds"] + [splits["final"]]:
        tr = f"{index[s.train[0]].date()} -> {index[s.train[-1]].date()}"
        te = f"{index[s.test[0]].date()} -> {index[s.test[-1]].date()}"
        print(f"{s.name:<9}{len(s.train):>12,}  {tr:<25}{len(s.test):>10,}  {te}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "small"
    cfg = get_config(mode)
    data = load_data(cfg, verbose=False)
    sp = make_splits(data.index, cfg)
    report(sp, data.index)
    print()
    ok = self_test(sp, data.index, cfg)
    sys.exit(0 if ok else 1)