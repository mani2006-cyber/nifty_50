# nifty_ml.src.config.py
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ON_KAGGLE = os.path.exists("/kaggle/input")
ROOT = Path(__file__).resolve().parents[1]

SMALL_FILE = "nifty_small.csv"
FULL_FILE = "nifty_full.csv"


def _find_data(filename: str) -> Path:
    """1) env var NIFTY_DATA_PATH wins. 2) Kaggle: search /kaggle/input. 3) Local: <root>/data/<filename>."""
    env = os.environ.get("NIFTY_DATA_PATH")
    if env:
        p = Path(env)
        if not p.exists():
            raise FileNotFoundError(f"NIFTY_DATA_PATH points to a missing file: {p}")
        return p
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(filename))
        if hits:
            return hits[0]
        found = [str(p) for p in Path("/kaggle/input").rglob("*") if p.is_file()][:20]
        raise FileNotFoundError(
            f"{filename} not found under /kaggle/input. Files seen: {found}. "
            f"Attach the dataset, or set NIFTY_DATA_PATH."
        )
    return ROOT / "data" / filename

@dataclass
class Config:
    mode: str                     # "small" | "full"
    data_path: Path
    out_dir: Path
    seed: int = 42

    # Market session (IST) - bars outside are dropped
    session_start: str = "09:15"
    session_end: str = "15:29"

    # Labels: direction of close[t+h] vs close[t]
    horizons: list = field(default_factory=lambda: [5, 1, 15, 30, 60])
    primary_horizon: int = 5
    label_dead_zone_bps: float = 0.0   # |ret| below this -> dropped from training (0 = keep all)

    # Validation (walk-forward, expanding window, time order only)
    n_folds: int = 5
    final_holdout_frac: float = 0.15   # last 15% of time never touched until the end
    purge_bars: int = 90               # gap between train end and test start (>= max horizon)

    # Backtest
    cost_bps_per_side: float = 1.0
    prob_threshold: float = 0.55       # long if p>thr, short if p<1-thr

    # LightGBM
    lgb_params: dict = field(default_factory=dict)
    n_estimators: int = 600
    early_stopping_rounds: int = 50


def get_config(mode: str = "small") -> Config:
    if mode not in ("small", "full"):
        raise ValueError("mode must be 'small' or 'full'")

    out_dir = (Path("/kaggle/working") if ON_KAGGLE else ROOT) / "outputs" / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    lgb_params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=31,
        min_data_in_leaf=500,
        feature_fraction=0.7,
        bagging_fraction=0.7,
        bagging_freq=1,
        lambda_l2=10.0,
        verbosity=-1,
        seed=42,
        n_jobs=-1,
    )

    if mode == "small":
        cfg = Config(
            mode=mode,
            data_path=_find_data(SMALL_FILE),
            out_dir=out_dir,
            n_folds=2,
            n_estimators=100,
            early_stopping_rounds=20,
            lgb_params={**lgb_params, "min_data_in_leaf": 50},
        )
    else:
        cfg = Config(
            mode=mode,
            data_path=_find_data(FULL_FILE),
            out_dir=out_dir,
            n_folds=5,
            n_estimators=1500,
            early_stopping_rounds=50,
            lgb_params=lgb_params,
        )

    assert cfg.purge_bars >= max(cfg.horizons), "purge_bars must be >= max horizon"
    return cfg


if __name__ == "__main__":
    import sys

    c = get_config(sys.argv[1] if len(sys.argv) > 1 else "small")
    print("ON_KAGGLE :", ON_KAGGLE)
    print("mode      :", c.mode)
    print("data_path :", c.data_path, "| exists:", c.data_path.exists())
    print("out_dir   :", c.out_dir)
    print("horizons  :", c.horizons, "| primary:", c.primary_horizon)
    print("folds     :", c.n_folds, "| purge:", c.purge_bars)