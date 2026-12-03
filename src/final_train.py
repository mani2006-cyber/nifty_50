# nifty_ml.src.final_train.py
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config, get_config
from .cv import make_splits
from .data import load_data
from .features import build_features
from .labels import build_labels
from .train import MODELS, _device, _metrics, summarize

warnings.filterwarnings("ignore")
ROUNDS = {1: 400, 5: 200, 15: 120}   # fixed tree counts, from walk-forward early-stopping results


def fit_xgb_fixed(Xv, y, tr, te, cfg: Config, cols: list, device: str, h: int, seeds: int):
    """Fixed trees, no early stopping, `seeds` models averaged. Returns (last_model, probs, mean gain)."""
    import xgboost as xgb
    rounds = 100 if cfg.mode == "small" else ROUNDS[h]
    dtr = xgb.DMatrix(Xv[tr], label=y[tr], feature_names=cols)
    dte = xgb.DMatrix(Xv[te], feature_names=cols)
    ps, imps, last = [], [], None
    for s in range(seeds):
        params = dict(objective="binary:logistic", eta=0.03, max_depth=6, min_child_weight=100,
                      subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0, tree_method="hist",
                      device=device, seed=cfg.seed + s)
        last = xgb.train(params, dtr, num_boost_round=rounds)
        ps.append(last.predict(dte))
        imps.append(pd.Series(last.get_score(importance_type="gain")).reindex(cols).fillna(0.0))
    return last, np.mean(ps, axis=0), pd.concat(imps, axis=1).mean(axis=1)


def run(cfg: Config, final: bool, seeds: int) -> pd.DataFrame:
    data = load_data(cfg, verbose=False)
    feats = build_features(data)
    labels = build_labels(data, cfg, verbose=False)
    splits = make_splits(data.index, cfg)
    todo = list(splits["folds"]) + ([splits["final"]] if final else [])

    cols = list(feats.columns)
    Xv = feats.to_numpy(dtype="float32")
    ret1 = feats["ret_1"].to_numpy()
    device = _device()
    horizons = [h for h in cfg.horizons if h in ROUNDS]
    print(f"[final] device={device} | seeds={seeds} | horizons={horizons} | holdout={'YES' if final else 'no'}")

    all_metrics, importance = [], []
    t0 = time.time()
    for h in horizons:
        y_full = labels[f"y_{h}"].to_numpy()
        r_full = labels[f"ret_{h}"].to_numpy()
        valid = ~np.isnan(y_full)
        pred_frames = []
        print(f"\n===== horizon h={h} =====")

        for sp in todo:
            tr = sp.train[valid[sp.train]]
            te = sp.test[valid[sp.test]]
            ytr, yte = y_full[tr], y_full[te]

            preds = {}
            preds["always_up"] = np.full(len(te), ytr.mean())
            preds["prev_dir"] = np.where(ret1[te] > 0, 1.0, np.where(ret1[te] < 0, 0.0, 0.5))
            lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(C=0.1, max_iter=500))
            lr.fit(Xv[tr], ytr)
            preds["logreg"] = lr.predict_proba(Xv[te])[:, 1]

            model, preds["lgb"], imp = fit_xgb_fixed(Xv, y_full, tr, te, cfg, cols, device, h, seeds)
            n_trees = 100 if cfg.mode == "small" else ROUNDS[h]

            for name in MODELS:
                m = _metrics(yte, preds[name])
                all_metrics.append(dict(horizon=h, split=sp.name, model=name, backend="xgbfix",
                                        n_test=len(te), best_iter=n_trees if name == "lgb" else np.nan, **m))
            importance.append(imp.rename(f"{h}_{sp.name}"))
            pred_frames.append(pd.DataFrame(
                {"split": sp.name, "y": yte, "ret": r_full[te], **{f"p_{k}": v for k, v in preds.items()}},
                index=data.index[te]))

            if sp.name == "holdout":
                model.save_model(str(cfg.out_dir / f"xgbfix_h{h}_final.json"))

            lg = [r for r in all_metrics if r["horizon"] == h and r["split"] == sp.name and r["model"] == "lgb"][0]
            print(f"  {sp.name:<8} n={len(te):>7,} | xgbfix auc={lg['auc']:.4f} acc={lg['acc']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

        pd.concat(pred_frames).to_parquet(cfg.out_dir / f"preds_h{h}.parquet")

    mdf = pd.DataFrame(all_metrics)
    mdf.to_csv(cfg.out_dir / "metrics.csv", index=False)
    pd.concat(importance, axis=1).mean(axis=1).sort_values(ascending=False).to_csv(
        cfg.out_dir / "feature_importance.csv", header=["gain"])
    return mdf


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = args[0] if args else "small"
    final = "--final" in sys.argv
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 3
    cfg = get_config(mode)
    summarize(run(cfg, final, seeds))
    print(f"\nSaved to: {cfg.out_dir}")