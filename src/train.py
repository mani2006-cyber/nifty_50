# nifty_ml.src.train.py
from __future__ import annotations

import sys
import warnings
import shutil

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config, get_config
from .cv import make_splits
from .data import load_data
from .features import build_features
from .labels import build_labels

warnings.filterwarnings("ignore", category=UserWarning)
MODELS = ["always_up", "prev_dir", "logreg", "lgb"]
VAL_FRAC = 0.15


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(
        acc=float(((p > 0.5) == (y == 1)).mean()),
        auc=float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        logloss=float(log_loss(y, p, labels=[0, 1])),
    )


def _fit_lgb(Xv, y, tr, cfg: Config, cols: list):
    """Fit on early part of train, early-stop on the last VAL_FRAC (with purge gap)."""
    n_val = int(len(tr) * VAL_FRAC)
    fit_idx = tr[: len(tr) - n_val - cfg.purge_bars]
    val_idx = tr[len(tr) - n_val:]
    dtr = lgb.Dataset(Xv[fit_idx], label=y[fit_idx], feature_name=cols)
    dva = lgb.Dataset(Xv[val_idx], label=y[val_idx], reference=dtr)
    model = lgb.train(
        cfg.lgb_params,
        dtr,
        num_boost_round=cfg.n_estimators,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False),
                   lgb.log_evaluation(0)],
    )
    return model

def _device() -> str:
    return "cuda" if shutil.which("nvidia-smi") else "cpu"


def _fit_xgb(Xv, y, tr, te, cfg: Config, cols: list, device: str):
    """XGBoost (GPU if available). Same early-stopping scheme as _fit_lgb. Returns (model, probs for te)."""
    import xgboost as xgb
    n_val = int(len(tr) * VAL_FRAC)
    fit_idx = tr[: len(tr) - n_val - cfg.purge_bars]
    val_idx = tr[len(tr) - n_val:]
    dtr = xgb.DMatrix(Xv[fit_idx], label=y[fit_idx], feature_names=cols)
    dva = xgb.DMatrix(Xv[val_idx], label=y[val_idx], feature_names=cols)
    params = dict(objective="binary:logistic", eval_metric="auc", eta=0.03, max_depth=6,
                  min_child_weight=100, subsample=0.7, colsample_bytree=0.7, reg_lambda=10.0,
                  tree_method="hist", device=device, seed=cfg.seed)
    model = xgb.train(params, dtr, num_boost_round=cfg.n_estimators, evals=[(dva, "val")],
                      early_stopping_rounds=cfg.early_stopping_rounds, verbose_eval=False)
    p = model.predict(xgb.DMatrix(Xv[te], feature_names=cols),
                      iteration_range=(0, model.best_iteration + 1))
    return model, p

def run_training(cfg: Config, final: bool = False) -> pd.DataFrame:
    data = load_data(cfg, verbose=False)
    feats = build_features(data)
    labels = build_labels(data, cfg, verbose=False)
    splits = make_splits(data.index, cfg)
    todo = list(splits["folds"]) + ([splits["final"]] if final else [])

    cols = list(feats.columns)
    Xv = feats.to_numpy(dtype="float32")
    ret1 = feats["ret_1"].to_numpy()

    all_metrics, importance = [], []

    for h in cfg.horizons:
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

            model = _fit_lgb(Xv, y_full, tr, cfg, cols)
            preds["lgb"] = model.predict(Xv[te], num_iteration=model.best_iteration)

            for name in MODELS:
                m = _metrics(yte, preds[name])
                all_metrics.append(dict(horizon=h, split=sp.name, model=name,
                                        n_test=len(te), best_iter=model.best_iteration if name == "lgb" else np.nan,
                                        **m))
            imp = pd.Series(model.feature_importance("gain"), index=cols)
            importance.append(imp.rename(f"{h}_{sp.name}"))

            fr = pd.DataFrame({"split": sp.name, "y": yte, "ret": r_full[te],
                               **{f"p_{k}": v for k, v in preds.items()}},
                              index=data.index[te])
            pred_frames.append(fr)

            if final and sp.name == "holdout" and h == cfg.primary_horizon:
                model.save_model(str(cfg.out_dir / f"lgb_h{h}_final.txt"))

            lg = [r for r in all_metrics if r["horizon"] == h and r["split"] == sp.name and r["model"] == "lgb"][0]
            print(f"  {sp.name:<8} n={len(te):>7,} | lgb auc={lg['auc']:.4f} acc={lg['acc']:.4f} "
                  f"iters={int(lg['best_iter'])}")

        pd.concat(pred_frames).to_parquet(cfg.out_dir / f"preds_h{h}.parquet")

    mdf = pd.DataFrame(all_metrics)
    mdf.to_csv(cfg.out_dir / "metrics.csv", index=False)
    pd.concat(importance, axis=1).mean(axis=1).sort_values(ascending=False).to_csv(
        cfg.out_dir / "feature_importance.csv", header=["gain"])
    return mdf


def summarize(mdf: pd.DataFrame) -> None:
    mdf = mdf.copy()
    mdf["kind"] = np.where(mdf["split"] == "holdout", "holdout", "walk-forward folds")
    for (h, kind), g in mdf.groupby(["horizon", "kind"]):
        t = g.groupby("model")[["acc", "auc", "logloss"]].mean().reindex(MODELS)
        print(f"\n--- h={h} | {kind} (mean over splits) ---")
        print(t.round(4).to_string())
        lgb_auc = t.loc["lgb", "auc"]
        if lgb_auc > 0.60:
            print(f"!! WARNING: lgb AUC {lgb_auc:.3f} is suspiciously high for 1-min data - check for leakage")


def run_training(cfg: Config, final: bool = False, backend: str = "lgb") -> pd.DataFrame:
    data = load_data(cfg, verbose=False)
    feats = build_features(data)
    labels = build_labels(data, cfg, verbose=False)
    splits = make_splits(data.index, cfg)
    todo = list(splits["folds"]) + ([splits["final"]] if final else [])

    cols = list(feats.columns)
    Xv = feats.to_numpy(dtype="float32")
    ret1 = feats["ret_1"].to_numpy()
    device = _device() if backend == "xgb" else "cpu"
    print(f"[train] backend={backend} device={device}")

    all_metrics, importance = [], []

    for h in cfg.horizons:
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

            if backend == "xgb":
                model, preds["lgb"] = _fit_xgb(Xv, y_full, tr, te, cfg, cols, device)
                n_iter = model.best_iteration + 1
                imp = pd.Series(model.get_score(importance_type="gain")).reindex(cols).fillna(0.0)
            else:
                model = _fit_lgb(Xv, y_full, tr, cfg, cols)
                preds["lgb"] = model.predict(Xv[te], num_iteration=model.best_iteration)
                n_iter = model.best_iteration
                imp = pd.Series(model.feature_importance("gain"), index=cols)

            for name in MODELS:
                m = _metrics(yte, preds[name])
                all_metrics.append(dict(horizon=h, split=sp.name, model=name, backend=backend,
                                        n_test=len(te), best_iter=n_iter if name == "lgb" else np.nan,
                                        **m))
            importance.append(imp.rename(f"{h}_{sp.name}"))

            fr = pd.DataFrame({"split": sp.name, "y": yte, "ret": r_full[te],
                               **{f"p_{k}": v for k, v in preds.items()}},
                              index=data.index[te])
            pred_frames.append(fr)

            if final and sp.name == "holdout" and h == cfg.primary_horizon:
                fn = f"xgb_h{h}_final.json" if backend == "xgb" else f"lgb_h{h}_final.txt"
                model.save_model(str(cfg.out_dir / fn))

            lg = [r for r in all_metrics if r["horizon"] == h and r["split"] == sp.name and r["model"] == "lgb"][0]
            print(f"  {sp.name:<8} n={len(te):>7,} | {backend} auc={lg['auc']:.4f} acc={lg['acc']:.4f} "
                  f"iters={int(lg['best_iter'])}", flush=True)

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
    backend = "xgb" if "--xgb" in sys.argv else "lgb"
    cfg = get_config(mode)
    res = run_training(cfg, final=final, backend=backend)
    summarize(res)

    fi = pd.read_csv(cfg.out_dir / "feature_importance.csv", index_col=0)["gain"]
    print("\n--- top 10 features by gain ---")
    print((fi / fi.sum()).head(10).round(4).to_string())
    print(f"\nSaved to: {cfg.out_dir}")