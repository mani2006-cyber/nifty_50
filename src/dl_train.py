# nifty_ml.src.dl_train.py
from __future__ import annotations

import argparse
import copy
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import Config, get_config
from .dl_data import SEQ_LEN, DLData, build_dl_data
from .evaluate import _day_groups, fast_auc

warnings.filterwarnings("ignore")
VAL_FRAC = 0.15


class SeqNet(nn.Module):
    def __init__(self, n_seq: int, n_static: int, hidden: int, n_out: int, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(n_seq, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.static = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden + 32, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, n_out))

    def forward(self, x, s):
        _, h = self.gru(x)
        return self.head(torch.cat([h[-1], self.static(s)], dim=1))


def gather(T: dict, idx: torch.Tensor):
    """Windows of the last SEQ_LEN bars ending at idx; earlier-day bars zeroed, valid flag appended."""
    pos = idx[:, None] + torch.arange(-SEQ_LEN + 1, 1, device=idx.device)[None, :]
    valid = pos >= T["day_start"][idx][:, None]
    pos = pos.clamp(min=0, max=T["seq"].shape[0] - 1)
    x = T["seq"][pos] * valid.unsqueeze(-1)
    x = torch.cat([x, valid.unsqueeze(-1).to(x.dtype)], dim=-1)
    return x, T["static"][idx]


def masked_bce(logits, y):
    m = ~torch.isnan(y)
    if m.sum() == 0:
        return logits.sum() * 0
    return nn.functional.binary_cross_entropy_with_logits(logits[m], y[m])


@torch.no_grad()
def predict(model, T, idx: np.ndarray, bs: int, device) -> np.ndarray:
    model.eval()
    idx_t = torch.as_tensor(idx, device=device)
    out = []
    for i in range(0, len(idx_t), bs):
        x, s = gather(T, idx_t[i:i + bs])
        out.append(torch.sigmoid(model(x, s)).float().cpu())
    return torch.cat(out).numpy()


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    m = ~np.isnan(y)
    p, yy = np.clip(p[m], 1e-6, 1 - 1e-6), y[m]
    return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())


def train_one(T, y_np, fit_idx, val_idx, hp, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SeqNet(T["seq"].shape[1] + 1, T["static"].shape[1], hp["hidden"], T["y"].shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-2)
    g = torch.Generator()
    g.manual_seed(seed)
    fit_t = torch.as_tensor(fit_idx, device=device)
    best, best_state, bad, ran = 1e9, None, 0, 0
    for ep in range(hp["epochs"]):
        model.train()
        perm = fit_t[torch.randperm(len(fit_t), generator=g).to(device)]
        for i in range(0, len(perm), hp["bs"]):
            b = perm[i:i + hp["bs"]]
            x, s = gather(T, b)
            loss = masked_bce(model(x, s), T["y"][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        ran = ep + 1
        v = logloss(predict(model, T, val_idx, hp["bs"] * 4, device), y_np[val_idx])
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    return model, dict(epochs=ran, val_logloss=best)


def hyperparams(cfg: Config, epochs):
    if cfg.mode == "small":
        hp = dict(hidden=32, epochs=3, bs=1024, lr=3e-3, patience=2)
    else:
        hp = dict(hidden=64, epochs=12, bs=2048, lr=2e-3, patience=3)
    if epochs:
        hp["epochs"] = epochs
    return hp


def run(cfg: Config, d: DLData, final: bool, seeds: int, folds_sel, hp: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"[dl] device={device} | seeds={seeds} | hp={hp} | holdout={'YES' if final else 'no'}")

    T = dict(
        seq=torch.as_tensor(d.seq, device=device),
        static=torch.as_tensor(d.static, device=device),
        day_start=torch.as_tensor(d.day_start, device=device),
        y=torch.as_tensor(d.y, device=device),
    )
    todo = list(d.splits["folds"]) + ([d.splits["final"]] if final else [])
    if folds_sel:
        keep = {f"fold{k}" for k in folds_sel}
        todo = [sp for sp in todo if sp.name in keep or sp.name == "holdout"]

    any_label = ~np.isnan(d.y).all(axis=1)
    frames = {h: [] for h in d.horizons}
    t0 = time.time()

    for sp in todo:
        tr = sp.train[any_label[sp.train]]
        te = sp.test[any_label[sp.test]]
        n_val = int(len(tr) * VAL_FRAC)
        fit_idx = tr[: len(tr) - n_val - cfg.purge_bars]
        val_idx = tr[len(tr) - n_val:]
        if len(fit_idx) < 1000:
            raise SystemExit(f"{sp.name}: too few training rows ({len(fit_idx)})")

        probs = []
        for s in range(seeds):
            model, info = train_one(T, d.y, fit_idx, val_idx, hp, cfg.seed + s, device)
            probs.append(predict(model, T, te, hp["bs"] * 4, device))
            print(f"  {sp.name} seed{s}: epochs={info['epochs']} val_logloss={info['val_logloss']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if sp.name == "holdout" and s == 0:
                torch.save(model.state_dict(), cfg.out_dir / "dl_holdout_seed0.pt")
        P = np.mean(probs, axis=0)

        line = []
        for j, h in enumerate(d.horizons):
            m = ~np.isnan(d.y[te, j])
            idx = te[m]
            frames[h].append(pd.DataFrame(
                {"split": sp.name, "y": d.y[idx, j], "ret": d.ret[idx, j], "p_dl": P[m, j]},
                index=d.index[idx]))
            line.append(f"h={h}: AUC={fast_auc(d.y[idx, j], P[m, j]):.4f}")
        print(f"  {sp.name:<8} n={len(te):>7,} | " + " | ".join(line), flush=True)

    for h in d.horizons:
        pd.concat(frames[h]).to_parquet(cfg.out_dir / f"preds_dl_h{h}.parquet")


def compare(cfg: Config, d: DLData, n_boot: int = 300) -> None:
    rng = np.random.default_rng(cfg.seed)
    rows = []
    for h in d.horizons:
        dl_path, xg_path = cfg.out_dir / f"preds_dl_h{h}.parquet", cfg.out_dir / f"preds_h{h}.parquet"
        if not (dl_path.exists() and xg_path.exists()):
            print(f"[compare] h={h}: missing preds (need src.final_train output and DL output)")
            continue
        dl = pd.read_parquet(dl_path)
        j = dl.join(pd.read_parquet(xg_path)[["p_lgb", "p_logreg"]], how="inner")
        if len(j) < len(dl):
            print(f"[compare] h={h}: warning, only {len(j):,} of {len(dl):,} rows matched XGBoost preds")
        for kind, mask in [("walk-forward", j["split"] != "holdout"), ("HOLDOUT", j["split"] == "holdout")]:
            g = j[mask]
            if len(g) < 1000:
                continue
            y = g["y"].to_numpy()
            p_dl, p_x = g["p_dl"].to_numpy(), g["p_lgb"].to_numpy()
            p_b = (p_dl + p_x) / 2
            groups = _day_groups(g.index)
            nd = len(groups)
            d1, d2 = [], []
            for _ in range(n_boot):
                idx = np.concatenate([groups[i] for i in rng.integers(0, nd, nd)])
                ax = fast_auc(y[idx], p_x[idx])
                d1.append(fast_auc(y[idx], p_dl[idx]) - ax)
                d2.append(fast_auc(y[idx], p_b[idx]) - ax)
            a_dl, a_x, a_b = fast_auc(y, p_dl), fast_auc(y, p_x), fast_auc(y, p_b)
            l1, h1 = np.nanpercentile(d1, [2.5, 97.5])
            l2, h2 = np.nanpercentile(d2, [2.5, 97.5])
            rows.append(dict(horizon=h, kind=kind, n=len(g), auc_dl=a_dl, auc_xgb=a_x, auc_blend=a_b,
                             dl_minus_xgb=a_dl - a_x, dl_lo=l1, dl_hi=h1,
                             blend_minus_xgb=a_b - a_x, bl_lo=l2, bl_hi=h2))
    if not rows:
        return
    res = pd.DataFrame(rows)
    res.to_csv(cfg.out_dir / "dl_compare.csv", index=False)
    print("\n--- DL vs XGBoost (same rows; differences with 95% day-block CI) ---")
    for _, r in res.iterrows():
        print(f"h={int(r['horizon']):>2} {r['kind']:<12} n={int(r['n']):>8,} | "
              f"AUC dl={r['auc_dl']:.4f} xgb={r['auc_xgb']:.4f} blend={r['auc_blend']:.4f} | "
              f"dl-xgb {r['dl_minus_xgb']:+.4f} [{r['dl_lo']:+.4f},{r['dl_hi']:+.4f}] | "
              f"blend-xgb {r['blend_minus_xgb']:+.4f} [{r['bl_lo']:+.4f},{r['bl_hi']:+.4f}]")
    print(f"\nSaved: {cfg.out_dir / 'dl_compare.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="small", choices=["small", "full"])
    ap.add_argument("--final", action="store_true", help="also score the untouched holdout")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="e.g. --folds 1 5")
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()

    cfg = get_config(a.mode)
    d = build_dl_data(cfg)
    if not a.compare_only:
        run(cfg, d, a.final, a.seeds or (1 if a.mode == "small" else 3), a.folds, hyperparams(cfg, a.epochs))
    compare(cfg, d)