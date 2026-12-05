"""
Fitted value iteration (Ernst, Geurts & Wehenkel 2005) for Model B (extra-trees) and Model C (oblique forest).

Transitions are between the SAME player's consecutive decisions: s_t is the afterstate that actually happened at
decision t, and the next state is that player's next decision, after every opponent has moved. Opponent turns are
part of the environment, which answers the proposal feedback on targets for opponent turns. Targets:
    y_t = γ · max_c V̄_prev(c)   over the candidates scored at decision t+1, V̄ = Σ_o P(o) V_prev(φ(s'_{c,o}))
    y_{T-1} = R                  (the seat's final reward: win 1 / loss 0 / capped game 0.4 · share² split)
Each FVI iteration refits the forest from scratch on (φ(s_t), y_t), then the next iteration recomputes targets with
it. V_prev for the very first round (a forest never trained by FVI) is a forest fitted to the Monte-Carlo returns
y_t = γ^(T-1-t) R, not the random initialisation: one FVI iteration moves the reward back one decision, a seat-game
has ~300 decisions, and with a random V_0 the targets would be noise around 0.5 for many rounds. γ defaults to 1: episodes are finite (200-round cap), so no discounting is needed for convergence. Pass
--gamma < 1 to prefer faster wins.

Usage: python3 -m training.train_fvi --kind extratrees --run overnight --last-iters 3 --fvi-iters 3 --tag iter001
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agents import models as M
from training.data import list_files, load


def _predict_chunked(model, X16: np.ndarray, chunk: int = 4096) -> np.ndarray:
    return np.concatenate([model.predict(X16[i:i + chunk].astype(np.float32)) for i in range(0, len(X16), chunk)]) if len(X16) else np.zeros(0)


def targets(model, games: list, gamma: float) -> np.ndarray:
    ys = []
    for g in games:
        v = _predict_chunked(model, g["X"])
        vbar = np.bincount(g["branch_cand"], weights=g["branch_prob"] * v, minlength=len(g["cand_dec"]))
        D = len(g["dec_chosen"])
        best = np.full(D, -np.inf)
        np.maximum.at(best, g["cand_dec"], vbar)
        y = np.empty(D)
        y[:-1] = gamma * best[1:]
        y[-1] = g["reward"]
        ys.append(y)
    return np.concatenate(ys)


def mc_returns(games: list, gamma: float) -> np.ndarray:
    return np.concatenate([g["reward"] * gamma ** np.arange(len(g["dec_chosen"]) - 1, -1, -1) for g in games])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["extratrees", "oblique"], required=True)
    ap.add_argument("--run", default="overnight")
    ap.add_argument("--last-iters", type=int, default=3)
    ap.add_argument("--max-games", type=int, default=160, help="newest seat-games kept in memory (each ~50 MB as float16)")
    ap.add_argument("--fvi-iters", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--weights-dir", default=os.path.join(ROOT, "weights"))
    a = ap.parse_args()

    data_dir = os.path.join(ROOT, "training_data", a.run)
    files = list_files(data_dir, last_iters=a.last_iters)[-a.max_games:]
    print(f"[train_fvi {a.kind}] {len(files)} seat-games from {data_dir}", flush=True)
    if not files:
        return
    t0 = time.time()
    games = [load(f) for f in files]
    games = [g for g in games if len(g["dec_chosen"])]
    X = np.concatenate([g["realized"] for g in games])
    print(f"  {len(X)} transitions x {X.shape[1]} features; mean reward {np.mean([g['reward'] for g in games]):.3f}", flush=True)

    model = M.load_model(a.kind, a.weights_dir)
    hparams = getattr(model, "hparams", {}) or {}
    if not (getattr(model, "info", None) or {}).get("fvi_trained"):
        y = mc_returns(games, a.gamma)
        model = M.init_model(a.kind, X.shape[1], feature_names=getattr(model, "feature_names", None), seed=1000, **hparams)
        model.fit(X, y)
        print(f"  V_0 fitted to Monte-Carlo returns (first FVI round): target mean {y.mean():.3f}, std {y.std():.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    for k in range(a.fvi_iters):
        y = targets(model, games, a.gamma)
        new = M.init_model(a.kind, X.shape[1], feature_names=getattr(model, "feature_names", None), seed=k, **hparams)
        new.fit(X, y)
        change = float(np.mean(np.abs(new.predict(X[:5000]) - model.predict(X[:5000]))))
        model = new
        print(f"  FVI iteration {k + 1}/{a.fvi_iters}: target mean {y.mean():.3f}, std {y.std():.3f}; "
              f"mean |ΔV| on 5k states {change:.4f} ({time.time() - t0:.0f}s)", flush=True)
    model.info = {"tag": a.tag, "files": len(files), "transitions": int(len(X)), "fvi_iters": a.fvi_iters, "gamma": a.gamma,
                  "fvi_trained": True}
    path = M.save_model(model, a.kind, a.weights_dir, tag=a.tag)
    print(f"[train_fvi {a.kind}] saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
