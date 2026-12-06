"""
Training for Model A (linear, V = σ(wᵀφ)) and the MLP: imitation, then offline TD(λ). Adam for both.

Stage 1, imitation (Model A's conditional logit, proposal 3.3): at every logged decision the heuristic's own choice
is among the scored candidates (cand_heur == 0). Maximise
    log softmax_c( logit(V̄_c) / T )[heuristic's choice],   V̄_c = Σ_o P(o) σ(f(φ(s'_{c,o})))
over the candidate set, which is the conditional logit when every candidate is deterministic.

Stage 2, TD(λ) with offline λ-returns (not eligibility traces, so weights stay interpretable post hoc): per logged
seat-game the realized afterstates s_0..s_{T-1} and terminal reward R. Each epoch recomputes, with the current
weights held fixed, G_{T-1} = R and G_t = γ[(1-λ) V(s_{t+1}) + λ G_{t+1}], then fits σ(f(s_t)) to G_t with
binary cross-entropy (G is in [0, 1]) over shuffled minibatches. Transitions within a game are correlated, so
minibatches mix rows from many games.

The standardizer is fitted once, on the first data the model sees, then frozen (refitting would silently change
what the weights mean).

Usage: python3 -m training.train_td --kind linear --run overnight --last-iters 3 [--imitation] --tag iter001
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F

from agents import models as M
from training.data import list_files, load, lambda_returns


def _info(model) -> dict:
    if not isinstance(getattr(model, "info", None), dict):
        model.info = {}
    return model.info


def fit_standardizer_once(model, files, max_rows: int = 50000):
    info = _info(model)
    if info.get("standardized"):
        return
    rows = []
    for f in files:
        rows.append(load(f, branches=False)["realized"])
        if sum(len(r) for r in rows) >= max_rows:
            break
    if rows:
        model.fit_standardizer(np.concatenate(rows))
        info["standardized"] = True
        print(f"  standardizer fitted on {sum(len(r) for r in rows)} rows", flush=True)


def imitation(model, files, epochs: int, lr: float, temperature: float = 1.0, weight_decay: float = 1e-4):
    """Conditional-logit MLE on the heuristic's choices. One file (all decisions of one seat-game) per step."""
    opt = torch.optim.Adam(model.net.parameters(), lr=lr, weight_decay=weight_decay)
    model.net.train()
    for epoch in range(epochs):
        order = np.random.permutation(len(files))
        total, n_dec, correct = 0.0, 0, 0
        for i in order:
            d = load(files[i])
            X = torch.from_numpy(d["X"].astype(np.float32))
            probs = torch.from_numpy(d["branch_prob"])
            bcand = torch.from_numpy(d["branch_cand"].astype(np.int64))
            cand_dec = d["cand_dec"].astype(np.int64)
            C, D = len(cand_dec), int(cand_dec.max()) + 1
            v = torch.sigmoid(model.logits(X))                              # per branch
            vbar = torch.zeros(C).index_add_(0, bcand, probs * v)           # per candidate
            s = torch.logit(vbar.clamp(1e-6, 1 - 1e-6)) / temperature
            # Pad candidates into (D, maxC) to take a softmax per decision
            counts = np.bincount(cand_dec, minlength=D)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            maxc = counts.max()
            pos = np.arange(C) - starts[cand_dec]
            mat = torch.full((D, maxc), -1e9)
            mat[torch.from_numpy(cand_dec), torch.from_numpy(pos)] = s
            heur = d["cand_heur"]
            target = np.zeros(D, dtype=np.int64)
            valid = np.zeros(D, dtype=bool)
            for c in np.flatnonzero(heur == 0):
                target[cand_dec[c]] = pos[c]
                valid[cand_dec[c]] = True
            if not valid.any():
                continue
            vmask = torch.from_numpy(valid)
            loss = F.cross_entropy(mat[vmask], torch.from_numpy(target)[vmask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * int(valid.sum())
            n_dec += int(valid.sum())
            correct += int((mat[vmask].argmax(1) == torch.from_numpy(target)[vmask]).sum())
        print(f"  imitation epoch {epoch + 1}/{epochs}: loss {total / max(n_dec, 1):.4f}, "
              f"agrees with heuristic {correct / max(n_dec, 1):.1%} over {n_dec} decisions", flush=True)
    model.net.eval()


def td_lambda(model, files, epochs: int, lr: float, lam: float, gamma: float, batch: int, weight_decay: float = 1e-4):
    """Offline λ-returns + minibatch BCE, targets recomputed each epoch with the weights frozen."""
    trajs = []
    for f in files:
        d = load(f, branches=False)
        if len(d["realized"]):
            trajs.append((d["realized"], d["reward"]))
    if not trajs:
        print("  no trajectories", flush=True)
        return
    X = np.concatenate([x for x, _ in trajs])
    opt = torch.optim.Adam(model.net.parameters(), lr=lr, weight_decay=weight_decay)
    for epoch in range(epochs):
        model.net.eval()
        with torch.no_grad():
            V = np.concatenate([model.predict(x) for x, _ in trajs])
        G, i = [], 0
        for x, r in trajs:
            T = len(x)
            v_next = np.append(V[i + 1:i + T], 0.0)
            G.append(lambda_returns(v_next, r, lam, gamma))
            i += T
        G = np.concatenate(G).astype(np.float32)
        model.net.train()
        perm = np.random.permutation(len(X))
        total = 0.0
        for b in range(0, len(X), batch):
            idx = perm[b:b + batch]
            logits = model.logits(torch.from_numpy(X[idx]))
            loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(G[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        td_err = float(np.mean(np.abs(G - V)))
        print(f"  TD(λ={lam}) epoch {epoch + 1}/{epochs}: BCE {total / len(X):.4f}, mean |G - V| {td_err:.4f}, "
              f"{len(trajs)} games / {len(X)} states, mean reward {np.mean([r for _, r in trajs]):.3f}", flush=True)
    model.net.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["linear", "mlp"], required=True)
    ap.add_argument("--run", default="overnight")
    ap.add_argument("--last-iters", type=int, default=3, help="use data from the most recent N collection iterations")
    ap.add_argument("--max-games", type=int, default=600, help="newest seat-games used (TD holds every realized state in memory)")
    ap.add_argument("--imitation", action="store_true", help="run the imitation stage first")
    ap.add_argument("--imitation-epochs", type=int, default=12, help="held-out agreement with the heuristic kept rising to ~12 epochs")
    ap.add_argument("--td-epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--weights-dir", default=os.path.join(ROOT, "weights"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 4))

    lr = a.lr if a.lr is not None else (3e-3 if a.kind == "linear" else 1e-3)
    data_dir = os.path.join(ROOT, "training_data", a.run)
    files = list_files(data_dir, last_iters=a.last_iters)[-a.max_games:]
    print(f"[train_td {a.kind}] {len(files)} seat-games from {data_dir} (last {a.last_iters} iters, newest {a.max_games} at most)", flush=True)
    if not files:
        return
    t0 = time.time()
    model = M.load_model(a.kind, a.weights_dir)
    fit_standardizer_once(model, files)
    if a.imitation:
        imitation(model, files, a.imitation_epochs, lr)
    td_lambda(model, files, a.td_epochs, lr, a.lam, a.gamma, a.batch)
    info = _info(model)
    info.setdefault("history", []).append({"tag": a.tag, "files": len(files), "imitation": a.imitation,
                                           "seconds": round(time.time() - t0, 1), "lam": a.lam, "gamma": a.gamma})
    path = M.save_model(model, a.kind, a.weights_dir, tag=a.tag)
    print(f"[train_td {a.kind}] saved {path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
