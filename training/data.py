"""Reading the self-play logs written by agents.value_agent.DecisionRecorder (one .npz per seat per game)."""

from __future__ import annotations

import glob
import json
import os
import re
import zipfile

import numpy as np


def list_files(data_dir: str, iters=None, kinds=None, roles=None, last_iters: int | None = None) -> list[str]:
    """Logged seat-games under data_dir/iter_XXX/, optionally filtered by iteration, recorder kind and role."""
    dirs = sorted(glob.glob(os.path.join(data_dir, "iter_*")))
    numbers = [int(re.search(r"iter_(\d+)", d).group(1)) for d in dirs]
    if last_iters is not None and numbers:
        keep = set(sorted(numbers)[-last_iters:])
        dirs = [d for d, n in zip(dirs, numbers) if n in keep]
        numbers = [n for n in numbers if n in keep]
    if iters is not None:
        dirs = [d for d, n in zip(dirs, numbers) if n in set(iters)]
    files = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
            if f.endswith(".tmp.npz") or not zipfile.is_zipfile(f): # Truncated copies (an interrupted sync) are skipped
                continue
            name = os.path.basename(f)[:-4] # g00012_s3_linear_learner
            parts = name.split("_")
            kind, role = "_".join(parts[2:-1]), parts[-1]
            if kinds is not None and kind not in kinds:
                continue
            if roles is not None and role not in roles:
                continue
            files.append(f)
    return files


def load(path: str, branches: bool = True) -> dict:
    """
    One seat-game. Always: realized (D, n) float32 = the afterstate that actually happened at each decision, reward,
    and the per-decision arrays. With branches=True also the full candidate data (X float16 and its index arrays).
    """
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in ("dec_chosen", "dec_realized", "dec_phase", "dec_round", "dec_value")}
    out["reward"] = float(z["reward"])
    out["kind"] = str(z["kind"])
    out["meta"] = json.loads(str(z["meta"]))
    X = z["X"]
    out["realized"] = X[out["dec_realized"]].astype(np.float32)
    if branches:
        out["X"] = X
        for k in ("branch_prob", "branch_cand", "cand_dec", "cand_heur", "cand_stop"):
            out[k] = z[k]
    return out


def lambda_returns(values_next: np.ndarray, reward: float, lam: float, gamma: float = 1.0) -> np.ndarray:
    """
    Offline λ-returns for one trajectory of afterstates s_0..s_{T-1} with only a terminal reward.
    values_next[t] = V(s_{t+1}) for t < T-1 (values_next[T-1] is ignored).
    G_{T-1} = reward;  G_t = γ[(1-λ) V(s_{t+1}) + λ G_{t+1}].
    """
    T = len(values_next)
    G = np.empty(T, dtype=np.float64)
    G[-1] = reward
    for t in range(T - 2, -1, -1):
        G[t] = gamma * ((1 - lam) * values_next[t] + lam * G[t + 1])
    return G
