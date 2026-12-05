"""Value-function models V(phi(s)) -> [0, 1] for the ML Risk agents, plus weights storage.

Four model kinds share the ``ValueModel`` interface:

* ``"linear"``     LinearValue          sigma(w . standardize(phi) + b)            (torch)
* ``"mlp"``        MLPValue             sigma(MLP(standardize(phi)))               (torch)
* ``"extratrees"`` ExtraTreesValue      sklearn ExtraTreesRegressor, clipped        (joblib)
* ``"oblique"``    ObliqueForestValue   in-house SPORF-style oblique forest, clipped (joblib)

Storage layout written by :func:`save_model`::

    {weights_dir}/{name}/current            -> symlink to .store/<version>/ (swapped atomically)
    {weights_dir}/{name}/.store/<version>/   meta.json, feature_names.json, weights file
    {weights_dir}/{name}/snapshots/{tag}/    same files, plain directory

Each model directory holds ``meta.json`` (kind, n_features, hparams, feature-name hash, created
timestamp, ``info`` dict), ``feature_names.json`` (if names are known) and either ``weights.pt``
(torch state_dict incl. the standardizer buffers) or ``forest.joblib``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from typing import Any

import joblib
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

__all__ = [
    "ValueModel",
    "TorchValue",
    "LinearValue",
    "MLPValue",
    "ExtraTreesValue",
    "ObliqueForestValue",
    "MODEL_KINDS",
    "init_model",
    "save_model",
    "load_model",
    "list_snapshots",
    "set_torch_threads",
]

META_FILE = "meta.json"
NAMES_FILE = "feature_names.json"
TORCH_FILE = "weights.pt"
FOREST_FILE = "forest.joblib"
FORMAT_VERSION = 1

# Batches up to this many rows are predicted serially (no joblib spin-up).
_SMALL_BATCH = 2048
_PREDICT_CHUNK = 1024


def set_torch_threads(n: int = 1) -> None:
    """Set torch intra-op threads. Call with 1 in game-playing worker processes (many processes,
    tiny batches); leave the default in training scripts."""
    torch.set_num_threads(max(1, int(n)))


def _names_hash(names: list[str] | None) -> str | None:
    if names is None:
        return None
    return hashlib.sha1("\n".join(names).encode("utf-8")).hexdigest()


def _as_2d_float32(X: np.ndarray, n_features: int) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.ndim != 2 or X.shape[1] != n_features:
        raise ValueError(f"expected X of shape (n, {n_features}), got {X.shape}")
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    return X


def _jsonable(obj: Any) -> Any:
    """Make hparams/info JSON-safe (tuples -> lists, numpy scalars -> python)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return str(obj)


# ----------------------------------------------------------------------------------------------
# Common interface
# ----------------------------------------------------------------------------------------------


class ValueModel:
    """Common interface. ``predict`` maps (n, d) float32 features to (n,) float64 values in [0, 1]."""

    kind: str = ""
    weights_file: str = ""

    def _init_common(self, n_features: int, feature_names: list[str] | None, hparams: dict) -> None:
        if feature_names is not None:
            feature_names = [str(s) for s in feature_names]
            if len(feature_names) != n_features:
                raise ValueError(f"{len(feature_names)} feature names for n_features={n_features}")
        self.n_features = int(n_features)
        self.feature_names = feature_names
        self.hparams = dict(hparams)
        self.info: dict = {}  # free-form training info; persisted in meta.json

    # -- interface ----------------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _save_weights(self, directory: str) -> None:
        raise NotImplementedError

    def _load_weights(self, directory: str) -> None:
        raise NotImplementedError

    # -- helpers ------------------------------------------------------------------------------
    def check_feature_names(self, names: list[str]) -> None:
        """Raise ValueError if ``names`` differ from the names the model was built with."""
        if self.feature_names is None:
            if len(names) != self.n_features:
                raise ValueError(f"model has {self.n_features} features, got {len(names)} names")
            return
        if list(names) != self.feature_names:
            if len(names) != self.n_features:
                raise ValueError(f"model has {self.n_features} features, got {len(names)} names")
            bad = next(i for i, (a, b) in enumerate(zip(names, self.feature_names)) if a != b)
            raise ValueError(
                f"feature name mismatch at index {bad}: {names[bad]!r} vs {self.feature_names[bad]!r}"
            )

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        meta = {
            "format_version": FORMAT_VERSION,
            "kind": self.kind,
            "n_features": self.n_features,
            "hparams": _jsonable(self.hparams),
            "feature_names_sha1": _names_hash(self.feature_names),
            "has_feature_names": self.feature_names is not None,
            "weights_file": self.weights_file,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "created_unix": time.time(),
            "info": _jsonable(getattr(self, "info", {}) or {}),
        }
        if self.feature_names is not None:
            with open(os.path.join(directory, NAMES_FILE), "w") as f:
                json.dump(self.feature_names, f)
        self._save_weights(directory)
        # meta last: a directory with meta.json is complete.
        with open(os.path.join(directory, META_FILE), "w") as f:
            json.dump(meta, f, indent=1)

    @classmethod
    def load(cls, directory: str) -> "ValueModel":
        directory = os.path.realpath(directory)  # pin the version if this is the `current` symlink
        with open(os.path.join(directory, META_FILE)) as f:
            meta = json.load(f)
        kind = meta["kind"]
        if kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind {kind!r} in {directory}")
        klass = MODEL_KINDS[kind]
        if cls is not ValueModel and not issubclass(klass, cls):
            raise TypeError(f"{directory} holds a {kind!r} model, not {cls.__name__}")
        names = None
        if meta.get("has_feature_names"):
            with open(os.path.join(directory, NAMES_FILE)) as f:
                names = json.load(f)
            if _names_hash(names) != meta.get("feature_names_sha1"):
                raise ValueError(f"feature_names.json does not match meta hash in {directory}")
        model = klass(meta["n_features"], feature_names=names, **meta.get("hparams", {}))
        model._load_weights(directory)
        model.info = meta.get("info", {}) or {}
        return model

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n_features={self.n_features}, hparams={self.hparams})"


# ----------------------------------------------------------------------------------------------
# Torch models
# ----------------------------------------------------------------------------------------------


class TorchValue(ValueModel, nn.Module):
    """Base for torch value models. Also an ``nn.Module``: ``parameters()``, ``state_dict()``,
    ``train()/eval()`` work directly. ``state_dict`` contains the standardizer buffers
    ``mean``/``std`` and ``net.*``."""

    weights_file = TORCH_FILE
    net: nn.Module

    def __init__(self, n_features: int, feature_names: list[str] | None = None, **hparams):
        nn.Module.__init__(self)
        self._init_common(n_features, feature_names, hparams)
        self.register_buffer("mean", torch.zeros(self.n_features, dtype=torch.float32))
        self.register_buffer("std", torch.ones(self.n_features, dtype=torch.float32))
        self.net = self._build_net()
        self.eval()

    def _build_net(self) -> nn.Module:
        raise NotImplementedError

    # -- standardizer -------------------------------------------------------------------------
    def fit_standardizer(self, X: np.ndarray, std_floor: float = 1e-6, chunk: int = 16384) -> None:
        """Set mean/std from data (float64 accumulation in row chunks, no full copy of X).
        Features with std < ``std_floor`` (constant) get std 1."""
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"expected X of shape (n, {self.n_features}), got {X.shape}")
        n = X.shape[0]
        if n == 0:
            raise ValueError("empty X")
        s1 = np.zeros(self.n_features)
        for a in range(0, n, chunk):
            s1 += X[a:a + chunk].sum(axis=0, dtype=np.float64)
        mean = s1 / n
        s2 = np.zeros(self.n_features)
        for a in range(0, n, chunk):
            dlt = X[a:a + chunk].astype(np.float64) - mean
            s2 += np.einsum("ij,ij->j", dlt, dlt)
        std = np.sqrt(s2 / n)
        std = np.where(std < std_floor, 1.0, std)
        self.set_standardizer(mean, std)

    def set_standardizer(self, mean: np.ndarray, std: np.ndarray) -> None:
        with torch.no_grad():
            self.mean.copy_(torch.as_tensor(np.asarray(mean), dtype=torch.float32))
            self.std.copy_(torch.as_tensor(np.asarray(std), dtype=torch.float32))

    # -- forward ------------------------------------------------------------------------------
    def logits(self, X: torch.Tensor) -> torch.Tensor:
        """Differentiable: standardize then net. (n, d) float32 tensor -> (n,) logits."""
        z = (X - self.mean) / self.std
        return self.net(z).squeeze(-1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.logits(X)

    def value(self, X: torch.Tensor) -> torch.Tensor:
        """Differentiable sigma(logits)."""
        return torch.sigmoid(self.logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d_float32(X, self.n_features)
        was_training = self.training
        if was_training:
            self.eval()
        try:
            with torch.inference_mode():
                out = torch.sigmoid(self.logits(torch.from_numpy(np.ascontiguousarray(X))))
        finally:
            if was_training:
                self.train()
        return out.numpy().astype(np.float64)

    # -- io -----------------------------------------------------------------------------------
    def _save_weights(self, directory: str) -> None:
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save(state, os.path.join(directory, TORCH_FILE))

    def _load_weights(self, directory: str) -> None:
        state = torch.load(os.path.join(directory, TORCH_FILE), map_location="cpu", weights_only=True)
        self.load_state_dict(state)
        self.eval()

    def __repr__(self) -> str:  # nn.Module's repr is fine but long; keep ours
        return ValueModel.__repr__(self)


class LinearValue(TorchValue):
    """V(s) = sigma(w . standardize(phi) + b). No hparams."""

    kind = "linear"

    def _build_net(self) -> nn.Module:
        return nn.Linear(self.n_features, 1)

    @property
    def weight(self) -> torch.Tensor:
        """(d,) weights on standardized features (for inspection)."""
        return self.net.weight.detach()[0]


_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "silu": nn.SiLU}


class MLPValue(TorchValue):
    """V(s) = sigma(MLP(standardize(phi))).

    hparams: hidden (default (256, 64)), activation ("relu"|"gelu"|"tanh"|"silu", default
    "relu"), dropout (default 0.0), last_init_std (default 1e-3: final layer starts near zero so
    a fresh net predicts ~0.5).
    """

    kind = "mlp"
    DEFAULTS = {"hidden": (256, 64), "activation": "relu", "dropout": 0.0, "last_init_std": 1e-3}

    def __init__(self, n_features: int, feature_names: list[str] | None = None, **hparams):
        unknown = set(hparams) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"unknown MLPValue hparams: {sorted(unknown)}")
        hp = {**self.DEFAULTS, **hparams}
        hp["hidden"] = tuple(int(h) for h in hp["hidden"])
        super().__init__(n_features, feature_names, **hp)

    def _build_net(self) -> nn.Module:
        hp = self.hparams
        act = _ACTIVATIONS[hp["activation"]]
        layers: list[nn.Module] = []
        prev = self.n_features
        for h in hp["hidden"]:
            layers += [nn.Linear(prev, h), act()]
            if hp["dropout"] > 0:
                layers.append(nn.Dropout(hp["dropout"]))
            prev = h
        last = nn.Linear(prev, 1)
        nn.init.normal_(last.weight, std=float(hp["last_init_std"]))
        nn.init.zeros_(last.bias)
        layers.append(last)
        return nn.Sequential(*layers)


# ----------------------------------------------------------------------------------------------
# Forest helpers
# ----------------------------------------------------------------------------------------------


def _resolve_n_jobs(n_jobs: int | None) -> int:
    if n_jobs is None:
        return 1
    if n_jobs < 0:
        return max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    return max(1, n_jobs)


def _rowchunk_parallel(fn, X: np.ndarray, n_jobs: int) -> np.ndarray:
    """Apply fn to row chunks; serial for small X, threaded (no process spin-up) for large X."""
    n = X.shape[0]
    if n <= _SMALL_BATCH or n_jobs == 1:
        if n <= _PREDICT_CHUNK:
            return fn(X)
        return np.concatenate([fn(X[a:a + _PREDICT_CHUNK]) for a in range(0, n, _PREDICT_CHUNK)])
    chunks = [X[a:a + _PREDICT_CHUNK] for a in range(0, n, _PREDICT_CHUNK)]
    outs = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(joblib.delayed(fn)(c) for c in chunks)
    return np.concatenate(outs)


# ----------------------------------------------------------------------------------------------
# Model B: extra-trees
# ----------------------------------------------------------------------------------------------


class ExtraTreesValue(ValueModel):
    """sklearn ExtraTreesRegressor; output clipped to [0, 1]. ``fit`` refits from scratch.

    hparams (passed to ExtraTreesRegressor): n_estimators=100, max_features=0.1,
    min_samples_leaf=20, max_depth=None, bootstrap=False, max_samples=None, n_jobs=-1,
    random_state=0.
    """

    kind = "extratrees"
    weights_file = FOREST_FILE
    DEFAULTS = {
        "n_estimators": 100,
        "max_features": 0.1,
        "min_samples_leaf": 20,
        "max_depth": None,
        "bootstrap": False,
        "max_samples": None,
        "n_jobs": -1,
        "random_state": 0,
    }

    def __init__(self, n_features: int, feature_names: list[str] | None = None, **hparams):
        unknown = set(hparams) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"unknown ExtraTreesValue hparams: {sorted(unknown)}")
        self._init_common(n_features, feature_names, {**self.DEFAULTS, **hparams})
        self.forest = None

    def fit(self, X, y, sample_weight=None) -> "ExtraTreesValue":
        from sklearn.ensemble import ExtraTreesRegressor

        X = _as_2d_float32(X, self.n_features)
        y = np.asarray(y, dtype=np.float64).ravel()
        forest = ExtraTreesRegressor(**self.hparams)
        forest.fit(X, y, sample_weight=sample_weight)
        self.forest = forest
        return self

    def _trees(self):
        if self.forest is None:
            raise RuntimeError("ExtraTreesValue is not fitted")
        return [est.tree_ for est in self.forest.estimators_]

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = _as_2d_float32(X, self.n_features)
        trees = self._trees()
        inv = 1.0 / len(trees)

        def chunk_pred(Xc):
            Xc = np.ascontiguousarray(Xc)
            acc = np.zeros(Xc.shape[0])
            for t in trees:
                acc += t.predict(Xc)[:, 0]
            return acc * inv

        out = _rowchunk_parallel(chunk_pred, X, _resolve_n_jobs(self.hparams.get("n_jobs")))
        return np.clip(out, 0.0, 1.0)

    def _save_weights(self, directory: str) -> None:
        if self.forest is None:
            raise RuntimeError("cannot save an unfitted ExtraTreesValue")
        joblib.dump(self.forest, os.path.join(directory, FOREST_FILE), compress=3)

    def _load_weights(self, directory: str) -> None:
        self.forest = joblib.load(os.path.join(directory, FOREST_FILE))


# ----------------------------------------------------------------------------------------------
# Model C: oblique forest (SPORF-style, per-tree sparse random projection bank)
# ----------------------------------------------------------------------------------------------


def _sample_projection(rng: np.random.Generator, d: int, k: int, nnz_mean: float, n_raw: int,
                       p: np.ndarray | None = None, sign: np.ndarray | None = None,
                       sign_prob: float = 0.0):
    """(k + n_raw, d) CSR float32: k sparse +-1 projections with 1 + Poisson(nnz_mean - 1)
    nonzeros each, plus n_raw single-feature (+1) rows. Coordinates are drawn from ``p``
    (feature-sampling distribution) or uniformly. With probability ``sign_prob`` a coordinate takes
    the sign of its correlation with the target (``sign``) instead of a random sign."""
    m = 1 + rng.poisson(max(nnz_mean - 1.0, 0.0), size=k)
    m = np.minimum(m, d)
    rows = np.repeat(np.arange(k), m)
    if p is None:
        cols = rng.integers(0, d, size=int(m.sum()))
    else:
        cols = rng.choice(d, size=int(m.sum()), p=p)
    vals = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=cols.size)
    if sign is not None and sign_prob > 0:
        use = rng.random(cols.size) < sign_prob
        vals[use] = sign[cols[use]]
    if n_raw > 0:
        raw = rng.choice(d, size=min(n_raw, d), replace=False, p=p)
        rows = np.concatenate([rows, k + np.arange(raw.size)])
        cols = np.concatenate([cols, raw])
        vals = np.concatenate([vals, np.ones(raw.size, dtype=np.float32)])
        k += raw.size
    P = sp.csr_matrix((vals.astype(np.float32), (rows, cols)), shape=(k, d), dtype=np.float32)
    P.sum_duplicates()
    P.eliminate_zeros()
    return P


def _screening_distribution(X, y, sample_weight, hp, seed):
    """Returns (p, sign) or (None, None). p = feature-sampling distribution
    mix * |corr(x_j, y)|^power (normalised) + (1 - mix) / d; sign = sign(corr(x_j, y)).

    With d ~ 8000 and a modest projection bank, uniform SPORF sampling rarely touches the
    informative coordinates; screening by marginal correlation (on <= screen_rows rows) fixes
    that while the uniform part keeps every feature reachable (e.g. pure interactions)."""
    mix = float(hp["screen"])
    if mix <= 0:
        return None, None
    n, d = X.shape
    rows = np.arange(n)
    if n > hp["screen_rows"]:
        rows = np.sort(np.random.default_rng(seed).choice(n, size=int(hp["screen_rows"]), replace=False))
    yy = y[rows]
    w = np.ones(rows.size) if sample_weight is None else sample_weight[rows]
    w = w / w.sum()
    yc = yy - w @ yy
    sx = np.zeros(d)
    sxx = np.zeros(d)
    sxy = np.zeros(d)
    for a in range(0, rows.size, 8192):
        Xc = X[rows[a:a + 8192]].astype(np.float64)
        wc = w[a:a + 8192]
        sx += wc @ Xc
        sxx += wc @ (Xc * Xc)
        sxy += (wc * yc[a:a + 8192]) @ Xc
    var_x = np.maximum(sxx - sx * sx, 0.0)
    var_y = float(w @ (yc * yc))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = sxy / np.sqrt(var_x * var_y)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr[var_x < 1e-12] = 0.0
    sign = np.where(corr < 0, -1.0, 1.0).astype(np.float32)
    score = np.abs(corr) ** float(hp["screen_power"])
    if score.sum() <= 0:
        return None, None
    p = mix * score / score.sum() + (1.0 - mix) / d
    return p / p.sum(), sign


def _fit_oblique_tree(X, y, sample_weight, tree_seed, hp, d, p_feat=None, sign=None):
    from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

    rng = np.random.default_rng(tree_seed)
    n = X.shape[0]
    k = int(hp["n_projections"]) if hp["n_projections"] else max(1, int(round(hp["proj_mult"] * math.sqrt(d))))
    P = _sample_projection(rng, d, k, float(hp["nnz_mean"]), int(hp["n_raw"]), p_feat,
                           sign, float(hp["screen_sign"]))

    # Bootstrap as unique rows + multiplicity weights (identical to resampling, ~37% less work).
    if hp["bootstrap"]:
        m = n if hp["max_samples"] is None else max(1, int(round(float(hp["max_samples"]) * n)))
        rows, counts = np.unique(rng.integers(0, n, size=m), return_counts=True)
        w = counts.astype(np.float64)
    else:
        if hp["max_samples"] is None:
            rows = np.arange(n)
        else:
            m = max(1, int(round(float(hp["max_samples"]) * n)))
            rows = np.sort(rng.choice(n, size=min(m, n), replace=False))
        w = np.ones(rows.size)
    if sample_weight is not None:
        w = w * sample_weight[rows]

    # Project only the columns the bank touches: Xp^T = P[:, cols] @ X[rows, cols]^T, row-chunked.
    cols = np.unique(P.indices)
    Ps = P[:, cols].tocsr()
    K = P.shape[0]
    XpT = np.empty((K, rows.size), dtype=np.float32)
    ch = int(hp["chunk_rows"])
    for a in range(0, rows.size, ch):
        G = X[rows[a:a + ch]][:, cols]
        XpT[:, a:a + ch] = Ps @ np.ascontiguousarray(G.T)
    Xp = XpT.T  # (rows, K) Fortran-ordered: column access is what the splitter does

    Tree = ExtraTreeRegressor if hp["splitter"] == "random" else DecisionTreeRegressor
    tree = Tree(
        max_features=hp["max_features"],
        min_samples_leaf=hp["min_samples_leaf"],
        max_depth=hp["max_depth"],
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    tree.fit(Xp, y[rows], sample_weight=w)
    return tree, P


class ObliqueForestValue(ValueModel):
    """Oblique random forest regressor (SPORF-style, Tomita et al. 2020), clipped to [0, 1].

    Each tree draws a sparse random projection bank P (K x d, entries +-1, on average
    ``nnz_mean`` nonzeros per projection; K = n_projections or round(proj_mult * sqrt(d));
    optionally ``n_raw`` extra raw features), bootstraps rows, and fits an sklearn
    ExtraTreeRegressor (splitter="random") or DecisionTreeRegressor (splitter="best") on X P^T,
    considering ``max_features`` of the K projected features at each node. Predict = mean over
    trees. Fitting is parallel over trees with joblib threads (no copies of X).

    Supervised screening (deviation from plain SPORF, needed at d ~ 8000): projection
    coordinates are drawn from ``screen`` * |corr(x_j, y)|^screen_power + (1 - screen) * uniform,
    and with probability ``screen_sign`` a coordinate gets the sign of corr(x_j, y) instead of a
    random sign. ``screen=0, screen_sign=0`` recovers uniform SPORF. On 20k x 8000 synthetic data
    uniform SPORF reached R^2 ~0.05-0.12, screened ~0.81.

    hparams: n_estimators=100, n_projections=None, proj_mult=6.0, nnz_mean=12.0, n_raw=0,
    splitter="random", max_features=0.5, min_samples_leaf=20, max_depth=None, bootstrap=True,
    max_samples=None, n_jobs=-1, chunk_rows=2048, screen=0.75, screen_power=2.0,
    screen_rows=50000, screen_sign=0.9, random_state=0.
    """

    kind = "oblique"
    weights_file = FOREST_FILE
    DEFAULTS = {
        "n_estimators": 100,
        "n_projections": None,
        "proj_mult": 6.0,
        "nnz_mean": 12.0,
        "n_raw": 0,
        "splitter": "random",
        "max_features": 0.5,
        "min_samples_leaf": 20,
        "max_depth": None,
        "bootstrap": True,
        "max_samples": None,
        "n_jobs": -1,
        "chunk_rows": 2048,
        "screen": 0.75,
        "screen_power": 2.0,
        "screen_rows": 50000,
        "screen_sign": 0.9,
        "random_state": 0,
    }

    def __init__(self, n_features: int, feature_names: list[str] | None = None, **hparams):
        unknown = set(hparams) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"unknown ObliqueForestValue hparams: {sorted(unknown)}")
        hp = {**self.DEFAULTS, **hparams}
        if hp["splitter"] not in ("random", "best"):
            raise ValueError("splitter must be 'random' or 'best'")
        self._init_common(n_features, feature_names, hp)
        self.trees: list = []
        self.projections: list[sp.csr_matrix] = []
        self._P_all = None  # stacked projections for one-shot prediction
        self._offsets = None

    def fit(self, X, y, sample_weight=None) -> "ObliqueForestValue":
        X = _as_2d_float32(X, self.n_features)
        y = np.asarray(y, dtype=np.float64).ravel()
        if y.shape[0] != X.shape[0]:
            raise ValueError("X and y have different numbers of rows")
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float64).ravel()
        hp = self.hparams
        seeds = np.random.SeedSequence(int(hp["random_state"])).generate_state(int(hp["n_estimators"]))
        n_jobs = _resolve_n_jobs(hp["n_jobs"])
        p_feat, sign = _screening_distribution(X, y, sample_weight, hp, int(hp["random_state"]))
        res = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
            joblib.delayed(_fit_oblique_tree)(X, y, sample_weight, int(s), hp, self.n_features, p_feat, sign)
            for s in seeds
        )
        self.trees = [r[0] for r in res]
        self.projections = [r[1] for r in res]
        self._build_stack()
        return self

    def _build_stack(self) -> None:
        self._P_all = sp.vstack(self.projections, format="csr", dtype=np.float32)
        self._offsets = np.cumsum([0] + [P.shape[0] for P in self.projections])
        self._tree_objs = [t.tree_ for t in self.trees]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.trees:
            raise RuntimeError("ObliqueForestValue is not fitted")
        X = _as_2d_float32(X, self.n_features)
        P_all, off, trees = self._P_all, self._offsets, self._tree_objs
        inv = 1.0 / len(trees)

        def chunk_pred(Xc):
            XpT = P_all @ np.ascontiguousarray(Xc.T)  # (sum K, n_chunk)
            acc = np.zeros(Xc.shape[0])
            for i, t in enumerate(trees):
                acc += t.predict(XpT[off[i]:off[i + 1]].T)[:, 0]
            return acc * inv

        out = _rowchunk_parallel(chunk_pred, X, _resolve_n_jobs(self.hparams.get("n_jobs")))
        return np.clip(out, 0.0, 1.0)

    def _save_weights(self, directory: str) -> None:
        if not self.trees:
            raise RuntimeError("cannot save an unfitted ObliqueForestValue")
        payload = {"version": 1, "trees": self.trees, "projections": self.projections}
        joblib.dump(payload, os.path.join(directory, FOREST_FILE), compress=3)

    def _load_weights(self, directory: str) -> None:
        payload = joblib.load(os.path.join(directory, FOREST_FILE))
        self.trees = payload["trees"]
        self.projections = [sp.csr_matrix(P, dtype=np.float32) for P in payload["projections"]]
        self._build_stack()


# ----------------------------------------------------------------------------------------------
# Factory + storage
# ----------------------------------------------------------------------------------------------

MODEL_KINDS = {
    "linear": LinearValue,
    "mlp": MLPValue,
    "extratrees": ExtraTreesValue,
    "oblique": ObliqueForestValue,
}


def init_model(kind: str, n_features: int, feature_names=None, seed: int = 0, **hparams) -> ValueModel:
    """Randomly initialised model. Torch: default random init (seeded; global RNG untouched),
    identity standardizer. Forests: fitted on 256 rows of N(0,1) X and U(0.4, 0.6) y, so they
    predict ~0.5 with noise."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(MODEL_KINDS)}")
    klass = MODEL_KINDS[kind]
    if issubclass(klass, TorchValue):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = klass(n_features, feature_names=feature_names, **hparams)
        model.info = {"init": "random", "seed": seed}
        return model
    hparams.setdefault("random_state", seed)
    model = klass(n_features, feature_names=feature_names, **hparams)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((256, n_features), dtype=np.float32)
    y = rng.uniform(0.4, 0.6, size=256)
    model.fit(X, y)
    model.info = {"init": "random", "seed": seed}
    return model


def _natural_key(s: str):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", s) if t]


def _gc_store(store: str, keep_name: str, keep: int = 3, min_age: float = 120.0) -> None:
    """Delete old versions, keeping the newest ``keep`` and anything younger than ``min_age`` s
    (a concurrent loader may still be reading it)."""
    try:
        entries = sorted(e for e in os.listdir(store) if not e.startswith("."))
    except FileNotFoundError:
        return
    now = time.time()
    for e in entries[:-keep]:
        if e == keep_name:
            continue
        p = os.path.join(store, e)
        try:
            if now - os.path.getmtime(p) > min_age:
                shutil.rmtree(p, ignore_errors=True)
        except FileNotFoundError:
            pass


def _replace_dir(tmp: str, dst: str) -> None:
    """Move finished directory tmp to dst, replacing any existing dst."""
    if os.path.lexists(dst):
        old = f"{dst}.old-{uuid.uuid4().hex[:8]}"
        os.rename(dst, old)
        os.rename(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.rename(tmp, dst)


def save_model(model: ValueModel, name: str, weights_dir: str = "weights", tag: str | None = None) -> str:
    """Write the model to {weights_dir}/{name}/current/ (and, if ``tag``, to
    {weights_dir}/{name}/snapshots/{tag}/). ``current`` is a symlink to an immutable version
    directory under ``.store/`` and is swapped atomically, so concurrent loaders always see a
    complete model. Returns the ``current`` path."""
    root = os.path.join(weights_dir, name)
    store = os.path.join(root, ".store")
    os.makedirs(store, exist_ok=True)
    version = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}-{uuid.uuid4().hex[:6]}"
    tmp = os.path.join(store, f".tmp-{version}")
    model.save(tmp)
    final = os.path.join(store, version)
    os.rename(tmp, final)

    current = os.path.join(root, "current")
    if os.path.isdir(current) and not os.path.islink(current):
        # a plain directory (e.g. copied without symlinks): move it aside first
        shutil.rmtree(current + ".legacy", ignore_errors=True)
        os.rename(current, current + ".legacy")
    link_tmp = os.path.join(root, f".current-{uuid.uuid4().hex[:8]}")
    os.symlink(os.path.join(".store", version), link_tmp)
    os.replace(link_tmp, current)  # atomic swap of the symlink
    shutil.rmtree(current + ".legacy", ignore_errors=True)

    if tag is not None:
        tag = str(tag)
        if not tag or "/" in tag or tag.startswith("."):
            raise ValueError(f"bad snapshot tag {tag!r}")
        snaps = os.path.join(root, "snapshots")
        os.makedirs(snaps, exist_ok=True)
        stmp = os.path.join(snaps, f".tmp-{tag}-{uuid.uuid4().hex[:8]}")
        shutil.copytree(final, stmp)
        _replace_dir(stmp, os.path.join(snaps, tag))

    _gc_store(store, keep_name=version)
    return current


def load_model(name: str, weights_dir: str = "weights", tag: str | None = None) -> ValueModel:
    """Load {weights_dir}/{name}/current (or snapshots/{tag}). Retries briefly on races."""
    root = os.path.join(weights_dir, name)
    path = os.path.join(root, "snapshots", str(tag)) if tag is not None else os.path.join(root, "current")
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            return ValueModel.load(path)
        except (FileNotFoundError, EOFError, json.JSONDecodeError) as e:
            last_err = e
            if not os.path.lexists(path) and attempt >= 1:
                break
            time.sleep(0.05 * (attempt + 1))
    raise FileNotFoundError(f"could not load model from {path}: {last_err}")


def list_snapshots(name: str, weights_dir: str = "weights") -> list[str]:
    """Snapshot tags for ``name``, naturally sorted (iter_2 < iter_10)."""
    snaps = os.path.join(weights_dir, name, "snapshots")
    if not os.path.isdir(snaps):
        return []
    tags = [
        t for t in os.listdir(snaps)
        if not t.startswith(".") and ".old-" not in t and os.path.isfile(os.path.join(snaps, t, META_FILE))
    ]
    return sorted(tags, key=_natural_key)
