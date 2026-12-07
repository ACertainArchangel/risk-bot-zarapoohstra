"""
Flat feature vectors for the value models: get_features' nested dict -> one float32 vector, always the same length
and order for a given number of players, so a model trained on one board reads any other.

The layout (schema) comes from a fresh game's features, where nothing is None. Later boards can have holes (e.g.
average_of_opponent_features is None once every opponent is eliminated); those read as 0.
"""

from functools import lru_cache
import math

import numpy as np

CLIP = 1e6 # Ratios can blow up (army ratio against a 1-army border); keep them finite for the standardizer


def _schema_of(x):
    """The shape of a features value: dict -> {key: schema}, list of dicts -> [schema, ...], array -> length, scalar -> None."""
    if isinstance(x, dict):
        return {k: _schema_of(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], dict):
        return [_schema_of(v) for v in x]
    if isinstance(x, (np.ndarray, list, tuple)):
        return int(np.size(x))
    return None


def _names(schema, prefix=""):
    if isinstance(schema, dict):
        for k, v in schema.items():
            yield from _names(v, f"{prefix}/{k}" if prefix else k)
    elif isinstance(schema, list):
        for i, v in enumerate(schema):
            yield from _names(v, f"{prefix}[{i}]")
    elif isinstance(schema, int):
        for i in range(schema):
            yield f"{prefix}[{i}]"
    else:
        yield prefix


def _fill(schema, x, out, i):
    """Write x into out starting at i following schema; returns the next index. Missing parts stay 0."""
    if isinstance(schema, dict):
        for k, sub in schema.items():
            i = _fill(sub, x.get(k) if isinstance(x, dict) else None, out, i)
        return i
    if isinstance(schema, list):
        for j, sub in enumerate(schema):
            i = _fill(sub, x[j] if isinstance(x, (list, tuple)) and j < len(x) else None, out, i)
        return i
    if isinstance(schema, int):
        if x is not None:
            flat = np.ravel(np.asarray(x, dtype=np.float64))[:schema]
            out[i:i + flat.size] = flat
        return i + schema
    if x is not None:
        v = float(x)
        out[i] = v if math.isfinite(v) else 0.0
    return i + 1


@lru_cache(maxsize=None)
def _reference(num_players: int, lite: bool = False):
    """(schema, names) from a fresh game's features. Built once per process per player count and feature set (~0.2 s)."""
    from .highlevel import GameHighLevel # Lazy: highlevel imports features, which imports this package
    from .features import feature_set
    game = GameHighLevel(num_players)
    with feature_set(lite):
        features = game.get_features(game.current_player.player)
    schema = _schema_of(features)
    return schema, tuple(_names(schema))


def feature_names(num_players: int, lite: bool = False) -> tuple:
    """Names of the vector's entries, e.g. 'players[1]/income' or 'players[0]/post_own_optimal_rampage_feature_subset/players[2]/territories'.
    lite: the search-free subset (riskgamelib.features.feature_set); each of its names is also a full-set name."""
    return _reference(num_players, bool(lite))[1]


def feature_vector(features: dict, num_players: int, lite: bool = False) -> np.ndarray:
    """get_features' dict (from the acting player's point of view) -> float32 vector of len(feature_names(num_players, lite)).
    lite must match the feature set the dict was computed with."""
    schema, names = _reference(num_players, bool(lite))
    out = np.zeros(len(names), dtype=np.float64)
    _fill(schema, features, out, 0)
    np.clip(out, -CLIP, CLIP, out=out)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)
