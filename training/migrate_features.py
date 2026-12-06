"""
Re-cut logged self-play data to the current feature layout when features were only removed (or reordered).

Each new feature must exist under the same name in the old layout; its column is copied as is. The old names come
from a model trained on the old data (its feature_names.json), since the logs themselves don't store names.

Usage: python3 -m training.migrate_features --src training_data/overnight_v8074 --dst training_data/overnight \
           --old-names weights/archive_v8074/linear/current/feature_names.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from riskgamelib.featurize import feature_names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="run folder with the old-layout iter_XXX/*.npz")
    ap.add_argument("--dst", required=True, help="run folder to write the re-cut files to (must not exist)")
    ap.add_argument("--old-names", required=True, help="feature_names.json of the old layout")
    ap.add_argument("--players", type=int, default=4)
    a = ap.parse_args()

    old = json.load(open(a.old_names))
    new = list(feature_names(a.players))
    where = {n: i for i, n in enumerate(old)}
    missing = [n for n in new if n not in where]
    if missing:
        sys.exit(f"{len(missing)} current features aren't in the old layout (e.g. {missing[:3]}): can't re-cut")
    cols = np.array([where[n] for n in new])
    if os.path.exists(a.dst):
        sys.exit(f"{a.dst} exists; pick a new folder")

    files = sorted(glob.glob(os.path.join(a.src, "iter_*", "*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    for f in files:
        z = np.load(f, allow_pickle=False)
        if z["X"].shape[1] != len(old):
            sys.exit(f"{f} has {z['X'].shape[1]} features, the old layout {len(old)}")
        out = {k: z[k] for k in z.files}
        out["X"] = z["X"][:, cols]
        dst = os.path.join(a.dst, os.path.relpath(f, a.src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, **out)
    print(f"re-cut {len(files)} seat-games: {len(old)} -> {len(new)} features, written to {a.dst}")


if __name__ == "__main__":
    main()
