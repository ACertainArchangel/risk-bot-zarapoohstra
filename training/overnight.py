"""
The overnight loop: collect self-play games, train all four value models, snapshot, repeat until a deadline.

  iteration 0   random-init weights for every kind (if missing), then "imitation" games: the learner seats are
                recording heuristics, so every logged decision carries the heuristic's choice among the scored
                candidates
  training      linear + mlp: imitation stage (on iteration-0 data, first time only) then TD(λ);
                extratrees + oblique: fitted value iteration. The four trainers run in parallel subprocesses.
                Each saves weights/<kind>/current and the snapshot weights/<kind>/snapshots/iterNNN
  iteration i   self-play with the newest weights against the opponent pool (heuristic, random, past snapshots)

Resumable: the next iteration number comes from training_data/<run>/. Everything is logged under runs/<run>/.

Usage: python3 -m training.overnight --run overnight --until 09:00 --workers 6
(On the M5 MacBook Pro, 4 performance + 6 efficiency cores, 6 workers gave ~4x one worker; 8 gave ~2.3x.)
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from training.selfplay import LEARNER_KINDS, collect, default_config

TD_KINDS = ("linear", "mlp")
FVI_KINDS = ("extratrees", "oblique")


def log(run_dir: str, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(run_dir, "overnight.log"), "a") as f:
        f.write(line + "\n")


def ensure_weights(weights_dir: str, run_dir: str, num_players: int = 4):
    """Random-init weights for any kind that has none yet."""
    from agents import models as M
    from riskgamelib.featurize import feature_names
    names = list(feature_names(num_players))
    for kind in LEARNER_KINDS:
        if os.path.isdir(os.path.join(weights_dir, kind, "current")):
            continue
        model = M.init_model(kind, len(names), feature_names=names, seed=0)
        M.save_model(model, kind, weights_dir, tag="iter000")
        log(run_dir, f"initialised random weights for {kind} ({len(names)} features)")


def next_iter(data_dir: str) -> int:
    nums = [int(re.search(r"iter_(\d+)", d).group(1)) for d in glob.glob(os.path.join(data_dir, "iter_*"))]
    return max(nums) + 1 if nums else 0


def train_all(run: str, run_dir: str, tag: str, imitation: bool, last_iters: int, deadline: float):
    """Launch the four trainers in parallel; wait (bounded by the deadline)."""
    procs = []
    for kind in TD_KINDS:
        cmd = [sys.executable, "-m", "training.train_td", "--kind", kind, "--run", run, "--last-iters", str(last_iters), "--tag", tag]
        if imitation:
            cmd.append("--imitation")
        procs.append((kind, cmd))
    for kind in FVI_KINDS:
        procs.append((kind, [sys.executable, "-m", "training.train_fvi", "--kind", kind, "--run", run,
                             "--last-iters", str(last_iters), "--tag", tag]))
    running = []
    env = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1")
    for kind, cmd in procs:
        out = open(os.path.join(run_dir, f"train_{kind}.log"), "a")
        out.write(f"\n===== {tag} {time.strftime('%Y-%m-%d %H:%M:%S')} :: {' '.join(cmd)}\n")
        out.flush()
        running.append((kind, subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env), out))
    for kind, p, out in running:
        remaining = max(60.0, deadline - time.time())
        try:
            code = p.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            p.kill()
            code = "killed (deadline)"
        out.close()
        log(run_dir, f"  trainer {kind}: exit {code}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="overnight")
    ap.add_argument("--until", default="09:00", help="when to stop starting new work: local time HH:MM (next occurrence) or 'YYYY-MM-DD HH:MM'")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--games-first", type=int, default=24, help="imitation games in iteration 0")
    ap.add_argument("--games-per-iter", type=int, default=16)
    ap.add_argument("--last-iters", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.3)
    a = ap.parse_args()

    run_dir = os.path.join(ROOT, "runs", a.run)
    os.makedirs(run_dir, exist_ok=True)
    weights_dir = os.path.join(ROOT, "weights")
    now = dt.datetime.now()
    if " " in a.until.strip(): # A full date and time, for runs longer than a day
        end = dt.datetime.strptime(a.until.strip(), "%Y-%m-%d %H:%M")
    else:
        hh, mm = map(int, a.until.split(":"))
        end = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if end <= now:
            end += dt.timedelta(days=1)
    deadline = end.timestamp()
    log(run_dir, f"overnight run '{a.run}' until {end:%Y-%m-%d %H:%M} with {a.workers} workers")

    ensure_weights(weights_dir, run_dir)
    cfg_base = dict(run=a.run, top_k=a.top_k, train_temperature=a.temperature)
    data_dir = default_config(**cfg_base)["data_dir"]
    it = next_iter(data_dir)
    while time.time() < deadline:
        mode = "imitation" if it == 0 else "selfplay"
        games = a.games_first if it == 0 else a.games_per_iter
        cfg = default_config(iter=it, mode=mode, learners=3 if mode == "imitation" else 2, seed=it, **cfg_base)
        log(run_dir, f"iteration {it}: collecting {games} {mode} games")
        t0 = time.time()
        results = collect(cfg, games, a.workers, os.path.join(run_dir, "selfplay_log.jsonl"), start_idx=it * 100000)
        ok = [r for r in results if r["ok"]]
        wins = {}
        for r in ok:
            wins[r["winner_kind"]] = wins.get(r["winner_kind"], 0) + 1
        log(run_dir, f"iteration {it}: {len(ok)}/{len(results)} games ok in {time.time() - t0:.0f}s; "
                     f"mean rounds {sum(r['rounds'] for r in ok) / max(len(ok), 1):.0f}; winners {json.dumps(wins)}")
        for r in results:
            if not r["ok"]:
                log(run_dir, f"  game {r['game']} failed: {r['error']}")
        if time.time() >= deadline:
            break
        tag = f"iter{it + 1:03d}"
        log(run_dir, f"training -> {tag}")
        train_all(a.run, run_dir, tag, imitation=(it == 0), last_iters=a.last_iters, deadline=deadline)
        it += 1
    log(run_dir, "done (deadline reached)")


if __name__ == "__main__":
    main()
