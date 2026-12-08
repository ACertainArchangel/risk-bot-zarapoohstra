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
       python3 -m training.overnight --lite --until "2026-12-07 12:00" --workers 8 --games-per-iter 200
--lite: the search-free feature set (riskgamelib.features.feature_set), ~100x cheaper per position, with its own
weights-lite/, training_data/lite/ and runs/lite/ (run name "lite" unless --run is given), so it never touches the
full-feature models.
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

from training.selfplay import LEARNER_KINDS, STARK, collect, default_config

TD_KINDS = ("linear", "mlp")
FVI_KINDS = ("extratrees", "oblique")


def log(run_dir: str, msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(run_dir, "overnight.log"), "a") as f:
        f.write(line + "\n")


def ensure_weights(weights_dir: str, run_dir: str, num_players: int = 4, lite: bool = False):
    """Random-init weights for any kind that has none yet."""
    from agents import models as M
    from riskgamelib.featurize import feature_names
    names = list(feature_names(num_players, lite=lite))
    for kind in LEARNER_KINDS:
        if os.path.isdir(os.path.join(weights_dir, kind, "current")):
            continue
        model = M.init_model(kind, len(names), feature_names=names, seed=0)
        M.save_model(model, kind, weights_dir, tag="iter000")
        log(run_dir, f"initialised random weights for {kind} ({len(names)} features)")


def next_iter(data_dir: str) -> int:
    nums = [int(re.search(r"iter_(\d+)", d).group(1)) for d in glob.glob(os.path.join(data_dir, "iter_*"))]
    return max(nums) + 1 if nums else 0


TRAIN_OPTS = {} # Set by main(): weights_dir, max_games_td, max_games_fvi (None = the trainers' defaults)


def train_all(run: str, run_dir: str, tag: str, imitation: bool, last_iters: int, deadline: float):
    """Launch the four trainers in parallel; wait (bounded by the deadline)."""
    procs = []
    common = ["--run", run, "--last-iters", str(last_iters), "--tag", tag, "--weights-dir", TRAIN_OPTS["weights_dir"]]
    for kind in TD_KINDS:
        cmd = [sys.executable, "-m", "training.train_td", "--kind", kind, *common]
        if TRAIN_OPTS.get("max_games_td"):
            cmd += ["--max-games", str(TRAIN_OPTS["max_games_td"])]
        if imitation:
            cmd.append("--imitation")
        procs.append((kind, cmd))
    for kind in FVI_KINDS:
        cmd = [sys.executable, "-m", "training.train_fvi", "--kind", kind, *common]
        if TRAIN_OPTS.get("max_games_fvi"):
            cmd += ["--max-games", str(TRAIN_OPTS["max_games_fvi"])]
        procs.append((kind, cmd))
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


def _have_weights(weights_dir: str, n: int) -> bool:
    return all(os.path.isdir(os.path.join(weights_dir, k, "snapshots", f"iter{n:03d}")) for k in LEARNER_KINDS)


def continuous(a, run_dir: str, cfg_base: dict, it: int, deadline: float, weights_dir: str):
    """Self-play without iteration barriers: keep every worker busy, each new game starting from the newest weights,
    and retrain in a background thread every --games-per-iter finished games. Iteration-barrier collection left most
    cores idle for hours waiting on the slowest game (one took 2.9 h); here a slow game only occupies its own worker.

    A game is filed under the iteration whose weights it started with (training_data/<run>/iter_NNN), so the
    trainers' --last-iters window still means "games from the last N weight generations"."""
    import queue
    import threading
    from multiprocessing import get_context
    from training.selfplay import play_game

    log_path = os.path.join(run_dir, "selfplay_log.jsonl")
    done: "queue.Queue[dict]" = queue.Queue()
    ctx = get_context("spawn")
    pool = ctx.Pool(a.workers, maxtasksperchild=4)
    in_flight = 0
    serial = 0 # Game index within the current iteration
    since_train = 0 # Games finished since the last training started
    trainer = None
    bump = True # Whether the running training starts a new iteration when it finishes
    stats = {"ok": 0, "failed": 0, "wins": {}}

    def submit():
        nonlocal in_flight, serial
        cfg = default_config(iter=it, mode="selfplay", learners=2, seed=it, **cfg_base)
        idx = it * 100000 + serial
        serial += 1
        pool.apply_async(play_game, ((idx, cfg),), callback=lambda r, i=it: done.put(dict(r, iter=i)),
                         error_callback=lambda e, i=it, g=idx: done.put({"game": g, "ok": False, "error": repr(e), "iter": i}))
        in_flight += 1

    log(run_dir, f"continuous self-play from iteration {it}: {a.workers} workers, retrain every {a.games_per_iter} games")
    if not _have_weights(weights_dir, it):
        # Resumed with data for iteration it-1 but no weights trained on it yet (weights iterN = what iteration N
        # plays with): train them now, in the background, while games start on the newest weights there are.
        log(run_dir, f"training -> iter{it:03d} (catch-up, in the background)")
        trainer = threading.Thread(target=train_all, args=(a.run, run_dir, f"iter{it:03d}", False, a.last_iters, deadline), daemon=True)
        trainer.start()
        bump = False
    try:
        while True:
            if trainer is not None and not trainer.is_alive():
                trainer = None
                if bump:
                    it, serial = it + 1, 0
                bump = True
                log(run_dir, f"iteration {it}: new weights live (games in progress finish on the old ones); "
                             f"so far {stats['ok']} ok / {stats['failed']} failed; winners {json.dumps(stats['wins'])}")
            accepting = time.time() < deadline
            while accepting and in_flight < a.workers:
                submit()
            if in_flight == 0:
                break
            try:
                res = done.get(timeout=30)
            except queue.Empty:
                continue
            in_flight -= 1
            res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(log_path, "a") as f:
                f.write(json.dumps(res) + "\n")
            if res["ok"]:
                stats["ok"] += 1
                stats["wins"][res["winner_kind"]] = stats["wins"].get(res["winner_kind"], 0) + 1
                print(f"[iter {res['iter']}] game {res['game']:6d}: {res['seconds']:7.1f}s rounds {res['rounds']:3d} "
                      f"winner {res['winner_kind']:<18}", flush=True)
            else:
                stats["failed"] += 1
                log(run_dir, f"  game {res['game']} failed: {res.get('error', '')[:300]}")
            since_train += 1
            if trainer is None and accepting and since_train >= a.games_per_iter:
                since_train = 0
                tag = f"iter{it + 1:03d}"
                log(run_dir, f"training -> {tag} (in the background; {in_flight} games keep running)")
                trainer = threading.Thread(target=train_all, args=(a.run, run_dir, tag, False, a.last_iters, deadline), daemon=True)
                trainer.start()
    finally:
        pool.terminate()
        pool.join()
    if trainer is not None:
        trainer.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help='run name (default: "overnight", or "lite" with --lite)')
    ap.add_argument("--lite", action="store_true", help="search-free feature set, separate weights-lite/ and data")
    ap.add_argument("--selfplay-round-cap", type=int, default=None, help="round cap for self-play games (default 60)")
    ap.add_argument("--max-games-td", type=int, default=None, help="newest seat-games the TD trainers use")
    ap.add_argument("--max-games-fvi", type=int, default=None, help="newest seat-games the FVI trainers use")
    ap.add_argument("--until", default="09:00", help="when to stop starting new work: local time HH:MM (next occurrence) or 'YYYY-MM-DD HH:MM'")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--games-first", type=int, default=24, help="imitation games in iteration 0")
    ap.add_argument("--games-per-iter", type=int, default=16)
    ap.add_argument("--last-iters", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--stark", action="store_true",
                    help="stark raving mad self-play: whole/staged battles, rampage packages, follow-through")
    ap.add_argument("--package-abort", type=float, default=0.8,
                    help="with --stark: abort a package when realized + expected conquests < this x the plan (<0: never)")
    ap.add_argument("--barrier", action="store_true",
                    help="old behaviour: each iteration waits for all its games before training (idles cores on slow games)")
    a = ap.parse_args()
    a.run = a.run or ("lite" if a.lite else "overnight")

    run_dir = os.path.join(ROOT, "runs", a.run)
    os.makedirs(run_dir, exist_ok=True)
    weights_dir = os.path.join(ROOT, "weights-lite" if a.lite else "weights")
    TRAIN_OPTS.update(weights_dir=weights_dir, max_games_td=a.max_games_td, max_games_fvi=a.max_games_fvi)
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

    ensure_weights(weights_dir, run_dir, lite=a.lite)
    cfg_base = dict(run=a.run, top_k=a.top_k, train_temperature=a.temperature, lite=a.lite, weights_dir=weights_dir)
    if a.stark:
        cfg_base.update(STARK, package_abort=a.package_abort if a.package_abort >= 0 else None)
    if a.selfplay_round_cap:
        cfg_base["selfplay_round_cap"] = a.selfplay_round_cap
    data_dir = default_config(**cfg_base)["data_dir"]
    it = next_iter(data_dir)
    if it > 0 and not a.barrier:
        continuous(a, run_dir, cfg_base, it, deadline, weights_dir)
        log(run_dir, "done (deadline reached)")
        return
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
