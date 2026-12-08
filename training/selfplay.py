"""
Self-play data collection: many 4-player games in parallel worker processes, each value-agent seat logging its
decisions (agents.value_agent.DecisionRecorder) to training_data/<run>/iter_XXX/.

Game configuration (answers the proposal feedback):
  * 4 players per game, seat order shuffled every game (so learners see every turn position).
  * Round cap 200 main-game rounds (initial placement not counted); 60 in self-play collection (SELFPLAY_ROUND_CAP). Reward: a win is 1, every other seat 0; at the cap 0.4 is shared
    among the surviving players in proportion to army share squared (the README's scheme). No intermediate rewards.
  * Seats per game (the opponent pool):
      - `learners` seats: current weights of a learner kind, drawn uniformly from LEARNER_KINDS (the same kind can
        appear twice: that's self-play), Boltzmann exploration at temperature `train_temperature`.
      - remaining seats, each drawn from: heuristic (p_heuristic), random (p_random), a past snapshot of a learner
        (p_snapshot; falls back to heuristic when no snapshots exist yet). Snapshots play greedily.
    Every value-agent seat records (its features are computed anyway, so the data is free); trainers can filter
    by the 'kind'/'role' stored in each file.
  * mode="imitation": every learner seat is a recording heuristic (ValueAgent with model=None): candidate features
    with the heuristic's choice. That's the data for Model A's imitation stage and the first FVI/TD iteration.

Usage: python3 -m training.selfplay --run overnight --iter 0 --games 16 --workers 8 [--mode imitation]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LEARNER_KINDS = ("linear", "mlp", "extratrees", "oblique")
ROUND_CAP = 200
SELFPLAY_ROUND_CAP = 60 # Self-play collection only: a feature dump is ~0.2 s and a learner seat scores ~200 positions a
                        # round, so a stalled 200-round game would eat a worker for hours. Heuristic games end in ~15-25.
CAP_REWARD = 0.4


def final_rewards(game) -> dict:
    """player_id -> reward. Win = 1 (others 0); at the round cap 0.4 split by army share squared."""
    from riskgamelib.highlevel import GamePhase
    from riskgamelib.game.combat import ArmyDistribution
    gs = game.game
    alive = [pid for pid, p in gs.players.items() if not p.is_eliminated]
    if game.game_phase == GamePhase.GAME_OVER or len(alive) == 1:
        winner = max(alive, key=lambda pid: len(gs.players[pid].territories))
        return {pid: float(pid == winner) for pid in gs.players}
    tm = gs.territory_manager
    armies = {pid: sum(ArmyDistribution.of(tm.get_territory(t).army_count).mean for t in gs.players[pid].territories)
              for pid in gs.players}
    total = sum(armies.values()) or 1.0
    weights = {pid: (a / total) ** 2 for pid, a in armies.items()}
    norm = sum(weights.values()) or 1.0
    return {pid: CAP_REWARD * w / norm for pid, w in weights.items()}


def _seat_plan(cfg: dict, rng: random.Random, snapshots: dict) -> list:
    """List of 4 seat specs: dicts with role, kind, tag."""
    seats = []
    for _ in range(cfg["learners"]):
        if cfg["mode"] == "imitation":
            seats.append({"role": "learner", "kind": "heuristic-recorder", "tag": None})
        else:
            seats.append({"role": "learner", "kind": rng.choice(cfg["kinds"]), "tag": None})
    while len(seats) < cfg["players"]:
        r = rng.random()
        if r < cfg["p_random"]:
            seats.append({"role": "opponent", "kind": "random", "tag": None})
        elif r < cfg["p_random"] + cfg["p_snapshot"] and cfg["mode"] != "imitation" and any(snapshots.values()):
            kind = rng.choice([k for k in cfg["kinds"] if snapshots.get(k)])
            seats.append({"role": "snapshot", "kind": kind, "tag": rng.choice(snapshots[kind])})
        else:
            seats.append({"role": "opponent", "kind": "heuristic", "tag": None})
    rng.shuffle(seats)
    return seats


def play_game(args) -> dict:
    """Worker: play one game, save every recording seat's decisions, return a summary."""
    game_idx, cfg = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        from riskgamelib.highlevel import GameHighLevel, GamePhase
        from agents.random import RandomAgent
        from agents.heuristic import HeuristicAgent
        from agents.value_agent import ValueAgent, DecisionRecorder
        from agents import models as M

        seed = cfg["seed"] * 100003 + game_idx
        rng = random.Random(seed)
        random.seed(seed) # The engine's dice use the global RNG
        np_rng = np.random.default_rng(seed)
        snapshots = {k: M.list_snapshots(k, cfg["weights_dir"]) for k in cfg["kinds"]} if cfg["mode"] != "imitation" else {}
        seats = _seat_plan(cfg, rng, snapshots)

        game = GameHighLevel(cfg["players"], territory_cards=cfg["territory_cards"])
        agents, recorders = {}, {}
        out_dir = os.path.join(cfg["data_dir"], f"iter_{cfg['iter']:03d}")
        for seat, (player, spec) in enumerate(zip(game.players, seats)):
            pid = player.player_id
            if spec["kind"] == "random":
                agents[pid] = RandomAgent(player, delay=0.0)
            elif spec["kind"] == "heuristic":
                agents[pid] = HeuristicAgent(player)
            else:
                rec = DecisionRecorder(os.path.join(out_dir, f"g{game_idx:05d}_s{seat}_{spec['kind']}_{spec['role']}.npz"),
                                       max_branches=cfg.get("record_branches"))
                recorders[pid] = (rec, seat, spec)
                if spec["kind"] == "heuristic-recorder":
                    model, temp = None, 0.0
                else:
                    model = M.load_model(spec["kind"], cfg["weights_dir"], tag=spec["tag"])
                    temp = cfg["train_temperature"] if spec["role"] == "learner" else 0.0
                agents[pid] = ValueAgent(player, model=model, kind=spec["kind"], top_k=cfg["top_k"], temperature=temp,
                                         expectation=cfg["expectation"], recorder=rec, chatter=cfg["chatter"], rng=np_rng,
                                         placement_chunks=cfg.get("placement_chunks", 3), lite=cfg.get("lite", False),
                                         **{k: cfg[k] for k in STARK_KEYS if k in cfg})

        t0 = time.perf_counter()
        loops = 0
        start_round = None # turn_number also counts initial-placement rounds; the cap counts main-game rounds
        round_cap = cfg["round_cap"] if cfg["mode"] == "imitation" else min(cfg["round_cap"], cfg.get("selfplay_round_cap", SELFPLAY_ROUND_CAP))
        while game.game_phase != GamePhase.GAME_OVER:
            if start_round is None and game.game_phase != GamePhase.SETUP:
                start_round = game.turn_number
            if start_round is not None and game.turn_number - start_round >= round_cap:
                break
            agents[game.current_player.player_id].loop()
            loops += 1
            if loops > 200000: # Safety net against a stuck agent
                break
        rounds = game.turn_number - (start_round or game.turn_number)
        rewards = final_rewards(game)
        saved = []
        for pid, (rec, seat, spec) in recorders.items():
            meta = json.dumps({"seats": seats, "rounds": rounds, "game_idx": game_idx, "seed": seed,
                               "role": spec["role"], "tag": spec["tag"], "stats": agents[pid].stats})
            path = rec.save(rewards[pid], seat, cfg["players"], spec["kind"], meta)
            if path:
                saved.append(path)
        winner = max(rewards, key=rewards.get)
        win_seat = [p.player_id for p in game.players].index(winner)
        return {"game": game_idx, "ok": True, "seconds": round(time.perf_counter() - t0, 1), "rounds": rounds,
                "capped": game.game_phase != GamePhase.GAME_OVER, "winner_kind": seats[win_seat]["kind"],
                "winner_role": seats[win_seat]["role"], "seats": [s["kind"] + ("@" + s["tag"] if s["tag"] else "") for s in seats],
                "rewards": [round(rewards[p.player_id], 3) for p in game.players], "files": saved,
                "positions": sum(a.stats["positions"] for a in agents.values() if hasattr(a, "stats"))}
    except Exception as e: # A crashed game must not kill the night
        return {"game": game_idx, "ok": False, "error": repr(e), "trace": traceback.format_exc()[-3000:]}


def collect(cfg: dict, games: int, workers: int, log_path: str, start_idx: int = 0) -> list:
    """Play `games` games over `workers` processes; append one JSON line per game to log_path."""
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    results = []
    ctx = get_context("spawn") # Fresh interpreters: no forked torch/numpy thread state
    with ctx.Pool(workers, maxtasksperchild=4) as pool:
        for res in pool.imap_unordered(play_game, [(start_idx + i, cfg) for i in range(games)]):
            res["iter"] = cfg["iter"]
            res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with open(log_path, "a") as f:
                f.write(json.dumps(res) + "\n")
            results.append(res)
            status = (f"{res['seconds']:7.1f}s rounds {res['rounds']:3d} winner {res['winner_kind']:<18}" if res["ok"]
                      else f"FAILED {res['error'][:120]}")
            print(f"[iter {cfg['iter']}] game {res['game']:5d}: {status}", flush=True)
    return results


STARK_KEYS = ("battles", "stages", "packages", "follow_through", "package_abort")  # ValueAgent's extra attack candidates
STARK = dict(battles=True, stages=True, packages=True, follow_through=True, package_abort=0.8, record_branches=8)


def default_config(**overrides) -> dict:
    cfg = dict(run="overnight", iter=0, mode="selfplay", players=4, learners=2, kinds=list(LEARNER_KINDS),
               p_random=0.15, p_snapshot=0.35, train_temperature=0.3, top_k=4, expectation="outcomes",
               territory_cards=False, chatter=True, seed=0, placement_chunks=3, round_cap=ROUND_CAP, lite=False, weights_dir=os.path.join(ROOT, "weights"),
               data_root=os.path.join(ROOT, "training_data"))
    cfg.update(overrides)
    cfg["data_dir"] = os.path.join(cfg["data_root"], cfg["run"])
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="overnight")
    ap.add_argument("--iter", type=int, default=0)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--mode", choices=["selfplay", "imitation"], default="selfplay")
    ap.add_argument("--learners", type=int, default=2)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--expectation", choices=["outcomes", "position"], default="outcomes")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--territory-cards", action="store_true")
    a = ap.parse_args()
    cfg = default_config(run=a.run, iter=a.iter, mode=a.mode, learners=a.learners, top_k=a.top_k,
                         expectation=a.expectation, train_temperature=a.temperature, seed=a.seed,
                         territory_cards=a.territory_cards)
    collect(cfg, a.games, a.workers, os.path.join(ROOT, "runs", a.run, "selfplay_log.jsonl"), start_idx=a.iter * 100000)


if __name__ == "__main__":
    main()
