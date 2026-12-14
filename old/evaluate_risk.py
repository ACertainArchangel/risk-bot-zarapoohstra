import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys


def make_agent(label, player, seed, cap):
    from agents import HeuristicAgent, LLMAgent, RandomAgent, ValueAgent

    if label == "random":
        return RandomAgent(player, delay=0)
    if label in ("heuristic", "heuristic-roll", "heuristic-battle"):
        agent = HeuristicAgent(player, seed=seed)
        agent.ev_mode = label.partition("-")[2] or "off"
        return agent
    if label.startswith("llm:") and len(label) > 4:
        return LLMAgent(player, model=label[4:], seed=seed, max_rounds=cap)
    if label in ("linear", "mlp", "extratrees", "oblique"):
        from agents.models import ValueModel, load_model
        import numpy as np
        current = Path("weights") / label / "current"
        if current.is_file():  # ZIP extraction on Windows can turn a symlink into a text file.
            checkpoint = current.parent / current.read_text().strip()
            model = ValueModel.load(str(checkpoint))
        else:
            model = load_model(label)
        return ValueAgent(player, kind=label, model=model, temperature=0,
                          chatter=False, rng=np.random.default_rng(seed))
    raise ValueError(f"Unknown agent {label!r}")


def play(seed, candidate, seat, opponents, cap):
    from riskgamelib.highlevel import GameHighLevel, GamePhase
    from training.selfplay import final_rewards

    random.seed(seed)
    game = GameHighLevel(4, territory_cards=False)
    order = list(game.game.player_order)
    players = {p.player_id: p for p in game.players}
    labels = list(opponents)
    labels.insert(seat, candidate)
    initial = sorted((name, order.index(t.owner), int(t.army_count))
                     for name, t in game.game.territory_manager.territories.items())
    setup = hashlib.sha256(json.dumps(initial).encode()).hexdigest()
    agents = {pid: make_agent(label, players[pid], seed * 4 + i, cap)
              for i, (pid, label) in enumerate(zip(order, labels))}
    first_round = None
    while game.game_phase != GamePhase.GAME_OVER:
        if game.game_phase != GamePhase.SETUP:
            if first_round is None:
                first_round = game.turn_number
            if game.turn_number - first_round >= cap:
                break
        agents[game.current_player.player_id].loop()
    capped = game.game_phase != GamePhase.GAME_OVER
    rewards = final_rewards(game)
    winner = None if capped else order.index(max(rewards, key=rewards.get))
    stats = {str(i + 1): agents[pid].stats for i, pid in enumerate(order)
             if labels[i].startswith("llm:")}
    return dict(seed=seed, candidate=candidate, seat=seat+1, lineup=json.dumps(labels),
                initial_board=setup, round_cap=cap, rounds=cap if capped else game.turn_number-first_round+1,
                capped=int(capped), winner_seat="" if capped else winner+1,
                winner_agent="" if capped else labels[winner], candidate_win=int(winner == seat),
                candidate_reward=rewards[order[seat]], llm_stats=json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", default=["heuristic", "heuristic-roll", "heuristic-battle"])
    parser.add_argument("--opponents", nargs=3, default=["random"]*3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--round-cap", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.seeds, args.round_cap) < 1 or args.seed < 0:
        parser.error("Use positive seeds count and round cap, and a nonnegative starting seed.")
    if len(set(args.candidates)) != len(args.candidates):
        parser.error("Each candidate must appear only once.")
    if os.environ.get("PYTHONHASHSEED") != "0":
        return subprocess.call([sys.executable, __file__, *sys.argv[1:]],
                               env=dict(os.environ, PYTHONHASHSEED="0"))
    sys.path.insert(0, str(Path.cwd()))
    with args.output.open("x", newline="", encoding="utf-8") as output:
        writer = None
        for seed in range(args.seed, args.seed + args.seeds):
            for seat in range(4):
                for candidate in args.candidates:
                    row = play(seed, candidate, seat, args.opponents, args.round_cap)
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    output.flush()
            print(f"Finished seed {seed}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
