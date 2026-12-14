"""
Play tournament games and record them (see tournaments/__init__.py for player specs).

Pool mode (--players): every game seats 4 players from the pool, those with the fewest finished games first
(random tiebreak), so coverage stays even however long it runs; with fewer than 4 in the pool, seats repeat.
Lineup mode (--lineup, repeatable): fixed 4-spec lineups (duplicates allowed), rotated game by game, e.g. each
model vs the same opponent set for the head-to-head hypotheses. One value model per game also keeps games fast:
the heuristics close games out, while a table of weak value models can drag on to the round cap. Seat order is shuffled every game in both modes.

Each finished game is committed immediately, so Ctrl-C loses only the games in progress and a later run with the
same database just adds more games.

  python3 -m tournaments.run --players random heuristic mlp@latest oblique@latest --games 200 --workers 6
  python3 -m tournaments.run --lineup mlp@iter020 heuristic heuristic random --games 100 --batch h1-mlp
  python3 -m tournaments.run --lineup human:gabriel claude-code:opus heuristic mlp@latest --games 3 --workers 1
"""

from __future__ import annotations

import argparse
import os
import queue
import random
import shlex
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tournaments import db
from tournaments.players import resolve

ROUND_CAP = 200


LOG_DIR_ENV = "RISK_TOURNAMENT_LOG_DIR"  # set by --save-logs; read in the workers


def _save_game_log(seed, seats, agents, out):
    """--save-logs: the engine's event log for one game (failed games too), as runs/tournaments/<batch>/<seed>.log."""
    d = os.environ.get(LOG_DIR_ENV)
    if not d or not agents:
        return
    try:
        game = next(iter(agents.values())).game.game
        head = [f"seed {seed}", "ok" if out.get("ok") else f"FAILED: {(out.get('error') or '').splitlines()[0][:300]}"]
        for i, (pid, kind, config, _) in enumerate(seats):
            s = out["seats"][i]
            head.append(f"seat {i}: player {pid} ({kind}) rank {s.get('rank')} reward {s.get('reward')}")
        with open(os.path.join(d, f"{seed}.log"), "w", encoding="utf-8") as f:
            f.write("\n".join(head) + "\n\n" + "\n".join(game.game_log) + "\n")
    except Exception:
        pass  # a log is a convenience: never let it fail the game


def play(args) -> dict:
    """One game in a worker process. seats: list of (player_id, kind, config, runtime)."""
    seed, seats, round_cap, bot_delay = args
    out = {"seed": seed, "round_cap": round_cap, "ok": False,
           "seats": [{"seat": i, "player_id": pid} for i, (pid, _, _, _) in enumerate(seats)]}
    agents = {}
    try:
        import numpy as np
        import torch
        torch.set_num_threads(1)
        from riskgamelib.highlevel import GameHighLevel, GamePhase
        from training.selfplay import final_rewards
        from tournaments.players import build

        random.seed(seed)  # the engine's dice use the global RNG
        np.random.seed(seed % 2**32)
        game = GameHighLevel(len(seats), territory_cards=False)
        with_human = any(kind == "human" for _, kind, _, _ in seats)
        for i, (player, (pid, kind, config, runtime)) in enumerate(zip(game.players, seats)):
            rt = dict(runtime or {}, bot_delay=bot_delay if with_human else 0.0)
            agents[player.player_id] = build(player, kind, config, seed * 10 + i, round_cap, rt)

        gs = game.game
        elim_order, out_count = {}, 0
        by_name = {p.name: p.player_id for p in game.players}
        log_mark = 0
        t0 = time.perf_counter()
        start_round, loops = None, 0
        while game.game_phase != GamePhase.GAME_OVER:
            if start_round is None and game.game_phase != GamePhase.SETUP:
                start_round = game.turn_number
            if start_round is not None and game.turn_number - start_round >= round_cap:
                break
            agents[game.current_player.player_id].loop()
            # Elimination order from the engine's event log, so two players knocked out in one turn still get
            # distinct places (the first one out ranks lower)
            for line in gs.game_log[log_mark:]:
                if line.endswith(" has been eliminated!"):
                    name = line.split("] ", 1)[-1][:-len(" has been eliminated!")]
                    if by_name.get(name) is not None and by_name[name] not in elim_order:
                        elim_order[by_name[name]] = out_count
                        out_count += 1
            log_mark = len(gs.game_log)
            for p, pl in gs.players.items():  # safety net if a log line was missed
                if pl.is_eliminated and p not in elim_order:
                    elim_order[p] = out_count
                    out_count += 1
            loops += 1
            if loops > 400000:
                raise RuntimeError("game did not finish (stuck agent?)")

        rewards = final_rewards(game)
        tm = gs.territory_manager
        pids = [p.player_id for p in game.players]
        # Finishing order: alive players by reward (the winner, or army share at the cap), then the eliminated,
        # latest out first. Equal keys share a rank.
        key = {p: ((1, rewards[p]) if p not in elim_order else (0, elim_order[p])) for p in pids}
        order = sorted(pids, key=lambda p: key[p], reverse=True)
        ranks = {}
        for i, p in enumerate(order):
            ranks[p] = ranks[order[i - 1]] if i and key[p] == key[order[i - 1]] else i + 1
        for s, p in zip(out["seats"], pids):
            agent = agents[p]
            s.update(reward=round(rewards[p], 6), rank=ranks[p], eliminated_at=elim_order.get(p),
                     territories=len(gs.players[p].territories),
                     armies=sum(tm.get_territory(t).army_count for t in gs.players[p].territories),
                     stats=getattr(agent, "stats", None))
        out.update(ok=True, rounds=game.turn_number - (start_round or game.turn_number),
                   capped=game.game_phase != GamePhase.GAME_OVER, seconds=round(time.perf_counter() - t0, 1))
    except Exception as e:  # a crashed game is recorded as failed, the run goes on
        out["error"] = f"{e!r}\n{traceback.format_exc()[-2500:]}"
    finally:
        _save_game_log(seed, seats, agents, out)
        # interactive players: tell the client the game is over and free the port for the next game
        for agent in agents.values():
            if hasattr(agent, "shutdown"):
                try:
                    agent.shutdown()
                except Exception:
                    pass
    return out


def code_version() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return (sha + "-dirty" if dirty else sha) or None
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--players", nargs="+", help="pool of player specs")
    mode.add_argument("--lineup", nargs=4, action="append",
                      help="exactly 4 player specs; repeat --lineup to rotate between several lineups game by game")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--batch", default=None, help="label for this run (default: a timestamp)")
    ap.add_argument("--round-cap", type=int, default=ROUND_CAP)
    ap.add_argument("--seed", type=int, default=None, help="base seed (default: from the clock)")
    ap.add_argument("--bot-delay", type=float, default=0.75,
                    help="seconds per random/heuristic action in games with a human (pacing only)")
    ap.add_argument("--db", default=db.DEFAULT_DB)
    ap.add_argument("--save-logs", action="store_true",
                    help="write each game's event log to runs/tournaments/<batch>/<seed>.log, and for LLM seats (llm, "
                         "claude-cli) every prompt and reply to <seed>_seat<i>_llm.jsonl")
    a = ap.parse_args()

    con = db.connect(a.db)
    specs = a.players or [s for lu in a.lineup for s in lu]
    resolved = {}
    for spec in specs:
        if spec not in resolved:
            p = resolve(spec)
            p["id"] = db.upsert_player(con, p)
            resolved[spec] = p
    interactive = {p["id"]: p for p in resolved.values() if p.get("exclusive")}
    ports = [p["runtime"]["port"] for p in interactive.values()]
    if len(ports) != len(set(ports)):
        sys.exit("two interactive players share a port: give each its own, e.g. claude-code:b:port=8766")
    for lu in a.lineup or []:
        excl = [resolved[s]["id"] for s in lu if resolved[s].get("exclusive")]
        if len(excl) != len(set(excl)):
            sys.exit("an interactive player can only take one seat in a game")
    rotation = 0
    batch = a.batch or time.strftime("batch-%Y%m%d-%H%M%S")
    if a.save_logs:
        os.environ[LOG_DIR_ENV] = os.path.join(ROOT, "runs", "tournaments", batch)
        os.makedirs(os.environ[LOG_DIR_ENV], exist_ok=True)
    db.add_batch(con, batch, " ".join(shlex.quote(x) for x in sys.argv), code_version())
    base_seed = a.seed if a.seed is not None else int(time.time())
    rng = random.Random(base_seed)
    print(f"[{batch}] {a.games} games, {a.workers} workers, round cap {a.round_cap}: "
          + ", ".join(sorted({p['name'] for p in resolved.values()})), flush=True)

    counts = db.game_counts(con)  # finished games per player id, plus games in flight (kept live below)

    busy = set()  # interactive player ids seated in a game in progress

    def pick():
        """4 seats for the next game, or None if it has to wait for an interactive player to be free."""
        nonlocal rotation
        if a.lineup:
            for k in range(len(a.lineup)):  # next lineup in rotation whose interactive players are free
                lu = a.lineup[(rotation + k) % len(a.lineup)]
                seats = [resolved[s] for s in lu]
                if not any(p["id"] in busy for p in seats):
                    rotation = (rotation + k + 1) % len(a.lineup)
                    break
            else:
                return None
        else:
            pool = [p for p in {p["id"]: p for p in resolved.values()}.values() if p["id"] not in busy]
            rng.shuffle(pool)
            pool.sort(key=lambda p: counts.get(p["id"], 0))
            if len(pool) >= 4:
                seats = pool[:4]
            else:  # fewer than 4 available: repeat the non-interactive ones
                fill = [p for p in pool if not p.get("exclusive")]
                if not fill:
                    return None
                seats = pool + [fill[i % len(fill)] for i in range(4 - len(pool))]
        seats = list(seats)
        busy.update(p["id"] for p in seats if p.get("exclusive"))
        rng.shuffle(seats)
        for p in seats:
            counts[p["id"]] = counts.get(p["id"], 0) + 1
        return seats

    from multiprocessing import get_context
    # Spawned workers are fresh interpreters that read this at startup: some search tie-breaks follow set order, so
    # without a fixed hash seed the same game seed can play out differently
    os.environ.setdefault("PYTHONHASHSEED", "0")
    done: "queue.Queue[dict]" = queue.Queue()
    pool = get_context("spawn").Pool(a.workers, maxtasksperchild=8)
    submitted = finished = failed = 0
    in_flight = 0
    t0 = time.time()
    try:
        while finished + failed < a.games:
            while in_flight < a.workers and submitted < a.games:
                seats = pick()
                if seats is None:
                    break
                seed = base_seed * 1000 + submitted
                args = (seed, [(p["id"], p["kind"], p["config"], p.get("runtime")) for p in seats], a.round_cap, a.bot_delay)
                names = [p["name"] for p in seats]
                excl = {p["id"] for p in seats if p.get("exclusive")}
                pool.apply_async(play, (args,), callback=lambda r, n=names, x=excl: done.put(dict(r, names=n, excl=x)),
                                 error_callback=lambda e, s=seed, ss=seats, n=names, x=excl: done.put(
                                     {"seed": s, "round_cap": a.round_cap, "ok": False, "error": repr(e), "names": n,
                                      "excl": x, "seats": [{"seat": i, "player_id": p["id"]} for i, p in enumerate(ss)]}))
                for p in seats:
                    if p.get("exclusive"):
                        port = p["runtime"]["port"]
                        if p["kind"] == "human":
                            print(f"[{batch}] {p['name']} is seated: http://127.0.0.1:{port}/", flush=True)
                        else:
                            from agents.claude_code import session_prompt
                            print(f"[{batch}] {p['name']} is seated on port {port}. For a fresh Claude Code session, "
                                  f"paste:\n\n{session_prompt(port)}\n", flush=True)
                submitted += 1
                in_flight += 1
            try:
                res = done.get(timeout=30)
            except queue.Empty:
                continue
            in_flight -= 1
            busy.difference_update(res.pop("excl", set()))
            gid = db.insert_game(con, batch, res)
            if res["ok"]:
                finished += 1
                order = sorted(zip(res["seats"], res["names"]), key=lambda x: x[0]["rank"])
                print(f"[{batch}] game {gid} ({finished}/{a.games}, {res['seconds']:.0f}s, {res['rounds']} rounds"
                      f"{', capped' if res['capped'] else ''}): " + " > ".join(n for _, n in order), flush=True)
            else:
                failed += 1
                print(f"[{batch}] game {gid} FAILED ({' '.join(res['names'])}): {res['error'][:400]}", flush=True)
    except KeyboardInterrupt:
        print(f"\n[{batch}] interrupted: {in_flight} games in progress dropped", flush=True)
    finally:
        pool.terminate()
        pool.join()
    print(f"[{batch}] done: {finished} games, {failed} failed, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
