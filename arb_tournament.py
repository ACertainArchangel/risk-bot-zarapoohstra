"""4-player Risk with any mix of seats: humans in the browser, Claude Code sessions, value agents and bots. Turn order
is shuffled.

Run: python3 arb_tournament.py <seat> [--name NAME] <seat> [--name NAME] <seat> [<seat>] [--plain | --mad --stark --plans --combos]

Three seats: you (in the browser) against them. Four seats: exactly those four, so you can sit out
(e.g. python3 arb_tournament.py cc cc mlp heuristic). With no human seat, a watch-only page opens on port 8000
instead (every hand and every message shown).
--name NAME right after a seat gives that seat its display name, e.g.
  python3 arb_tournament.py mlp --name Napoleon linear --name Wellington heuristic
(to name yourself, give all four seats with yourself as `human --name ...`).

Seats (case-insensitive):
  human              another browser player (its own tab and port: 8000, 8001, ...)
  cc                 a Claude Code session on its own bridge (8765, 8766, ...); whichever session dials in plays it.
                     Tell the session: fetch http://127.0.0.1:<port>/ and follow the instructions it returns
                     (or drive it yourself with cc_play.py wait / reply --port <port>).
                     So for Sonnet vs Opus, dial one seat in from a Sonnet session and the other from an Opus one
  mlp, linear, trees, oblique
                     the lite value agents (weights-lite/), snapshot iter267 (the one every reported result uses: the
                     later, stark-trained snapshots play worse); pick another with @tag, e.g. mlp@iter255, or
                     mlp@latest for the newest. top_k 16, greedy, as in the tournaments' best run
  heuristic, random  the rule-based bots

Value agent search (every value seat). Default: the full harness, i.e. --stark --plans --combos (84% against
heuristic, heuristic, random; the strongest setting tested). Give any of these flags to use only those instead:
  --plain: none of the below (top_k 16 search only)
  --mad: also consider every attack rolled to the end (ValueAgent battles=True)
  --stark: battles, staged battles, rampage move packages and follow-through, all on
  --plans: also multi-stack plans (eliminations, continents) as one move; --combos: also placement + unlocked attack
"""
import random
import sys
from collections import Counter

import numpy as np

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent, RandomAgent, HeuristicAgent, ValueAgent
from agents.human import SpectatorAgent, hold_page, save_game_log

BOT_DELAY = 0.75  # seconds per bot action, so you can follow along
WEIGHTS = "weights-lite"
TOP_K = 16
DEFAULT_TAG = "iter267"
VALUE_KINDS = {"mlp": "mlp", "linear": "linear", "trees": "extratrees", "oblique": "oblique"}
LABELS = {"human": "Human", "cc": "Claude", "mlp": "MLP", "linear": "Linear", "trees": "Trees", "oblique": "Oblique",
          "heuristic": "Heuristic", "random": "Random"}
FLAGS = ("--plain", "--mad", "--stark", "--plans", "--combos")

given = [a for a in sys.argv[1:] if a in FLAGS]
if not given:  # default: the full harness
    given = ["--stark", "--plans", "--combos"]
STARK = "--stark" in given
MAD = "--mad" in given or STARK
PLANS, COMBOS = "--plans" in given, "--combos" in given

# Seats, each optionally followed by --name NAME
seats, custom = [], {}
args = [a for a in sys.argv[1:] if a not in FLAGS]
i = 0
while i < len(args):
    if args[i] == "--name":
        if not seats or i + 1 >= len(args):
            sys.exit("--name NAME goes right after the seat it names")
        custom[len(seats) - 1] = args[i + 1]
        i += 2
        continue
    seats.append(args[i].lower())
    i += 1
if len(seats) == 3:
    seats = ["you"] + seats
    custom = {k + 1: v for k, v in custom.items()}
if len(seats) != 4:
    sys.exit(__doc__)
for s in seats:
    if s != "you" and s.partition("@")[0] not in LABELS:
        sys.exit(f"Unknown seat {s!r}. Choose from: {', '.join(LABELS)}")

# Display names: "You" for the implied human; repeated kinds get letters (MLP-A, MLP-B); pinned tags are shown
counts, seen = Counter(s.partition("@")[0] for s in seats), Counter()
names = []
for s in seats:
    kind, _, tag = s.partition("@")
    if kind == "you":
        names.append("You")
        continue
    name = LABELS[kind] + (f"@{tag}" if tag else "")
    if counts[kind] > 1:
        name += "-" + "ABCD"[seen[kind]]
        seen[kind] += 1
    names.append(name)
names = [custom.get(i, n) for i, n in enumerate(names)]
if len(set(names)) < 4:
    sys.exit(f"Two seats share a name: {', '.join(names)}")

order = list(range(4))
random.shuffle(order)
game = GameHighLevel(4, name_from_playernum=lambda i: names[order[i]])
players = {order[i]: pl for i, pl in enumerate(game.players)}  # seat index -> player
print("Turn order:", ", ".join(names[i] for i in order))

spectator = None if any(s.partition("@")[0] in ("you", "human") for s in seats) else SpectatorAgent(game)
models = {}  # (kind, tag) -> model, loaded once and shared between seats
human_port, cc_port = 8000, 8765
agents, ccs = {}, []
for i, s in enumerate(seats):
    kind, _, tag = s.partition("@")
    player = players[i]
    if kind in ("you", "human"):
        agent = HumanAgent(player, port=human_port)
        human_port += 1
    elif kind == "cc":
        from agents.claude_code import ClaudeCodeAgent
        agent = ClaudeCodeAgent(player, port=cc_port, talk=True, verbose=True)
        print(f"  {names[i]}: tell a Claude Code session: fetch http://127.0.0.1:{cc_port}/ and follow the "
              f"instructions it returns")
        ccs.append(agent)
        cc_port += 1
    elif kind in VALUE_KINDS:
        from agents import models as M
        mk = VALUE_KINDS[kind]
        tag = M.list_snapshots(mk, WEIGHTS)[-1] if tag == "latest" else (tag or DEFAULT_TAG)
        if (mk, tag) not in models:
            models[mk, tag] = M.load_model(mk, WEIGHTS, tag=tag)
            print(f"  {names[i]}: {mk}-lite@{tag}, top_k {TOP_K}")
        agent = ValueAgent(player, model=models[mk, tag], kind=mk, top_k=TOP_K, temperature=0.0, delay=BOT_DELAY,
                           rng=np.random.default_rng(), lite=True, battles=MAD, stages=STARK, packages=STARK,
                           follow_through=STARK, plans=PLANS, combos=COMBOS)
    elif kind == "heuristic":
        agent = HeuristicAgent(player, delay=BOT_DELAY, chat=True)
    else:
        agent = RandomAgent(player, delay=BOT_DELAY)
    agents[player.player_id] = agent
if models:
    print("Value agents: " + (" + ".join(x for x, on in (("stark raving mad" if STARK else "mad", MAD), ("plans", PLANS),
                                                          ("combos", COMBOS)) if on) or "plain"))

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()
for cc in ccs:
    cc.close()

save_game_log(game, "arb_tournament_" + "_".join(s.replace("@", "-") for s in seats))
hold_page()  # Keeps the page(s) up so you can see the final board
