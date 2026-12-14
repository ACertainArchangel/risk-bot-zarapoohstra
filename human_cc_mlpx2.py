"""4-player Risk: you in the browser, Claude Code (through agents/claude_code.py + cc_play.py) and two copies of the
newest lite MLP value agent (weights-lite/mlp), at the same settings as the tournaments' best run (top_k 16, greedy).
Turn order is shuffled. Run: python3 human_cc_mlpx2.py [snapshot tag, e.g. iter255; default: newest] [--mad]
--mad: "mad MLPs", which also consider every attack rolled to the end (ValueAgent battles=True)
--stark: "stark raving mad MLPs": battles, staged battles, rampage move packages and follow-through, all on
--plans: also multi-stack plans (eliminations, continents) as one move; --combos: also placement + unlocked attack"""
import random
import sys

import numpy as np

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent, ValueAgent
from agents import models as M
from agents.claude_code import ClaudeCodeAgent
from agents.human import hold_page, save_game_log

BOT_DELAY = 0.75  # seconds per MLP action, so you can follow along
WEIGHTS = "weights-lite"
TOP_K = 16

STARK = "--stark" in sys.argv
MAD = "--mad" in sys.argv or STARK
PLANS, COMBOS = "--plans" in sys.argv, "--combos" in sys.argv
args = [a for a in sys.argv[1:] if a not in ("--mad", "--stark", "--plans", "--combos")]
tag = args[0] if args else M.list_snapshots("mlp", WEIGHTS)[-1]  # pinned now: the box keeps syncing new ones
model = M.load_model("mlp", WEIGHTS, tag=tag)
print(f"{'Stark raving mad MLPs' if STARK else 'Mad MLPs' if MAD else 'MLPs'}: mlp-lite@{tag}, top_k {TOP_K}"
      f"{', battles + stages + packages + follow-through' if STARK else ', whole-battle attacks' if MAD else ''}"
      f"{' + plans' if PLANS else ''}{' + combos' if COMBOS else ''}")

roles = ["You", "Claude", "MLP-A", "MLP-B"]
random.shuffle(roles)
game = GameHighLevel(4, name_from_playernum=lambda i: roles[i])
by_role = dict(zip(roles, game.players))
print("Turn order:", ", ".join(roles))

claude = ClaudeCodeAgent(by_role["Claude"], talk=True, verbose=True)
agents = {
    by_role["You"].player_id: HumanAgent(by_role["You"]),
    by_role["Claude"].player_id: claude,
}
for name in ("MLP-A", "MLP-B"):
    agents[by_role[name].player_id] = ValueAgent(by_role[name], model=model, kind="mlp", top_k=TOP_K, temperature=0.0,
                                                 delay=BOT_DELAY, rng=np.random.default_rng(), lite=True, battles=MAD,
                                                 stages=STARK, packages=STARK, follow_through=STARK,
                                                 plans=PLANS, combos=COMBOS)

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()
claude.close()

save_game_log(game, "human_cc_mlpx2")
hold_page()  # Keeps the page up so you can see the final board
