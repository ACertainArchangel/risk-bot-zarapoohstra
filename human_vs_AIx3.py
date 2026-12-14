"""4-player Risk: you in the browser against three Claude Code players, each on its own bridge
(agents/claude_code.py). Turn order is shuffled. Run: python3 human_vs_AIx3.py

Each AI is driven from its own terminal / Claude Code session through cc_play.py:
  python3 cc_play.py wait --port <port>
  python3 cc_play.py reply <id> '<json reply>' --port <port>
"""
import random

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent
from agents.human import hold_page, save_game_log
from agents.claude_code import ClaudeCodeAgent

AI_PORTS = {"Claude": 8765, "Claudio": 8766, "Claub": 8767}  # one bridge per AI; the human UI is on 8000

roles = ["Human", *AI_PORTS]
random.shuffle(roles)
game = GameHighLevel(4, name_from_playernum=lambda i: roles[i])
by_role = dict(zip(roles, game.players))
print("Turn order:", ", ".join(roles))

ais = {name: ClaudeCodeAgent(by_role[name], port=port, talk=True, verbose=True) for name, port in AI_PORTS.items()}
for name, port in AI_PORTS.items():
    print(f"  {name}: python3 cc_play.py wait --port {port}")

agents = {by_role["Human"].player_id: HumanAgent(by_role["Human"])}
agents.update({by_role[name].player_id: ai for name, ai in ais.items()})

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()
for ai in ais.values():
    ai.close()

save_game_log(game, "human_vs_AIx3")
hold_page()  # Keeps the page up so you can see the final board
