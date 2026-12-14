"""4-player Risk: you in the browser, Claude Code (through agents/claude_code.py + cc_play.py), the heuristic bot
and a random bot. Turn order is shuffled. Run: python3 human_cc_heuristic_random.py"""
import random

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent, RandomAgent, HeuristicAgent
from agents.claude_code import ClaudeCodeAgent
from agents.human import hold_page, save_game_log

BOT_DELAY = 0.75  # seconds per heuristic/random action, so you can follow along

roles = ["You", "Claude", "Heuristic", "Random"]
random.shuffle(roles)
game = GameHighLevel(4, name_from_playernum=lambda i: roles[i])
by_role = dict(zip(roles, game.players))
print("Turn order:", ", ".join(roles))

claude = ClaudeCodeAgent(by_role["Claude"], talk=True, verbose=True)
agents = {
    by_role["You"].player_id: HumanAgent(by_role["You"]),
    by_role["Claude"].player_id: claude,
    by_role["Heuristic"].player_id: HeuristicAgent(by_role["Heuristic"], delay=BOT_DELAY, chat=True),
    by_role["Random"].player_id: RandomAgent(by_role["Random"], delay=BOT_DELAY),
}

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()
claude.close()

save_game_log(game, "human_cc_heuristic_random")
hold_page()  # Keeps the page up so you can see the final board
