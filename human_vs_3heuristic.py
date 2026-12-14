"""Play Risk in the browser against random bots: python play_human.py"""
import random as rand
import time

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent, RandomAgent, HeuristicAgent
from agents.human import hold_page, save_game_log

BOT_DELAY = 0.75  # seconds per bot action (each army placed, each dice roll); the page refreshes every 0.5 s

# Anti-human options (off by default: they cost strength against other bots, see agents/heuristic.py)
ANTI_HUMAN = dict(isolate_size=2, deny_weight=2.0, fixation_chance=0.2, doomed_attacks=True)

game = GameHighLevel(4)
human, *bots = game.players
agents = {human.player_id: HumanAgent(human)}
agents.update({bot.player_id: HeuristicAgent(bot, aggression=aggression, delay=BOT_DELAY, **ANTI_HUMAN) for bot, aggression in zip(bots, [0.0, 0.5, 1.0])})

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()

save_game_log(game, "human_vs_3heuristic")
hold_page()  # Keeps the page up so you can see the final board
