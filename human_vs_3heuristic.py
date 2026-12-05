"""Play Risk in the browser against random bots: python play_human.py"""
import random as rand
import time

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents import HumanAgent, RandomAgent, HeuristicAgent

game = GameHighLevel(4)
human, *bots = game.players
agents = {human.player_id: HumanAgent(human)}
agents.update({bot.player_id: HeuristicAgent(bot) for bot in bots})

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()

input("Game over. Press Enter to quit.")  # keeps the page up so you can see the final board
