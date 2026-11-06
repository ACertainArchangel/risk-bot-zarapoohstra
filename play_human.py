"""Play Risk in the browser against random bots: python play_human.py"""
import random as rand
import time

from riskgamelib.highlevel import GameHighLevel, GamePhase
from agents.human import HumanAgent


class RandomAgent:
    """Stand-in for the real bots: same interface, loop() plays until it isn't this player's turn."""
    def __init__(self, player, delay: float = 0.4):
        self.player = player
        self.delay = delay  # seconds per action, so a human can follow along

    def loop(self):
        p = self.player
        while p.is_my_turn() and p.game.game_phase != GamePhase.GAME_OVER:
            phase = p.game.game_phase
            time.sleep(self.delay / 20 if phase == GamePhase.SETUP else self.delay)
            if phase == GamePhase.REINFORCEMENT:
                p.trade_cards()
            moves = p.get_possible_moves()
            if phase in (GamePhase.ATTACK, GamePhase.FORTIFY) and (not moves or rand.random() < 0.1):
                p.end_phase()
            else:
                p.move_to_func(rand.choice(tuple(moves)))()


game = GameHighLevel(4)
human, *bots = game.players
agents = {human.player_id: HumanAgent(human)}
agents.update({bot.player_id: RandomAgent(bot) for bot in bots})

while game.game_phase != GamePhase.GAME_OVER:
    agents[game.current_player.player_id].loop()

input("Game over. Press Enter to quit.")  # keeps the page up so you can see the final board
