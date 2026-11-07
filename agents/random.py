import random as rand
import time
from riskgamelib.highlevel import GamePhase
from .agent import Agent

class RandomAgent(Agent):
    """Stand-in for the real bots: same interface, loop() plays until it isn't this player's turn."""
    def __init__(self, player, delay: float = 0.4, pass_on_attack_prob=0.1):
        super().__init__(player)
        self.delay = delay  # seconds per action, so a human can follow along
        self.pass_on_attack_prob = pass_on_attack_prob

    def loop(self):
        p = self.player
        while p.is_my_turn() and p.game.game_phase != GamePhase.GAME_OVER:
            phase = p.game.game_phase
            time.sleep(self.delay)
            if phase == GamePhase.REINFORCEMENT:
                p.trade_cards()
            moves = p.get_possible_moves()
            if phase in (GamePhase.ATTACK, GamePhase.FORTIFY) and (not moves or rand.random() < self.pass_on_attack_prob):
                p.end_phase()
            else:
                p.move_to_func(rand.choice(tuple(moves)))()