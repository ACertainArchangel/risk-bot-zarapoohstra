from abc import ABC, abstractmethod
from riskgamelib.highlevel import GamePhase, PlayerHighLevel

class Agent(ABC):
    def __init__(self, player: PlayerHighLevel):
        self.player = player
        self.game = player.game

    @abstractmethod
    def loop(self):
        """Play until it's no longer this player's turn or the game is over, then return."""
        ...

    def my_turn(self) -> bool:
        """Whether it is currently this agent's turn."""
        return self.player.is_my_turn() and self.game.game_phase != GamePhase.GAME_OVER