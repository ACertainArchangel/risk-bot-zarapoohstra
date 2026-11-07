from abc import ABC, abstractmethod
from riskgamelib.highlevel import GamePhase, PlayerHighLevel

class Agent(ABC):
    def __init__(self, player: PlayerHighLevel, *args, **kwargs):
        self.player = player
        self.game = player.game

    @abstractmethod
    def loop(self):
        """Execute this agent's turn."""
        ...

    @abstractmethod
    def my_turn(self) -> bool:
        """Whether it is currently this agent's turn."""
        ...