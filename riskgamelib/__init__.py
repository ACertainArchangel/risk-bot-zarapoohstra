import logging
import uuid

from .data import TERRITORY_DATA, territories, continents
from .game.game_state import GameState, GamePhase
from .game.player import Player
from .game.territory import Territory, TerritoryManager
from .game.combat import CombatEngine, CombatResult
from .game.cards import CardManager, CardType
from .game.notepad import NotepadManager

__version__ = "0.1.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())


def new_game(num_players: int, game_id: str | None = None) -> GameState:
    """Create a GameState on the standard 42-territory board."""
    return GameState(game_id or uuid.uuid4().hex[:8], num_players, TERRITORY_DATA) # We might make this work for other maps in the future, but for now we just use the standard 42-territory board.


__all__ = [
    "new_game", "GameState", "GamePhase", "Player", "Territory", "TerritoryManager",
    "CombatEngine", "CombatResult", "CardManager", "CardType", "NotepadManager",
    "TERRITORY_DATA", "territories", "continents", "__version__",
]
