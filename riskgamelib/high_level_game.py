from .data import TERRITORY_DATA
from .game.game_state import GameState
import uuid
from typing import List, Dict, Optional

def _new_game(num_players: int, game_id: str | None = None) -> GameState:
    """Create a GameState on the standard 42-territory board."""
    return GameState(uuid.uuid4().hex[:8], num_players, TERRITORY_DATA)

class PlayerHighLevel: # Internal but no _ so vscode doesn't yell at me
    def __init__(self, game: HighLevelGame, player_id: int):
        self.player_id = player_id
        self.name = f"Player {player_id + 1}"
        self.color = lambda: game.game.players[player_id].color
        self.territories: List[str] = lambda: game.game.players[player_id].territories
        self.army_count: int = lambda: game.game.players[player_id].army_count
        self.cards: List[str] = lambda: game.game.players[player_id].cards
        self.private_notes: str = lambda: game.game.players[player_id].private_notes
        self.is_eliminated: bool = lambda: game.game.players[player_id].is_eliminated
        self.short_term_strategy: str = lambda: game.game.players[player_id].short_term_strategy
        self.long_term_strategy: str = lambda: game.game.players[player_id].long_term_strategy

    def is_my_turn(self) -> bool:
        return self.player_id == self.game.game.current_player_index

    def what_I_have_to_do(self):
        if not self.is_my_turn():
            return None
        else:
            return self.game.game_phase

    def place_armies(self, territory: str, count: int):
        pass

    def attack(self, from_territory: str, to_territory: str, attacking_armies: int):
        pass

    def fortify(self, from_territory: str, to_territory: str, moving_armies: int):
        pass

    def read_cards(self) -> List[str]:
        pass

    def trade_cards(self, card_indices: None | List[int]):
        if card_indices is None:
            pass # TODO: Make it trade as many sets as possible.
        else:
            pass # TODO: Make it trade the specified cards or return an error if the trade is invalid.

    # For use by trigrms and LLMs
    def send_message(self, to_player_id: int, content: str): #
        pass

    # These will likely only be used by LLMs (methods below this line)

    def read_messages(self) -> List[Dict]:
        pass
    
    def read_private_notes(self) -> str:
        pass

    def delete_private_notes(self, notes: str):
        pass

    def update_private_notes(self, notes: str):
        pass

    def append_private_notes(self, notes: str):
        pass

    def get_game_features(self) -> Dict:
        pass

    def about_me(self) -> Dict:
        pass

    def about_player(self, player_id: int) -> Dict:
        pass

    def get_territory_info(self, territory_name: str) -> Dict:
        pass

    # These will likely be used by nobody but it's here for completeness

    def get_game_state(self) -> Dict:
        return self.game.game # As in the object behind our wrapper. GameState not HighLevelGame.



class HighLevelGame:
    def __init__(self, num_players: int):
        self.game = _new_game(num_players=num_players)
        self.players = []
        for i in range(num_players):
            self.players.append(PlayerHighLevel(self, i))

    def get_features(self):
        pass # TODO: Implement a method to return game features, such as the map, continents, and territories in a format we can use in our models.

    