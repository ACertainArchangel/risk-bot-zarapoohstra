from __future__ import annotations
from .data import TERRITORY_DATA
from .game.game_state import GameState
import uuid
from typing import List, Dict, Optional
from riskgamelib import new_game
import copy

class PlayerHighLevel: # Internal but no _ so vscode doesn't yell at me
    def __init__(self, game: HighLevelGame, player_id: int, player_index: int):
        self.game = game
        self.player_id = player_id
        
        self.name = f"Player {player_index + 1}"
    @property
    def color(self):
        return self.game.game.players[self.player_id].color
    @property
    def territories(self):
        return self.game.game.players[self.player_id].territories
    @property
    def army_count(self):
        return self.game.game.players[self.player_id].army_count
    @property
    def cards(self):
        return self.game.game.players[self.player_id].cards
    @property
    def private_notes(self):
        return self.game.game.players[self.player_id].private_notes
    @property
    def is_eliminated(self):
        return self.game.game.players[self.player_id].is_eliminated
    @property
    def short_term_strategy(self):
        return self.game.game.players[self.player_id].short_term_strategy
    @property
    def long_term_strategy(self):
        return self.game.game.players[self.player_id].long_term_strategy


    def is_my_turn(self) -> bool:
        return self.player_id == self.game.game.get_current_player().player_id

    def what_I_have_to_do(self):
        if not self.is_my_turn():
            return None
        else:
            return self.game.game.game_phase # Game game game game game game game phase

    # dry_run doesn't affect the game state but it still returns what the game state would be if the action were taken.
    # In the case of stochaistic actions such as combat, it will return the expected value of the game state after the action is taken.
    # return_features when false will return the raw game state instead of the features.

    def place_armies(self, territory: str, count: int, dry_run: bool = False, return_features: bool = True): 
        if dry_run:
            deepcopy = copy.deepcopy(self)
            return deepcopy.place_armies(territory, count, dry_run=False, return_features=return_features)
        else:
            pass # TODO: Actually implement it

    def attack(self, from_territory: str, to_territory: str, attacking_armies: int, dry_run: bool = False, return_features: bool = True):
        if dry_run:
                deepcopy = copy.deepcopy(self)
                return deepcopy.attack(from_territory, to_territory, attacking_armies, dry_run=False, return_features=return_features)
        else:
            pass # TODO: Actually implement it

    def fortify(self, from_territory: str, to_territory: str, moving_armies: int, dry_run: bool = False, return_features: bool = True):
        if dry_run:
            deepcopy = copy.deepcopy(self)
            return deepcopy.attack(from_territory, to_territory, moving_armies, dry_run=False, return_features=return_features)
        else:
            pass # TODO: Actually implement it

    def read_cards(self) -> List[str]:
        return self.game.game.players[self.player_id].cards

    def trade_cards(self, card_indices: None | List[int], dry_run: bool = False, return_features: bool = True):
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

    def get_game_features(self):
        pass

    def about_me(self):
        pass

    def about_player(self, player_id) -> Dict:
        try:
            return self.game.game.players[player_id].to_dict()
        except KeyError:
            return None

    def get_territory_info(self, territory_name: str) -> Dict:
        return self.game.game.territory_manager.get_territory(territory_name).to_dict()

    # These will likely be used by nobody but it's here for completeness

    def get_game_state(self):
        return self.game.game # As in the object behind our wrapper. GameState not HighLevelGame.



class HighLevelGame:
    def __init__(self, num_players: int):
        self.game = new_game(num_players=num_players)
        self.players = []
        for i in range(num_players):
            success, playerid, message = self.game.add_player(f"Player {i + 1}")
            self.players.append(PlayerHighLevel(self, playerid, i))

    def get_features(self):
        pass # TODO: Implement a method to return game features, such as the map, continents, and territories in a format we can use in our models.

    