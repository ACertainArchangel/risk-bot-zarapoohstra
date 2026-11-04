from __future__ import annotations
from .data import TERRITORY_DATA
from .game.game_state import GameState
import uuid
from typing import List, Dict, Optional
from riskgamelib import new_game
import copy
from collections import Counter

from .game.cards import CardType

from collections.abc import Callable

from .game.game_state import GamePhase

def optimise_indices_for_card_trade(cards):
    indices = {
        item: [i for i, card in enumerate(cards) if card == item]
        for item in (
            CardType.INFANTRY.value,
            CardType.CAVALRY.value,
            CardType.ARTILLERY.value,
        )
    }

    wild = [i for i, card in enumerate(cards)
            if card == CardType.WILDCARD.value]

    result = []

    for item in indices:
        while len(indices[item]) + len(wild) >= 3 and len(result) < 3:
            needed = max(0, 3 - len(indices[item]))

            trade = indices[item][:3-needed] + wild[:needed]

            indices[item] = indices[item][3-needed:]
            wild = wild[needed:]

            result.append(tuple(trade))

    return result

def name_from_playernum(i):
    # Can be changed to something like
    # return ["Machiavelli", "Winnie the Pooh", "Sun Tzu", "Caesar", "Cherry Garcia", "John Cena"][i]
    return f"Player {i + 1}" 

class PlayerHighLevel: # Internal but no _ so vscode doesn't yell at me
    def __init__(self, game: HighLevelGame, player_id: int, player_index: int):
        self.game = game
        self.player_id = player_id
        
        self.name = game.players[player_id].name

    @property
    def color(self) -> str:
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
        if not self.is_my_turn() or (self.game.game.game_phase != GamePhase.REINFORCEMENT and self.game.game.game_phase != GamePhase.SETUP):
            return None
        if dry_run:
            deepcopy = copy.deepcopy(self)
            return deepcopy.place_armies(territory, count, dry_run=False, return_features=return_features)
        else:
            return self.game.game.place_armies(self.player_id, territory, count)

    def attack(self, from_territory: str, to_territory: str, attacking_armies: int, dry_run: bool = False, return_features: bool = True, _stochastic: bool = True):
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.ATTACK:
            return None
        if dry_run:
                deepcopy = copy.deepcopy(self)
                return deepcopy.attack(from_territory, to_territory, attacking_armies, dry_run=False, return_features=return_features, _stochastic=False)
        else:
            return self.game.game.attack_territory(self.player_id, from_territory, to_territory, attacking_armies, stochastic=_stochastic, return_features=return_features)

    def fortify(self, from_territory: str, to_territory: str, moving_armies: int, dry_run: bool = False, return_features: bool = True):
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.FORTIFY:
            return None
        if dry_run:
            deepcopy = copy.deepcopy(self)
            return deepcopy.attack(from_territory, to_territory, moving_armies, dry_run=False, return_features=return_features)
        else:
            return self.game.game.fortify_position(self.player_id, from_territory, to_territory, moving_armies)

    def move_in(self, armies: int):
        """Only to be used in the MOVE_IN phase after a successful attack. Move armies into the newly conquered territory."""
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.MOVE_IN:
            return None
        return self.game.game.move_in(self.player_id, armies)

    def read_cards(self) -> List[str]:
        return self.game.game.players[self.player_id].cards

    def trade_cards(self, card_indices: None | List[int], dry_run: bool = False, return_features: bool = True):
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.REINFORCEMENT:
            return None
        if dry_run:
            deepcopy = copy.deepcopy(self)
            return deepcopy.trade_cards(card_indices, dry_run=False, return_features=return_features)
        else:
            if card_indices is None:
                card_indices = optimise_indices_for_card_trade(self.game.game.players[self.player_id].cards)
                return self.trade_cards(card_indices, dry_run=False, return_features=return_features)
            else:
                if len(card_indices) != 3:
                    return False, 0, "You must trade exactly 3 cards."
                else:
                    cards_to_trade = [self.game.game.players[self.player_id].cards[i] for i in card_indices]
                    _cards_to_trade = copy.copy(cards_to_trade)
                    _cards_to_trade.remove(CardType.WILDCARD.value) if CardType.WILDCARD.value in cards_to_trade else None
                    if len(set(_cards_to_trade)) == 1 or len(set(_cards_to_trade)) == 0:
                        self.game.game.card_manager.trade_cards(cards_to_trade)

    # For use by trigrms and LLMs
    def send_message(self, player_ids: None | list[int], content: str, show_recipients=False):
        """Send a message to one or more players. If player_ids is None, send to all other players."""
        if player_ids == None:
            player_ids = [player_id for player_id in self.game.game.players.keys]
        modified_content = f"""\
Recipients:
{str([self.game.game.players[player_id].name for player_id in player_ids])}

Content:
{content}
""" if show_recipients else content
        
        for player_id in self.game.game.players.keys:
            if player_id in player_ids:
                self.game.game.notepad_manager.send_message(self.player_id, self.name, player_id, content=modified_content)
    #ENDFUNC

    # These will likely only be used by LLMs (methods below this line)

    def read_messages(self, unread_only=True, mark_as_read=True) -> List[Dict]: # dict of shape {"from_player_id": str, "from_player_name": str, "to_player_id": str, "content": str, "timestamp": datetime, "is_read": bool} (derrived from the Message dataclass in game/notepad.py)
        """Read all messages sent to this player."""
        return self.game.game.notepad_manager.get_unread_messages(self.player_id, mark_as_read=mark_as_read) if unread_only else self.game.game.notepad_manager.get_messages(self.player_id, mark_as_read=mark_as_read)
    
    def read_private_notes(self) -> list[str]:
        """Read this player's private notes."""
        return self.game.game.notepad_manager.get_private_notes(self.player_id)

    def delete_private_note(self, note_idx: int):
        """Delete a specific private note by index."""
        return self.game.game.notepad_manager.private_notes[self.player_id].pop(note_idx) if self.player_id in self.game.game.notepad_manager.private_notes and 0 <= note_idx < len(self.game.game.notepad_manager.private_notes[self.player_id]) else None # Long conditional lol

    def clear_private_notes(self):
        self.game.game.notepad_manager.private_notes[self.player_id] = []

    def update_private_note(self, note_idk: int, new_content: str):
        """Overwrite a specific private note by index with new content (destructive)"""
        return self.game.game.notepad_manager.private_notes[self.player_id].__setitem__(note_idk, new_content) if self.player_id in self.game.game.notepad_manager.private_notes and 0 <= note_idk < len(self.game.game.notepad_manager.private_notes[self.player_id]) else None # Could have abstracted but copy paste works

    def append_private_note(self, notes: str):
        """New note at new index."""
        return self.game.game.notepad_manager.private_notes.setdefault(self.player_id, []).append(notes) # setdefault returns the list so we can append to it and makes sure the player_id key exists in the dict.

    # May technically belong to the domain of the game itself but I want to include it here so the model can interface with the game entirely with methods of the PlayerHighLevel class.
    # Think of it as a "player.observe()". 
    # Observation belongs to the player so this still makes sense in the OOP sense. 
    def get_game_features(self):
        return self.game.get_features()

    def about_player(self, player_id) -> Dict:
        try:
            return self.game.game.players[player_id].to_dict()
        except KeyError:
            return None

    # These will likely be used by nobody but it's here for completeness

    def get_game_state(self):
        return self.game.game # As in the object behind our wrapper. GameState not HighLevelGame.



class HighLevelGame:
    def __init__(self, num_players: int, name_from_playernum: Callable[[int], str] = name_from_playernum): # Callable that takes int & returns str
        self.game = new_game(num_players=num_players)
        self.players = []
        for i in range(num_players):
            success, playerid, message = self.game.add_player(name_from_playernum(i))
            self.players.append(PlayerHighLevel(self, playerid, i))

    def get_territory_info(self, territory_name: str) -> Dict:
        return self.game.territory_manager.get_territory(territory_name).to_dict()

    def get_features(self):
        pass # TODO: Implement a method to return game features, such as the map, continents, and territories in a format we can use in our models.
