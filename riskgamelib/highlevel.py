from __future__ import annotations
from typing import List, Dict, Optional
import copy

from collections.abc import Callable
from functools import lru_cache
from itertools import combinations_with_replacement

from . import new_game
from .game.game_state import GamePhase
from .game.combat import BattleOdds, CombatEngine, roll_outcome_probabilities

import numpy as np

from .data import TERRITORY_DATA

from .possible_moves import get_possible_moves

from .features import board_features

from .chat import ChatLog

__all__ = ["GameHighLevel", "PlayerHighLevel", "GamePhase", "best_trade_plan"]

_CARD_TYPES = ("Infantry", "Cavalry", "Artillery", "Wild")

def best_trade_plan(cards, card_manager) -> list[tuple[str, str, str]]:
    """Most sets tradeable from `cards`; among those, fewest wilds spent."""
    triples = [t for t in combinations_with_replacement(_CARD_TYPES, 3) if card_manager.is_valid_set(list(t))]

    @lru_cache(maxsize=None) # dp so no duplicate solve
    def solve(counts):
        best = (0, 0, ())  # (sets, -wilds used, plan)
        for t in triples:
            need = tuple(t.count(k) for k in _CARD_TYPES)
            if all(n <= c for n, c in zip(need, counts)):
                s, w, plan = solve(tuple(c - n for c, n in zip(counts, need)))
                if (s + 1, w - need[3]) > best[:2]:
                    best = (s + 1, w - need[3], (t,) + plan)
        return best

    return list(solve(tuple(cards.count(k) for k in _CARD_TYPES))[2])

def name_from_playernum(i):
    # Can be changed to something like
    # return ["Machiavelli", "Winnie the Pooh", "Sun Tzu", "Caesar", "Cherry Garcia", "John Cena"][i]
    return f"Player {i + 1}"

class PlayerHighLevel: # Internal but no _ so vscode doesn't yell at me
    """Created by GameHighLevel do not construct manually."""
    def __init__(self, game: GameHighLevel, player_id: str, player_index: int):
        self.game = game
        self.player_id = player_id
        self.player_index = player_index
        self.player = self.game.game.players[player_id]
        self.name = game.game.players[player_id].name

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
    # For stochaistic actions (attack rolls) it returns every possible result instead: [{"probability": p, "state": ...}, ...].
    # return_features when false will return the raw game state instead of the features.
    # Any action that isn't legal right now returns None (dry run or not).

    def _dry_run(self, method: str, *args, return_features: bool = True, **kwargs):
        """
        Run `method` on a deep copy; return the resulting features/state, or None if the action was refused.
        Using return_features = False returns the game state instead (the embedded low level game object).
        """
        sim = copy.deepcopy(self)
        result = getattr(sim, method)(*args, dry_run=False, **kwargs)
        if result is None or result[0] is False:
            return None
        return sim.get_game_features() if return_features else sim.get_game_state()

    def place_armies(self, territory: str, count: int, dry_run: bool = False, return_features: bool = True, auto_end_phase = True):
        if not self.is_my_turn() or (self.game.game.game_phase != GamePhase.REINFORCEMENT and self.game.game.game_phase != GamePhase.SETUP):
            return None
        if dry_run:
            return self._dry_run("place_armies", territory, count, return_features=return_features)
        return_val = self.game.game.place_armies(self.player_id, territory, count)
        if return_val[0]:
            self.game.last_move = {"type": "place", "player_id": self.player_id, "to": territory, "armies": count}
        if self.army_count==0 and auto_end_phase:
            self.end_phase()
        return return_val

    def attack(self, from_territory: str, to_territory: str, num_dice: Optional[int] = None, dry_run: bool = False, return_features: bool = True):
        """
        One roll where num_dice defaults to the maximum allowed.
        dry_run returns every possible result of the roll (at most 3, whole armies only) as
        [{"probability": p, "state": features or GameState}, ...], or None if the attack isn't legal.
        """
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.ATTACK:
            return None
        if dry_run:
            tm = self.game.game.territory_manager
            from_terr, to_terr = tm.get_territory(from_territory), tm.get_territory(to_territory)
            if not from_terr or not to_terr:
                return None
            max_dice = CombatEngine.get_attacker_dice_count(from_terr.army_count)
            att_dice = max_dice if num_dice is None else num_dice
            if not 1 <= att_dice <= max_dice:
                return None
            branches = []
            for attacker_losses, defender_losses, probability in roll_outcome_probabilities(att_dice, CombatEngine.get_defender_dice_count(to_terr.army_count)):
                sim = copy.deepcopy(self)
                ok, _, _ = sim.game.game.attack_territory(sim.player_id, from_territory, to_territory, num_dice, outcome=(attacker_losses, defender_losses))
                if not ok:
                    return None
                branches.append({"probability": probability, "state": sim.get_game_features() if return_features else sim.get_game_state()})
            return branches
        return_val = self.game.game.attack_territory(self.player_id, from_territory, to_territory, num_dice)
        if return_val[0]:
            result = return_val[2]
            self.game.last_move = {"type": "attack", "player_id": self.player_id, "from": from_territory, "to": to_territory,
                                   "attacker_losses": result.attacker_losses, "defender_losses": result.defender_losses,
                                   "conquered": result.territory_conquered}
        return return_val

    def move_in(self, armies: int, dry_run: bool = False, return_features: bool = True):
        """Only to be used in the MOVE_IN phase after a successful attack. Move armies into the newly conquered territory."""
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.MOVE_IN:
            return None
        if dry_run:
            return self._dry_run("move_in", armies, return_features=return_features)
        pending = self.game.game.pending_move_in
        return_val = self.game.game.move_in(self.player_id, armies)
        if return_val[0]:
            self.game.last_move = {"type": "move_in", "player_id": self.player_id, "from": pending["from"], "to": pending["to"], "armies": armies}
        return return_val

    def fortify(self, from_territory: str, to_territory: str, moving_armies: int, dry_run: bool = False, return_features: bool = True, auto_end_phase=True):
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.FORTIFY:
            return None
        if dry_run:
            return self._dry_run("fortify", from_territory, to_territory, moving_armies, return_features=return_features)
        return_val = self.game.game.fortify_position(self.player_id, from_territory, to_territory, moving_armies)
        if return_val[0]:
            self.game.last_move = {"type": "fortify", "player_id": self.player_id, "from": from_territory, "to": to_territory, "armies": moving_armies}
        if return_val[0] and auto_end_phase:
            self.end_phase()

        return return_val

    def end_phase(self, dry_run: bool = False, return_features: bool = True, specific_phase = None):
        """The "stop" action: reinforcement -> attack, attack -> fortify, fortify -> end of turn."""

        if not self.is_my_turn() or (specific_phase and self.game.game_phase!=specific_phase):
            return None
        if dry_run:
            return self._dry_run("end_phase", return_features=return_features)
        g = self.game.game
        if g.game_phase == GamePhase.REINFORCEMENT:
            return g.start_attack_phase(self.player_id)
        if g.game_phase == GamePhase.ATTACK:
            return g.start_fortify_phase(self.player_id)
        if g.game_phase == GamePhase.FORTIFY:
            return g.end_turn(self.player_id)
        return None  # SETUP, MOVE_IN and GAME_OVER have no "stop"

    def read_cards(self) -> List[str]:
        return self.game.game.players[self.player_id].cards

    def trade_cards(self, card_indices: None | List[int] = None, dry_run: bool = False, return_features: bool = True):
        """Trade the given 3 card indices, or with None trade as many sets as possible (see best_trade_plan)."""
        if not self.is_my_turn() or self.game.game.game_phase != GamePhase.REINFORCEMENT:
            return None
        if dry_run:
            return self._dry_run("trade_cards", card_indices, return_features=return_features)
        g = self.game.game
        if card_indices is not None:
            return g.trade_cards(self.player_id, list(card_indices))
        traded = []
        for triple in best_trade_plan(self.cards, g.card_manager):
            used = []
            for card in triple:
                used.append(next(i for i, c in enumerate(self.cards) if c == card and i not in used))
            ok, msg = g.trade_cards(self.player_id, used)
            if not ok:
                break
            traded.append(msg)
        return (len(traded) > 0, traded)

    # For use by trigrms and LLMs
    def send_message(self, player_ids: None | list[str], content: str, show_recipients=False):
        """Send a message to one or more players. If player_ids is None, send to all other players."""
        if player_ids is None:
            player_ids = [pid for pid in self.game.game.players if pid != self.player_id]
        modified_content = f"""\
Recipients:
{str([self.game.game.players[player_id].name for player_id in player_ids])}

Content:
{content}
""" if show_recipients else content

        sent = [self.game.game.notepad_manager.send_message(self.player_id, self.name, player_id, content=modified_content)
                for player_id in player_ids if player_id in self.game.game.players]
        return (all(sent) and len(sent) > 0, f"Sent to {len(sent)} player(s)")
    #ENDFUNC

    # Table talk, including the human's browser (riskgamelib/chat.py): public messages plus private DMs.
    # Allowed any time, any turn.
    def post_chat(self, text: str) -> Optional[Dict]:
        """Say something to the whole table. Returns the message dict, or None if text is blank."""
        return self.game.post_chat(self.player_id, text)

    def send_private(self, to_player_id: str, text: str) -> Optional[Dict]:
        """Private chat message only to_player_id (and you) will see. Returns the message dict, or None if
        text is blank, to_player_id is unknown, or it is yourself."""
        return self.game.send_private(self.player_id, to_player_id, text)

    def chat_history(self, since: Optional[int] = None, limit: Optional[int] = None) -> List[Dict]:
        """Chat messages this player may see (public + DMs sent by or to them) with id > since (all if None),
        oldest first: dicts with id, player_id, name, text, turn, phase, timestamp, to, to_name
        (to/to_name are None for public messages)."""
        return self.game.chat_history(since, limit, viewer=self.player_id)

    # These will likely only be used by LLMs (methods below this line)

    def read_messages(self, unread_only=True, mark_as_read=True) -> List[Dict]:
        """Read messages sent to this player, as dicts (see Message.to_dict in game/notepad.py)."""
        return [m.to_dict() for m in (self.game.game.notepad_manager.get_unread_messages(self.player_id, mark_as_read=mark_as_read) if unread_only else self.game.game.notepad_manager.get_messages(self.player_id, mark_as_read=mark_as_read))]

    def _note_list(self) -> list[str]:
        return self.game.game.notepad_manager.private_notes.setdefault(self.player_id, [])

    def read_private_notes(self) -> list[str]:
        """Read this player's private notes."""
        return list(self._note_list())

    def delete_private_note(self, note_idx: int):
        """Delete a specific private note by index."""
        notes = self._note_list()
        return notes.pop(note_idx) if 0 <= note_idx < len(notes) else None

    def clear_private_notes(self):
        self._note_list().clear()

    def update_private_note(self, note_idx: int, new_content: str):
        """Overwrite a specific private note by index with new content (destructive)"""
        notes = self._note_list()
        if not 0 <= note_idx < len(notes):
            return None
        notes[note_idx] = new_content
        return True

    def append_private_note(self, notes: str):
        """New note at new index."""
        self._note_list().append(notes)

    # May technically belong to the domain of the game itself but I want to include it here so the model can interface with the game entirely with methods of the PlayerHighLevel class.
    # Think of it as a "player.observe()".
    # Observation belongs to the player so this still makes sense in the OOP sense.
    def get_game_features(self, **kwargs):
        return self.game.get_features(self.player, **kwargs)

    def about_player(self, player_id) -> Dict:
        try:
            return self.game.game.players[player_id].to_dict()
        except KeyError:
            return None

    # This will likely be used by nobody but it's here for completeness

    def get_game_state(self):
        return self.game.game # As in the object behind our wrapper. GameState not GameHighLevel.

    # Useful

    def get_possible_moves(self, fortify_topk_origin=5, fortify_bottomk_dest=5, fortify_troop_steps=10):
        if not self.is_my_turn():
            return None
        else:
            return get_possible_moves(self, fortify_topk_origin, fortify_bottomk_dest, fortify_troop_steps)

    def move_to_func(self, move, phase=None, dry_run=False):

        if phase is None:
            phase = self.game.game_phase

        if phase==GamePhase.GAME_OVER:
            raise ValueError("OH NOES!!1! Y U CONVERTIN MOVES IF TEH GAME IZ OVAR, HUH??/??!1!! Y U DOIN THE MOVE CONVERSIONZ?!?!?!?!!?!? 😾")
        elif phase==GamePhase.ATTACK:
            return lambda: self.attack(*move, dry_run=dry_run)
        elif phase==GamePhase.REINFORCEMENT:
            return lambda: self.place_armies(move, 1, dry_run=dry_run)
        elif phase==GamePhase.SETUP:
            return lambda: self.place_armies(move, 1, dry_run=dry_run)
        elif phase==GamePhase.MOVE_IN:
            return lambda: self.move_in(move, dry_run=dry_run)
        elif phase==GamePhase.FORTIFY:
            return lambda: self.fortify(*move, dry_run=dry_run)
        else:
            raise ValueError("Huh? I expected ATTACK, REINFORCEMENT, SETUP, MOVE_IN, or FORTIFY for `phase`. Bruthuh eeeeeh. What's that bruthuh?")


class GameHighLevel:
    def __init__(self, num_players: int, name_from_playernum: Callable[[int], str] = name_from_playernum, territory_cards: bool = False): # Callable that takes int & returns str
        self.game = new_game(num_players=num_players, territory_cards=territory_cards)  # territory_cards: +2 territory card bonus (default off)
        self.players = []
        for i in range(num_players):
            success, playerid, message = self.game.add_player(name_from_playernum(i))
            self.players.append(PlayerHighLevel(self, playerid, i))
        self.last_move = None  # Last place/attack/move_in/fortify made through the wrapper, for render_html
        self.chat = ChatLog()  # Public table talk; lives here, not on GameState, so hypothetical boards stay lean

    def post_chat(self, player_id: Optional[str], text: str) -> Optional[Dict]:
        """Post to the table chat as player_id (None = the game itself). Returns the message dict, or None if blank."""
        name = self.game.players[player_id].name if player_id is not None else "Game"
        return self.chat.add(player_id, name, text, self.game.turn_number, self.game.game_phase.name)

    def send_private(self, from_player_id: str, to_player_id: str, text: str) -> Optional[Dict]:
        """Private chat message from one player to another. Returns the message dict, or None if text is
        blank, either id is unknown, or from == to."""
        players = self.game.players
        if from_player_id not in players or to_player_id not in players or from_player_id == to_player_id:
            return None
        return self.chat.add(from_player_id, players[from_player_id].name, text, self.game.turn_number,
                             self.game.game_phase.name, to=to_player_id, to_name=players[to_player_id].name)

    def chat_history(self, since: Optional[int] = None, limit: Optional[int] = None,
                     viewer: Optional[str] = None) -> List[Dict]:
        """Chat messages with id > since (all if None), oldest first. viewer=None: every message, DMs included
        (admin/debug); viewer=<player_id>: only public messages and DMs sent by or to that player."""
        return self.chat.history(since, limit, viewer=viewer)

    @property
    def game_id(self):
        return self.game.game_id
    @property
    def num_players(self):
        return self.game.num_players
    @property
    def game_phase(self):
        return self.game.game_phase
    @property
    def phase(self):
        """Alias of game_phase for ease of use"""
        return self.game.game_phase
    @property
    def turn_number(self):
        return self.game.turn_number
    @property
    def player_order(self):
        return self.game.player_order
    @property
    def current_player_index(self):
        return self.game.current_player_index
    @property
    def created_at(self):
        return self.game.created_at
    @property
    def territory_manager(self):
        return self.game.territory_manager
    @property
    def card_manager(self):
        return self.game.card_manager
    @property
    def notepad_manager(self):
        return self.game.notepad_manager
    @property
    def game_log(self):
        return self.game.game_log
    @property
    def setup_armies_remaining(self):
        return self.game.setup_armies_remaining
    @property
    def captured_this_turn(self):
        return self.game.captured_this_turn
    @property
    def pending_move_in(self):
        return self.game.pending_move_in

    @property
    def current_player(self) -> PlayerHighLevel:
        current_id = self.game.get_current_player().player_id
        return next(p for p in self.players if p.player_id == current_id)

    def get_territory_info(self, territory_name: str) -> Dict:
        territory = self.game.territory_manager.get_territory(territory_name)
        return territory.to_dict() if territory else None

    def get_features(self, as_player, phase_encoding="1Hot", **search_options) -> dict:
        """
        Dump a bunch of features. search_options for search AlGorerhythm (min_probability, search_budget).
        """

        g = self.game
        p = as_player
        tm = self.game.territory_manager
        cm = self.game.card_manager

        features = {}

        if phase_encoding == "1Hot":
            features["phase"] = np.zeros(len(GamePhase))
            features["phase"][list(GamePhase).index(g.game_phase)] = 1
        elif phase_encoding == "Ordinal":
            features["phase"] = list(GamePhase).index(g.game_phase)
        else:
            raise ValueError("Currently accepted phase encodings are '1Hot' and 'Ordinal'.")


        assert not (p.army_count and (g.game_phase!=GamePhase.REINFORCEMENT and g.game_phase!=GamePhase.SETUP))
        features["armies_to_deploy"] = p.army_count ####################################################################### THIS IS THE ONLY ABSOLUTE ARMY FEATURE!!!
        features["has_captured_territory"] = g.captured_this_turn and (g.get_current_player().player_id == p.player_id)

        start = g.player_order.index(p.player_id)
        players_in_order = [g.players[g.player_order[(start + i)%g.num_players]] for i in range(0, g.num_players)]

        features.update(board_features(g, players_in_order, **search_options))

        to_move = (g.current_player_index - start) % len(g.player_order)   # 0 = me, 1 = next player, ...
        features["to_move"] = np.zeros(len(g.player_order))
        features["to_move"][to_move] = 1

        return features

    def get_territories(self):
        return self.game.territory_manager.to_dict()
    def render_html(self, path: Optional[str] = None, highlight=(), annotations: Optional[Dict[str, str]] = None,
                    heat: Optional[Dict[str, float]] = None, title: Optional[str] = None,
                    show_last_move: bool = False, hover: bool = False, map_only: bool = False, clickable: bool = False) -> str:
        """Self-contained HTML page of the board (see render.render_html for the overlays). Also written to path if given."""
        from .render import render_html  # Lazy so rendering stays optional
        html = render_html(self, highlight=highlight, annotations=annotations, heat=heat, title=title,
                           show_last_move=show_last_move, hover=hover, map_only=map_only, clickable=clickable)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(html)
        return html
