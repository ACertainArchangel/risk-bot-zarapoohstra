import json
import random
import uuid
from enum import Enum
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from .player import Player
from .territory import TerritoryManager
from .combat import CombatEngine, CombatResult, roll_outcome_probabilities
from .cards import CardManager, card_territory, TERRITORY_CARD_BONUS
from .notepad import NotepadManager
import copy

class GamePhase(Enum):
    SETUP = "setup"
    REINFORCEMENT = "reinforcement"
    ATTACK = "attack"
    MOVE_IN = "move_in"  # choosing how many armies occupy a just-conquered territory
    FORTIFY = "fortify"
    GAME_OVER = "game_over"

class GameState:
    """Main game state manager for Risk."""
    
    def __init__(self, game_id: str, num_players: int, territory_data: dict, territory_cards: bool = False): # Allows for other board topologies.
        """territory_cards (default off): cards picture territories and give the +2 territory bonus on trade (see CardManager)."""
        self.game_id = game_id
        self.num_players = num_players
        self.players: Dict[str, Player] = {}
        self.player_order: List[str] = []
        self.current_player_index = 0
        self.game_phase = GamePhase.SETUP
        self.turn_number = 1
        self.created_at = datetime.now()
        
        # Game systems
        self.territory_manager = TerritoryManager(territory_data)
        self.card_manager = CardManager(territory_cards, territories=list(territory_data['territories']))
        self.notepad_manager = NotepadManager()
        
        # Game log
        self.game_log: List[str] = []
        
        # Setup tracking
        self.setup_armies_remaining = 0
        self.initial_territories_assigned = False

        # Per-turn attack tracking
        self.captured_this_turn = False  # earns one card at end of turn
        self.pending_move_in: Optional[Dict] = None  # {'from', 'to', 'min', 'max'} after a conquest
        self.territory_bonus_claimed_this_turn = False  # Territory-card +2 is limited to once per turn
        # Set while the attacker places the armies of a forced trade after an elimination (a short REINFORCEMENT
        # in the middle of the attack): {'from', 'to', 'min'} of the conquest to move into once they're placed
        self.attack_reinforcement: Optional[Dict] = None
        
        # Available player colors
        self.available_colors = [
            "Blue", "Red", "Green", "Orange", "Purple", "Teal"  # names render.py knows how to draw
        ]
        random.shuffle(self.available_colors)
    
    def add_player(self, player_name: str) -> Tuple[bool, str, str]:
        """
        Add a player to the game.
        Returns (success, player_id, message).
        """
        if len(self.players) >= self.num_players:
            return False, "", "Game is full"
        
        if self.game_phase != GamePhase.SETUP:
            return False, "", "Game has already started"
        
        # Check for duplicate names
        if any(p.name.lower() == player_name.lower() for p in self.players.values()):
            return False, "", "Player name already taken"
        
        player_id = str(uuid.uuid4())
        color = self.available_colors[len(self.players)]
        
        player = Player(
            player_id=player_id,
            name=player_name,
            color=color
        )
        
        self.players[player_id] = player
        self.player_order.append(player_id)
        
        self.log_event(f"{player_name} ({color}) joined the game")
        
        # Start setup if we have enough players
        if len(self.players) == self.num_players:
            self._start_setup()
        
        return True, player_id, f"Joined as {player_name} ({color})"
    
    def _start_setup(self) -> None:
        """Start the game setup phase."""
        self.log_event("Game setup started - assigning territories")
        
        # Shuffle player order
        random.shuffle(self.player_order)
        
        # Assign territories randomly
        territories = list(self.territory_manager.territories.keys())
        random.shuffle(territories)
        
        # Distribute territories evenly
        for i, territory_name in enumerate(territories):
            player_id = self.player_order[i % len(self.players)]
            territory = self.territory_manager.get_territory(territory_name)
            if territory:
                territory.set_owner(player_id)
                territory.add_armies(1)  # Each territory starts with 1 army
                
                player = self.players[player_id]
                player.add_territory(territory_name)
        
        # Calculate initial armies for each player
        initial_armies = self._calculate_initial_armies()
        territories_per_player = len(territories) // len(self.players)
        
        for player in self.players.values():
            # Total initial armies minus what's already placed
            player.army_count = initial_armies - territories_per_player
        
        self.setup_armies_remaining = sum(p.army_count for p in self.players.values())
        self.initial_territories_assigned = True
        
        self.log_event(f"Territories assigned. Each player has {initial_armies} armies to place.")
        self.log_event(f"Turn order: {', '.join(self.players[pid].name for pid in self.player_order)}")
    
    def _calculate_initial_armies(self) -> int:
        """Calculate initial army count based on number of players."""
        army_counts = {2: 40, 3: 35, 4: 30, 5: 25, 6: 20}
        return army_counts.get(len(self.players), 20)
    
    def get_current_player(self) -> Optional[Player]:
        """Get the current player whose turn it is."""
        if not self.player_order:
            return None
        return self.players[self.player_order[self.current_player_index]]
    
    def advance_turn(self) -> None:
        """Advance to the next player's turn."""
        self.current_player_index = (self.current_player_index + 1) % len(self.player_order)
        
        # If we've cycled through all players, increment turn number
        if self.current_player_index == 0:
            self.turn_number += 1
        
        # Skip eliminated players
        current_player = self.get_current_player()
        if current_player and current_player.is_eliminated:
            self.advance_turn()
    
    def place_armies(self, player_id: str, territory_name: str, army_count: int) -> Tuple[bool, str]:
        """Place armies on a territory."""
        player = self.players.get(player_id)
        territory = self.territory_manager.get_territory(territory_name)
        
        if not player or not territory:
            return False, "Invalid player or territory"
        
        if not territory.is_owned_by(player_id):
            return False, "You don't own this territory"
        
        if army_count <= 0:
            return False, "Must place at least 1 army"
        
        if self.game_phase == GamePhase.SETUP:
            # During setup, can only place available armies
            if army_count > player.army_count:
                return False, f"You only have {player.army_count} armies to place"
            
            player.army_count -= army_count
            territory.add_armies(army_count)
            
            self.setup_armies_remaining -= army_count
            
            self.log_event(f"{player.name} placed {army_count} armies on {territory_name}")
            
            # Check if setup is complete
            if self.setup_armies_remaining == 0:
                self._start_main_game()
            else:
                self.advance_turn()
            
            return True, f"Placed {army_count} armies on {territory_name}"
        
        elif self.game_phase == GamePhase.REINFORCEMENT:
            # During reinforcement, can place reinforcement armies
            current_player = self.get_current_player()
            if not current_player or current_player.player_id != player_id:
                return False, "Not your turn"
            
            if army_count > player.army_count:
                return False, f"You only have {player.army_count} armies to place"
            
            player.army_count -= army_count
            territory.add_armies(army_count)
            
            self.log_event(f"{player.name} placed {army_count} armies on {territory_name}")
            
            return True, f"Placed {army_count} armies on {territory_name}"
        
        else:
            return False, "Cannot place armies during this phase"
    
    def _start_main_game(self) -> None:
        """Start the main game after setup is complete."""
        self.current_player_index = 0
        
        # Calculate reinforcements for the first player
        current_player = self.get_current_player()
        if current_player:
            self._begin_turn(current_player)
        
        self.log_event("Setup complete! Main game begins.")

    def _begin_turn(self, player: Player) -> None:
        """Enter the reinforcement phase: income, then the forced trade when starting with 5+ cards."""
        self.game_phase = GamePhase.REINFORCEMENT
        self._calculate_reinforcements(player)
        # Standard rule: 5+ cards at the start of a turn must be traded. The set armies join the
        # reinforcement pool the player places as usual; any territory-card +2 lands on its territory.
        self._forced_trades(player)

    def calculate_income(self, player: Player):
        """Returns total_armies, continent_bonuses given a player."""
        # Base reinforcement: territories / 3 (minimum 3)
        base_armies = max(3, len(player.territories) // 3)
                
        # Continent bonuses
        continent_bonuses = self.territory_manager.get_player_continent_bonuses(player.player_id)
        bonus_armies = sum(continent_bonuses.values())
        
        total_armies = base_armies + bonus_armies

        return total_armies, continent_bonuses
    
    def _calculate_reinforcements(self, player: Player) -> None:
        """Calculate and assign reinforcement armies for a player."""
        
        total_armies, continent_bonuses = self.calculate_income(player)
        player.army_count += total_armies
        
        bonus_str = ""
        if continent_bonuses:
            bonus_details = [f"{cont}: +{bonus}" for cont, bonus in continent_bonuses.items()]
            bonus_str = f" (including continent bonuses: {', '.join(bonus_details)})"
        
        self.log_event(f"{player.name} receives {total_armies} reinforcement armies{bonus_str}")
    
    def start_attack_phase(self, player_id: str) -> Tuple[bool, str]:
        """Start the attack phase for the current player."""
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"
        
        if self.game_phase != GamePhase.REINFORCEMENT:
            return False, "Must complete reinforcement phase first"
        
        if current_player.army_count > 0:
            return False, "Must place all reinforcement armies first"

        if self.attack_reinforcement:
            self._resume_attack()
            return True, "Back to the attack"

        self.game_phase = GamePhase.ATTACK
        self.log_event(f"{current_player.name} begins attack phase")
        
        return True, "Attack phase started"

    def _resume_attack(self) -> None:
        """After the mid-attack placement: move into the conquered territory (armies placed on the attacking
        territory can move in too), or straight back to attacking if there's nothing extra to move."""
        r, self.attack_reinforcement = self.attack_reinforcement, None
        from_terr = self.territory_manager.get_territory(r['from'])
        max_move = r['min'] + from_terr.army_count - 1
        if max_move > r['min']:
            self.pending_move_in = {'from': r['from'], 'to': r['to'], 'min': r['min'], 'max': max_move}
            self.game_phase = GamePhase.MOVE_IN
        else:
            self.game_phase = GamePhase.ATTACK
        self.log_event(f"{self.get_current_player().name} placed the elimination armies and goes back to attacking")
    
    def attack_territory(self, player_id: str, from_territory: str, to_territory: str,
                         num_dice: Optional[int] = None,
                         outcome: Optional[Tuple[int, int]] = None) -> Tuple[bool, str, Optional[CombatResult]]:
        """
        Execute one roll of an attack. num_dice defaults to the maximum allowed.
        outcome=(attacker_losses, defender_losses) applies that roll result instead of rolling,
        so every possible result can be enumerated on copies (see roll_outcome_probabilities).
        """
        if self.game_phase != GamePhase.ATTACK:
            return False, "Not in attack phase", None
        
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn", None
        
        # Validate territories
        from_terr = self.territory_manager.get_territory(from_territory)
        to_terr = self.territory_manager.get_territory(to_territory)
        
        if not from_terr or not to_terr:
            return False, "Invalid territory", None
        
        if not from_terr.is_owned_by(player_id):
            return False, "You don't own the attacking territory", None
        
        if to_terr.is_owned_by(player_id):
            return False, "Cannot attack your own territory", None
        
        if not from_terr.can_attack_from():
            return False, "Need more than 1 army to attack", None
        
        if not self.territory_manager.are_adjacent(from_territory, to_territory):
            return False, "Territories are not adjacent", None

        max_dice = CombatEngine.get_attacker_dice_count(from_terr.army_count)
        if num_dice is not None and not 1 <= num_dice <= max_dice:
            return False, f"Can roll 1 to {max_dice} dice from {from_territory}", None

        # Conduct battle
        if outcome is None:
            result = CombatEngine.conduct_battle(from_terr.army_count, to_terr.army_count, num_dice)
        else:
            att_dice = num_dice or max_dice
            def_dice = CombatEngine.get_defender_dice_count(to_terr.army_count)
            if tuple(outcome) not in {(al, dl) for al, dl, _ in roll_outcome_probabilities(att_dice, def_dice)}:
                return False, f"Outcome {outcome} can't happen rolling {att_dice} vs {def_dice} dice", None

            attacker_losses, defender_losses = outcome
            result = CombatResult(
                attacker_losses=attacker_losses,
                defender_losses=defender_losses,
                attacker_dice=["corridor peristalsis"] * att_dice,
                defender_dice=["corridor peristalsis"] * def_dice,
                territory_conquered=to_terr.army_count - defender_losses <= 0,
            )

        # Apply losses
        from_terr.remove_armies(result.attacker_losses)
        to_terr.remove_armies(result.defender_losses)

        # Check if territory was conquered
        if result.territory_conquered:
            # Transfer ownership
            defender = None
            if to_terr.owner:
                defender = self.players[to_terr.owner]
                defender.remove_territory(to_territory)
            
            current_player.add_territory(to_territory)
            to_terr.set_owner(player_id)

            # Move in at least the attacking armies that survived this roll (always the
            # dice rolled, since a conquering roll costs the attacker nothing); move_in() can add more
            min_move = min(len(result.attacker_dice) - result.attacker_losses, from_terr.army_count - 1)
            to_terr.add_armies(min_move)
            from_terr.remove_armies(min_move)

            # The card is awarded once, at end of turn
            self.captured_this_turn = True

            won = len(current_player.territories) == len(self.territory_manager.territories)

            # Check if defender is eliminated
            if defender and len(defender.territories) == 0:
                defender.is_eliminated = True
                self.log_event(f"{defender.name} has been eliminated!")
                
                # Transfer all cards to attacker
                current_player.cards.extend(defender.cards)
                defender.cards.clear()

                # Standard rule: 6+ cards after taking a hand -> trade down to 4 or fewer right away and place
                # the armies before attacking on: a short REINFORCEMENT phase, then the move-in (_resume_attack)
                if len(current_player.cards) >= 6 and not won:
                    self._forced_trades(current_player)
                    if current_player.army_count > 0:
                        self.attack_reinforcement = {'from': from_territory, 'to': to_territory, 'min': min_move}
                        self.game_phase = GamePhase.REINFORCEMENT
                        self.log_event(f"{current_player.name} places {current_player.army_count} armies from the forced trade")

            max_move = min_move + from_terr.army_count - 1
            if max_move > min_move:
                self.pending_move_in = {'from': from_territory, 'to': to_territory,
                                        'min': min_move, 'max': max_move}
            
            # Check for victory
            if won:
                self.pending_move_in = None
                self._end_game(current_player)
            elif self.attack_reinforcement:
                self.pending_move_in = None # Decided after the placement (_resume_attack)
            elif self.pending_move_in:
                self.game_phase = GamePhase.MOVE_IN

        # Log the battle
        defender_name = self.players[to_terr.owner].name if to_terr.owner else "Unknown"
        battle_log = CombatEngine.format_battle_result(
            result, current_player.name, defender_name, from_territory, to_territory
        )
        self.log_event(battle_log)
        
        return True, "Attack completed", result

    def move_in(self, player_id: str, army_count: int) -> Tuple[bool, str]:
        """
        Choose how many armies occupy the territory just conquered (total, including
        the minimum already moved), then return to the attack phase.
        """
        if self.game_phase != GamePhase.MOVE_IN:
            return False, "Not in move-in phase"

        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"

        pending = self.pending_move_in
        if not pending:
            return False, "No conquest to move into"

        if not pending['min'] <= army_count <= pending['max']:
            return False, f"Must move in {pending['min']} to {pending['max']} armies"

        extra = army_count - pending['min']
        self.territory_manager.get_territory(pending['from']).remove_armies(extra)
        self.territory_manager.get_territory(pending['to']).add_armies(extra)
        self.pending_move_in = None
        self.game_phase = GamePhase.ATTACK

        self.log_event(f"{current_player.name} moved {army_count} armies into {pending['to']}")

        return True, f"Moved {army_count} armies into {pending['to']}"

    def start_fortify_phase(self, player_id: str) -> Tuple[bool, str]:
        """Start the fortify phase for the current player."""
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"

        if self.game_phase != GamePhase.ATTACK:
            return False, "Must be in attack phase"

        self.game_phase = GamePhase.FORTIFY
        self.log_event(f"{current_player.name} begins fortify phase")
        
        return True, "Fortify phase started"
    
    def fortify_position(self, player_id: str, from_territory: str, to_territory: str, army_count: int) -> Tuple[bool, str]:
        """Move armies between connected territories."""
        if self.game_phase != GamePhase.FORTIFY:
            return False, "Not in fortify phase"
        
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"
        
        # Validate territories
        from_terr = self.territory_manager.get_territory(from_territory)
        to_terr = self.territory_manager.get_territory(to_territory)
        
        if not from_terr or not to_terr:
            return False, "Invalid territory"
        
        if not from_terr.is_owned_by(player_id) or not to_terr.is_owned_by(player_id):
            return False, "You don't own both territories"
        
        if army_count <= 0:
            return False, "Must move at least 1 army"
        
        if from_terr.army_count <= army_count:
            if from_terr.army_count == 1:
                return False, f"{from_territory} has only 1 army, which has to stay"
            return False, f"You can only move {from_terr.army_count - 1} from {from_territory} (1 army has to stay)"
        
        if from_territory == to_territory:
            return False, "Origin and destination must differ"

        # Classic rule: origin and destination must be joined by a chain of your own territories
        if not self.territory_manager.are_connected_via_owner(from_territory, to_territory, player_id):
            return False, f"{from_territory} and {to_territory} aren't connected through your territories"
        
        from_terr.remove_armies(army_count)
        to_terr.add_armies(army_count)
        
        self.log_event(f"{current_player.name} moved {army_count} armies from {from_territory} to {to_territory}")
        
        return True, f"Moved {army_count} armies from {from_territory} to {to_territory}"
    
    def end_turn(self, player_id: str) -> Tuple[bool, str]:
        """End the current player's turn."""
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"
        
        if self.game_phase == GamePhase.REINFORCEMENT and current_player.army_count > 0:
            return False, "Must place all reinforcement armies before ending turn"

        if self.game_phase == GamePhase.MOVE_IN:
            return False, "Must choose how many armies to move in before ending turn"

        self._close_turn(current_player)

        # Advance to next player
        self.advance_turn()
        next_player = self.get_current_player()
        
        if next_player:
            self._begin_turn(next_player)
            self.log_event(f"Turn {self.turn_number}: {next_player.name}'s turn begins")
        
        return True, f"Turn ended. Next player: {next_player.name if next_player else 'Unknown'}"

    def _close_turn(self, player: Player) -> None:
        """Award the turn's card (one per turn with a conquest) and reset per-turn state."""
        if self.captured_this_turn:
            card = self.card_manager.draw_card()
            if card:
                player.add_card(card)
                self.log_event(f"{player.name} receives a {card} card")
        self.captured_this_turn = False
        self.pending_move_in = None
        self.attack_reinforcement = None
        self.territory_bonus_claimed_this_turn = False

    def auto_advance_phase(self) -> bool:
        """
        Automatically advance to the next appropriate phase based on game state.
        Returns True if phase was advanced, False if no advancement needed.
        """
        current_player = self.get_current_player()
        if not current_player:
            return False
            
        if self.game_phase == GamePhase.REINFORCEMENT:
            # Auto-advance from reinforcement to attack when all armies are placed
            if current_player.army_count == 0:
                if self.attack_reinforcement:
                    self._resume_attack()
                    return True
                self.game_phase = GamePhase.ATTACK
                self.log_event(f"{current_player.name} enters attack phase (auto-advanced)")
                return True
                
        elif self.game_phase == GamePhase.ATTACK:
            # Attack phase can transition to fortify when agent calls end_turn
            # or when no valid attacks are possible (handled by game runner)
            pass
            
        elif self.game_phase == GamePhase.FORTIFY:
            # Fortify phase can transition to next player when agent calls end_turn
            # or when no valid fortifications are possible (handled by game runner)
            pass
            
        return False
    
    def can_perform_action(self, player_id: str, action_type: str) -> Tuple[bool, str]:
        """
        Check if a player can perform a specific action in the current phase.
        Returns (can_perform, reason).
        """
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return False, "Not your turn"
            
        if self.game_phase == GamePhase.SETUP:
            if action_type == "place_armies":
                return True, "Can place armies during setup"
            return False, f"Cannot {action_type} during setup phase"
            
        elif self.game_phase == GamePhase.REINFORCEMENT:
            if action_type == "trade_cards" and self.attack_reinforcement:
                return False, "Only the forced trade happens mid-attack"
            if action_type in ["place_armies", "trade_cards"]:
                return True, f"Can {action_type} during reinforcement phase"
            return False, f"Cannot {action_type} during reinforcement phase"
            
        elif self.game_phase == GamePhase.ATTACK:
            if action_type == "attack_territory":
                return True, f"Can {action_type} during attack phase"
            return False, f"Cannot {action_type} during attack phase"

        elif self.game_phase == GamePhase.MOVE_IN:
            if action_type == "move_in":
                return True, f"Can {action_type} during move-in phase"
            return False, f"Cannot {action_type} during move-in phase"

        elif self.game_phase == GamePhase.FORTIFY:
            if action_type == "fortify_position":
                return True, f"Can {action_type} during fortify phase"
            return False, f"Cannot {action_type} during fortify phase"
            
        elif self.game_phase == GamePhase.GAME_OVER:
            return False, "Game is over"
            
        return False, "Unknown game phase"
    
    def get_available_actions(self, player_id: str) -> List[str]:
        """Get list of actions available to the player in the current phase."""
        current_player = self.get_current_player()
        if not current_player or current_player.player_id != player_id:
            return []
            
        if self.game_phase == GamePhase.SETUP:
            return ["place_armies"] if current_player.army_count > 0 else []
            
        elif self.game_phase == GamePhase.REINFORCEMENT:
            actions = []
            if current_player.army_count > 0:
                actions.append("place_armies")
            if len(current_player.cards) >= 3 and not self.attack_reinforcement:
                actions.append("trade_cards")
            return actions
            
        elif self.game_phase == GamePhase.ATTACK:
            actions = ["end_turn"]  # Can always end turn

            # Check if any attacks are possible
            if self._can_attack_somewhere(player_id):
                actions.append("attack_territory")

            return actions

        elif self.game_phase == GamePhase.MOVE_IN:
            return ["move_in"]

        elif self.game_phase == GamePhase.FORTIFY:
            actions = ["end_turn"]  # Can always end turn

            # Check if any fortifications are possible
            if self._can_fortify_somewhere(player_id):
                actions.append("fortify_position")
            
            return actions
            
        return []
    
    def _can_attack_somewhere(self, player_id: str) -> bool:
        """Check if the player can attack from any of their territories."""
        for territory_name in self.players[player_id].territories:
            territory = self.territory_manager.get_territory(territory_name)
            if territory and territory.can_attack_from():
                # Check if any adjacent territories are owned by enemies
                for adj_name in territory.adjacent_territories:
                    adj_territory = self.territory_manager.get_territory(adj_name)
                    if adj_territory and not adj_territory.is_owned_by(player_id):
                        return True
        return False
    
    def _can_fortify_somewhere(self, player_id: str) -> bool:
        """Check if the player can fortify between any of their territories."""
        player_territories = self.players[player_id].territories
        for from_territory_name in player_territories:
            from_territory = self.territory_manager.get_territory(from_territory_name)
            if from_territory and from_territory.army_count > 1:
                # Can move armies from this territory if it touches another of theirs (so is connected to one)
                if any(self.territory_manager.get_territory(adj).owner == player_id
                       for adj in from_territory.adjacent_territories):
                    return True
        return False
    
    def force_advance_phase(self, reason: str = "forced") -> bool:
        """
        Force advancement to the next phase when agent gets stuck.
        Returns True if phase was advanced, False if no advancement possible.
        """
        current_player = self.get_current_player()
        if not current_player:
            return False
            
        if self.game_phase == GamePhase.REINFORCEMENT:
            # Force advance to attack phase
            if self.attack_reinforcement:
                current_player.army_count = 0 # Unplaced forced-trade armies are forfeited
                self._resume_attack()
                return True
            self.game_phase = GamePhase.ATTACK
            self.log_event(f"{current_player.name} forced to attack phase ({reason})")
            return True
            
        elif self.game_phase == GamePhase.ATTACK:
            # Force advance to fortify phase
            self.game_phase = GamePhase.FORTIFY
            self.log_event(f"{current_player.name} forced to fortify phase ({reason})")
            return True

        elif self.game_phase == GamePhase.MOVE_IN:
            # Keep the minimum already moved in and return to attacking
            self.pending_move_in = None
            self.game_phase = GamePhase.ATTACK
            self.log_event(f"{current_player.name} forced back to attack phase ({reason})")
            return True

        elif self.game_phase == GamePhase.FORTIFY:
            # Force end turn and advance to next player
            self._close_turn(current_player)
            self.advance_turn()
            next_player = self.get_current_player()
            
            if next_player:
                self._begin_turn(next_player)
                self.log_event(f"Turn {self.turn_number}: {next_player.name}'s turn begins (forced advancement)")
            return True
            
        return False
    
    def trade_cards(self, player_id: str, card_indices: List[int]) -> Tuple[bool, str]:
        """Trade in a set of Risk cards for army bonus."""
        player = self.players.get(player_id)
        if not player:
            return False, "Invalid player"

        if self.game_phase != GamePhase.REINFORCEMENT:
            return False, "Cards can only be traded during the reinforcement phase"

        if self.attack_reinforcement:
            return False, "Only the forced trade happens mid-attack; trade at the start of your turn"

        if len(card_indices) != 3:
            return False, "Must trade exactly 3 cards"
        
        # Validate indices
        if any(idx < 0 or idx >= len(player.cards) for idx in card_indices):
            return False, "Invalid card indices"
        
        if len(set(card_indices)) != 3:
            return False, "Must trade 3 different cards"

        success, army_bonus, message = self._execute_trade(player, card_indices)
        if success:
            player.army_count += army_bonus
        
        return success, message

    def _execute_trade(self, player: Player, card_indices: List[int]) -> Tuple[bool, int, str]:
        """
        Trade the cards at card_indices (assumed distinct and in range). Returns (success, set armies, message);
        the set armies are left for the caller to hand out. With territory cards on, the territory bonus
        (+2 on the first traded card's territory the player owns, at most once per turn, as in the
        official rules) is placed here.
        """
        cards_to_trade = [player.cards[idx] for idx in card_indices]
        success, army_bonus, message = self.card_manager.trade_cards(cards_to_trade)
        if not success:
            return False, 0, message

        player.remove_cards(card_indices)
        self.log_event(f"{player.name} traded cards for {army_bonus} armies")

        if self.card_manager.territory_cards and not self.territory_bonus_claimed_this_turn:
            for card in cards_to_trade:
                name = card_territory(card)
                terr = self.territory_manager.get_territory(name) if name else None
                if terr and terr.is_owned_by(player.player_id):
                    terr.add_armies(TERRITORY_CARD_BONUS)
                    self.territory_bonus_claimed_this_turn = True
                    self.log_event(f"{player.name} gets +{TERRITORY_CARD_BONUS} armies on {name} (territory card)")
                    message += f" +{TERRITORY_CARD_BONUS} armies placed on {name} (territory card)."
                    break

        return True, army_bonus, message

    def _forced_trades(self, player: Player) -> None:
        """
        Trade automatically while the player holds 5+ cards (5+ cards always contain a set), i.e. down
        to 4 or fewer. The set armies join the player's pool to place (at the start of the turn, or in the
        short mid-attack REINFORCEMENT after an elimination).
        """
        while len(player.cards) >= 5:
            card_indices = self.card_manager.choose_forced_set(player.cards, player.territories)
            if card_indices is None:
                break
            success, army_bonus, _ = self._execute_trade(player, card_indices)
            if not success:
                break
            self.log_event(f"{player.name} was forced to trade cards (held {len(player.cards) + 3})")
            player.army_count += army_bonus

    def _end_game(self, winner: Player) -> None:
        """End the game with a winner."""
        self.game_phase = GamePhase.GAME_OVER
        self.log_event(f"🎉 {winner.name} has conquered the world and won the game!")

    def _calculate_final_scores(self) -> List[Dict]:
        """Calculate final scores for all players."""
        scores = []
        for player in self.players.values():
            territory_count = len(player.territories)
            army_count = sum(
                self.territory_manager.get_territory(t).army_count 
                for t in player.territories 
                if self.territory_manager.get_territory(t)
            )
            continent_bonuses = self.territory_manager.get_player_continent_bonuses(player.player_id)
            
            scores.append({
                'player_id': player.player_id,
                'player_name': player.name,
                'territory_count': territory_count,
                'army_count': army_count,
                'continent_bonuses': sum(continent_bonuses.values()),
                'is_eliminated': player.is_eliminated,
                'cards_held': len(player.cards)
            })
        
        # Sort by territory count (winner first)
        scores.sort(key=lambda x: x['territory_count'], reverse=True)
        return scores
    
    def __deepcopy__(self, memo):
        """Overrided so deep copy comes with no log; and disables logging on the copy."""
        new = self.__class__.__new__(self.__class__)  # skips __init__, so no RNG
        memo[id(self)] = new
        for k, v in self.__dict__.items():
            if k == "game_log":
                new.game_log = None # Yea it's not a list what are you gonna do about it
            else:
                setattr(new, k, copy.deepcopy(v, memo))
        new._logging = False
        return new

    def log_event(self, event: str) -> None:
        """Add an event to the game log."""
        if not getattr(self, "_logging", True):
            return
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.game_log.append(f"[{timestamp}] {event}")
    
    def get_game_status(self) -> dict:
        """Get current game status."""
        current_player = self.get_current_player()
        
        return {
            'game_id': self.game_id,
            'phase': self.game_phase.value,
            'turn_number': self.turn_number,
            'current_player': current_player.name if current_player else None,
            'current_player_id': current_player.player_id if current_player else None,
            'players': [p.to_dict() for p in self.players.values()],
            'setup_armies_remaining': self.setup_armies_remaining,
            'captured_this_turn': self.captured_this_turn,
            'pending_move_in': self.pending_move_in,
            'created_at': self.created_at.isoformat()
        }
    
    def get_player_info(self, player_id: str) -> Optional[dict]:
        """Get detailed information for a specific player."""
        player = self.players.get(player_id)
        if not player:
            return None
        
        continent_bonuses = self.territory_manager.get_player_continent_bonuses(player_id)
        
        return {
            **player.to_dict(),
            'continent_bonuses': continent_bonuses,
            'total_continent_bonus': sum(continent_bonuses.values()),
            'message_summary': self.notepad_manager.get_message_summary(player_id)
        }