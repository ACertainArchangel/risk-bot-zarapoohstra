import random
from collections import defaultdict
from functools import lru_cache
from itertools import product
from typing import List, Optional, Tuple
from dataclasses import dataclass

@dataclass
class CombatResult:
    attacker_losses: int
    defender_losses: int
    attacker_dice: List[int]
    defender_dice: List[int]
    territory_conquered: bool = False
    
    def to_dict(self) -> dict:
        """Convert combat result to dictionary."""
        return {
            'attacker_losses': self.attacker_losses,
            'defender_losses': self.defender_losses,
            'attacker_dice': self.attacker_dice,
            'defender_dice': self.defender_dice,
            'territory_conquered': self.territory_conquered
        }

class CombatEngine:
    """Handles dice rolling and combat resolution for Risk."""
    
    @staticmethod
    def roll_dice(count: int) -> List[int]:
        """Roll the specified number of dice and return sorted results (highest first)."""
        dice = [random.randint(1, 6) for _ in range(count)]
        return sorted(dice, reverse=True)
    
    @staticmethod
    def get_attacker_dice_count(army_count: int) -> int:
        """Determine how many dice the attacker can roll based on army count."""
        if army_count >= 4:
            return 3
        elif army_count >= 3:
            return 2
        elif army_count >= 2:
            return 1
        else:
            return 0  # Cannot attack
    
    @staticmethod
    def get_defender_dice_count(army_count: int) -> int:
        """Determine how many dice the defender can roll based on army count."""
        if army_count >= 2:
            return 2
        elif army_count >= 1:
            return 1
        else:
            return 0  # No armies to defend
    
    @staticmethod
    def resolve_combat(attacker_dice: List[int], defender_dice: List[int]) -> Tuple[int, int]:
        """
        Resolve combat between attacker and defender dice.
        Returns (attacker_losses, defender_losses).
        """
        attacker_losses = 0
        defender_losses = 0
        
        # Compare dice in pairs, highest vs highest
        comparisons = min(len(attacker_dice), len(defender_dice))
        
        for i in range(comparisons):
            if attacker_dice[i] > defender_dice[i]:
                defender_losses += 1
            else:
                attacker_losses += 1
        
        return attacker_losses, defender_losses
    
    @classmethod
    def conduct_battle(cls, attacking_armies: int, defending_armies: int,
                       attacker_dice_count: Optional[int] = None) -> CombatResult:
        """
        Conduct a single battle between attacking and defending armies.
        attacker_dice_count defaults to the maximum allowed; the caller validates it.
        Returns detailed combat result.
        """
        # Determine dice counts
        if attacker_dice_count is None:
            attacker_dice_count = cls.get_attacker_dice_count(attacking_armies)
        defender_dice_count = cls.get_defender_dice_count(defending_armies)
        
        if attacker_dice_count == 0:
            # Cannot attack
            return CombatResult(
                attacker_losses=0,
                defender_losses=0,
                attacker_dice=[],
                defender_dice=[]
            )
        
        # Roll dice
        attacker_dice = cls.roll_dice(attacker_dice_count)
        defender_dice = cls.roll_dice(defender_dice_count)
        
        # Resolve combat
        attacker_losses, defender_losses = cls.resolve_combat(attacker_dice, defender_dice)
        
        # Check if territory is conquered
        territory_conquered = (defending_armies - defender_losses) <= 0
        
        return CombatResult(
            attacker_losses=attacker_losses,
            defender_losses=defender_losses,
            attacker_dice=attacker_dice,
            defender_dice=defender_dice,
            territory_conquered=territory_conquered
        )
    
    @classmethod
    def simulate_full_attack(cls, attacking_armies: int, defending_armies: int) -> List[CombatResult]:
        """
        Simulate a full attack until one side has no armies left.
        Returns list of all battle results.
        """
        battles = []
        current_attacking = attacking_armies
        current_defending = defending_armies
        
        while current_attacking > 1 and current_defending > 0:
            result = cls.conduct_battle(current_attacking, current_defending)
            battles.append(result)
            
            current_attacking -= result.attacker_losses
            current_defending -= result.defender_losses
            
            if result.territory_conquered:
                break
        
        return battles
    
    @staticmethod
    def format_battle_result(result: CombatResult, attacker_name: str, defender_name: str, 
                           from_territory: str, to_territory: str) -> str:
        """Format a battle result into a readable string."""
        attacker_dice_str = ", ".join(map(str, result.attacker_dice))
        defender_dice_str = ", ".join(map(str, result.defender_dice))
        
        message = f"Battle: {attacker_name} attacks {to_territory} from {from_territory}\n"
        message += f"Attacker rolled: [{attacker_dice_str}]\n"
        message += f"Defender rolled: [{defender_dice_str}]\n"
        message += f"Losses - Attacker: {result.attacker_losses}, Defender: {result.defender_losses}\n"
        
        if result.territory_conquered:
            message += f"🎉 {to_territory} has been conquered!"

        return message


@lru_cache(maxsize=None)
def roll_outcome_probabilities(attacker_dice: int, defender_dice: int) -> Tuple[Tuple[int, int, float], ...]:
    """Exact (attacker_losses, defender_losses, probability) for one roll, by enumerating every roll."""
    counts = {}
    for roll in product(range(1, 7), repeat=attacker_dice + defender_dice):
        losses = CombatEngine.resolve_combat(sorted(roll[:attacker_dice], reverse=True),
                                             sorted(roll[attacker_dice:], reverse=True))
        counts[losses] = counts.get(losses, 0) + 1
    total = 6 ** (attacker_dice + defender_dice)
    return tuple((a, d, n / total) for (a, d), n in sorted(counts.items()))


class BattleOdds: # We must prove rolling max is the universally optimal strategy in terms of tpk-prob for both attacker and defender. (total-party-kill)
    """
    Exact odds for attacking until the attacking territory is down to 1 army or the defender is
    wiped out, always rolling the most dice allowed. "attackers" is the whole attacking territory,
    including the army that must stay behind. Tables grow lazily, bottom-up (no recursion limit).
    """
    _win: List[List[float]] = [[1.0]]  # _win[a][d] = P(a territory holding a armies conquers d defenders)

    @classmethod
    def win_probability(cls, attackers: int, defenders: int) -> float:
        if attackers >= len(cls._win) or defenders >= len(cls._win[0]):
            cls._grow(max(attackers + 1, 2 * len(cls._win)), max(defenders + 1, 2 * len(cls._win[0])))
        return cls._win[attackers][defenders]

    @classmethod
    def _grow(cls, rows: int, cols: int) -> None:
        win = [[0.0] * cols for _ in range(rows)]
        for a in range(rows):
            for d in range(cols):
                if d == 0:
                    win[a][d] = 1.0
                elif a >= 2:
                    rolls = roll_outcome_probabilities(CombatEngine.get_attacker_dice_count(a),
                                                       CombatEngine.get_defender_dice_count(d))
                    win[a][d] = sum(p * win[a - al][d - dl] for al, dl, p in rolls)
        cls._win = win

    @staticmethod
    @lru_cache(maxsize=None)
    def win_survivors(attackers: int, defenders: int) -> Tuple[float, ...]:
        """dist[k] = P(the attacker conquers and is left with k armies in the attacking territory)."""
        dist = [0.0] * (attackers + 1)
        buckets = defaultdict(dict)  # a + d -> {(a, d): probability}; every roll lowers a + d
        buckets[attackers + defenders][(attackers, defenders)] = 1.0
        for total in range(attackers + defenders, 0, -1):
            for (a, d), p in buckets.pop(total, {}).items():
                if d == 0:
                    dist[a] += p
                elif a >= 2:
                    for al, dl, q in roll_outcome_probabilities(CombatEngine.get_attacker_dice_count(a),
                                                                CombatEngine.get_defender_dice_count(d)):
                        nxt = (a - al, d - dl)
                        bucket = buckets[nxt[0] + nxt[1]]
                        bucket[nxt] = bucket.get(nxt, 0.0) + p * q
        return tuple(dist)

    @classmethod
    def breakthrough_probability(cls, attackers: int, front: int, second_line: int) -> float:
        """P(conquer the front territory, move in all but one army, then conquer the second-line territory from there)."""
        return sum(p * cls.win_probability(k - 1, second_line)
                   for k, p in enumerate(cls.win_survivors(attackers, front)) if k >= 3)
