import random
from collections import defaultdict
from functools import lru_cache
from itertools import product
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np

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


class ConquestTable:
    "table[a, d, k] = P(a territory holding a armies conquers d defenders and is left with k armies); max dice."
    def __init__(self, cap: int = 255): # We can go 337 if it crashes out; on a 172 df quantised chi squared intager it's the cap 99.9% we have confidance that no sample goes over out of one billion. Totally sucked this out of my thumb but that's what feels right. It came to me in a dream, okay? Oh wait no we can extend it on exceed. Duh. Cole you do that I'm lazy.
        self.cap = cap
        self.table = np.zeros((cap+1, cap+1, cap+1))
        for a in range(cap+1):
            self.table[a, 0, a] = 1.0
            if a < 2:
                continue # can't attack
            for d in range(1, cap + 1):
                for al, dl, p in roll_outcome_probabilities(CombatEngine.get_attacker_dice_count(a),
                                                            CombatEngine.get_defender_dice_count(d)):
                    self.table[a, d] += p * self.table[a - al, d - dl]
    def __getitem__(self, idx):
        return self.table[idx]

conquest_table = ConquestTable()

class ArmyDistribution(np.ndarray):
    """
    dist[k] = P(k armies). Territory.army_count may hold one instead of an int (the stochaistic return).
    It does .attack, .mean, .normalized() and .sum(); every other arithmetic op raises, so code that expects an int
    crashes instead of quietly working on the probabilities.
    """
    def __new__(cls, armies, size=None):
        if size is None:
            size = armies + 1
        # Convert input data `v` into an ndarray and cast it to `cls`
        obj = np.zeros(size).view(cls)
        obj[armies] = 1.0
        return obj

    def __array_finalize__(self, obj):
        #https://numpy.org/doc/stable/reference/arrays.classes.html#subclassing-ndarray
        if obj is None:
            return

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is np.add and method == "reduce": # .sum() is fine
            return ufunc.reduce(*(np.asarray(x) for x in inputs), **kwargs)
        raise TypeError(f"ArmyDistribution doesn't do arithmetic ({ufunc.__name__}); use .mean, .attack, .normalized() or .sum()")

    def sum(self, *args, **kwargs):
        """Total mass. Same as ndarray.sum, minus the __array_ufunc__ detour (the searches call it a lot)."""
        return np.asarray(self).sum(*args, **kwargs)

    def __repr__(self):
        return f"ArmyDistribution({np.asarray(self)!r})"
    __str__ = __repr__ # ndarray's printing runs ufuncs

    @classmethod
    def of(cls, armies, size=None) -> "ArmyDistribution":
        """armies as a distribution: an int becomes a point mass, a distribution passes through (zero-padded to size if given)."""
        if not isinstance(armies, ArmyDistribution):
            return cls(int(armies), size)
        if size is None or size == armies.size:
            return armies
        assert size >= armies.size
        out = cls(0, size); out[0] = 0.0
        out[:armies.size] = armies
        return out

    @property
    def mean(self) -> float:
        """Expected armies, normalised by the mass: E[k | this distribution]. A property (unlike ndarray.mean), so .mean() crashes."""
        p = np.asarray(self)
        return float(np.arange(p.size) @ p / p.sum())

    def normalized(self) -> "ArmyDistribution":
        """Scaled to mass 1, e.g. a spearhead's distribution given that it succeeded."""
        p = np.asarray(self)
        return (p / p.sum()).view(ArmyDistribution)

    def attack(self, defenders, table: ConquestTable = conquest_table) -> "ArmyDistribution":
        """
        This stack attacks `defenders` (an int or an ArmyDistribution) until it conquers or is down to 1 army, max dice,
        then moves in all but one. Returns the distribution of armies moved into the conquered territory; its mass is
        P(conquest) (lost mass = failure). A distribution of defenders is the probability weighted sum over its counts.
        """
        # Stacks past the table's cap (random agents do build 255+ stacks in long games): the extra armies ride along.
        # A stack of v > cap fights as a cap-stack and the v - cap extras move in with it. That's exact unless the
        # cap-stack itself would be worn below 4 armies, i.e. only against ~200+ defenders. Defenders past the cap
        # are read as cap defenders. Growing the table instead costs (cap+1)^3 floats: 134 MB already at 255.
        # The searches call this ~10^5 times per feature dump, so int defenders skip building a distribution.
        a = np.asarray(self)
        T = table.table
        cap = table.cap
        if isinstance(defenders, ArmyDistribution):
            d = np.asarray(defenders)
            rows = [(min(int(idx), cap), d[idx]) for idx in np.flatnonzero(d)]
        else:
            rows = [(min(int(defenders), cap), 1.0)] # A point mass is one pass
        head = min(a.size, cap)                      # attacker counts the table covers directly
        proba = np.zeros(a.size)
        for row, weight in rows:
            moved = a[:head] @ T[:head, row, 1:head + 1]  # left with k in the old territory -> k - 1 move in
            proba[:head] += moved if weight == 1.0 else weight * moved
        if a.size > cap:
            for v in np.flatnonzero(a[head:]) + head: # attacker counts >= cap (usually none)
                extra = v - cap
                for row, weight in rows:
                    proba[extra:extra + cap] += weight * a[v] * T[cap, row, 1:cap + 1]
        return proba.view(ArmyDistribution)

