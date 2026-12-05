# Import-ant stuff

import copy
import numpy as np

from .game.combat import ArmyDistribution # Army counts may be ints or distributions; read them through ArmyDistribution.of(...)
from .game.game_state import GameState, GamePhase
from .game.player import Player

import itertools

from itertools import chain, combinations

from math import prod

def board_features(game, order: list, min_probability: float = 0.01,
                   search_budget: int = 4000, scenario_probability: float = 0.1) -> dict:
    """
    The whole enchilada: board-wide features, player features, and hypothetical feature subsets for each player after their best rampage and after each continent sweep.
    min_probability prunes legs in the searches; scenario_probability is the least P(whole plan happens) for the post-rampage board.
    """

    if isinstance(order[0], Player):
        order = list(map(lambda p: p.player_id, order))

    f = {}
    f["players"] = player_features(game, order, min_probability=min_probability, search_budget=search_budget,
                                   scenario_probability=scenario_probability)
    f.update(_summary(game, order, f["players"]))

    return f

###################################################################################################
###################################################################################################
# PLAYER WIDE AND PER PLAYER THINGS
###################################################################################################
###################################################################################################
def _features_from_player(game, player):
    features = {}

    g = game
    p = player
    tm = game.territory_manager
    cm = game.card_manager

    income, _ = g.calculate_income(p)
    features["income"] = income

    players_territories = tm.get_territories_by_owner(p.player_id)
    mine = {t.name for t in players_territories} # A set not a dict
    dist = {name: ArmyDistribution.of(t.army_count) for name, t in tm.territories.items()} # ints become point masses
    expected_armies = {name: d.mean for name, d in dist.items()} # The linear features use E[armies]

    for c, info in tm.continents.items(): # Counted off the map so other board topologies work too
        features[f"distance_to_completing_{c.lower().replace(' ', '_')}"] = sum(n not in mine for n in info["territories"])

    border_sa = 0
    ratios_us_them = []
    us_border_troops = 0
    them_border_troops = 0
    counted_troops_in = set() # Names
    worst_loss_prob_def = 0
    best_win_prob_atk = 0
    for t in players_territories:
        adjacent_territories = [tm.get_territory(name) for name in t.adjacent_territories]
        for adj in adjacent_territories:
            if adj.name not in mine:
                border_sa += 1
                ratios_us_them.append(expected_armies[t.name]/expected_armies[adj.name])
                worst_loss_prob_def = max(worst_loss_prob_def, float(dist[adj.name].attack(t.army_count).sum()))
                best_win_prob_atk = max(best_win_prob_atk, float(dist[t.name].attack(adj.army_count).sum()))

                if adj.name not in counted_troops_in:
                    counted_troops_in.add(adj.name)
                    them_border_troops += expected_armies[adj.name]

                if t.name not in counted_troops_in:
                    counted_troops_in.add(t.name)
                    us_border_troops += expected_armies[t.name]


    features["border_surface_area"] = border_sa
    features["territories"] = len(players_territories)
    if ratios_us_them:
        features["front_line_army_ratio_average_totals"] = us_border_troops/them_border_troops # front-line army ratio totals on borders vs total enemies on borders (not topology weighted)
        features["front_line_army_ratio_average"] = sum(ratios_us_them)/border_sa
    else:
        features["front_line_army_ratio_average_totals"] = 0
        features["front_line_army_ratio_average"] = 0


    features["cards_held"] = len(p.cards)

    features["eliminated"] = p.is_eliminated

    my_armies = sum([expected_armies[t.name] for t in players_territories])

    features["army_share"] = my_armies / sum(expected_armies.values())

    front_line_territories = {t.name for t in players_territories if any(n not in mine for n in t.adjacent_territories)} # Set comprehentions!
    second_line_territories = {t.name for t in players_territories if (not any(n not in mine for n in t.adjacent_territories)) and any(n in front_line_territories for n in t.adjacent_territories)}
    interior_territories = {t.name for t in players_territories if t.name not in front_line_territories}
    front_names = front_line_territories
    front_line_territories = [tm.get_territory(n) for n in front_line_territories]
    second_line_territories = [tm.get_territory(n) for n in second_line_territories]
    interior_territories = [tm.get_territory(n) for n in interior_territories]

    front_line_armies = sum(expected_armies[t.name] for t in front_line_territories)
    second_line_armies = sum(expected_armies[t.name] for t in second_line_territories)
    interior_armies = sum(expected_armies[t.name] for t in interior_territories)

    features["interior_army_fraction"] = interior_armies/my_armies if my_armies else 0

    second_to_front_ratios = []

    for t in front_line_territories:
        for adj in second_line_territories:
            if adj.name in t.adjacent_territories:
                second_to_front_ratios.append(expected_armies[adj.name]/expected_armies[t.name])

    features["second_line_ratio_average"] = sum(second_to_front_ratios)/len(second_to_front_ratios) if second_to_front_ratios else 0

    features["second_line_ratio_totals"] = second_line_armies/front_line_armies if front_line_armies else 0


    features["worst_front_line_defense_lose_prob"] = worst_loss_prob_def
    features["best_front_line_attack_win_prob"] = best_win_prob_atk


    # Worst route E -> F -> S: an adjacent enemy stack E conquers front territory F, moves in all but
    # one army, then conquers second-line territory S. Zero if second line does not exist.
    breakthrough = 0.0
    for f in front_line_territories:
        second_line = [tm.get_territory(n) for n in f.adjacent_territories if n in mine and n not in front_names]
        for e in (tm.get_territory(n) for n in f.adjacent_territories if n not in mine):
            for s in second_line:
                breakthrough = max(breakthrough, float(dist[e.name].attack(f.army_count).attack(s.army_count).sum()))
    features["enemy_breakthrough_max_probability"] = breakthrough

    return features

def player_features(game: GameState, players_in_order, min_probability: float = 0.01,
                   search_budget: int = 4000, scenario_probability: float = 0.1) -> list:
    players = []
    eliminated = {pid: p.is_eliminated for pid, p in game.players.items()}
    alive = [pid for pid in list(game.player_order) if not eliminated[pid]] # Ah ah ah ah stayin' alive, stayin' alive. Ah ah ah ah stayin' alIIIIIIIIIiIiIIIIIIIIIIIIIiIiIIIIIIIIIIIIIIIiiiiiiiiiive.
    continents = game.territory_manager.continents

    # Disruption features: per continent someone holds, P(each other player takes one of its territories).
    disruption = _disruption_features(game, min_probability, search_budget, players_in_order, next_player=True)

    for i, pid in enumerate(players_in_order):
        f = _base_features(game, pid)
        player_is_alive = pid in alive
        rampage = best_rampage(game, pid, min_probability=min_probability, budget=search_budget)

        f["best_rampage_expected_conquests"] = sum(r.expected_conquests for r in rampage)

        mine = frozenset(game.players[pid].territories)
        threats = [best_rampage(game, enemy, targets=mine, min_probability=min_probability, budget=search_budget)
                    for enemy in alive if enemy != pid] if player_is_alive else []
        f["enemy_rampage_expected_conquests"] = max((sum(r.expected_conquests for r in plan) for plan in threats), default=0.0)

        sweeps = {c: best_conquest(game, pid, info["territories"], min_probability, search_budget) if player_is_alive else (0.0, [])
                    for c, info in continents.items()}
        for c in continents:
            f[f"{c.lower().replace(' ', '_')}_sweep_probability"] = sweeps[c][0]

        f.update(disruption[i])

        for c in continents:
            f[f"post_{c.lower().replace(' ', '_')}_rampage_feature_subset"] = _feature_subset(_conquer(game, pid, sweeps[c][1]), players_in_order, min_probability, search_budget)
        # The hypothetical board assumes every leg completed, so use the best plan that fully happens with P >= scenario_probability.
        # The unconstrained rampage (used for best_rampage_expected_conquests) is reused when it already qualifies.
        if prod(r.completion_probability for r in rampage) >= scenario_probability:
            scenario = rampage
        else:
            scenario = best_rampage(game, pid, min_probability=min_probability, budget=search_budget,
                                    scenario_probability=scenario_probability)
        f["post_own_optimal_rampage_feature_subset"] = _feature_subset(_conquer(game, pid, scenario),
                                                                       players_in_order, min_probability, search_budget)

        players.append(f)
    return players

def _base_features(game: GameState, pid: str):
    "This is the base feature set for one player (no searches). It is used to build the full feature set and the hypothetical subsets."
    g = game
    p = game.players[pid]
    tm = game.territory_manager
    cm = game.card_manager

    owner = {name: t.owner for name, t in tm.territories.items()}
    armies = {name: t.army_count for name, t in tm.territories.items()}
    adj = {name: tuple(t.adjacent_territories) for name, t in tm.territories.items()}
    continent_of = {name: t.continent for name, t in tm.territories.items()}
    mine = [t for t, o in owner.items() if o == pid]
    features = _features_from_player(game, p)
    continents = {c: tuple(info["territories"]) for c, info in tm.continents.items()}

    worst_loss_prob_def = dict.fromkeys(continents, 0.0)  # by the continent of the territory we'd lose
    best_win_prob_atk = dict.fromkeys(continents, 0.0)    # by the continent of the territory we'd take
    for t in mine:
        for n in adj[t]:
            if owner[n] == pid:
                continue
            worst_loss_prob_def[continent_of[t]] = max(worst_loss_prob_def[continent_of[t]], float(ArmyDistribution.of(armies[n]).attack(armies[t]).sum()))
            best_win_prob_atk[continent_of[n]] = max(best_win_prob_atk[continent_of[n]], float(ArmyDistribution.of(armies[t]).attack(armies[n]).sum()))


    continent_key = lambda c: c.lower().replace(" ", "_")  # "North America" -> "north_america"; title case to snake case.

    for c in continents:
        features[f"{continent_key(c)}_worst_front_line_defense_lose_prob"] = worst_loss_prob_def[c]
    for c in continents:
        features[f"{continent_key(c)}_best_front_line_attack_win_prob"] = best_win_prob_atk[c]

    return features

###################################################################################################
###################################################################################################
# Fighting and searches
###################################################################################################
###################################################################################################

# Conquest table, ArmyDistribution and .attack live in game/combat.py so GameState can hold distributions.

from typing import Optional, NamedTuple
from dataclasses import dataclass

class Rampage(NamedTuple):              # One spearhead's run; also each leg of a best_conquest plan
    source: str                        # the territory the spearhead formation starts on
    path: tuple                       # territories conquered, in order. Tuple if frozen list if still being generated.
    expected_conquests: float        # sum over the path of P(conquering it up to there)
    completion_probability: float     # P(conquering the whole path)
    dist: ArmyDistribution             # armies moved into path[-1]; mass = completion_probability

@dataclass(slots=True)
class RampageGenerating:
    source: str
    path: list[str] | tuple[str, ...]
    expected_conquests: float
    completion_probability: float
    dist: ArmyDistribution
    ready_to_end: bool
    def freeze(self) -> Rampage:
        return Rampage(
            source=self.source,
            path=tuple(self.path),
            expected_conquests=self.expected_conquests,
            completion_probability=self.completion_probability,
            dist=self.dist,
        )
    def evolve(self, terr):
        self.path.append(terr.name)
        self.dist = self.dist.attack(terr.army_count)
        self.completion_probability = sum(self.dist)
        self.expected_conquests += self.dist.sum()
        



def best_rampage(game: GameState, pid: str, targets=None, min_probability: float = None,
                 budget: int = None, scenario_probability: float = 0.0) -> list[Rampage]:
    """
    Most expected conquests of any best run at any given opponent teritory or set of opponent
    territories (given forkbomb>1), which checks all pairs and not just each one), and given
    constraint to target territories: the argmax, by total expected_conquests [] if no plan beets
    min_probability. Only plans whose legs all complete with probability >= scenario_probability count.
    """

    if targets is None:
        targets = {n for n, t in game.territory_manager.territories.items() if t.owner != pid}

    plans = (
    best_conquest(game, pid, [goal], min_probability, budget, through=targets, mode="Ambition",
                  scenario_probability=scenario_probability)[1]
    for goal in targets
    )

    return max((legs for legs in plans if legs), key=lambda legs: sum(r.expected_conquests for r in legs), default=[])

def best_conquest(game: GameState, pid: str, goal, min_probability: float = 0.0,
                  budget: int = None, through=None, mode="Precision",
                  scenario_probability: float = 0.0) -> tuple[float, list]:
    """
    (probability, legs) for the likeliest way pid could conquer every territory in `goal` (any iterable of names)
    by the end of this attack phase in this `game`. Constrained to territories in `through`.

    legs = list of rampages starting from ArmyDistribution of each source's army_count.

    `budget` unused for now until we institude some other limiting factor on search but for now it seems most dope.

    `mode` = "Precision" --> Rank by probability
    `mode` = "Ambition" --> Rank by expected conquests

    `min_probability` prunes each leg during the search (a leg stops growing once its completion probability drops below it).
    `scenario_probability` filters whole plans: P(every leg completes) = prod of completion probabilities must be >= it.
    """

    tm = game.territory_manager

    if not goal: return (1.0, [])
    if all(tm.get_territory(goalter).is_owned_by(pid) for goalter in goal): return (1.0, [])

    goal = [ter for ter in goal if not tm.get_territory(ter).owner==pid]

    if through is None:
        graph = {t:tm.get_territory(t).adjacent_territories for t in tm.territories if tm.get_territory(t).owner!=pid}
    else:
        for t in through:
            assert tm.get_territory(t).owner != pid, "You can't go through your own territories."
        graph = {t:tm.get_territory(t).adjacent_territories for t in through if tm.get_territory(t).owner!=pid}

    touched_by_graph = set(graph) | set(itertools.chain.from_iterable(graph.values()))
    my_borders = [t for t in touched_by_graph if tm.get_territory(t).owner==pid]

    legs_so_far = [RampageGenerating(
        source = t,
        path = [t],
        expected_conquests = 0,
        completion_probability = 1,
        dist = ArmyDistribution.of(tm.get_territory(t).army_count),
        ready_to_end = False
    ) for t in my_borders]

    while np.any([not leg.ready_to_end for leg in legs_so_far]):
        for leg in legs_so_far:
            if not leg.ready_to_end:
                targets = [t for t in tm.get_territory(leg.path[-1]).adjacent_territories if t not in leg.path and t in graph]
                if targets:
                    for target_ter in targets: # Yea it's O(e^n) I know
                        new_leg = copy.deepcopy(leg)
                        new_leg.evolve(tm.get_territory(target_ter))
                        if sum(new_leg.dist)>=min_probability:
                            if np.all([goal_ter in new_leg.path for goal_ter in goal]):
                                new_leg.ready_to_end = True
                            legs_so_far.append(new_leg)     
                leg.ready_to_end = True

    legs = legs_so_far

    #https://stackoverflow.com/questions/13572559/find-in-python-combinations-of-mutually-exclusive-sets-from-a-lists-elements
    inters = [
        (leg, leg.path[1:])
        for leg in legs
        if len(leg.path) > 1
    ]

    results = [
        [leg for leg, _ in combo]
        for r in range(1, len(inters) + 1)
        for combo in combinations(inters, r)
        for names in [[name for _, path in combo for name in path]]
        if all(goal_ter in names for goal_ter in goal)
        and len(set(names)) == len(names)
        and len({leg.source for leg, _ in combo}) == len(combo) # This is the longest comprehention I have ever written in my entire coding career
        and prod(leg.completion_probability for leg, _ in combo) >= scenario_probability # The whole plan happens with at least this probability
    ]

    diddly_squat = None

    if mode == "Precision":
        key = lambda x: prod(leg.completion_probability for leg in x) 
    elif mode == "Ambition":
        key = lambda x: sum(leg.expected_conquests for leg in x) 

    best = max(results, key=key, default=diddly_squat)

    if best is None: return (0.0, [])

    prob = prod(leg.completion_probability for leg in best)

    return (prob, best)
               

###################################################################################################
###################################################################################################
# Helpers for individual features and feature groups 
# (ALL FUNCS DEFINED HERE ARE ONLY USED IN THIS SECTION ITSELF, THE ABOVE SECTION AND IN THE TOP LEVEL FUNC)
###################################################################################################
###################################################################################################

def _disruption_features(game: GameState, min_probability, search_budget, order: list, next_player: bool = False) -> list:
    """Disruption features for every pid in `order` (list[i] belongs to order[i]). The searches run once, shared by all of them."""

    continents = {c: tuple(info["territories"]) for c, info in game.territory_manager.continents.items()}
    territories_by_owner = {name: t.owner for name, t in game.territory_manager.territories.items()}

    disruption = {}
    for c, ts in continents.items():
        holder = territories_by_owner[ts[0]]
        if holder is None or any(territories_by_owner[t] != holder for t in ts):
            continue
        # P(q takes at least one of its territories) = best over single-territory goals
        disruption[c] = (holder, {q: max(best_conquest(game, q, [t], min_probability, search_budget)[0] for t in ts)
                                  for q in game.players if (not game.players[q].is_eliminated) if q != holder})

    features = []
    for pid in order:
        f = {}
        for c in continents:  # P(we take one territory of a continent someone else holds)
            holder, odds = disruption.get(c, (None, {}))
            f[f"{c.lower().replace(' ', '_')}_disrupt_probability"] = odds.get(pid, 0.0) if holder != pid else 0.0
        for c in continents:  # worst P(somebody takes one territory of a continent we hold)
            holder, odds = disruption.get(c, (None, {}))
            f[f"{c.lower().replace(' ', '_')}_disrupted_probability"] = max(odds.values(), default=0.0) if holder == pid else 0.0
        if next_player:
            i = list(game.player_order).index(pid)
            after_us = next((q for q in list(game.player_order)[i + 1:] + list(game.player_order)[:i] if not game.players[q].is_eliminated), None) #iterator and we can rotate
            for c in continents:  # same thing as before but only the player who moves after us
                holder, odds = disruption.get(c, (None, {}))
                f[f"{c.lower().replace(' ', '_')}_disrupted_probability_next_player"] = odds.get(after_us, 0.0) if holder == pid else 0.0
        features.append(f)
    return features

def _conquer(game: GameState, pid: str, legs) -> GameState:
    """
    A deepcopy of game (no logs as in GameState.__deepcopy__) given (|) every leg succeeded (still rtns dists).
    legs = [Rampage, Rampage, Rampage, Rampage, Rampage, ..., A BUNCH OF RAMPAGES] as best_conquest and best_rampage 
    return them.
    """
    gamecopy = copy.deepcopy(game)
    tm = gamecopy.territory_manager
    already_capturing = game.get_current_player().player_id == pid and game.captured_this_turn # This turn's card is already coming

    gamecopy.current_player_index = gamecopy.player_order.index(pid)
    gamecopy.game_phase = GamePhase.ATTACK
    gamecopy.pending_move_in = None
    gamecopy.captured_this_turn = already_capturing or bool(legs)

    losers = set() # specifically for tracking whose cards we might get to steel
    for leg in legs:
        leg.path.insert(0, leg.source)
        tm.get_territory(leg.source).army_count = 1
        for name in leg.path:
            t = tm.get_territory(name)
            if t.owner is not None:
                losers.add(t.owner)
                gamecopy.players[t.owner].remove_territory(name)
            t.owner = pid
            gamecopy.players[pid].add_territory(name)
            t.army_count = 1
        tm.get_territory(leg.path[-1]).army_count = leg.dist.normalized()
    for loser in losers:
        if not gamecopy.players[loser].territories:
            gamecopy.players[loser].is_eliminated = True
            gamecopy.players[pid].cards.extend(gamecopy.players[loser].cards)
            gamecopy.players[loser].cards.clear()
    if legs and not already_capturing: # Drawn now (not at end_turn) so cards_held sees it
        card = gamecopy.card_manager.draw_card()
        if card:
            gamecopy.players[pid].add_card(card)
    return gamecopy

def _mean(values: list):
    """
    Return the mean of a list of same-shaped feature dicts, or None if the list is empty. Helper method.
    """
    if not values:
        return None
    first = values[0]
    if any(v is None for v in values):
        return None
    if isinstance(first, dict):
        return {k: _mean([v[k] for v in values]) for k in first}
    if isinstance(first, list):
        return [_mean([v[i] for v in values]) for i in range(len(first))]
    return sum(values) / len(values)

def _summary(game: GameState, order: list, players: list) -> dict:
    """The board-wide features, from the point of view of order[0] (players[i] belongs to order[i])."""
    tm = game.territory_manager
    features = {}

    territories_by_player = [0] # Index 0 is me, so 0 means "no opponent left"

    for pid in order[1:]:
        territories_by_player.append(len(game.players[pid].territories))

    features["strongest_opponent_by_territories_idx"] = np.argmax(territories_by_player)

    troop_counts_by_player = [0]

    for pid in order[1:]:
        troop_counts_by_player.append(sum([ArmyDistribution.of(tm.get_territory(t).army_count).mean for t in game.players[pid].territories]))

    features["strongest_opponent_by_troop_count_idx"] = np.argmax(troop_counts_by_player)

    other_players = [f for f in players[1:] if not f["eliminated"]]
    features["average_of_opponent_features"] = _mean(other_players)

    return features

def _feature_subset(game: GameState, order: list, min_probability: float, budget: int) -> dict:
    """The smaller feature set used to describe hypothetical boards."""
    disruption = _disruption_features(game, min_probability, budget, order)
    players = [{**_base_features(game, pid), **d} for pid, d in zip(order, disruption)]
    return {"players": players, **_summary(game, order, players)}
