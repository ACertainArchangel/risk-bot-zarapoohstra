# Import-ant stuff

import copy
import numpy as np

from .game.combat import ArmyDistribution # Army counts may be ints or distributions; read them through ArmyDistribution.of(...)
from .game.game_state import GameState, GamePhase
from .game.player import Player

import heapq
import itertools

from math import prod
from functools import lru_cache
import threading

@lru_cache(maxsize=1 << 18) # Bounded: triples of big stacks could otherwise pile up in a long game
def _conquer_odds_int(*armies) -> float:
    """P(armies[0] takes armies[1], moves in, then takes armies[2], ...) for plain int stacks. Cached: the base
    features ask the same few hundred (attacker, defender) pairs millions of times. Same arithmetic as uncached."""
    d = ArmyDistribution.of(armies[0])
    for n in armies[1:]:
        d = d.attack(n)
    return float(d.sum())

def _conquer_odds(*armies) -> float:
    """_conquer_odds_int for army counts that may be ArmyDistributions (hypothetical boards); only ints are cached."""
    if not any(isinstance(a, ArmyDistribution) for a in armies):
        return _conquer_odds_int(*map(int, armies))
    d = ArmyDistribution.of(armies[0])
    for n in armies[1:]:
        d = d.attack(n)
    return float(d.sum())

# Leg memo, live only inside one board_features call (thread-local, so concurrent games don't share it): per game
# object, (path..., next territory) -> (dist, P) of the leg after conquering it. The 24 continent sweeps, the
# rampages and every probability floor re-grow the same legs; a leg's armies depend only on the board, not on the
# search, so the values are identical. Boards aren't mutated during a call (_conquer deep-copies).
_LEG_MEMO = threading.local()
_LEG_MEMO_CAP = 150_000 # Entries per call (~0.5 KB each); past it legs are computed but no longer stored
# (source armies, defenders along the path...) -> (dist, P), for plain int armies; process-wide and kept between
# calls (pure values, so threads may share it). Cleared whole when full: ~0.5 KB an entry.
_DIST_CACHE = {}
_DIST_CACHE_CAP = 200_000

def _expected(armies) -> float:
    """E[armies]; same value as ArmyDistribution.of(armies).mean, without building a point mass for an int."""
    return armies.mean if isinstance(armies, ArmyDistribution) else float(armies)

# The "lite" feature set: per player only the search-free base features (+ the board summary over them). ~100x
# cheaper than the full set, for training on many more games. Every lite name is also a full-set name, with the same
# value. Switched per thread with `feature_set(lite=True)`, so the engine's dry runs (which call get_features with
# no options) follow the agent that asked for them.
_FEATURE_SET = threading.local()

class feature_set:
    """with feature_set(lite=True): board_features calls in this thread (dry runs included) compute the lite set."""
    def __init__(self, lite: bool = True):
        self.lite = bool(lite)
    def __enter__(self):
        self.prev = getattr(_FEATURE_SET, "lite", False)
        _FEATURE_SET.lite = self.lite
        return self
    def __exit__(self, *exc):
        _FEATURE_SET.lite = self.prev

def board_features(game, order: list, min_probability: float = 0.01,
                   search_budget: int = 4000, scenario_probability: float = 0.1, lite: bool | None = None) -> dict:
    """
    The whole enchilada: board-wide features, player features, and hypothetical feature subsets for each player after their best rampage and after each continent sweep.
    min_probability prunes legs in the searches; scenario_probability is the least P(whole plan happens) for the post-rampage board.
    lite: only the search-free base features per player (default: the thread's feature_set, normally the full set).
    """

    if isinstance(order[0], Player):
        order = list(map(lambda p: p.player_id, order))

    if lite is None:
        lite = getattr(_FEATURE_SET, "lite", False)
    if lite:
        players = [_base_features(game, pid) for pid in order]
        return {"players": players, **_summary(game, order, players)}

    outer = getattr(_LEG_MEMO, "boards", None)
    if outer is None:
        _LEG_MEMO.boards, _LEG_MEMO.size = {}, 0
    try:
        f = {}
        f["players"] = player_features(game, order, min_probability=min_probability, search_budget=search_budget,
                                       scenario_probability=scenario_probability)
        f.update(_summary(game, order, f["players"]))
    finally:
        if outer is None:
            _LEG_MEMO.boards = None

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
    expected_armies = {name: _expected(t.army_count) for name, t in tm.territories.items()} # The linear features use E[armies]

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
                worst_loss_prob_def = max(worst_loss_prob_def, _conquer_odds(adj.army_count, t.army_count))
                best_win_prob_atk = max(best_win_prob_atk, _conquer_odds(t.army_count, adj.army_count))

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
                breakthrough = max(breakthrough, _conquer_odds(e.army_count, f.army_count, s.army_count))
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

        # (The six post-continent-sweep hypothetical boards were cut: 82% of the vector and ~half the feature time,
        # 24 of the 28 hypothetical boards per position. The sweep probabilities above stay.)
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
            worst_loss_prob_def[continent_of[t]] = max(worst_loss_prob_def[continent_of[t]], _conquer_odds(armies[n], armies[t]))
            best_win_prob_atk[continent_of[n]] = max(best_win_prob_atk[continent_of[n]], _conquer_odds(armies[t], armies[n]))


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
    akey: tuple | None = None # (source armies, defenders along the path...) when all plain ints: the _DIST_CACHE key
    def freeze(self) -> Rampage:
        return Rampage(
            source=self.source,
            path=tuple(self.path),
            expected_conquests=self.expected_conquests,
            completion_probability=self.completion_probability,
            dist=self.dist,
        )
    def evolve(self, terr) -> "RampageGenerating":
        """A new leg: this one, then conquering terr. Built directly (no deepcopy) since the searches make a lot of them."""
        dist = self.dist.attack(terr.army_count)
        p = float(dist.sum())
        return RampageGenerating(self.source, self.path + [terr.name], self.expected_conquests + p, p, dist, False)




def best_rampage(game: GameState, pid: str, targets=None, min_probability: float = None,
                 budget: int = None, scenario_probability: float = 0.0) -> list[Rampage]:
    """
    The global optimal attack through `targets` (default: every territory pid doesn't own): the set of legs (one per
    source, no shared territories) with the most total expected conquests, [] if no leg beats min_probability.
    Only plans whose legs all complete with probability >= scenario_probability count.
    One goal-free Ambition search: the best plan containing T, maximised over every T, is just the best plan.
    """

    if targets is None:
        targets = {n for n, t in game.territory_manager.territories.items() if t.owner != pid}

    return best_conquest(game, pid, [], min_probability, budget, through=targets, mode="Ambition",
                         scenario_probability=scenario_probability)[1]

def best_conquest(game: GameState, pid: str, goal, min_probability: float = 0.0,
                  budget: int = None, through=None, mode="Precision",
                  scenario_probability: float = 0.0) -> tuple[float, list]:
    """
    (probability, legs) for the likeliest way pid could conquer every territory in `goal` (any iterable of names)
    by the end of this attack phase in this `game`. Constrained to territories in `through`.

    legs = list of rampages starting from ArmyDistribution of each source's army_count.

    `budget` caps the branch and bound's nodes (None = no cap); past it the best plan found so far is returned.
    It also caps the legs listed at `budget`; past that a beam search picks the legs (big stacks on open boards).

    `mode` = "Precision" --> Rank by probability
    `mode` = "Ambition" --> Rank by expected conquests
    `mode` = "Any" --> (P, [leg]) for the likeliest single leg that takes at least one territory of `goal`

    `min_probability` prunes each leg during the search (a leg stops growing once its completion probability drops below it).
    `scenario_probability` filters whole plans: P(every leg completes) = prod of completion probabilities must be >= it.
    """

    tm = game.territory_manager

    if mode not in ("Precision", "Ambition", "Any"):
        raise ValueError(f"mode must be 'Precision', 'Ambition' or 'Any', not {mode!r}")

    # Nothing left to conquer is a sure thing in Precision; Ambition still wants the best attack (an empty goal = no constraint).
    if mode == "Precision" and all(tm.get_territory(goalter).is_owned_by(pid) for goalter in goal): return (1.0, [])

    goal = [ter for ter in goal if not tm.get_territory(ter).owner==pid]

    if through is None:
        graph = {t:tm.get_territory(t).adjacent_territories for t in tm.territories if tm.get_territory(t).owner!=pid}
    else:
        for t in through:
            assert tm.get_territory(t).owner != pid, "You can't go through your own territories."
        graph = {t:tm.get_territory(t).adjacent_territories for t in through if tm.get_territory(t).owner!=pid}

    touched_by_graph = set(graph) | set(itertools.chain.from_iterable(graph.values()))
    my_borders = sorted(t for t in touched_by_graph if tm.get_territory(t).owner==pid) # Sorted: set order follows the hash seed, and seed order decides ties and budget cut-offs

    seeds = [RampageGenerating(
        source = t,
        path = [t],
        expected_conquests = 0,
        completion_probability = 1,
        dist = ArmyDistribution.of(tm.get_territory(t).army_count),
        ready_to_end = False,
        akey = None if isinstance(tm.get_territory(t).army_count, ArmyDistribution) else (tm.get_territory(t).army_count,)
    ) for t in my_borders]

    # A plan is never likelier than any one of its legs, so legs under scenario_probability can't be in a valid plan.
    floor = max(min_probability or 0.0, scenario_probability)

    # Dominance pruning. Leg A beats leg B (same source, same end territory, same goal territories taken) when A took a
    # subset of B's territories and is at least as likely to still have >= k armies for every k: A blocks less, can
    # go everywhere B can go next, and more attackers never lower the odds of a conquest (checked on the conquest
    # table), so B can never be in a better plan. That kills the many orderings of one set a big stack can take, and
    # the detours. Ambition skips it: the same set taken in another order has different expected conquests, and
    # checking for a leg that also has at least as many costs more than it prunes.
    ambition = mode == "Ambition"
    goal_terr = frozenset(goal)
    kept = {} # (source, end, goal territories taken) -> [(conquered set, tail)] of the non-dominated legs, tail[k] = P(>= k armies)
    def dominated(leg):
        conquered = frozenset(leg.path[1:])
        tail = np.cumsum(np.asarray(leg.dist)[::-1])[::-1]
        others = kept.setdefault((leg.source, leg.path[-1], conquered & goal_terr), [])
        for o_set, o_tail in others:
            if o_set <= conquered and (o_tail >= tail - 1e-12).all():
                return True
        others[:] = [o for o in others if not (conquered <= o[0] and (tail >= o[1] - 1e-12).all())]
        others.append((conquered, tail))
        return False

    boards = getattr(_LEG_MEMO, "boards", None)
    memo = None if boards is None else boards.setdefault(id(game), (game, {}))[1] # The game ref keeps id() unique

    def grow(leg, terr):
        if memo is None:
            return leg.evolve(terr)
        a = terr.army_count
        if leg.akey is not None and not isinstance(a, ArmyDistribution):
            # Plain-int path: a leg's distribution depends only on the army counts along it, so it's shared across
            # calls and boards (the afterstates of one decision differ in a territory or two). Same attack() calls
            # on the same inputs, so the same floats.
            akey = (*leg.akey, a)
            hit = _DIST_CACHE.get(akey)
            if hit is None:
                dist = leg.dist.attack(a)
                hit = (dist, float(dist.sum()))
                if len(_DIST_CACHE) >= _DIST_CACHE_CAP:
                    _DIST_CACHE.clear()
                _DIST_CACHE[akey] = hit
        else:
            akey = None
            key = (*leg.path, terr.name)
            hit = memo.get(key)
            if hit is None:
                dist = leg.dist.attack(a)
                hit = (dist, float(dist.sum()))
                if _LEG_MEMO.size < _LEG_MEMO_CAP:
                    memo[key] = hit
                    _LEG_MEMO.size += 1
        dist, p = hit
        return RampageGenerating(leg.source, leg.path + [terr.name], leg.expected_conquests + p, p, dist, False, akey)

    def children(leg):
        for name in tm.get_territory(leg.path[-1]).adjacent_territories:
            if name in graph and name not in leg.path:
                child = grow(leg, tm.get_territory(name))
                if child.completion_probability >= floor and (ambition or not dominated(child)):
                    yield child

    # Big stacks on an open board have astronomically many legs (a 37-stack next to 1-army territories: minutes, and a
    # worker ran out of memory), so with a budget every search is capped at max_legs legs. Below the cap everything is
    # exact; past it the listing falls back to a beam search (see list_legs).
    max_legs = budget # Real boards stay far below this; late-game 100+ stacks blow past it (exact listing up to here is wasted work)

    # One target (or "at least one of these"): best-first search. A leg only gets less likely as it grows, so always
    # growing the likeliest leg means the first leg to land on a target is the likeliest way there. Stops early.
    # Past the cap the targets are out of reach in practice: (0.0, []).
    if mode == "Any" or (mode == "Precision" and len(goal) == 1):
        if not goal: return (0.0, [])
        targets = set(goal)
        heap = [(-1.0, i, leg) for i, leg in enumerate(seeds)]
        tiebreak = len(heap) # Legs aren't comparable; this keeps the heap from trying
        while heap and (max_legs is None or tiebreak <= max_legs):
            neg_p, _, leg = heapq.heappop(heap)
            if len(leg.path) > 1 and leg.path[-1] in targets:
                return (-neg_p, [leg])
            for child in children(leg):
                heapq.heappush(heap, (-child.completion_probability, tiebreak, child))
                tiebreak += 1
        return (0.0, [])

    # Otherwise list every leg (depth first). Past full coverage a Precision leg only gets less likely, so it stops
    # there; an Ambition leg keeps conquering.
    goal_set = set(goal)
    stops = (lambda leg: goal_set <= set(leg.path)) if mode == "Precision" else (lambda leg: False)
    if ambition:
        score = lambda leg: leg.expected_conquests
    else:
        score = lambda leg: (len(goal_set.intersection(leg.path)), leg.completion_probability)

    overflowed = False # A lower floor only lists more legs, so once over the cap, go straight to the beam

    def list_legs(beam_width: int = 64):
        nonlocal overflowed
        kept.clear()
        legs = []
        stack = [] if overflowed else list(seeds)
        while stack and (max_legs is None or len(legs) <= max_legs):
            leg = stack.pop()
            for child in children(leg):
                legs.append(child)
                if not stops(child):
                    stack.append(child)
        if not stack and not overflowed:
            return legs
        overflowed = True
        # Too many: beam search instead. Per source and per path length keep the beam_width best legs (Ambition: most
        # expected conquests; Precision: most goal territories, then likeliest) and only grow those. Deterministic,
        # and it still reaches the long marches a big stack can make, which a truncated listing would miss.
        kept.clear()
        legs = []
        for seed in seeds:
            frontier = [seed]
            while frontier:
                grown = [child for leg in frontier for child in children(leg)]
                legs.extend(grown)
                grown = [leg for leg in grown if not stops(leg)]
                grown.sort(key=score, reverse=True)
                frontier = grown[:beam_width]
        return legs

    # Branch and bound instead of trying every subset of legs. A plan picks at most one leg per source (a stack
    # marches once), legs may not share territories, the goal must end up covered, and the whole plan must happen
    # with P >= scenario_probability. `budget` caps the search nodes; when it runs out we keep the best plan so far.
    def by_source_of(legs):
        by_source = {}
        for leg in legs:
            if len(leg.path) > 1:
                by_source.setdefault(leg.source, []).append((leg, frozenset(leg.path[1:])))
        return by_source
    goal = frozenset(goal)
    nodes = 0
    best = None

    if mode == "Precision":
        # Every extra leg multiplies the probability down, so only branch on legs covering the next uncovered goal
        # territory. Candidates are grouped by source (a used source is skipped whole: with a big stack nearly every leg
        # is its) and sorted likeliest first, so the first one that can't beat the best ends the source, and the
        # first source whose best can't ends the node. `budget` caps nodes; candidates looked at are capped at 50x.
        best_p = 0.0

        def cover(uncovered, used_sources, used_terr, p, plan):
            nonlocal best, best_p, nodes, scans
            nodes += 1
            if not uncovered:
                best, best_p = list(plan), p # Only reachable if p beats best_p: checked before descending
                return
            g = min(uncovered, key=lambda g: (count[g], g)) # Most constrained territory first (name breaks ties deterministically)
            for source, cands in containing[g]:
                if source in used_sources:
                    continue
                for i, (leg, terr) in enumerate(cands):
                    q = p * leg.completion_probability
                    if q < scenario_probability or (best is not None and q <= best_p):
                        if i == 0:
                            return # Sources are sorted by their likeliest leg: no later one can do better either
                        break
                    if budget is not None and (nodes >= budget or scans >= 50 * budget):
                        return
                    scans += 1
                    if terr & used_terr:
                        continue
                    plan.append(leg)
                    cover(uncovered - terr, used_sources | {source}, used_terr | terr, q, plan)
                    plan.pop()

        # Floors from high to low: listing only legs with P >= f is cheap when f is high, and a plan found there with
        # P >= f is optimal (a likelier plan's legs are each at least that likely, so they were all listed). Only
        # boards where nothing likely exists pay for the full listing at the real floor.
        base = floor
        for level in [f for f in (0.5, 0.125, 0.03) if f > base] + [base]:
            floor = level
            by_source = by_source_of(list_legs())
            containing, count = {}, {}
            for g in goal:
                groups = []
                for source, ls in by_source.items():
                    cands = sorted(((leg, terr) for leg, terr in ls if g in terr), key=lambda lt: -lt[0].completion_probability)
                    if cands:
                        groups.append((source, cands))
                groups.sort(key=lambda sc: -sc[1][0][0].completion_probability)
                containing[g] = groups
                count[g] = sum(len(c) for _, c in groups)
            best, best_p, nodes, scans = None, 0.0, 0, 0
            cover(goal, frozenset(), frozenset(), 1.0, [])
            if best is not None and best_p >= floor:
                break

    else:
        # Any compatible set of legs may march together; maximise total expected conquests. Each source either sends
        # one of its legs or stays home. Strongest sources and legs go first so good plans turn up early, and a
        # branch dies once even its best case (every remaining source's best leg) can't beat the best plan found.
        by_source = by_source_of(list_legs())
        options = sorted((sorted(ls, key=lambda lt: -lt[0].expected_conquests) for ls in by_source.values()),
                         key=lambda ls: -ls[0][0].expected_conquests)
        n = len(options)
        rest = [0.0] * (n + 1)          # rest[i] = upper bound on expected conquests from sources i onwards
        reach = [frozenset()] * (n + 1) # reach[i] = every territory sources i onwards could still cover
        for i in range(n - 1, -1, -1):
            rest[i] = rest[i + 1] + options[i][0][0].expected_conquests
            reach[i] = reach[i + 1].union(*(terr for _, terr in options[i]))
        best_ec = -1.0

        def march(i, uncovered, used_terr, p, ec, plan):
            nonlocal best, best_ec, nodes
            nodes += 1
            if ec + rest[i] <= best_ec or not uncovered <= reach[i]:
                return
            if i == n:
                best, best_ec = list(plan), ec # The bound check above guarantees ec > best_ec here
                return
            if budget is not None and nodes >= budget:
                return
            for leg, terr in options[i]:
                if ec + leg.expected_conquests + rest[i + 1] <= best_ec:
                    break # Sorted by expected conquests: no later leg of this source can do better
                q = p * leg.completion_probability
                if q < scenario_probability or terr & used_terr:
                    continue
                plan.append(leg)
                march(i + 1, uncovered - terr, used_terr | terr, q, ec + leg.expected_conquests, plan)
                plan.pop()
            march(i + 1, uncovered, used_terr, p, ec, plan) # This source stays home

        march(0, goal, frozenset(), 1.0, 0.0, [])

    if best is None: return (0.0, [])

    return (prod(leg.completion_probability for leg in best), best)
               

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
        # P(q takes at least one of its territories) = best over single-territory goals: one "Any" search does them all
        disruption[c] = (holder, {q: best_conquest(game, q, ts, min_probability, search_budget, mode="Any")[0]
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
    gamecopy.attack_reinforcement = None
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
