import copy
import numpy as np

from .game.combat import BattleOdds, CombatEngine, roll_outcome_probabilities
from .game.game_state import GameState

def board_features(game, order: list, beam_width: int = None, min_probability: float = None,
                   search_budget: int = None) -> dict:
    f = _base_features(game, order[0].player_id, order)

    ...
    beam_width
    min_probability
    search_budget
    ...

    return f

def _features_from_player(game, player) -> dict:

    features = {}

    g = game
    p = player
    tm = game.territory_manager
    cm = game.card_manager

    income, _ = g.calculate_income(p)
    features["income"] = income

    players_territories = tm.get_territories_by_owner(p.player_id)

    north_american_territories_owned = [t for t in players_territories if t.continent=="North America"]
    south_american_territories_owned = [t for t in players_territories if t.continent=="South America"]
    african_territories_owned = [t for t in players_territories if t.continent=="Africa"]
    australian_territories_owned = [t for t in players_territories if t.continent=="Australia"]
    asian_territories_owned = [t for t in players_territories if t.continent=="Asia"]
    european_territories_owned = [t for t in players_territories if t.continent=="Europe"]
    
    features["distance_to_completing_north_america"] = 9-len(north_american_territories_owned)
    features["distance_to_completing_south_america"] = 4-len(south_american_territories_owned)
    features["distance_to_completing_africa"] = 6-len(african_territories_owned)
    features["distance_to_completing_australia"] = 4-len(australian_territories_owned)
    features["distance_to_completing_asia"] = 12-len(asian_territories_owned)
    features["distance_to_completing_europe"] = 7-len(european_territories_owned)

    border_sa = 0
    ratios_us_them = []
    us_border_troops = 0
    them_border_troops = 0
    counted_troops_in = []
    worst_loss_prob_def = 0
    best_win_prob_atk = 0
    for t in players_territories:
        adjacent_territories = [tm.get_territory(name) for name in t.adjacent_territories]
        for adj in adjacent_territories:
            if adj not in players_territories:
                border_sa += 1
                ratios_us_them.append(t.army_count/adj.army_count)
                worst_loss_prob_def = max(worst_loss_prob_def, BattleOdds.win_probability(adj.army_count, t.army_count))
                best_win_prob_atk = max(best_win_prob_atk, BattleOdds.win_probability(t.army_count, adj.army_count))

                if adj not in counted_troops_in:
                    counted_troops_in.append(adj)
                    them_border_troops += adj.army_count

                if t not in counted_troops_in:
                    counted_troops_in.append(t)
                    us_border_troops += t.army_count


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

    my_armies = sum([t.army_count for t in tm.get_territories_by_owner(p.player_id)])

    features["army_share"] = my_armies / sum(t.army_count for t in tm.get_all_territories())

    own_territories = tm.get_territories_by_owner(p.player_id)
    own_names = {t.name for t in own_territories}

    front_line_territories = {t.name for t in own_territories if any(n not in own_names for n in t.adjacent_territories)} # Set comprehentions!
    second_line_territories = {t.name for t in own_territories if (not any(n not in own_names for n in t.adjacent_territories)) and any(n in front_line_territories for n in t.adjacent_territories)}
    interior_territories = {t.name for t in own_territories if t.name not in front_line_territories}

    front_line_territories = [tm.get_territory(n) for n in front_line_territories]
    second_line_territories = [tm.get_territory(n) for n in second_line_territories]
    interior_territories = [tm.get_territory(n) for n in interior_territories]

    front_line_armies = sum(t.army_count for t in front_line_territories)
    second_line_armies = sum(t.army_count for t in second_line_territories)
    interior_armies = sum(t.army_count for t in interior_territories)

    features["interior_army_fraction"] = interior_armies/my_armies if my_armies else 0

    second_to_front_ratios = []

    for t in front_line_territories:
        for adj in second_line_territories:
            if adj.name in t.adjacent_territories:
                second_to_front_ratios.append(adj.army_count/t.army_count)

    features["second_line_ratio_average"] = sum(second_to_front_ratios)/len(second_to_front_ratios) if second_to_front_ratios else 0

    features["second_line_ratio_totals"] = second_line_armies/front_line_armies if front_line_armies else 0


    features["worst_front_line_defense_lose_prob"] = worst_loss_prob_def
    features["best_front_line_attack_win_prob"] = best_win_prob_atk


    # Worst route E -> F -> S: an adjacent enemy stack E conquers front territory F, moves in all but
    # one army, then conquers second-line territory S. Zero if second line does not exist.
    mine = {t.name for t in players_territories} # A set not a dict
    front_names = {t.name for t in players_territories if any(n not in mine for n in t.adjacent_territories)} # A set not a dict
    breakthrough = 0.0
    for f in (tm.get_territory(n) for n in front_names):
        second_line = [tm.get_territory(n) for n in f.adjacent_territories if n in mine and n not in front_names]
        for e in (tm.get_territory(n) for n in f.adjacent_territories if n not in mine):
            for s in second_line:
                breakthrough = max(breakthrough, BattleOdds.breakthrough_probability(
                    e.army_count, f.army_count, s.army_count))
    features["enemy_breakthrough_max_probability"] = breakthrough

    return features

def _base_features(game: GameState, pid: str, players_in_order):

    g = game
    p = game.players[pid]
    tm = game.territory_manager
    cm = game.card_manager

    owner = {name: t.owner for name, t in tm.territories.items()}
    armies = {name: t.army_count for name, t in tm.territories.items()}
    adj = {name: tuple(t.adjacent_territories) for name, t in tm.territories.items()}
    continent_of = {name: t.continent for name, t in tm.territories.items()}
    mine = [t for t, o in owner.items() if o == pid]
    features = {}
    features["players"] = list(map(lambda player: _features_from_player(game, player), players_in_order)) # Players starting with me ending in future peeps.
    continents = {c: tuple(info["territories"]) for c, info in tm.continents.items()}

    territories_by_player = [0]

    players_in_order_no_me = copy.copy(players_in_order)
    players_in_order_no_me.pop(0)

    for player in players_in_order_no_me:
        territories_by_player.append(len(player.territories))

    features["strongest_opponent_by_territories_idx"] = np.argmax(territories_by_player)

    troop_counts_by_player = [0]
    
    for player in players_in_order_no_me:
        troop_counts_by_player.append(sum([tm.get_territory(t).army_count for t in player.territories]))

    features["strongest_opponent_by_troop_count_idx"] = np.argmax(troop_counts_by_player)


    other_players = features["players"][1:]
    other_players = [p for p in other_players if not p["eliminated"]]
    features["average_of_opponent_features"] = (
        {k: sum(d[k] for d in other_players) / len(other_players) for k in other_players[0]}
        if other_players else None
    )

    worst_loss_prob_def = dict.fromkeys(continents, 0.0)  # by the continent of the territory we'd lose
    best_win_prob_atk = dict.fromkeys(continents, 0.0)    # by the continent of the territory we'd take
    for t in mine:
        for n in adj[t]:
            if owner[n] == pid:
                continue
            worst_loss_prob_def[continent_of[t]] = max(worst_loss_prob_def[continent_of[t]], BattleOdds.win_probability(armies[n], armies[t]))
            best_win_prob_atk[continent_of[n]] = max(best_win_prob_atk[continent_of[n]], BattleOdds.win_probability(armies[t], armies[n]))


    continent_key = lambda c: c.lower().replace(" ", "_")  # "North America" -> "north_america"; title case to snake case.

    for c in continents:
        features[f"{continent_key(c)}_worst_front_line_defense_lose_prob"] = worst_loss_prob_def[c]
    for c in continents:
        features[f"{continent_key(c)}_best_front_line_attack_win_prob"] = best_win_prob_atk[c]

    return features

