from riskgamelib import GamePhase
import itertools

def get_possible_moves(player, fortify_topk_origin=5, fortify_bottomk_dest=5):
    if (not player.is_my_turn()) or player.game.game_phase == GamePhase.GAME_OVER:
        return None
    elif player.game.game_phase == GamePhase.ATTACK:
        moves = set()
        terrirories = player.territories
        tm = player.game.game.territory_manager
        territory_objects = [tm.get_territory(t) for t in terrirories]
        for t in territory_objects:
            for adj in t.adjacent_territories:
                if adj not in terrirories:
                    moves.add((t.name, adj))
        return moves
    elif player.game.game_phase == GamePhase.REINFORCEMENT or player.game.game_phase == GamePhase.SETUP:
        return set(player.territories) # All of these at 1 so it's incrimental.

    elif player.game.game_phase == GamePhase.MOVE_IN:
        # List of possible move-in values
        {i for i in range(player.pending_move_in['min'], player.pending_move_in['max']+1)}
    elif player.game.game_phase == GamePhase.FORTIFY:
        terrirories = player.territories
        tm = player.game.game.territory_manager
        territory_objects = [tm.get_territory(t) for t in terrirories]
        front_line_territories = set()
        for t in territory_objects:
            for adj in t.adjacent_territories:
                if adj not in terrirories:
                    front_line_territories.add(t)
                    continue

        second_line_territories = set()
        for t in territory_objects:
            for adj in t.adjacent_territories:
                if (adj in [ter.name for ter in front_line_territories]) and (t not in front_line_territories):
                    second_line_territories.add(t)
                    continue

        front_line_territories = {t.name for t in front_line_territories}

        sorted_turfs = sorted(territory_objects, key=lambda x: x.army_count, reverse=True)

        topk_turfs = sorted_turfs[:fortify_topk_origin]
        bottomk_turfs = sorted_turfs[-fortify_bottomk_dest:]

        destinations = set(t.name for t in bottomk_turfs) | front_line_territories
        origins = set(t.name for t in topk_turfs)

        return set(itertools.product(origins, destinations))

    else:
        raise ValueError("Expected game phases: SETUP, ATTACK, REINFORCEMENT, MOVE_IN, FORTIFY, GAME_OVER")
