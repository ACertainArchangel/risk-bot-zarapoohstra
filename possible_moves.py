from riskgamelib import GamePhase
import itertools

def get_possible_moves(player, fortify_topk_origin=5, fortify_bottomk_dest=5):
    if (not player.is_my_turn()) or player.game.game_phase == GamePhase.GAME_OVER:
        return None
    elif player.game.game_phase == GamePhase.ATTACK:
        # TODO: All borders are proposed at maximum dice down to 1.
        pass
    elif player.game.game_phase == GamePhase.REINFORCEMENT or player.game.game_phase == GamePhase.SETUP:
        # TODO: all territories at 1 only so it's incrimental.
        pass
    elif player.game.game_phase == GamePhase.MOVE_IN:
        # List of possible move-in values
        [i for i in range(player.pending_move_in['min'], player.pending_move_in['max']+1)]
    elif player.game.game_phase == GamePhase.FORTIFY:
        # TODO: From topk to (bottomk union all borders) are the ones proposed. None on fortify_topk_origin proposes all armies>2 territories as origins and None on fortify_bottomk_dest proposes all terrirories as destinations. Same for values that are greater than the possible number of elegable territories.
        pass
    else:
        raise ValueError("Expected game phases: SETUP, ATTACK, REINFORCEMENT, MOVE_IN, FORTIFY, GAME_OVER")
