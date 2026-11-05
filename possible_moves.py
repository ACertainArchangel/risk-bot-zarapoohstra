from riskgamelib import GamePhase
import itertools

def get_possible_moves(player, fortify_topk_origin=5, fortify_bottomk_dest=5):
    if (not player.is_my_turn()) or player.game.game_phase == GamePhase.GAME_OVER:
        return None
    elif player.game.game_phase == GamePhase.SETUP:
        pass
    elif player.game.game_phase == GamePhase.ATTACK:
        pass
    elif player.game.game_phase == GamePhase.REINFORCEMENT:
        pass
    elif player.game.game_phase == GamePhase.MOVE_IN:
        # List of possible move in values
        [i for i in range(player.pending_move_in['min'], player.pending_move_in['max']+1)]
    elif player.game.game_phase == GamePhase.FORTIFY:
        topk = "Do this in the morning too tired."
    else:
        raise ValueError("Expected game phases: SETUP, ATTACK, REINFORCEMENT, MOVE_IN, FORTIFY, GAME_OVER")
    