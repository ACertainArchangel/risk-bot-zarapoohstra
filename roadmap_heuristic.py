from .heuristic import HeuristicAgent


class RoadmapHeuristicAgent(HeuristicAgent):
    """Defend against the largest adjacent stack and use whole-battle expected losses."""

    ev_mode = "battle"

    def __init__(self, player, delay=0.0):
        super().__init__(player, delay=delay, aggression=0.0, noise=0.0,
                         income_weight=0.0, continent_weight=0.0,
                         weak_opponent_weight=0.0, elimination_size=0,
                         attack_carefulness=1.0, effective_internal_one_ratio=None)

    def _attack_threshold(self, to):
        # The first capture earns the turn's card. Target identity has no effect.
        return self._threshold()

    def _score_placements(self, moves):
        scores = []
        for name in moves:
            territory = self._terrs().get(name)
            if territory is None or territory.owner != self.player.player_id:
                score = float("-inf")
            else:
                ratio = self._ratio(name)
                # Every border outranks every interior, even for very large stacks.
                score = 1.0 / (1.0 + ratio) if ratio is not None else -territory.army_count
            scores.append((name, score))
        return scores
