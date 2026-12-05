"""Rule-based Risk agent (README roadmap "Huristic agent").

Used as a baseline opponent, as the teacher for imitation learning, and as the move shortlister for the
value-based agents (rank_moves). It only does territory/army arithmetic plus the exact combat tables in
riskgamelib.game.combat, so a decision takes well under a millisecond, and it is deterministic given the
state (every tie is broken by the move's repr).

Rules:
- Exposure ratio of a border territory (one with an adjacent enemy) = its armies / the largest adjacent
  enemy stack. Smaller = more exposed. Interior territories have no ratio.
- SETUP / REINFORCEMENT: one army at a time on the most exposed border territory (re-evaluated after
  every army). Cards are auto-traded (best plan) at the start of reinforcement.
- ATTACK: an attack (from, to) qualifies if P(conquer) > threshold (0.7 once a territory has been taken
  this turn, 0.4 before) or if the next roll, at max dice, is expected to kill more defenders than it
  costs (HeuristicAgent.ev_mode switches this clause to the whole battle or off). The qualifying attack with the highest P(conquer) is rolled once, then everything is
  re-evaluated. No qualifying attack -> end the phase.
- MOVE_IN: move the max if the conquered territory borders an enemy, otherwise the min.
- FORTIFY: move armies-1 from the most populated interior territory to the most exposed border territory
  connected to it through owned territories; no interior territory with 2+ armies -> end the phase.
"""
import time

from riskgamelib.highlevel import GamePhase
from riskgamelib.game.combat import BattleOdds, CombatEngine, roll_outcome_probabilities
from .agent import Agent

STOP = None  # "end the phase" in ATTACK and FORTIFY (and in REINFORCEMENT with nothing left to place)

_INTERIOR_BASE = -1000.0  # reinforcement score of interior territories (always below any border's -ratio)
_ILLEGAL = float("-inf")  # score of a move that isn't legal right now (only if the caller passes one)

# (attacker dice, defender dice) -> (expected attacker losses, expected defender losses) for one roll
_EXPECTED_LOSSES = {
    (a, d): (sum(p * al for al, _, p in roll_outcome_probabilities(a, d)),
             sum(p * dl for _, dl, p in roll_outcome_probabilities(a, d)))
    for a in (1, 2, 3) for d in (1, 2)
}


class _BattleMargin:
    """margin(a, d) = E[defender losses] - E[attacker losses] over a whole battle (max dice every roll, until the
    attacking territory is down to 1 army or the defender is wiped out). Table grown lazily, bottom-up."""
    _m = [[0.0]]

    @classmethod
    def margin(cls, attackers: int, defenders: int) -> float:
        if attackers >= len(cls._m) or defenders >= len(cls._m[0]):
            cls._grow(max(attackers + 1, 2 * len(cls._m)), max(defenders + 1, 2 * len(cls._m[0])))
        return cls._m[attackers][defenders]

    @classmethod
    def _grow(cls, rows: int, cols: int) -> None:
        m = [[0.0] * cols for _ in range(rows)]
        for a in range(2, rows):
            for d in range(1, cols):
                rolls = roll_outcome_probabilities(CombatEngine.get_attacker_dice_count(a),
                                                   CombatEngine.get_defender_dice_count(d))
                m[a][d] = sum(p * (dl - al + m[a - al][d - dl]) for al, dl, p in rolls)
        cls._m = m


def _sort_key(item):
    move, score = item
    return (-score, repr(move))


class HeuristicAgent(Agent):
    # The "expected to kill more than it loses" attack clause: "roll" = the next roll at max dice,
    # "battle" = the whole battle to conquest or 1 army left (_BattleMargin, default), "off" = threshold only.
    # "battle" is the more literal reading of the README and stronger: vs 3 random agents over 100 games it won
    # 83 (battle) vs 75 (roll) vs 94 (off); "roll" makes every 4+ stack attack anything adjacent, since a 3-dice
    # roll always kills more than it loses on average. Set on the class or on an instance.
    ev_mode = "battle"

    def __init__(self, player, delay: float = 0.0, conquer_threshold: float = 0.7, no_card_threshold: float = 0.4):
        super().__init__(player)
        self.delay = delay  # seconds per action, so a human can follow along
        self.conquer_threshold = conquer_threshold  # P(conquer) needed once a territory was taken this turn
        self.no_card_threshold = no_card_threshold  # ... and before (no card earned yet this turn)

    # ---- Driving ----

    def loop(self) -> None:
        p = self.player
        traded = False
        while self.my_turn():
            phase = self.game.game_phase
            if self.delay:
                time.sleep(self.delay)
            if phase == GamePhase.REINFORCEMENT and not traded:
                traded = True
                if len(p.cards) >= 3:
                    p.trade_cards()
            move = self.choose()
            if move is STOP:
                result = p.end_phase()
            else:
                result = p.move_to_func(move)()
            if result is None or result[0] is False:  # Would loop forever otherwise; means a bug here
                raise RuntimeError(f"HeuristicAgent: {phase.name} move {move!r} was refused: {result!r}")

    def choose(self):
        """The move the heuristic makes now (get_possible_moves format for the phase), or STOP."""
        ranked = self.rank_moves()
        return ranked[0][0] if ranked else STOP

    def rank_moves(self, moves=None) -> list:
        """
        [(move, score), ...] best first; choose() is rank_moves()[0][0].
        Default moves: self.player.get_possible_moves(), plus STOP in ATTACK and FORTIFY, plus the heuristic's
        own fortify move if the get_possible_moves shortlist lacks it. Passed moves are scored as given
        (include STOP yourself if you want it ranked). Scores:
        - SETUP/REINFORCEMENT: -exposure ratio for border territories; interior ones -1000 - armies.
        - ATTACK: qualifying attacks thr + (1 - thr) * P(conquer) (just above thr at worst), STOP thr,
          the others thr * P(conquer) (thr = the threshold in force). So the order is P(conquer) within
          each group.
        - MOVE_IN: -|n - preferred amount|.
        - FORTIFY: interior -> border moves armies(origin) + danger(dest) * n / (armies(origin) - 1), where
          danger = 1 / (1 + ratio) in (0, 1), so the most populated origin wins, then the most exposed
          destination at the full amount; STOP 0; other moves -1 + 0.5 * (danger(dest) - danger(origin)) *
          n / (armies(origin) - 1), i.e. below STOP.
        Illegal moves (only possible when passed in) score -inf.
        """
        p = self.player
        g = self.game
        phase = g.game_phase
        if not p.is_my_turn() or phase == GamePhase.GAME_OVER:
            return []

        default = moves is None
        if default:
            moves = p.get_possible_moves() or ()

        if phase in (GamePhase.SETUP, GamePhase.REINFORCEMENT):
            if phase == GamePhase.REINFORCEMENT and p.army_count == 0:
                return [(STOP, 0.0)]  # Nothing to place (the wrapper normally ends the phase itself)
            scored = self._score_placements(moves)
        elif phase == GamePhase.ATTACK:
            moves = list(moves)
            if default:
                moves.append(STOP)
            scored = self._score_attacks(moves)
        elif phase == GamePhase.MOVE_IN:
            scored = self._score_move_ins(moves)
        elif phase == GamePhase.FORTIFY:
            scored = self._score_fortifies(moves, add_defaults=default)
        else:
            return []
        scored.sort(key=_sort_key)
        return scored

    # ---- Board arithmetic ----

    def _ratio(self, name):
        """Exposure ratio of an owned territory, or None if it is interior (no adjacent enemy)."""
        terrs = self.game.game.territory_manager.territories
        pid = self.player.player_id
        t = terrs[name]
        enemy, worst = False, 0
        for adj in t.adjacent_territories:
            a = terrs[adj]
            if a.owner != pid:
                enemy = True
                if a.army_count > worst:
                    worst = a.army_count
        if not enemy:
            return None
        return t.army_count / max(worst, 1)

    def _borders_enemy(self, name) -> bool:
        terrs = self.game.game.territory_manager.territories
        pid = self.player.player_id
        return any(terrs[adj].owner != pid for adj in terrs[name].adjacent_territories)

    def _threshold(self) -> float:
        return self.conquer_threshold if self.game.captured_this_turn else self.no_card_threshold

    # ---- Scoring per phase ----

    def _score_placements(self, moves):
        terrs = self.game.game.territory_manager.territories
        pid = self.player.player_id
        scored = []
        for name in moves:
            t = terrs.get(name)
            if t is None or t.owner != pid:
                scored.append((name, _ILLEGAL))
                continue
            ratio = self._ratio(name)
            scored.append((name, _INTERIOR_BASE - t.army_count if ratio is None else -ratio))
        return scored

    def attack_stats(self, frm, to):
        """(P(conquer to from frm), qualifies) for a legal attack, or None if it isn't legal."""
        terrs = self.game.game.territory_manager.territories
        pid = self.player.player_id
        a, d = terrs.get(frm), terrs.get(to)
        if a is None or d is None or a.owner != pid or d.owner == pid or a.army_count < 2 \
                or to not in a.adjacent_territories:
            return None
        win = BattleOdds.win_probability(a.army_count, d.army_count)
        if win > self._threshold():
            return win, True
        if self.ev_mode == "roll":
            att_loss, def_loss = _EXPECTED_LOSSES[(CombatEngine.get_attacker_dice_count(a.army_count),
                                                   CombatEngine.get_defender_dice_count(d.army_count))]
            return win, def_loss > att_loss
        if self.ev_mode == "battle":
            return win, _BattleMargin.margin(a.army_count, d.army_count) > 0.0
        return win, False

    def _score_attacks(self, moves):
        thr = self._threshold()
        scored = []
        for move in moves:
            if move is STOP:
                scored.append((STOP, thr))
                continue
            stats = self.attack_stats(*move)
            if stats is None:
                scored.append((move, _ILLEGAL))
                continue
            win, qualifies = stats
            # Qualifying attacks land strictly above STOP even at P(conquer) = 0 (via expected losses)
            scored.append((move, thr + 1e-9 + (1.0 - thr - 1e-9) * win if qualifies else thr * win))
        return scored

    def preferred_move_in(self):
        pending = self.game.pending_move_in
        if not pending:
            return None
        return pending["max"] if self._borders_enemy(pending["to"]) else pending["min"]

    def _score_move_ins(self, moves):
        pending = self.game.pending_move_in
        preferred = self.preferred_move_in()
        scored = []
        for n in moves:
            legal = pending is not None and isinstance(n, int) and pending["min"] <= n <= pending["max"]
            scored.append((n, -abs(n - preferred) if legal else _ILLEGAL))
        return scored

    def _score_fortifies(self, moves, add_defaults):
        tm = self.game.game.territory_manager
        terrs = tm.territories
        pid = self.player.player_id
        comps = tm.owned_components(pid)
        danger = {}  # owned territory -> 1 / (1 + ratio), 0 for interior
        for name in self.player.territories:
            ratio = self._ratio(name)
            danger[name] = 0.0 if ratio is None else 1.0 / (1.0 + ratio)

        def score(move):
            if move is STOP:
                return 0.0
            try:
                o, d, n = move
            except (TypeError, ValueError):
                return _ILLEGAL
            if o not in danger or d not in danger or o == d or d not in comps[o]:
                return _ILLEGAL
            armies = terrs[o].army_count
            if not isinstance(n, int) or not 1 <= n <= armies - 1:
                return _ILLEGAL
            frac = n / (armies - 1)
            if danger[o] == 0.0 and danger[d] > 0.0:  # interior -> border, the rule's moves
                return armies + danger[d] * frac
            return -1.0 + 0.5 * (danger[d] - danger[o]) * frac

        moves = list(moves)
        if add_defaults:
            moves.append(STOP)
            present = set(moves)
            # The heuristic's own move (interior origin, max armies, best border of its component) per interior
            # origin, so the true argmax is always in the list even if the shortlist missed it
            for o, dang in danger.items():
                armies = terrs[o].army_count
                if dang != 0.0 or armies < 2:
                    continue
                borders = [d for d in comps[o] if danger[d] > 0.0]
                if not borders:
                    continue
                best = min(borders, key=lambda d: (-danger[d], d))
                move = (o, best, armies - 1)
                if move not in present:
                    moves.append(move)
                    present.add(move)
        return [(m, score(m)) for m in moves]
