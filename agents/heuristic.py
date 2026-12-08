"""Rule-based Risk agent (README roadmap "Huristic agent").

Used as a baseline opponent, as the teacher for imitation learning, and as the move shortlister for the
value-based agents (rank_moves). It only does territory/army arithmetic plus the exact combat tables in
riskgamelib.game.combat, so a decision takes about a millisecond. With noise=0 and stochastic_placement off it is
deterministic given the state (every tie is broken by the move's repr); otherwise it is reproducible from `seed`.

Rules (constructor settings in brackets; each new rule can be switched off for ablations, see the end):
- Threat of an enemy territory = its armies + [income_weight=1] * its owner's income next turn (territories / 3,
  min 3, plus continent bonuses; card trades ignored).
- Exposure ratio of a border territory (one with an adjacent enemy) = its armies / the largest adjacent threat,
  times exp([noise=0.1] * N(0, 1)) (drawn once per territory per decision). Smaller = more exposed. Interior
  territories have no ratio.
- Continent closeness for the agent: a continent with d territories still missing has value
  bonus / max_bonus / (1 + d) (d counted after the capture for attack targets, so finishing it = full value).
- SETUP / REINFORCEMENT: each army is offensive or defensive. Deterministic placement (default): the first
  round([aggression=0.5] * N) of the phase's N armies are offensive, the rest defensive. [stochastic_placement]:
  each army is offensive with probability aggression. Re-evaluated after every army. Cards are auto-traded at the
  start of reinforcement; armies gained by trading mid-phase are added to N.
  - Defensive: the lowest effective ratio, ratio / (1 + [continent_weight=1] * value of the territory's own
    continent), so borders of nearly-complete or held continents look more exposed. Interior territories with 1
    army count as ratio [effective_internal_one_ratio=0.51] (same continent scaling; None turns that off).
  - Offensive: the highest ratio * (1 + bonus), bonus = best over adjacent enemy territories of
    continent_weight * value of finishing that territory's continent + [weak_opponent_weight=1] / its owner's
    territory count.
  - Elimination (offensive armies only): an opponent with <= [elimination_size=3] territories, all bordered by
    the agent, is a target if greedily stacking this phase's remaining offensive armies on the attackers of its
    weakest territories gets the sweep probability (product of the best P(conquer) per territory, as if each
    territory were attacked by its own stack) above [elimination_trigger=0.4]. Offensive armies then go on the
    attacker of the weakest territory until the sweep reaches [elimination_cap=0.9]; past the cap that
    opponent's weak-opponent bonus is dropped, so the agent doesn't keep stacking against it.
- ATTACK, always with max dice: an attack (from, to) qualifies if P(conquer) > threshold and it is safe.
  - Threshold: [conquer_threshold=0.7] once a territory has been taken this turn, [no_card_threshold=0.4]
    before, and also 0.4 if taking `to` would break an opponent's complete continent or its owner has <=
    elimination_size territories. Plus noise * 0.5 * N(0, 1) per decision.
  - Safe: let R = the fewest armies left in `from` that keep P(the largest remaining adjacent threat conquers
    it) below carefulness, and s = the expected armies in `from` when the whole battle (max dice to the end)
    conquers `to`. Safe if s minus the forced move-in (min(3, s - 1)) is still >= R. Carefulness =
    [attack_carefulness=0.5], relaxed towards 1 (no reserve) as c + (1 - c) / d with d = the agent's missing
    territories of `to`'s continent before the capture; fully off (no reserve) before the first capture of the
    turn and when the capture breaks or completes a continent.
  [doomed_attacks] (off): skip the safety check when `from` is already unsafe without attacking.
  The qualifying attack with the highest P(conquer) is rolled once, then everything is re-evaluated (so a
  battle stops as soon as it is no longer safe). No qualifying attack -> end the phase. (ev_mode adds an
  expected-losses clause; off by default.)
- MOVE_IN: if the conquered territory borders an enemy, move as much as possible while leaving R (same
  carefulness, with d counted after the capture) in the origin, or everything if the origin can't keep R anyway;
  otherwise the min.
- Anti-human options, all off by default because each made the agent weaker against the previous version in
  4-player bot games (they target habits of a planning human, which bot-vs-bot tests can't measure):
  - Islands [isolate_size=2 to enable]: an enemy group of <= isolate_size connected territories is attacked at
    no_card_threshold with no carefulness, and adds [enemy_isolate_weight=1] to the offensive bonus; the agent's
    own islands look (1 + [own_isolate_weight=2]) times as exposed in defensive placement and fortify.
  - Continent denial [deny_weight, e.g. 2]: the agent's last (<= 2) territories on a continent one opponent
    holds all the rest of look (1 + deny_weight * bonus / max_bonus) times as exposed.
  - Fixation [fixation_chance, e.g. 0.2]: each reinforcement phase without a fixation, with this probability
    fixate on a random adjacent enemy territory for [fixation_turns=2] turns: offensive armies (after any
    elimination plan) go on the strongest own territory next to it, and it is attacked at
    [fixation_threshold=0.4] with no carefulness.
  - doomed_attacks, above.
- FORTIFY: move armies-1 from the most populated interior territory to the most exposed border territory (the
  defensive, continent-scaled ratio) connected to it through owned territories; no interior territory with 2+
  armies -> end the phase.

Turning the new rules off: continent_weight=0, weak_opponent_weight=0, elimination_size=0 (also drops the
0.4 threshold against small opponents), attack_carefulness=1, income_weight=0, noise=0.

[chat] (off): post one zarapoohstra trigram sentence to the table at the start of each of its turns, and answer
every private message with one, sent privately to the sender. Doesn't affect play.
"""
import math
import random
import time
from collections import defaultdict

from riskgamelib.highlevel import GamePhase
from riskgamelib.game.combat import BattleOdds, CombatEngine, roll_outcome_probabilities
from .agent import Agent

STOP = None  # "end the phase" in ATTACK and FORTIFY (and in REINFORCEMENT with nothing left to place)

_INTERIOR_BASE = -1000.0  # reinforcement score of interior territories (always below any border's score)
_ELIMINATION_SCORE = 1e6  # reinforcement score of the elimination plan's next territory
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


def _clip(x, lo=0.01, hi=0.99):
    return lo if x < lo else hi if x > hi else x


class HeuristicAgent(Agent):
    # The "expected to kill more than it loses" attack clause: "roll" = the next roll at max dice,
    # "battle" = the whole battle to conquest or 1 army left (_BattleMargin), "off" = threshold only (default).
    # Before the newer rules, vs 3 random agents over 100 games it won 83 (battle) vs 75 (roll) vs 94 (off).
    ev_mode = "off"

    def __init__(self, player, delay: float = 0.0, conquer_threshold: float = 0.7, no_card_threshold: float = 0.4,
                 aggression: float = 0.5, effective_internal_one_ratio=0.51, stochastic_placement: bool = False,
                 continent_weight: float = 1.0, weak_opponent_weight: float = 1.0, elimination_size: int = 3,
                 elimination_trigger: float = 0.4, elimination_cap: float = 0.9, attack_carefulness: float = 0.5,
                 income_weight: float = 1.0, noise: float = 0.1, doomed_attacks: bool = False, isolate_size: int = 0,
                 enemy_isolate_weight: float = 1.0, own_isolate_weight: float = 2.0, deny_weight: float = 0.0,
                 fixation_chance: float = 0.0, fixation_turns: int = 2, fixation_threshold: float = 0.4, chat: bool = False,
                 seed=None):
        super().__init__(player)
        if not 0.0 <= aggression <= 1.0:
            raise ValueError(f"aggression must be in [0, 1], got {aggression}")
        self.delay = delay  # seconds per action, so a human can follow along
        self.conquer_threshold = conquer_threshold  # P(conquer) needed once a territory was taken this turn
        self.no_card_threshold = no_card_threshold  # ... before, or to break a continent / hit a small opponent
        self.aggression = aggression  # share of each placement phase that is offensive
        self.effective_internal_one_ratio = effective_internal_one_ratio  # defensive ratio of 1-army interiors (None = off)
        self.stochastic_placement = stochastic_placement  # Bernoulli(aggression) per army instead of a clean split
        self.continent_weight = continent_weight
        self.weak_opponent_weight = weak_opponent_weight
        self.elimination_size = elimination_size
        self.elimination_trigger = elimination_trigger
        self.elimination_cap = elimination_cap
        self.attack_carefulness = attack_carefulness
        self.income_weight = income_weight
        self.noise = noise
        self.doomed_attacks = doomed_attacks  # attack from a territory that can't be held anyway, despite carefulness
        self.isolate_size = isolate_size  # a connected group of <= this many territories is an island (0 = off)
        self.enemy_isolate_weight = enemy_isolate_weight
        self.own_isolate_weight = own_isolate_weight
        self.deny_weight = deny_weight
        self.fixation_chance = fixation_chance
        self.fixation_turns = fixation_turns
        self.fixation_threshold = fixation_threshold
        self._fix_target = None  # Territory the agent is fixated on (see _fixation)
        self._fix_until = -1
        self._fix_rolled = None
        self.rng = random.Random(seed)  # own RNG, so the agent's draws don't shift the engine's dice
        self._draw_key = None
        self._draw = False
        # Placement-phase bookkeeping (see _placement_progress)
        self._place_key = None
        self._place_total = 0
        self._place_last = 0
        # Per-decision cache (incomes, ratios, noise draws, continent counts), keyed on the board (see _refresh)
        self._ctx_key = None
        self._ctx = None
        self._disrupts = {}  # attack target -> whether taking it breaks a complete continent (read at MOVE_IN)
        self.chat = chat
        self._chatted_turn = None
        if chat:
            from zarapoohstra.zarapoohsrtra import generate_message  # Only chatting agents need the corpus
            self._babble = generate_message
            self._babble(override=False)  # Builds the trigram table now, not inside the first DM reply on the sender's thread

    # ---- Driving ----

    def loop(self) -> None:
        p = self.player
        traded = False
        while self.my_turn():
            phase = self.game.game_phase
            if self.chat and phase != GamePhase.SETUP and self._chatted_turn != self.game.turn_number:
                self._chatted_turn = self.game.turn_number
                self.post_chat(self._babble())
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

    def on_chat(self, message) -> None:
        if self.chat and message.get("to") == self.player.player_id:
            self.send_private(message["player_id"], self._babble())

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
        - SETUP/REINFORCEMENT: offensive army: the elimination plan's territory 1e6, other border territories
          ratio * (1 + bonus), interior ones -1000 - armies. Defensive army: border territories -effective ratio,
          1-army interior ones -effective_internal_one_ratio (continent-scaled), other interior ones -1000 - armies.
        - ATTACK: qualifying attacks thr + (1 - thr) * P(conquer) (just above thr at worst), STOP thr,
          the others thr * P(conquer) (thr = the general threshold in force). So the order is P(conquer) within
          each group.
        - MOVE_IN: -|n - preferred amount|.
        - FORTIFY: interior -> border moves armies(origin) + danger(dest) * n / (armies(origin) - 1), where
          danger = 1 / (1 + effective ratio) in (0, 1), so the most populated origin wins, then the most exposed
          destination at the full amount; STOP 0; other moves -1 + 0.5 * (danger(dest) - danger(origin)) *
          n / (armies(origin) - 1), i.e. below STOP.
        Illegal moves (only possible when passed in) score -inf.
        """
        p = self.player
        g = self.game
        phase = g.game_phase
        if not p.is_my_turn() or phase == GamePhase.GAME_OVER:
            return []
        self._refresh()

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

    # ---- Per-decision cache ----

    def _refresh(self):
        """Start a new per-decision cache if the board changed. Called by every public entry point."""
        g = self.game
        gs = g.game
        key = (g.turn_number, g.game_phase, gs.current_player_index,
               tuple((t.owner, t.army_count) for t in gs.territory_manager.territories.values()))
        if key != self._ctx_key:
            self._ctx_key = key
            self._ctx = {"income": {}, "ratio": {}, "missing": None, "capped": set(), "elim": None, "comps": {},
                         "thr_noise": self.noise * 0.5 * self.rng.gauss(0.0, 1.0) if self.noise else 0.0}
        return self._ctx

    # ---- Board arithmetic ----

    def _terrs(self):
        return self.game.game.territory_manager.territories

    def _income(self, pid) -> int:
        cache = self._ctx["income"]
        if pid not in cache:
            gs = self.game.game
            cache[pid] = gs.calculate_income(gs.players[pid])[0]
        return cache[pid]

    def _territory_count(self, pid) -> int:
        return len(self.game.game.players[pid].territories)

    def _threat(self, name, exclude=None):
        """Largest adjacent enemy threat (armies + income_weight * owner's income), or None if no enemy
        neighbour (ignoring `exclude`)."""
        terrs = self._terrs()
        pid = self.player.player_id
        best = None
        for adj in terrs[name].adjacent_territories:
            if adj == exclude:
                continue
            a = terrs[adj]
            if a.owner != pid:
                v = a.army_count + (self.income_weight * self._income(a.owner) if self.income_weight else 0.0)
                if best is None or v > best:
                    best = v
        return best

    def _ratio(self, name):
        """Exposure ratio of an owned territory (with noise), or None if it is interior (no adjacent enemy)."""
        cache = self._ctx["ratio"]
        if name not in cache:
            threat = self._threat(name)
            if threat is None:
                cache[name] = None
            else:
                r = self._terrs()[name].army_count / max(threat, 1.0)
                if self.noise:
                    r *= math.exp(self.noise * self.rng.gauss(0.0, 1.0))
                cache[name] = r
        return cache[name]

    def _borders_enemy(self, name) -> bool:
        terrs = self._terrs()
        pid = self.player.player_id
        return any(terrs[adj].owner != pid for adj in terrs[name].adjacent_territories)

    def _missing(self) -> dict:
        """Continent -> number of its territories the agent doesn't own."""
        if self._ctx["missing"] is None:
            tm = self.game.game.territory_manager
            pid = self.player.player_id
            self._ctx["missing"] = {c: sum(tm.territories[t].owner != pid for t in info["territories"])
                                    for c, info in tm.continents.items()}
        return self._ctx["missing"]

    def _continent_value(self, continent, missing_after) -> float:
        """bonus / max_bonus / (1 + territories still missing)."""
        conts = self.game.game.territory_manager.continents
        max_bonus = max(info.get("bonus", 0) for info in conts.values()) or 1
        return conts[continent].get("bonus", 0) / max_bonus / (1 + missing_after)

    def _group_size(self, name) -> int:
        """Size of the connected same-owner group `name` belongs to."""
        owner = self._terrs()[name].owner
        comps = self._ctx["comps"]
        if owner not in comps:
            comps[owner] = self.game.game.territory_manager.owned_components(owner)
        return len(comps[owner][name])

    def _is_isolate(self, name) -> bool:
        return self.isolate_size > 0 and self._group_size(name) <= self.isolate_size

    def _denies_continent(self, name) -> bool:
        """Whether owned `name` is one of the agent's last (<= 2) territories on a continent one opponent holds
        all the rest of."""
        tm = self.game.game.territory_manager
        pid = self.player.player_id
        members = tm.get_continent_territories(tm.territories[name].continent)
        others = {tm.territories[t].owner for t in members if tm.territories[t].owner != pid}
        return len(others) == 1 and len(members) - self._missing()[tm.territories[name].continent] <= 2

    def _defense_factor(self, name) -> float:
        """How much more exposed an owned territory should look in defensive placement and fortify (>= 1)."""
        c = self._terrs()[name].continent
        f = 1.0
        if self.continent_weight:
            f += self.continent_weight * self._continent_value(c, self._missing()[c])
        if self.own_isolate_weight and self._is_isolate(name):
            f *= 1.0 + self.own_isolate_weight
        if self.deny_weight and self._denies_continent(name):
            f *= 1.0 + self.deny_weight * self._continent_value(c, 0)
        return f

    def _fixation(self):
        """The enemy territory the agent is fixated on, or None. At the start of each of its reinforcement phases
        with no fixation, it fixates with probability fixation_chance on a random adjacent enemy territory, for
        fixation_turns turns or until it owns it."""
        g = self.game
        terrs = self._terrs()
        pid = self.player.player_id
        tn = g.turn_number
        if self._fix_target is not None and (terrs[self._fix_target].owner == pid or tn > self._fix_until):
            self._fix_target = None
        if self.fixation_chance > 0 and g.game_phase == GamePhase.REINFORCEMENT and self._fix_rolled != tn:
            self._fix_rolled = tn
            if self._fix_target is None and self.rng.random() < self.fixation_chance:
                cands = sorted({adj for name in self.player.territories for adj in terrs[name].adjacent_territories
                                if terrs[adj].owner != pid})
                if cands:
                    self._fix_target = self.rng.choice(cands)
                    self._fix_until = tn + self.fixation_turns - 1
        return self._fix_target

    def _fixation_attacker(self):
        """The agent's strongest territory next to the fixation target, or None."""
        target = self._fixation()
        if target is None:
            return None
        terrs = self._terrs()
        pid = self.player.player_id
        mine = [a for a in terrs[target].adjacent_territories if terrs[a].owner == pid]
        return max(sorted(mine), key=lambda a: terrs[a].army_count) if mine else None

    def _offense_bonus(self, name) -> float:
        """Best over adjacent enemy territories of continent value of taking it + weak-opponent bonus."""
        terrs = self._terrs()
        pid = self.player.player_id
        missing = self._missing()
        capped = self._ctx["capped"]
        best = 0.0
        for adj in terrs[name].adjacent_territories:
            e = terrs[adj]
            if e.owner == pid:
                continue
            b = 0.0
            if self.continent_weight:
                b += self.continent_weight * self._continent_value(e.continent, missing[e.continent] - 1)
            if self.weak_opponent_weight and e.owner not in capped:
                b += self.weak_opponent_weight / max(self._territory_count(e.owner), 1)
            if self.enemy_isolate_weight and self._is_isolate(adj):
                b += self.enemy_isolate_weight
            if b > best:
                best = b
        return best

    def _breaks_continent(self, name) -> bool:
        """Whether territory `name` is part of a continent its owner holds completely."""
        tm = self.game.game.territory_manager
        t = tm.territories[name]
        return tm.player_controls_continent(t.owner, t.continent)

    def _threshold(self) -> float:
        base = self.conquer_threshold if self.game.captured_this_turn else self.no_card_threshold
        return _clip(base + self._ctx["thr_noise"])

    def _attack_threshold(self, to) -> float:
        thr = self._threshold()
        owner = self._terrs()[to].owner
        if self._breaks_continent(to) or self._territory_count(owner) <= self.elimination_size or self._is_isolate(to):
            thr = min(thr, _clip(self.no_card_threshold + self._ctx["thr_noise"]))
        if to == self._fixation():
            thr = min(thr, _clip(self.fixation_threshold + self._ctx["thr_noise"]))
        return thr

    def _reserve(self, origin, exclude, carefulness) -> int:
        """Fewest armies to leave in `origin` so the largest adjacent threat (not counting `exclude`) conquers it
        with probability below `carefulness`."""
        if carefulness >= 1.0:
            return 1
        threat = self._threat(origin, exclude=exclude)
        if threat is None:
            return 1
        attackers = int(round(threat))
        carefulness = max(carefulness, 1e-3)
        r = 1
        while BattleOdds.win_probability(attackers, r) >= carefulness:
            r += 1
        return r

    def _carefulness(self, missing_before, disrupts) -> float:
        """Carefulness for a capture (missing_before = the agent's missing territories on that continent before
        it); 1.0 = no reserve."""
        if disrupts or missing_before <= 1:  # Breaks or completes a continent
            return 1.0
        c = self.attack_carefulness
        return c + (1.0 - c) / missing_before

    # ---- Placement ----

    def _placement_progress(self):
        """(armies placed so far, total armies) in the current SETUP or REINFORCEMENT phase.

        The total is army_count the first time this phase is seen, plus any later increase (card trades), so it
        stays right as long as rank_moves is called before the phase's first placement (true for loop() and
        ValueAgent, which both trade first and then rank every placement)."""
        g = self.game
        n = self.player.army_count
        phase = g.game_phase
        key = (phase, g.turn_number if phase == GamePhase.REINFORCEMENT else None)
        if key != self._place_key:
            self._place_key, self._place_total = key, n
        elif n > self._place_last:
            self._place_total += n - self._place_last
        self._place_last = n
        return self._place_total - n, self._place_total

    def _offensive_placement(self):
        """(whether the next army is offensive, offensive armies left this phase including it)."""
        placed, total = self._placement_progress()
        if not self.stochastic_placement:
            quota = int(self.aggression * total + 0.5)  # Offensive share first
            return placed < quota, quota - placed
        key = (self._place_key, placed)  # One draw per army, however many times rank_moves is called for it
        if key != self._draw_key:
            self._draw_key = key
            self._draw = self.rng.random() < self.aggression
        left = total - placed
        return self._draw, max(1, int(self.aggression * left + 0.5))

    def _elimination_target(self, budget):
        """The territory to put the next offensive army on to eliminate an opponent, or None. Also records the
        opponents already past elimination_cap (their weak-opponent bonus is dropped)."""
        if self._ctx["elim"] is not None:
            return self._ctx["elim"][0]
        terrs = self._terrs()
        pid = self.player.player_id
        best = None  # (achievable sweep probability, territory to place on)
        for opp_pid, opp in self.game.game.players.items():
            n = len(opp.territories)
            if opp_pid == pid or n == 0 or n > self.elimination_size:
                continue
            attackers = {}
            for e in opp.territories:
                mine = sorted(a for a in terrs[e].adjacent_territories if terrs[a].owner == pid)
                if not mine:
                    break
                attackers[e] = mine
            else:
                extra = defaultdict(int)

                def best_attack(e):
                    return max(((BattleOdds.win_probability(terrs[a].army_count + extra[a], terrs[e].army_count), a)
                                for a in attackers[e]), key=lambda x: (x[0], x[1]))

                def sweep():
                    return math.prod(best_attack(e)[0] for e in attackers)

                if sweep() >= self.elimination_cap:
                    self._ctx["capped"].add(opp_pid)
                    continue
                first = None
                for _ in range(budget):
                    weakest = min(sorted(attackers), key=lambda e: best_attack(e)[0])
                    a = best_attack(weakest)[1]
                    if first is None:
                        first = a
                    extra[a] += 1
                    if sweep() >= self.elimination_cap:
                        break
                achievable = sweep()
                if first is not None and achievable > self.elimination_trigger \
                        and (best is None or achievable > best[0]):
                    best = (achievable, first)
        self._ctx["elim"] = (best[1] if best else None,)
        return self._ctx["elim"][0]

    def _score_placements(self, moves):
        terrs = self._terrs()
        pid = self.player.player_id
        offensive, budget = self._offensive_placement()
        target = self._elimination_target(budget) if offensive and self.elimination_size > 0 else None
        if offensive and target is None:
            target = self._fixation_attacker()
        scored = []
        for name in moves:
            t = terrs.get(name)
            if t is None or t.owner != pid:
                scored.append((name, _ILLEGAL))
                continue
            if name == target:
                scored.append((name, _ELIMINATION_SCORE))
                continue
            ratio = self._ratio(name)
            if ratio is not None:
                if offensive:
                    scored.append((name, ratio * (1.0 + self._offense_bonus(name))))
                else:
                    scored.append((name, -ratio / self._defense_factor(name)))
            elif not offensive and t.army_count == 1 and self.effective_internal_one_ratio is not None:
                scored.append((name, -self.effective_internal_one_ratio / self._defense_factor(name)))
            else:
                scored.append((name, _INTERIOR_BASE - t.army_count))
        return scored

    # ---- Attack ----

    def attack_stats(self, frm, to):
        """(P(conquer to from frm), qualifies) for a legal attack, or None if it isn't legal."""
        self._refresh()
        terrs = self._terrs()
        pid = self.player.player_id
        a, d = terrs.get(frm), terrs.get(to)
        if a is None or d is None or a.owner != pid or d.owner == pid or a.army_count < 2 \
                or to not in a.adjacent_territories:
            return None
        win = BattleOdds.win_probability(a.army_count, d.army_count)
        disrupts = self._breaks_continent(to)
        self._disrupts[to] = disrupts
        if not self.game.captured_this_turn or self._is_isolate(to) or to == self._fixation():
            care = 1.0  # Carefulness is off until the turn's card is earned, and against islands / the fixation
        else:
            care = self._carefulness(self._missing()[d.continent], disrupts)
        safe = True
        if care < 1.0:
            reserve = self._reserve(frm, to, care)
            # Only refuse if attacking would make a territory that is safe now unsafe; if `frm` can't be held
            # even without attacking, holding back gains nothing
            if 1 < reserve and (reserve <= a.army_count or not self.doomed_attacks):
                dist = BattleOdds.win_survivors(a.army_count, d.army_count)
                p_win = sum(dist)
                if p_win <= 0.0:
                    safe = False
                else:
                    s = int(round(sum(k * p for k, p in enumerate(dist)) / p_win))
                    safe = s - min(3, s - 1) >= reserve
        if win > self._attack_threshold(to):
            return win, safe
        if self.ev_mode == "roll":
            att_loss, def_loss = _EXPECTED_LOSSES[(CombatEngine.get_attacker_dice_count(a.army_count),
                                                   CombatEngine.get_defender_dice_count(d.army_count))]
            return win, safe and def_loss > att_loss
        if self.ev_mode == "battle":
            return win, safe and _BattleMargin.margin(a.army_count, d.army_count) > 0.0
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

    # ---- Move-in ----

    def preferred_move_in(self):
        pending = self.game.pending_move_in
        if not pending:
            return None
        self._refresh()
        to = pending["to"]
        if not self._borders_enemy(to):
            return pending["min"]
        continent = self._terrs()[to].continent
        missing_after = self._missing()[continent]
        care = self._carefulness(missing_after + 1, self._disrupts.get(to, False))
        reserve = self._reserve(pending["from"], None, care)
        # The origin holds max - min + 1 armies now; moving n in total leaves max + 1 - n there. A reserve it
        # can't keep anyway isn't kept
        if reserve > pending["max"] - pending["min"] + 1:
            return pending["max"]
        return max(pending["min"], min(pending["max"], pending["max"] + 1 - reserve))

    def _score_move_ins(self, moves):
        pending = self.game.pending_move_in
        preferred = self.preferred_move_in()
        scored = []
        for n in moves:
            legal = pending is not None and isinstance(n, int) and pending["min"] <= n <= pending["max"]
            scored.append((n, -abs(n - preferred) if legal else _ILLEGAL))
        return scored

    # ---- Fortify ----

    def _score_fortifies(self, moves, add_defaults):
        tm = self.game.game.territory_manager
        terrs = tm.territories
        comps = tm.owned_components(self.player.player_id)
        danger = {}  # owned territory -> 1 / (1 + effective ratio), 0 for interior
        for name in self.player.territories:
            ratio = self._ratio(name)
            danger[name] = 0.0 if ratio is None else 1.0 / (1.0 + ratio / self._defense_factor(name))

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
