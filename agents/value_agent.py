"""
Value-based agents (the "TradML" agents): score each candidate move by the value of the position it leads to.

Decision procedure (writing/EECE5644 Project Proposal, section 3.3):
    V̄(s, a) = Σ_o P(o | s, a) · V(φ(s'_{a,o}))        expectation="outcomes" (default)
    V̄(s, a) = V(Σ_o P(o | s, a) · φ(s'_{a,o}))        expectation="position" (ablation: value of the expected position)
    π(a | s) ∝ exp(logit(V̄(s, a)) / T)                 T = 0 means greedy (argmax)
where o ranges over the roll outcomes of a one-roll attack (one outcome for deterministic moves) and the stop
action is scored by the position after ending the phase. Optional extra attack candidates (all off by default), each
scored exactly over its end states, so a payoff several rolls away is visible:
    battles=True        each shortlisted attack also as a whole battle (Battle): rolled until the territory falls or the
                        attacker is down to 1 army; end states: conquered with k armies, or failed with d defenders left
    stages=True         the same battles with floors (Battle.stop_below at 1/4, 1/2, 3/4 of the attacking stack): committed
                        until the territory falls or bad luck takes the stack below the floor
    packages=True       rampage legs from the feature searches (riskgamelib.features.best_conquest) as move packages
                        (Package): march from a source through a path, moving everything in after each conquest; the
                        last move-in is left to the next decision. Legs: the best rampage, each unowned continent's
                        likeliest sweep, each opponent's likeliest elimination
    follow_through=True a single roll that costs the attacker nothing is rolled again at the same target (no stuttering)
    plans=True          multi-stack plans as one candidate (Plan): each opponent's likeliest elimination, each unowned
                        continent's likeliest capture and the best rampage, legs chained, so the payoff of the last leg
                        (an elimination's cards and forced trade, a continent bonus) is in the scored end states
    combos=True         placement candidates that put every army left on one territory and are scored over the end states
                        of the attack it unlocks (Combo); that attack is offered again at the next attack decision
Placement goes in at most `placement_chunks` (default 3)
decisions per turn: each puts ceil(armies left / chunks left) armies on one territory (None = one army at a time, which
was ~30% of all featurized positions).

Full features (riskgamelib/features.py) cost 0.1-6 s per position, so only the heuristic's top-k candidates (plus
"stop" where it exists) are scored. Card trades use the fixed heuristic (auto trade), as in the proposal.
Initial placement (SETUP) is left to the heuristic too: it's 30+ near-identical decisions per seat per game.

Every scored decision can be logged by a DecisionRecorder for training: imitation (the heuristic's choice is always
among the candidates), TD(λ) (the realized afterstate of each decision) and fitted value iteration (every
candidate's afterstates at the next decision).
"""

from __future__ import annotations

import copy
import math
import os
import time
from functools import lru_cache
from typing import Optional

import numpy as np

from riskgamelib.highlevel import GamePhase
from riskgamelib.game.combat import CombatEngine, roll_outcome_probabilities
from riskgamelib.featurize import feature_vector, feature_names
from riskgamelib.features import feature_set

from .agent import Agent
from .heuristic import HeuristicAgent, STOP


class Battle(tuple):
    """An attack candidate rolled until the target falls or the attacking territory drops below stop_below armies
    (2 = all out)."""
    __slots__ = ()

    def __new__(cls, frm: str, to: str, stop_below: int = 2):
        return super().__new__(cls, (frm, to, stop_below))

    def __repr__(self):
        return f"Battle{tuple(self)}"


@lru_cache(maxsize=65536)
def expected_conquests(attackers: int, defenders: tuple) -> float:
    """Expected conquests of a march from a stack of `attackers` through territories holding `defenders` (in order),
    all-out battles, moving all but 1 army on after each conquest."""
    if not defenders or attackers < 2:
        return 0.0
    total = 0.0
    for q, a, d in battle_outcomes(attackers, defenders[0]):
        if d == 0:
            total += q * (1.0 + expected_conquests(a - 1, defenders[1:]))
    return total


class Package(tuple):
    """A rampage leg as one candidate: from `source`, conquer each territory of `path` in order (all-out battles), moving
    everything but 1 army in after each conquest except the last (that move-in is the next decision). Stops at the
    first failed battle, and aborts on bad luck (see ValueAgent.package_abort)."""
    __slots__ = ()

    def __new__(cls, source: str, path: tuple):
        return super().__new__(cls, (source, tuple(path)))

    def __repr__(self):
        return f"Package({self[0]} -> {' -> '.join(self[1])})"


class Plan(tuple):
    """Several rampage legs, each (source, path), marched one after another as one candidate: best_conquest's
    multi-stack plans (an opponent's elimination, a continent, the best rampage). Each leg is played like a Package; a
    finished leg moves everything on into its last territory before the next leg starts. The plan ends at the first leg
    that fails or aborts."""
    __slots__ = ()

    def __new__(cls, legs):
        return super().__new__(cls, tuple((source, tuple(path)) for source, path in legs))

    def __repr__(self):
        return "Plan(" + " | ".join(f"{s} -> {' -> '.join(p)}" for s, p in self) + ")"


class Combo(tuple):
    """REINFORCEMENT: every army left placed on `territory`, scored over the end states of the attack that placement
    unlocks (a Package or Plan from the board after the placement). Playing it places the armies; the attack is then
    offered again at the next ATTACK decision."""
    __slots__ = ()

    def __new__(cls, territory: str, attack):
        return super().__new__(cls, (territory, attack))

    def __repr__(self):
        return f"Combo(all on {self[0]}, then {self[1]!r})"


def _leg_ends(attackers: int, defenders: tuple) -> list:
    """[(probability, step, attackers_left, defenders_left)] over the end states of one leg (Package semantics): failed
    at path[step] with d defenders left, conquered everything (step = len(path), a armies before the last move-in), or
    conquered path[step - 1] with nothing left to push on."""
    ends, frontier = {}, {attackers: 1.0}
    last = len(defenders) - 1
    for step, d0 in enumerate(defenders):
        nxt = {}
        for a, pa in frontier.items():
            for q, a2, d2 in battle_outcomes(a, d0):
                if d2:
                    key = (step, a2, d2)
                elif step == last:
                    key = (step + 1, a2, 0)
                elif a2 - 1 >= 2:
                    nxt[a2 - 1] = nxt.get(a2 - 1, 0.0) + pa * q # All but 1 move on
                    continue
                else:
                    key = (step + 1, a2, 0)
                ends[key] = ends.get(key, 0.0) + pa * q
        frontier = {a: q for a, q in nxt.items() if q >= 1e-4}
    return [(q, *k) for k, q in sorted(ends.items())]


_roll_probs = lru_cache(maxsize=None)(roll_outcome_probabilities) # Enumerates up to 6^5 rolls: cache it


@lru_cache(maxsize=8192)
def battle_outcomes(attackers: int, defenders: int, min_prob: float = 1e-3, stop_below: int = 2) -> tuple:
    """((probability, attackers_left, defenders_left), ...) at the end of a battle from `attackers` armies (the
    attacking territory, including the one that stays) against `defenders`, always rolling the most dice, until the
    defender is wiped out or the attacker drops below stop_below (>= 2). defenders_left == 0: conquered,
    attackers_left counted before the move-in. End states below min_prob are dropped and the rest renormalized."""
    stop_below = max(2, stop_below)
    frontier, ends = {(attackers, defenders): 1.0}, {}
    while frontier: # Every roll removes 1-2 armies, so this ends after at most attackers + defenders rounds
        nxt = {}
        for (a, d), p in frontier.items():
            if d == 0 or a < stop_below:
                ends[(a, d)] = ends.get((a, d), 0.0) + p
                continue
            for al, dl, q in _roll_probs(min(3, a - 1), min(2, d)):
                k = (a - al, d - dl)
                nxt[k] = nxt.get(k, 0.0) + p * q
        frontier = nxt
    kept = {k: p for k, p in ends.items() if p >= min_prob} or ends
    total = sum(kept.values())
    return tuple((p / total, a, d) for (a, d), p in sorted(kept.items(), key=lambda kv: (kv[0][1], -kv[0][0])))

try: # The TradML agents' mouthpiece (a Thus Spake Zarathustra x Winnie-the-Pooh trigram)
    from zarapoohstra.zarapoohsrtra import generate_message
except Exception: # pragma: no cover - keep agents usable if the package moves
    def generate_message():
        return "..."

PHASES = list(GamePhase)
FLOAT16_MAX = 65000.0


class DecisionRecorder:
    """
    Logs one seat's scored decisions in one game; save() writes them as one compressed .npz.

    Per decision d: candidates c (in the order scored), each with one or more afterstate branches b (roll outcomes).
    Flat arrays (B = total branches, C = total candidates, D = decisions):
        X            (B, n_features) float16   afterstate features, acting player's point of view
        branch_prob  (B,) float32              P(outcome) within its candidate
        branch_cand  (B,) int32                global candidate index of each branch
        cand_dec     (C,) int32                decision index of each candidate
        cand_heur    (C,) int8                 heuristic rank of the candidate (0 = the heuristic's own choice)
        cand_stop    (C,) bool                 candidate is "end the phase"
        dec_chosen   (D,) int32                global candidate index actually played
        dec_realized (D,) int32                global branch index that actually happened
        dec_phase    (D,) int8                 index into GamePhase
        dec_round    (D,) int32                round (turn_number)
        dec_value    (D,) float32              V̄ of the chosen candidate under the model that played
    plus scalars reward, seat, num_players, kind, and a JSON 'meta' string.
    """

    def __init__(self, path: str, max_branches: Optional[int] = None, branch_mass: float = 0.95):
        """max_branches: keep at most this many branches per candidate (the likeliest, until branch_mass of the
        probability is covered; the realized branch is always kept) and renormalize. None keeps them all. Whole
        battles and packages have up to ~40 end states each, which would otherwise swamp the data."""
        self.path = path
        self.max_branches, self.branch_mass = max_branches, branch_mass
        self.X, self.branch_prob, self.branch_cand = [], [], []
        self.cand_dec, self.cand_heur, self.cand_stop = [], [], []
        self.dec_chosen, self.dec_realized, self.dec_phase, self.dec_round, self.dec_value = [], [], [], [], []
        self.n_branches = 0
        self.n_cands = 0

    def add(self, cands, branch_vectors, chosen: int, realized_branch: int, phase, round_: int, value: float):
        """cands: list of dicts with 'probs' (per branch), 'heur_rank', 'stop'; branch_vectors: (B_d, n) float32."""
        d = len(self.dec_chosen)
        cand_base, branch_base = self.n_cands, self.n_branches
        rows, realized_row, start = [], None, 0
        for c in cands:
            self.cand_dec.append(d); self.cand_heur.append(min(c["heur_rank"], 127)); self.cand_stop.append(c["stop"])
            probs = np.asarray(c["probs"], np.float64)
            keep = self._keep(probs, realized_branch - start if start <= realized_branch < start + len(probs) else None)
            total = probs[keep].sum()
            for i in keep:
                if start + i == realized_branch:
                    realized_row = len(rows)
                rows.append(start + i)
                self.branch_prob.append(probs[i] / total); self.branch_cand.append(self.n_cands)
                self.n_branches += 1
            self.n_cands += 1
            start += len(probs)
        self.X.append(np.clip(branch_vectors[rows], -FLOAT16_MAX, FLOAT16_MAX).astype(np.float16))
        self.dec_chosen.append(cand_base + chosen)
        self.dec_realized.append(branch_base + realized_row)
        self.dec_phase.append(PHASES.index(phase)); self.dec_round.append(round_); self.dec_value.append(value)

    def _keep(self, probs: np.ndarray, realized: Optional[int]) -> list:
        """Indices of the branches to record, in their original order."""
        if self.max_branches is None or len(probs) <= self.max_branches:
            return list(range(len(probs)))
        order = np.argsort(-probs, kind="stable")
        n = min(self.max_branches, int(np.searchsorted(np.cumsum(probs[order]), self.branch_mass * probs.sum())) + 1)
        keep = set(order[:n].tolist())
        if realized is not None:
            keep.add(realized)
        return sorted(keep)

    def save(self, reward: float, seat: int, num_players: int, kind: str, meta: str = "{}") -> Optional[str]:
        if not self.dec_chosen:
            return None
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp.npz"
        np.savez_compressed(
            tmp, X=np.concatenate(self.X), branch_prob=np.asarray(self.branch_prob, np.float32),
            branch_cand=np.asarray(self.branch_cand, np.int32), cand_dec=np.asarray(self.cand_dec, np.int32),
            cand_heur=np.asarray(self.cand_heur, np.int8), cand_stop=np.asarray(self.cand_stop, bool),
            dec_chosen=np.asarray(self.dec_chosen, np.int32), dec_realized=np.asarray(self.dec_realized, np.int32),
            dec_phase=np.asarray(self.dec_phase, np.int8), dec_round=np.asarray(self.dec_round, np.int32),
            dec_value=np.asarray(self.dec_value, np.float32), reward=np.float32(reward), seat=np.int32(seat),
            num_players=np.int32(num_players), kind=np.str_(kind), meta=np.str_(meta))
        os.replace(tmp, self.path) # Atomic: the trainer may be scanning the folder
        return self.path


class ValueAgent(Agent):
    """
    Plays by V̄ over the heuristic's top-k candidates. `model` is any agents.models.ValueModel (predict: X -> V in
    [0, 1]); None plays the heuristic's choice (useful as a recorder for imitation data).
    """

    def __init__(self, player, model=None, kind: str = "value", top_k: int = 4, temperature: float = 0.0,
                 expectation: str = "outcomes", recorder: Optional[DecisionRecorder] = None, chatter: bool = True,
                 delay: float = 0.0, rng: Optional[np.random.Generator] = None, placement_chunks: Optional[int] = 3,
                 lite: Optional[bool] = None, battles: bool = False, stages: bool = False, packages: bool = False,
                 follow_through: bool = False, max_packages: int = 24, package_abort: Optional[float] = 0.8,
                 plans: bool = False, combos: bool = False, max_plans: int = 8, combo_sources: int = 4,
                 combo_attacks: int = 3):
        super().__init__(player)
        if expectation not in ("outcomes", "position"):
            raise ValueError("expectation must be 'outcomes' or 'position'")
        self.model = model
        self.kind = kind
        self.top_k = top_k
        self.temperature = temperature
        self.expectation = expectation
        self.recorder = recorder
        self.chatter = chatter
        self.delay = delay
        self.rng = rng or np.random.default_rng()
        self.placement_chunks = placement_chunks
        self.battles = battles # Also offer each shortlisted attack as a whole battle (Battle)
        self.stages = stages # ... and as battles with floors
        self.packages = packages # Rampage legs as move packages (Package)
        self.max_packages = max_packages
        # Bad luck: a package is abandoned (control back to the model) as soon as conquests so far + expected conquests
        # still to come drops below package_abort x the plan's expected conquests at the start. None: never abort.
        self.package_abort = package_abort
        self.follow_through = follow_through # A single roll that cost nothing is rolled again
        self.plans, self.max_plans = plans, max_plans # Multi-stack plans (Plan)
        # Combos: the top combo_sources placement territories, each with up to combo_attacks attacks it unlocks
        self.combos, self.combo_sources, self.combo_attacks = combos, combo_sources, combo_attacks
        self._promised = [] # Attacks a played Combo was scored on: offered at the next ATTACK decision
        self._chunk_turn, self._chunks_used = None, 0
        self._place_count = 1 # Armies per placement decision, set by step() each REINFORCEMENT decision
        self.advisor = HeuristicAgent(player, noise=0.0, fixation_chance=0.0) # Shortlists candidates; also plays SETUP and the 1-candidate cases
        self._chatted_round = None
        self.stats = {"decisions": 0, "scored": 0, "positions": 0, "seconds": 0.0}
        # Feature set: lite (search-free, riskgamelib.features.feature_set) or full. Default: whatever the model was
        # trained on, read from its feature names; full when that's unknown (no model, or a model without names).
        if lite is None:
            names = getattr(model, "feature_names", None)
            lite = names is not None and list(names) == list(feature_names(player.game.num_players, lite=True))
        self.lite = bool(lite)

    # ---- the loop ----

    def loop(self):
        p = self.player
        while p.is_my_turn() and self.game.game_phase != GamePhase.GAME_OVER:
            phase = self.game.game_phase
            if phase == GamePhase.SETUP:
                self._play(self.advisor.choose(), phase)
                continue
            if self.chatter and self._chatted_round != self.game.turn_number:
                self._chatted_round = self.game.turn_number # Once per turn, at its start
                try:
                    self.post_chat(generate_message())
                except Exception:
                    pass
            if phase == GamePhase.REINFORCEMENT:
                p.trade_cards() # Fixed heuristic trade (the engine also forces trades at 5+ cards)
                if p.army_count == 0: # Nothing to place
                    p.end_phase()
                    continue
            if self.delay:
                time.sleep(self.delay)
            self.step()

    def step(self):
        """One decision: shortlist, score, choose, play, record."""
        phase = self.game.game_phase
        ranked = self.advisor.rank_moves()
        if not ranked:
            self.player.end_phase()
            return
        if phase == GamePhase.REINFORCEMENT:
            self._place_count = self._chunk_size()
        shortlist = [(m, r) for r, (m, _) in enumerate(ranked) if m is not STOP][:self.top_k]
        if phase in (GamePhase.ATTACK, GamePhase.FORTIFY):
            stop_rank = next((r for r, (m, _) in enumerate(ranked) if m is STOP), len(ranked))
            shortlist.append((STOP, stop_rank))
        if phase == GamePhase.ATTACK:
            shortlist += self._extra_attacks(shortlist)
        elif phase == GamePhase.REINFORCEMENT and self.combos and self.model is not None:
            shortlist += self._combos(shortlist)
        self.stats["decisions"] += 1
        if len(shortlist) == 1: # Nothing to decide
            self._play(shortlist[0][0], phase)
            return
        if self.model is None and self.recorder is None: # Pure heuristic, no features needed
            self._play(ranked[0][0], phase)
            return

        t0 = time.perf_counter()
        cands, vectors = [], []
        for move, heur_rank in shortlist:
            branches = self._afterstates(move, phase)
            if not branches:
                continue
            cands.append({"move": move, "heur_rank": heur_rank, "stop": move is STOP,
                          "probs": [prob for prob, _, _ in branches], "outcomes": [o for _, o, _ in branches]})
            vectors.extend(vec for _, _, vec in branches)
        if not cands:
            self._play(ranked[0][0], phase)
            return
        vectors = np.stack(vectors)
        values = self._values(cands, vectors)
        self.stats["scored"] += 1
        self.stats["positions"] += len(vectors)
        self.stats["seconds"] += time.perf_counter() - t0

        if self.model is not None:
            chosen = self._choose(values)
        else: # Recording the heuristic's own play
            chosen = min(range(len(cands)), key=lambda i: cands[i]["heur_rank"])
        result = self._play(cands[chosen]["move"], phase)
        if self.recorder is not None and not isinstance(cands[chosen]["move"], Combo): # A Combo's outcome comes later
            offset = sum(len(c["probs"]) for c in cands[:chosen])
            self.recorder.add(cands, vectors, chosen, offset + self._realized(cands[chosen], result), phase,
                              self.game.turn_number, float(values[chosen]))

    # ---- scoring ----

    def _chunk_size(self) -> int:
        """Armies to place with this decision: the rest split evenly over the chunks left this turn."""
        left_armies = self.player.army_count
        if not self.placement_chunks or left_armies <= 1:
            return 1
        key = (self.game.turn_number, self.game.game.attack_reinforcement is not None) # The mid-attack placement after an elimination gets its own chunks
        if self._chunk_turn != key:
            self._chunk_turn, self._chunks_used = key, 0
        chunks_left = max(1, self.placement_chunks - self._chunks_used)
        self._chunks_used += 1
        return math.ceil(left_armies / chunks_left)

    def _afterstates(self, move, phase):
        """[(probability, outcome, feature vector)] for the positions `move` can lead to; [] if it's illegal."""
        with feature_set(self.lite): # The engine's dry runs featurize through board_features
            return self._afterstates_inner(move, phase)

    def _afterstates_inner(self, move, phase):
        p = self.player
        lite = self.lite
        n = self.game.num_players
        if move is STOP:
            f = p.end_phase(dry_run=True)
            return [(1.0, None, feature_vector(f, n, lite))] if f is not None else []
        if isinstance(move, Battle):
            return self._battle_afterstates(*move)
        if isinstance(move, Package):
            return self._package_afterstates(*move)
        if isinstance(move, Plan):
            return self._plan_afterstates(move)
        if isinstance(move, Combo):
            base = self._placed_all(move[0])
            if base is None:
                return []
            attack = move[1]
            return (self._plan_afterstates(attack, base) if isinstance(attack, Plan)
                    else self._package_afterstates(*attack, base=base))
        if phase == GamePhase.ATTACK:
            frm, to = move
            tm = self.game.game.territory_manager
            att = CombatEngine.get_attacker_dice_count(tm.get_territory(frm).army_count)
            dfn = CombatEngine.get_defender_dice_count(tm.get_territory(to).army_count)
            branches = p.attack(frm, to, dry_run=True)
            if not branches:
                return []
            outcomes = [(al, dl) for al, dl, _ in roll_outcome_probabilities(att, dfn)] # Same order the dry run used
            return [(b["probability"], o, feature_vector(b["state"], n, lite)) for b, o in zip(branches, outcomes)]
        if phase == GamePhase.REINFORCEMENT:
            f = p.place_armies(move, self._place_count, dry_run=True)
            return [(1.0, None, feature_vector(f, n, lite))] if f is not None else []
        f = p.move_to_func(move, dry_run=True)()
        return [(1.0, None, feature_vector(f, n, lite))] if f is not None else []

    def _extra_attacks(self, shortlist):
        """Battle / staged-battle / package candidates for this ATTACK decision, as (move, heuristic rank) pairs (a
        package gets the rank of the shortlisted attack on its first step, or the stop rank)."""
        extra = []
        attacks = [(m, r) for m, r in shortlist if m is not STOP and not isinstance(m, (Battle, Package))]
        tm = self.game.game.territory_manager
        if self.battles or self.stages:
            for (frm, to), r in attacks:
                a = tm.get_territory(frm).army_count
                floors = {2} if self.battles else set()
                if self.stages:
                    floors |= {max(2, math.ceil(a * f)) for f in (0.25, 0.5, 0.75)}
                extra += [(Battle(frm, to, s), r) for s in sorted(floors) if s < a]
        if self.packages:
            rank = {m: r for m, r in shortlist}
            stop_rank = rank.get(STOP, len(shortlist))
            extra += [(pk, rank.get((pk[0], pk[1][0]), stop_rank)) for pk in self._packages()]
        if self.plans:
            rank = {m: r for m, r in shortlist}
            stop_rank = rank.get(STOP, len(shortlist))
            extra += [(pl, stop_rank) for pl in self._plans()]
        promised, self._promised = self._promised, []
        have = {m for m, _ in shortlist} | {m for m, _ in extra}
        extra += [(m, len(shortlist)) for m in promised if m not in have]
        return extra

    def _packages(self):
        """Rampage legs (2+ conquests) from the feature searches: the best rampage, each unowned continent's likeliest
        sweep, each opponent's likeliest elimination, plus each leg's shorter prefixes (2+ conquests: the same march
        stopping early). Deduplicated, at most max_packages; legs by expected conquests, each followed by its
        prefixes."""
        from riskgamelib.features import best_rampage, best_conquest
        g = self.game.game
        pid = self.player.player_id
        legs = list(best_rampage(g, pid, min_probability=0.05, budget=2000))
        for c, info in g.territory_manager.continents.items():
            if not g.territory_manager.player_controls_continent(pid, c):
                legs += best_conquest(g, pid, info["territories"], 0.05, 2000)[1]
        for q, pl in g.players.items():
            if q != pid and not pl.is_eliminated and pl.territories:
                legs += best_conquest(g, pid, list(pl.territories), 0.05, 2000)[1]
        seen, out = set(), []
        for leg in sorted(legs, key=lambda l: -l.expected_conquests):
            path = tuple(leg.path[1:]) if leg.path and leg.path[0] == leg.source else tuple(leg.path)
            for k in range(len(path), 1, -1):
                if (leg.source, path[:k]) not in seen:
                    seen.add((leg.source, path[:k]))
                    out.append(Package(leg.source, path[:k]))
            if len(out) >= self.max_packages:
                break
        return out[:self.max_packages]

    def _plan_searches(self, g, pid, source=None):
        """[(kind, legs)] from the conquest searches on GameState g: each opponent's likeliest elimination, each
        unowned continent's likeliest capture, the best rampage (kind "elimination", "continent", "rampage"). With
        source: only plans with a leg from there."""
        from riskgamelib.features import best_rampage, best_conquest
        out = []
        for q, pl in g.players.items():
            if q != pid and not pl.is_eliminated and pl.territories:
                out.append(("elimination", best_conquest(g, pid, list(pl.territories), 0.05, 2000)[1]))
        for c, info in g.territory_manager.continents.items():
            if not g.territory_manager.player_controls_continent(pid, c):
                out.append(("continent", best_conquest(g, pid, info["territories"], 0.05, 2000)[1]))
        out.append(("rampage", list(best_rampage(g, pid, min_probability=0.05, budget=2000))))
        res = []
        for kind, legs in out:
            legs = [(leg.source, tuple(leg.path[1:]) if leg.path and leg.path[0] == leg.source else tuple(leg.path))
                    for leg in legs]
            legs = [(src, path) for src, path in legs if path]
            if legs and (source is None or any(src == source for src, _ in legs)):
                res.append((kind, legs))
        return res

    def _plans(self):
        """Multi-stack plans (2+ legs) as Plan candidates, hardest leg first (it's the one that decides whether the
        others are worth it), deduplicated, at most max_plans."""
        g = self.game.game
        tm = g.territory_manager
        out = []
        for kind, legs in self._plan_searches(g, self.player.player_id):
            if len(legs) < 2:
                continue
            legs.sort(key=lambda sp: expected_conquests(tm.get_territory(sp[0]).army_count,
                                                        tuple(tm.get_territory(t).army_count for t in sp[1])) / len(sp[1]))
            plan = Plan(legs)
            if plan not in out:
                out.append(plan)
        return out[:self.max_plans]

    def _placed_all(self, territory):
        """A copy of the player with every army left placed on territory, back in the attack phase (a mid-attack
        placement's move-in goes the minimum, so the armies stay put); None if it can't be done."""
        sim = copy.deepcopy(self.player)
        r = sim.place_armies(territory, sim.army_count)
        if not r or not r[0]:
            return None
        g = sim.game.game
        if g.game_phase == GamePhase.MOVE_IN and g.pending_move_in:
            sim.move_in(g.pending_move_in["min"])
        return sim if g.game_phase == GamePhase.ATTACK else None

    def _combos(self, shortlist):
        """Combo candidates for this REINFORCEMENT decision: for each of the top combo_sources placement territories,
        up to combo_attacks attacks from it the placement unlocks (eliminations, then continents, then the best
        rampage; a one-leg plan is a Package)."""
        out = []
        pid = self.player.player_id
        for terr, r in [(m, r) for m, r in shortlist if isinstance(m, str)][:self.combo_sources]:
            sim = self._placed_all(terr)
            if sim is None:
                continue
            seen = []
            for kind, legs in self._plan_searches(sim.game.game, pid, source=terr):
                if not self.plans or len(legs) == 1:
                    legs = [leg for leg in legs if leg[0] == terr][:1]
                    attack = Package(*legs[0]) if len(legs[0][1]) >= 1 else None
                else:
                    attack = Plan(legs)
                if attack is not None and attack not in seen:
                    seen.append(attack)
                if len(seen) >= self.combo_attacks:
                    break
            out += [(Combo(terr, a), r) for a in seen]
        return out

    def _apply_leg(self, sim, source, path, step, a, d) -> bool:
        """Put sim (a player copy) in one end state of a leg: the battle at path[step] failed with d defenders left
        (attacker down to 1), or (d == 0) path[:step - 1] passed through and path[step - 1] taken with a armies, its
        move-in pending. Passing through = a forced 2-vs-1 conquest leaving 1 army on each side; the engine handles
        ownership, eliminations and cards. False if it can't be built."""
        g = sim.game.game
        stm = g.territory_manager
        frm = source
        for t in (path[:step] if d else path[:step - 1]):
            stm.get_territory(frm).army_count, stm.get_territory(t).army_count = 2, 1
            ok, _, _ = g.attack_territory(sim.player_id, frm, t, 1, outcome=(0, 1))
            if not ok or g.game_phase != GamePhase.ATTACK: # e.g. an elimination's forced trade mid-leg: not modelled
                return False
            frm = t
        if d:
            stm.get_territory(frm).army_count, stm.get_territory(path[step]).army_count = 1, d
            return True
        t = path[step - 1]
        stm.get_territory(frm).army_count, stm.get_territory(t).army_count = a, 1
        ok, _, _ = g.attack_territory(sim.player_id, frm, t, None, outcome=(0, 1)) # May eliminate (cards, forced trade)
        return bool(ok)

    def _leg_ok(self, base, source, path) -> bool:
        tm = base.game.game.territory_manager
        src = tm.get_territory(source)
        if src is None or src.owner != base.player_id or src.army_count < 2:
            return False
        return all(tm.get_territory(t) is not None and tm.get_territory(t).owner != base.player_id for t in path)

    def _package_afterstates(self, source, path, base=None):
        """[(probability, ("package", step, attackers_left, defenders_left), vector)] over the package's end states
        (see _leg_ends; step = len(path): the last conquest with a armies before its move-in). base: the player (or a
        copy) to start from."""
        base = base or self.player
        n = self.game.num_players
        if not self._leg_ok(base, source, path):
            return []
        tm = base.game.game.territory_manager
        ends = [e for e in _leg_ends(tm.get_territory(source).army_count,
                                     tuple(tm.get_territory(t).army_count for t in path)) if e[0] >= 1e-3]
        total = sum(e[0] for e in ends)
        out = []
        for q, step, a, d in ends:
            sim = copy.deepcopy(base)
            if self._apply_leg(sim, source, path, step, a, d):
                out.append((q / total, ("package", step, a, d), feature_vector(sim.get_game_features(), n, self.lite)))
        return out

    def _plan_afterstates(self, plan, base=None):
        """[(probability, ("plan", leg, step, a, d), vector)] over a Plan's end states: leg i failed (or ran dry) at
        path[step], the legs before it done; or the last leg done. A finished leg that isn't the last is carried on
        with its mean conquering stack (one state, not a branch per stack size) and its move-in all the way."""
        base = base or self.player
        n = self.game.num_players
        cur, reach, out = copy.deepcopy(base), 1.0, []
        for i, (source, path) in enumerate(plan):
            if not self._leg_ok(cur, source, path):
                break
            tm = cur.game.game.territory_manager
            ends = _leg_ends(tm.get_territory(source).army_count, tuple(tm.get_territory(t).army_count for t in path))
            last = i == len(plan) - 1
            done = [(q, a) for q, step, a, d in ends if d == 0 and step == len(path)]
            for q, step, a, d in ends:
                if (not last and d == 0 and step == len(path)) or reach * q < 1e-3:
                    continue
                sim = copy.deepcopy(cur)
                if self._apply_leg(sim, source, path, step, a, d):
                    out.append((reach * q, ("plan", i, step, a, d), feature_vector(sim.get_game_features(), n, self.lite)))
            if last:
                break
            p_done = sum(q for q, _ in done)
            if reach * p_done < 1e-3:
                break
            a_mean = max(2, round(sum(q * a for q, a in done) / p_done))
            if not self._apply_leg(cur, source, path, len(path), a_mean, 0):
                break
            g = cur.game.game
            if g.game_phase == GamePhase.MOVE_IN and g.pending_move_in:
                cur.move_in(g.pending_move_in["max"])
            reach *= p_done
            if g.game_phase != GamePhase.ATTACK: # An elimination's forced trade (or the game won): the plan stops here
                out.append((reach, ("plan", i, len(path), a_mean, 0), feature_vector(cur.get_game_features(), n, self.lite)))
                break
        total = sum(q for q, _, _ in out)
        return [(q / total, o, v) for q, o, v in out] if total > 0 else []

    def _battle_afterstates(self, frm, to, stop_below=2):
        """[(probability, ("battle", attackers_left, defenders_left), vector)] over the battle's end states. A conquest is
        built as a forced last roll that takes the final defender, so it lands in the same state a real one does
        (move-in pending, elimination and cards handled by the engine)."""
        p, n = self.player, self.game.num_players
        tm = self.game.game.territory_manager
        src, dst = tm.get_territory(frm), tm.get_territory(to)
        if src is None or dst is None or src.army_count < 2 or src.owner != p.player_id or dst.owner == p.player_id:
            return []
        out = []
        for prob, a, d in battle_outcomes(src.army_count, dst.army_count, stop_below=stop_below):
            sim = copy.deepcopy(p)
            g = sim.game.game
            s2, d2 = g.territory_manager.get_territory(frm), g.territory_manager.get_territory(to)
            if d == 0:
                s2.army_count, d2.army_count = a, 1
                ok, _, _ = g.attack_territory(sim.player_id, frm, to, None, outcome=(0, 1))
                if not ok:
                    return []
            else:
                s2.army_count, d2.army_count = a, d
            out.append((prob, ("battle", a, d), feature_vector(sim.get_game_features(), n, self.lite)))
        return out

    def _values(self, cands, vectors):
        """V̄ for each candidate."""
        if self.model is None:
            return np.full(len(cands), 0.5)
        if self.expectation == "outcomes":
            v = self.model.predict(vectors)
            out, i = [], 0
            for c in cands:
                k = len(c["probs"])
                out.append(float(np.dot(c["probs"], v[i:i + k])))
                i += k
            return np.asarray(out)
        expected, i = [], 0
        for c in cands:
            k = len(c["probs"])
            expected.append(np.asarray(c["probs"], np.float32) @ vectors[i:i + k])
            i += k
        return np.asarray(self.model.predict(np.stack(expected)), dtype=np.float64)

    def _choose(self, values):
        if self.temperature <= 0:
            return int(np.argmax(values))
        v = np.clip(values, 1e-6, 1 - 1e-6)
        logits = np.log(v) - np.log1p(-v)
        z = (logits - logits.max()) / self.temperature
        p = np.exp(z)
        return int(self.rng.choice(len(values), p=p / p.sum()))

    # ---- playing ----

    def _play(self, move, phase):
        p = self.player
        if move is STOP:
            return p.end_phase()
        if isinstance(move, Battle):
            frm, to, stop_below = move
            conquered, a, d = self._roll_battle(frm, to, stop_below)
            return ("battle", a, d)
        if isinstance(move, Package):
            return self._march(*move)
        if isinstance(move, Plan):
            return self._campaign(move)
        if isinstance(move, Combo):
            r = p.place_armies(move[0], p.army_count)
            self._promised = [move[1]]
            return r
        if phase == GamePhase.REINFORCEMENT:
            return p.place_armies(move, self._place_count)
        result = p.move_to_func(move, phase=phase)()
        if self.follow_through and phase == GamePhase.ATTACK and isinstance(move, tuple) and len(move) == 2:
            r, tm = result, self.game.game.territory_manager
            while (r and r[0] and r[2] is not None and r[2].attacker_losses == 0 and not r[2].territory_conquered
                   and self.game.game_phase == GamePhase.ATTACK and tm.get_territory(move[0]).army_count >= 2):
                r = p.attack(*move) # Cost nothing: roll again (the recorded branch stays the first roll)
        return result

    def _march(self, source, path):
        """Play a Package roll by roll, aborting on bad luck (package_abort). Returns ("package", step, a, d) like the
        end states of _package_afterstates."""
        p = self.player
        tm = self.game.game.territory_manager
        defs = [tm.get_territory(t).army_count for t in path]
        floor = (self.package_abort or 0.0) * expected_conquests(tm.get_territory(source).army_count, tuple(defs))
        frm, done = source, 0
        for step, t in enumerate(path):
            src, dst = tm.get_territory(frm), tm.get_territory(t)
            while dst.owner != p.player_id:
                if self.game.game_phase != GamePhase.ATTACK or src.army_count < 2:
                    return ("package", step, src.army_count, dst.army_count)
                r = p.attack(frm, t)
                if not r or r[0] is False:
                    return ("package", step, src.army_count, dst.army_count)
                if dst.owner != p.player_id and done + expected_conquests(
                        src.army_count, (dst.army_count, *defs[step + 1:])) < floor:
                    return ("package", step, src.army_count, dst.army_count) # Bad luck: re-decide from here
            done += 1
            a = src.army_count + dst.army_count # Before the move-in
            if (step == len(path) - 1 or self.game.game_phase != GamePhase.MOVE_IN
                    or done + expected_conquests(a - 1, tuple(defs[step + 1:])) < floor):
                return ("package", step + 1, a, 0) # The move-in (or a mid-attack trade) is the next decision
            p.move_in(self.game.game.pending_move_in["max"]) # Everything on
            frm = t
        return ("package", len(path), 0, 0)

    def _campaign(self, plan):
        """Play a Plan leg by leg (each like a Package, aborting on bad luck). ("plan", leg, step, a, d) like the end
        states of _plan_afterstates."""
        p = self.player
        for i, (source, path) in enumerate(plan):
            if self.game.game_phase != GamePhase.ATTACK:
                return ("plan", i, 0, 0, 0)
            _, step, a, d = self._march(source, path)
            if d or step < len(path) or i == len(plan) - 1:
                return ("plan", i, step, a, d)
            g = self.game.game
            if g.game_phase == GamePhase.MOVE_IN and g.pending_move_in:
                p.move_in(g.pending_move_in["max"]) # Leg done: everything on
            if self.game.game_phase != GamePhase.ATTACK: # A forced trade: the placement is the next decision
                return ("plan", i, step, a, d)
        return ("plan", len(plan) - 1, 0, 0, 0)

    def _roll_battle(self, frm, to, stop_below):
        """Roll frm -> to until it falls or frm drops below stop_below. (conquered, attackers, defenders left), the
        attackers counted before the move-in."""
        p = self.player
        tm = self.game.game.territory_manager
        src, dst = tm.get_territory(frm), tm.get_territory(to)
        while (self.game.game_phase == GamePhase.ATTACK and dst.owner != p.player_id
               and src.army_count >= max(2, stop_below)):
            r = p.attack(frm, to)
            if not r or r[0] is False:
                break
        if dst.owner == p.player_id: # The attackers left before the move-in are split over both now
            return True, src.army_count + dst.army_count, 0
        return False, src.army_count, dst.army_count

    @staticmethod
    def _realized(cand, result) -> int:
        """Which branch of the played candidate actually happened (attacks: match the roll's losses; battles: the
        nearest kept end state)."""
        if isinstance(result, tuple) and result and result[0] in ("battle", "package", "plan"):
            key = tuple(result[1:]) # battle: (a, d); package: (step, a, d); plan: (leg, step, a, d)
            def dist(o):
                o = tuple(o[1:])
                return (o[:-2] != key[:-2], (o[-1] == 0) != (key[-1] == 0),
                        sum(abs(x - y) for x, y in zip(o[-2:], key[-2:])))
            return min(range(len(cand["outcomes"])), key=lambda i: dist(cand["outcomes"][i]))
        if len(cand["probs"]) == 1 or result is None or not isinstance(result, tuple) or len(result) < 3 or result[2] is None:
            return 0
        losses = (result[2].attacker_losses, result[2].defender_losses)
        return next((i for i, o in enumerate(cand["outcomes"]) if o == losses), 0)
