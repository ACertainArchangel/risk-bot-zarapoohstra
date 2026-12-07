"""
Value-based agents (the "TradML" agents): score each candidate move by the value of the position it leads to.

Decision procedure (writing/EECE5644 Project Proposal, section 3.3):
    V̄(s, a) = Σ_o P(o | s, a) · V(φ(s'_{a,o}))        expectation="outcomes" (default)
    V̄(s, a) = V(Σ_o P(o | s, a) · φ(s'_{a,o}))        expectation="position" (ablation: value of the expected position)
    π(a | s) ∝ exp(logit(V̄(s, a)) / T)                 T = 0 means greedy (argmax)
where o ranges over the roll outcomes of a one-roll attack (one outcome for deterministic moves) and the stop
action is scored by the position after ending the phase. Placement goes in at most `placement_chunks` (default 3)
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
from typing import Optional

import numpy as np

from riskgamelib.highlevel import GamePhase
from riskgamelib.game.combat import CombatEngine, roll_outcome_probabilities
from riskgamelib.featurize import feature_vector, feature_names
from riskgamelib.features import feature_set

from .agent import Agent
from .heuristic import HeuristicAgent, STOP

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

    def __init__(self, path: str):
        self.path = path
        self.X, self.branch_prob, self.branch_cand = [], [], []
        self.cand_dec, self.cand_heur, self.cand_stop = [], [], []
        self.dec_chosen, self.dec_realized, self.dec_phase, self.dec_round, self.dec_value = [], [], [], [], []
        self.n_branches = 0
        self.n_cands = 0

    def add(self, cands, branch_vectors, chosen: int, realized_branch: int, phase, round_: int, value: float):
        """cands: list of dicts with 'probs' (per branch), 'heur_rank', 'stop'; branch_vectors: (B_d, n) float32."""
        d = len(self.dec_chosen)
        cand_base, branch_base = self.n_cands, self.n_branches
        for c in cands:
            self.cand_dec.append(d); self.cand_heur.append(min(c["heur_rank"], 127)); self.cand_stop.append(c["stop"])
            for p in c["probs"]:
                self.branch_prob.append(p); self.branch_cand.append(self.n_cands)
                self.n_branches += 1
            self.n_cands += 1
        self.X.append(np.clip(branch_vectors, -FLOAT16_MAX, FLOAT16_MAX).astype(np.float16))
        self.dec_chosen.append(cand_base + chosen)
        self.dec_realized.append(branch_base + realized_branch)
        self.dec_phase.append(PHASES.index(phase)); self.dec_round.append(round_); self.dec_value.append(value)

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
                 lite: Optional[bool] = None):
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
        if self.recorder is not None:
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
        if phase == GamePhase.REINFORCEMENT:
            return p.place_armies(move, self._place_count)
        return p.move_to_func(move, phase=phase)()

    @staticmethod
    def _realized(cand, result) -> int:
        """Which branch of the played candidate actually happened (attacks: match the roll's losses)."""
        if len(cand["probs"]) == 1 or result is None or not isinstance(result, tuple) or len(result) < 3 or result[2] is None:
            return 0
        losses = (result[2].attacker_losses, result[2].defender_losses)
        return next((i for i, o in enumerate(cand["outcomes"]) if o == losses), 0)
