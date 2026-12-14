"""
Ratings and tests from the tournament database.

  python3 -m tournaments.ratings                     OpenSkill table (Plackett-Luce over finishing order)
                                                     + pairwise head-to-head sign tests, Holm-corrected
  python3 -m tournaments.ratings --vs heuristic,heuristic,random --baseline llm:
        per-player win rate with exactly that opponent set, and one-sided Fisher tests "X wins more often than
        baseline B against the same opponents" for every non-baseline X and baseline B, Holm-corrected
  python3 -m tournaments.ratings --fit --shuffles 20
        also the all-games Plackett-Luce fits (MAP, no drift: order-free, every game informs every rating), winner
        only and full finishing order, with bootstrap intervals, next to the order-averaged OpenSkill mu
  python3 -m tournaments.ratings --power 0.40,0.25 --tests 12
        games per player needed for a one-sided two-proportion test to detect win rate 0.40 vs 0.25 with 80% power,
        at the Bonferroni level alpha/tests (Holm is never less powerful than that, so it is a safe upper bound)
  --batch NAME (repeatable) restricts to some runs; --shuffles N averages OpenSkill over N game orders.
  Games with a human seat are left out unless --include-humans, and games with a player marked unreproducible
  (claude-code:<label>:unreproducible=true, e.g. a session that has seen the source code) unless
  --include-unreproducible: neither belongs in the paper.

OpenSkill updates depend on the order games are processed in; averaging over shuffled orders (--shuffles 20)
gives an order-free estimate for the final table. Shuffle 0 is always chronological.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import random
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tournaments import db


def load_games(con, batches=None, exclude_kinds=("human",), include_unreproducible=False) -> list:
    """[(game_id, [(name, rank, reward), ...]), ...] for finished games, in id order. Games with any seat of an
    excluded kind, or (unless include_unreproducible) a player marked unreproducible, are dropped whole: a human at
    the table (mood, fatigue, distractions) or a Claude Code session with extra context (the source code, earlier
    conversation) changes how every other seat's game goes, not just its own result."""
    import json
    q = ("SELECT g.id, p.name, p.kind, p.config, s.rank, s.reward FROM games g JOIN seats s ON s.game_id = g.id "
         "JOIN players p ON p.id = s.player_id WHERE g.status = 'done'")
    params = []
    if batches:
        q += f" AND g.batch IN ({','.join('?' * len(batches))})"
        params = list(batches)
    games, dropped = defaultdict(list), set()
    for r in con.execute(q + " ORDER BY g.id, s.seat", params):
        games[r["id"]].append((r["name"], r["rank"], r["reward"]))
        if r["kind"] in exclude_kinds:
            dropped.add(r["id"])
        elif not include_unreproducible and json.loads(r["config"]).get("unreproducible"):
            dropped.add(r["id"])
    if dropped:
        why = [f"kind {', '.join(sorted(exclude_kinds))}"] if exclude_kinds else []
        if not include_unreproducible:
            why.append("an unreproducible player")
        print(f"(left out {len(dropped)} game{'s' if len(dropped) > 1 else ''} with a seat of {' or '.join(why)}; "
              f"--include-humans / --include-unreproducible to keep them)\n")
    return sorted((g, seats) for g, seats in games.items() if g not in dropped)


def openskill_table(games: list, shuffles: int = 1, seed: int = 0) -> dict:
    """name -> {mu, sigma, ordinal}, averaged over `shuffles` processing orders (0 = chronological).
    A player seated twice in one game (lineup mode) is rated by its best-placed seat only."""
    from openskill.models import PlackettLuce
    rng = random.Random(seed)
    acc = defaultdict(lambda: [0.0, 0.0])
    for k in range(shuffles):
        order = list(games)
        if k:
            rng.shuffle(order)
        model = PlackettLuce()
        ratings = {}
        for _, seats in order:
            best = {}
            for name, rank, _ in seats:
                best[name] = min(rank, best.get(name, rank))
            if len(best) < 2:
                continue
            names = list(best)
            teams = [[ratings.setdefault(n, model.rating(name=n))] for n in names]
            for n, (r,) in zip(names, model.rate(teams, ranks=[best[n] for n in names])):
                ratings[n] = r
        for n, r in ratings.items():
            acc[n][0] += r.mu
            acc[n][1] += r.sigma
    return {n: {"mu": mu / shuffles, "sigma": sg / shuffles, "ordinal": (mu - 3 * sg) / shuffles} for n, (mu, sg) in acc.items()}


def pl_fit(games: list, prior_sd: float = 3.0, winner_only: bool = False, weights=None, names=None, x0=None):
    """Plackett-Luce MAP fit over all games at once: name -> theta (log-strength). Unlike openskill_table this is a
    function of the set of games, not their order, and every game informs every rating through the final ratings of
    the players in it; skills are taken as fixed (pinned agents don't drift). Every seat counts, so a player seated
    twice in one game is two draws with the same theta. Ties (equal rank) use Breslow's approximation: each seat's
    term is theta_i - log sum_{j: rank_j >= rank_i} exp(theta_j). winner_only: only the winner's term (a softmax over
    the table), for when the lower places (elimination order) are thought too noisy to rate on. A N(0, prior_sd^2)
    prior keeps players who always lose (random) or always win finite; report thetas relative to a reference.
    weights: per-game weights (a bootstrap resample's counts)."""
    import numpy as np
    from scipy.optimize import minimize
    names = names or sorted({n for _, seats in games for n, _, _ in seats})
    idx = {n: i for i, n in enumerate(names)}
    P = np.array([[idx[n] for n, _, _ in seats] for _, seats in games])  # (G, S) player index per seat
    R = np.array([[r for _, r, _ in seats] for _, seats in games], dtype=float)
    M = R[:, None, :] >= R[:, :, None]  # M[g, i, j]: seat j is still "in the running" when seat i is placed
    inc = (R == R.min(axis=1, keepdims=True)) if winner_only else np.ones_like(R, dtype=bool)
    w = np.ones(len(games)) if weights is None else np.asarray(weights, dtype=float)
    inc_w = inc * w[:, None]

    def f(theta):
        T = theta[P]
        A = np.where(M, T[:, None, :], -np.inf)
        lse = np.logaddexp.reduce(A, axis=2)  # (G, S)
        ll = (inc_w * (T - lse)).sum()
        soft = np.where(M, np.exp(A - lse[:, :, None]), 0.0)  # (G, i, j)
        gT = inc_w - np.einsum("gi,gij->gj", inc_w, soft)
        grad = np.bincount(P.ravel(), weights=gT.ravel(), minlength=len(names))
        return -(ll - (theta ** 2).sum() / (2 * prior_sd ** 2)), -(grad - theta / prior_sd ** 2)

    res = minimize(f, np.zeros(len(names)) if x0 is None else x0, jac=True, method="L-BFGS-B")
    return dict(zip(names, res.x))


def pl_table(games: list, shuffles: int, boots: int = 200, ref: str = "heuristic", seed: int = 0):
    """OpenSkill (order-averaged) next to the all-games Plackett-Luce fits (winner only, and full finishing order),
    thetas relative to `ref`, each with a bootstrap 95% interval (games resampled with replacement). Sorted by the
    winner-only fit: the game's reward is (almost) all for winning, so that is the skill the agents are built for;
    the full-order fit also rates the lower places (elimination order), which reward nothing."""
    import numpy as np
    names = sorted({n for _, seats in games for n, _, _ in seats})
    rng = np.random.default_rng(seed)
    fits, cis = {}, {}
    for kind in ("winner", "full"):
        fit = pl_fit(games, winner_only=kind == "winner", names=names)
        x0 = np.array([fit[n] for n in names])
        samples = []
        for _ in range(boots):
            wts = rng.multinomial(len(games), [1 / len(games)] * len(games))
            b = pl_fit(games, winner_only=kind == "winner", weights=wts, names=names, x0=x0)
            samples.append([b[n] - b[ref] for n in names])
        fits[kind] = {n: fit[n] - fit[ref] for n in names}
        cis[kind] = np.percentile(np.array(samples), [2.5, 97.5], axis=0) if boots else np.full((2, len(names)), np.nan)
    osk = openskill_table(games, shuffles)
    count = Counter(n for _, seats in games for n, _, _ in seats)
    w = max(len(n) for n in names) + 2
    print(f"\nAll-games Plackett-Luce fits (MAP, prior sd 3, no drift: order-free), theta relative to {ref}, with 95% "
          f"bootstrap intervals over {boots} resamples.\nwinner-only: rates who wins; full: the whole finishing "
          f"order. 1v1 = exp(theta) / (1 + exp(theta)), the implied chance of beating {ref} one on one.\n")
    print(f"{'player':<{w}}{'games':>6}{'winner':>8}{'95% CI':>17}{'1v1':>6}{'full':>8}{'95% CI':>17}{'OpenSkill mu':>14}")
    for i, n in sorted(enumerate(names), key=lambda t: -fits["winner"][t[1]]):
        dw, df = fits["winner"][n], fits["full"][n]
        (lw, hw), (lf, hf) = cis["winner"][:, i], cis["full"][:, i]
        print(f"{n:<{w}}{count[n]:>6}{dw:>8.2f}   [{lw:>5.2f}, {hw:>5.2f}]{1 / (1 + math.exp(-dw)):>6.0%}"
              f"{df:>8.2f}   [{lf:>5.2f}, {hf:>5.2f}]{osk.get(n, {}).get('mu', float('nan')):>14.2f}")
    return fits, cis


def holm(pvals: list) -> list:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (m - j) * pvals[i]))
        adj[i] = running
    return adj


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summary(games: list, shuffles: int):
    stats = defaultdict(lambda: {"games": 0, "wins": 0, "reward": 0.0, "rank": 0.0})
    for _, seats in games:
        for name, rank, reward in seats:
            s = stats[name]
            s["games"] += 1
            s["wins"] += reward == 1.0
            s["reward"] += reward
            s["rank"] += rank
    rating = openskill_table(games, shuffles)
    print(f"{len(games)} games. OpenSkill (Plackett-Luce, averaged over {shuffles} order{'s' if shuffles > 1 else ''}); "
          f"ordinal = mu - 3 sigma, the conservative score to rank by.\n")
    w = max(8, *(len(n) for n in stats)) + 2
    print(f"{'player':<{w}}{'games':>6}{'wins':>6}{'win%':>7}{'reward':>8}{'rank':>6}{'mu':>8}{'sigma':>7}{'ordinal':>9}")
    for name in sorted(stats, key=lambda n: -rating.get(n, {"ordinal": -1e9})["ordinal"]):
        s, r = stats[name], rating.get(name, {"mu": float("nan"), "sigma": float("nan"), "ordinal": float("nan")})
        print(f"{name:<{w}}{s['games']:>6}{s['wins']:>6}{100 * s['wins'] / s['games']:>6.1f}%{s['reward'] / s['games']:>8.3f}"
              f"{s['rank'] / s['games']:>6.2f}{r['mu']:>8.2f}{r['sigma']:>7.2f}{r['ordinal']:>9.2f}")


def head_to_head(games: list, alpha: float):
    """For every pair seated together: how often each finished ahead; two-sided sign test on the non-ties."""
    from scipy.stats import binomtest
    ahead = defaultdict(lambda: [0, 0, 0])  # (a, b) with a < b -> [a ahead, b ahead, tie]
    for _, seats in games:
        best = {}
        for name, rank, _ in seats:
            best[name] = min(rank, best.get(name, rank))
        for a, b in itertools.combinations(sorted(best), 2):
            ahead[(a, b)][0 if best[a] < best[b] else 1 if best[b] < best[a] else 2] += 1
    rows = []
    for (a, b), (wa, wb, t) in sorted(ahead.items()):
        p = binomtest(wa, wa + wb, 0.5).pvalue if wa + wb else 1.0
        rows.append((a, b, wa, wb, t, p))
    if not rows:
        return
    adj = holm([r[5] for r in rows])
    print(f"\nHead-to-head (finished ahead in games they shared; sign test, Holm over {len(rows)} pairs, alpha {alpha}):\n")
    w = max(8, *(len(r[0]) for r in rows), *(len(r[1]) for r in rows)) + 2
    print(f"{'A':<{w}}{'B':<{w}}{'A>B':>6}{'B>A':>6}{'ties':>6}{'p':>10}{'p_holm':>10}")
    for (a, b, wa, wb, t, p), pa in zip(rows, adj):
        print(f"{a:<{w}}{b:<{w}}{wa:>6}{wb:>6}{t:>6}{p:>10.4f}{pa:>10.4f}{'  *' if pa < alpha else ''}")


def versus(games: list, opponents: list, baseline: str, alpha: float):
    """Win rates against one fixed opponent multiset, and X-beats-baseline tests."""
    from scipy.stats import fisher_exact
    want = Counter(opponents)
    rec = defaultdict(lambda: [0, 0])  # name -> [wins, games]
    for _, seats in games:
        names = Counter(n for n, _, _ in seats)
        for focal in names:
            if names[focal] != 1 or focal in want:
                continue
            if names - Counter([focal]) == want:
                rec[focal][1] += 1
                rec[focal][0] += next(r for n, _, r in seats if n == focal) == 1.0
    print(f"\nWin rate against exactly [{', '.join(opponents)}] (chance = 25%):\n")
    w = max(8, *(len(n) for n in rec)) + 2 if rec else 10
    print(f"{'player':<{w}}{'wins':>6}{'games':>7}{'win%':>8}   95% CI (Wilson)")
    for name, (k, n) in sorted(rec.items(), key=lambda x: -x[1][0] / max(x[1][1], 1)):
        lo, hi = wilson(k, n)
        print(f"{name:<{w}}{k:>6}{n:>7}{100 * k / n:>7.1f}%   [{100 * lo:.1f}%, {100 * hi:.1f}%]")
    if not baseline:
        return
    bases = [n for n in rec if n.startswith(baseline)]
    others = [n for n in rec if not n.startswith(baseline)]
    tests = []
    for x, b in itertools.product(others, bases):
        (kx, nx), (kb, nb) = rec[x], rec[b]
        p = fisher_exact([[kx, nx - kx], [kb, nb - kb]], alternative="greater").pvalue
        tests.append((x, b, kx / nx, kb / nb, p))
    if not tests:
        print(f"\n(no baseline players matching {baseline!r} with games against this opponent set)")
        return
    adj = holm([t[4] for t in tests])
    print(f"\nH1: X wins more often than baseline B against the same opponents "
          f"(one-sided Fisher exact, Holm over {len(tests)} tests, alpha {alpha}):\n")
    w = max(8, *(len(t[0]) for t in tests), *(len(t[1]) for t in tests)) + 2
    print(f"{'X':<{w}}{'B':<{w}}{'X win%':>8}{'B win%':>8}{'p':>10}{'p_holm':>10}")
    for (x, b, px, pb, p), pa in zip(tests, adj):
        print(f"{x:<{w}}{b:<{w}}{100 * px:>7.1f}%{100 * pb:>7.1f}%{p:>10.4f}{pa:>10.4f}{'  *' if pa < alpha else ''}")


def power_n(p1: float, p2: float, tests: int = 1, alpha: float = 0.05, power: float = 0.8) -> int:
    """Games per arm for a one-sided two-proportion z-test of p1 > p2 at level alpha/tests (normal approximation)."""
    from scipy.stats import norm
    za, zb = norm.ppf(1 - alpha / tests), norm.ppf(power)
    pbar = (p1 + p2) / 2
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
    return math.ceil(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=db.DEFAULT_DB)
    ap.add_argument("--batch", action="append", help="only these batches (repeatable)")
    ap.add_argument("--shuffles", type=int, default=1)
    ap.add_argument("--no-pairs", action="store_true", help="skip the head-to-head table")
    ap.add_argument("--fit", action="store_true", help="also the all-games Plackett-Luce fit (order-free), next to "
                    "OpenSkill, with bootstrap intervals (--boots resamples)")
    ap.add_argument("--boots", type=int, default=200)
    ap.add_argument("--vs", help="comma-separated opponent set, e.g. heuristic,heuristic,random")
    ap.add_argument("--baseline", default="", help="name prefix of the baseline players for --vs tests, e.g. llm:")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--include-humans", action="store_true",
                    help="keep games with a human seat (left out by default: not reproducible, not for the paper)")
    ap.add_argument("--include-unreproducible", action="store_true",
                    help="keep games with a player marked unreproducible (e.g. claude-code:...:unreproducible=true)")
    ap.add_argument("--exclude-kind", action="append", default=[], help="also leave out games with this player kind "
                    "(random, heuristic, value, llm, claude-code); repeatable")
    ap.add_argument("--power", help="p1,p2: games per arm to detect win rate p1 > p2 (no database needed)")
    ap.add_argument("--tests", type=int, default=1, help="number of hypotheses, for --power")
    a = ap.parse_args()

    if a.power:
        p1, p2 = (float(x) for x in a.power.split(","))
        print(f"{power_n(p1, p2, a.tests, a.alpha)} games per player to detect {p1:.0%} > {p2:.0%} with 80% power "
              f"at alpha {a.alpha}/{a.tests} (one-sided)")
        return

    excluded = set(a.exclude_kind) | (set() if a.include_humans else {"human"})
    games = load_games(db.connect(a.db), a.batch, tuple(excluded), a.include_unreproducible)
    if not games:
        sys.exit("no finished games in the database yet")
    summary(games, a.shuffles)
    if a.fit:
        pl_table(games, a.shuffles, a.boots)
    if not a.no_pairs:
        head_to_head(games, a.alpha)
    if a.vs:
        versus(games, [s.strip() for s in a.vs.split(",") if s.strip()], a.baseline, a.alpha)


if __name__ == "__main__":
    main()
