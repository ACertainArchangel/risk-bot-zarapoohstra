# Final project for EECE 5644. 

## BUGS!!! AAAAH! BUGS EVERYWHERE!!! GET! THEM! OOOOOOOFFF!

None known right now. Fixed:

- Territory cards: one card per territory plus 2 wilds, and +2 armies on an owned territory shown on a traded card (at most once per turn, as in the printed rules). Behind `territory_cards=False` on `GameHighLevel` / `GameState` / `new_game`.
- Forced trades: starting a turn with 5+ cards trades down to 4 or fewer (armies go to the reinforcement pool). Eliminating someone and reaching 6+ cards trades immediately; the attacker then places those armies in a short mid-attack reinforcement phase (humans and bots alike), moves into the conquered territory, and keeps attacking.
- Fortify now needs a chain of your own territories between origin and destination.
- Search: branch and bound replaces the all-subsets loop in `best_conquest`, plus a best-first search for single targets and an "Any" mode. Exact dominance pruning (a leg that took a subset of another's territories, ending in the same place with the same goal coverage and stochastically more armies, wins) and probability floors tried from high to low keep continent sweeps fast. Past `budget` legs (100+ army stacks on open boards) the listing falls back to a per-source beam search, which stopped a 9 GB / 150 s blowup. `board_features` takes about 20 ms on a median board (90th percentile ~0.2 s, up to a few seconds with very big stacks): the six post-continent-sweep hypothetical boards were cut (82% of the vector, now 1,414 floats; the sweep probabilities stay), searches share a per-call memo of leg distributions, and int-vs-int odds are cached. Results no longer depend on Python's hash seed (they did when a node budget bound or plans tied).
- `ArmyDistribution.attack` handles stacks past the conquest table's 255 cap: the extra armies come along without fighting.

## Things to add thereafter (roadmap):

Chat feature on human board: built (`riskgamelib/chat.py`, the "Table talk" panel). Agents can use `post_chat` / `chat_history` / `new_chat` and override `on_chat`. Still needs someone to try it in a real browser.

Huristic agent (place troops on your most exposed by ratio with any bordering enemy one at a time; attack all places where you are expected more than 70% to either conquer or where you are expected defeat more troops than you loose. When no card has been captured drop attack conquor probability to 40%. During move phase always move max from most populated interior to most exposed border by ratio. Auto trade; place with same rules as reinforce.)

LLM agent

TradML Agent-A
MLP agent
TD(λ) (offline λ-returns, train with minibatches. not traces cus post-hoc interperetability) script for Model A training and MLP agent (Adam for both). Share a reward of 0.4 based on (share proportional to) army share squared at a round cap of 200 but ideally they won't reach that or will stop reaching it.

TradML Agent-B
scikit-tree oblique trees agent (TradML Agent-C).
FVI loop for TradML-B and oblique trees. Share a reward of 0.4 based on (share proportional to) army share squared at a round cap of 200 but ideally they won't reach that or will stop reaching it.

Full tournaments and evals with OpenSkill; power analysis to test each hypothesis that each of our agents wins more often than not compared to all LLMs against the same opponents given the opponents are (various combos of non-human-agents). Use holm correction since we will have a LOT of hypotheses.

Write report

Have fun fighting our risk robots and include observations in an appendix that doesn't matter for the headline result but still can be fun or interesting.

## What this is

Will put more stuff here later.

## AI Note

Temp dev note: This is a reminder to make all AI assisted commits end in [AI assisted commit] so in the final paper we can specifically list what we used any LLM's for. Previous policy was that it should be zero for anything ML-related but given I am not recieving any assistance from a partner and expected to, the professor said I could use AI or "whatever I need to to get reasonable results in three days" so I'mma start using it left right and center.
