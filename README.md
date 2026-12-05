# Final project for EECE 5644. 

## BUGS!!! AAAAH! BUGS EVERYWHERE!!! GET! THEM! OOOOOOOFFF!

I noticed cards are only one of the four types (infantry, cavilry, artillary, wild) and don't have territories on them or grant special +2 bonuses. I chose not to patch this in the core game but could later on. To any contributor reading this; it would be much appreciated if you could enable this behavior, gating it behind a default-off flag for now.

Another todo task would be making auto trade and place on eliminate bringing to 6+ cards like in normal risk. Also start with 5+ = forced auto trade.

Realising fortify doesn't inforce a topological connection between origin and destination territories!!!!!

Search SUCKS. TOO MUCH TIME. Branch and bound or DFS needed. Badly.

## Things to add thereafter (roadmap):

Chat feature on human board

Greedy agent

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
