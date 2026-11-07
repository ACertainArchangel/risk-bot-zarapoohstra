# Final project for EECE 5644. 

## BUGS!!! AAAAH! BUGS EVERYWHERE!!! GET! THEM! OOOOOOOFFF!

I noticed cards are only one of the four types (infantry, cavilry, artillary, wild) and don't have territories on them or grant special +2 bonuses. I chose not to patch this in the core game but could later on. To any contributor reading this; it would be much appreciated if you could enable this behavior, gating it behind a default-off flag for now.

Another todo task would be making auto trade and place on eliminate bringing to 6+ cards like in normal risk. Also start with 5+ = forced auto trade.

Another fix: logs should be noped out when we deepcopy a game for dry runs so it doesn't take ages.

Realising fortify doesn't inforce a topological connection between origin and destination territories!!!!!

## Features

Missing features: 
    Per player:
        best probability to win per continent/worst probability to lose per continent (replaces the current global best/worst).

        best_rampage_expected_conquests (expected conquests for best rampage path)
        best_rampage_completion_probability

        enemy_rampage_expected_conquests (max of expected conquests for best rampage path of any enemy acting maliciously against you specifically)

        insertcontinent_sweep_probability (best probability you could sweep the continent) # It's okay that this will be zero most of the time

        insertcontinent_disrupt_probability (best probability you could break through and take one of a complete continent; 0 if not completed by anyone or if completed by you)

        insertcontinent_disrupted_probability (worst probability someone_else could break through and take one of this player's complete continent; 0 if not completed by you) (max over opponents AND another feature of specifically the next player)

        post_insertcontinent_rampage_feature_subset # It's okay that this will be unchanged most of the time. post-sweep = board assuming success

        post_own_optimal_rampage_feature_subset # Where optimal means the rampage that generated best_rampage_expected_conquests. Assume success.

Where this subset includes:
    Per player:
        insertcontinent_disrupt_probabilities
        distance_to_completing_insertcontinent
        border_surface_area
        territories
        front_line_army_ratio_average_totals
        front_line_army_ratio_average
        army_share
        eliminated
        interior_army_fraction
        worst_front_line_defense_lose_prob
        best_front_line_attack_win_prob
        second_line_ratio_average
        second_line_ratio_totals
        income
        cards_held (eg. one strong opponent with two weak ones where one has 4 cards that you need to beat the strong one and you can only wipe out one of the weak ones)
        insertcontinent_disrupted_probability
    strongest_opponent_by_territories_idx
    strongest_opponent_by_troop_count_idx
    average_of_opponent_features

## Things to add thereafter (roadmap):

Agent ABC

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

Temp dev note: This is a reminder to make all AI assisted commits end in [AI assisted commit] so in the final paper we can specifically list what we used any LLM's for. Should be zero for anything ML-related.
