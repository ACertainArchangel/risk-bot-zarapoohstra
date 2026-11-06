# Final project for EECE 5644. 

## BUGS!!! AAAAH! BUGS EVERYWHERE!!! GET! THEM! OOOOOOOFFF!

I noticed cards are only one of the four types (infantry, cavilry, artillary, wild) and don't have territories on them or grant special +2 bonuses. I chose not to patch this in the core game but could later on. To any contributor reading this; it would be much appreciated if you could enable this behavior, gating it behind a default-off flag for now.

Another todo task would be making card trading in/placement work on any phase because I think it glitches out right now (test and fix).

Another fix: logs should be noped out when we deepcopy a game for dry runs so it doesn't take ages.

Realising reinforce doesn't inforce a topological connection between origin and destination territories!!!!!

Missing features: best probability to win per continent/worst probability to lose per continent (replaces the current global best/worst).

## What this is

Will put more stuff here later.

## AI Note

Temp dev note: This is a reminder to make all AI assisted commits end in [AI assisted commit] so in the final paper we can specifically list what we used any LLM's for. Should be zero for anything ML-related.
