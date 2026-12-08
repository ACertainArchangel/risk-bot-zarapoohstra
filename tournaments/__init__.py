"""
Tournaments: play evaluation games between pinned agents, store every result in SQLite, rate with OpenSkill.

  python3 -m tournaments.run --players random heuristic mlp@latest oblique@latest --games 200 --workers 6
  python3 -m tournaments.run --lineup mlp@iter020 heuristic heuristic random --games 100
  python3 -m tournaments.ratings                       # OpenSkill table + head-to-head tests (Holm-corrected)
  python3 -m tournaments.ratings --vs heuristic,heuristic,random --baseline llm:

Player specs (also the player's name in the database):
  random | heuristic | heuristic:aggression=0.7,noise=0   built-in agents, optional constructor params
  <kind>@<tag> | <kind>@latest                          a value model snapshot, kind in linear/mlp/extratrees/oblique;
                                                        "latest" is resolved to the concrete tag when the run starts
  <kind>-lite@<tag>                                     the same from weights-lite/ (search-free feature set)
  <value spec>:top_k=8,temperature=0.1                  override the evaluation settings (top_k, temperature,
                                                        expectation, placement_chunks, battles, stages, packages,
                                                        follow_through); part of the name. battles/stages/packages add
                                                        attack candidates, follow_through re-rolls free rolls
  llm:<model>[:param=value,...]                         LLMAgent (OPENAI_BASE_URL / OPENAI_API_KEY from the env;
                                                        the key is never stored)
  human[:label][:port=8000]                             you, in the browser (opens a tab per game)
  claude-code[:label][:port=8765,talk=true]             a Claude Code session dialled in via cc_play.py; add
                                                        unreproducible=true for a session with extra context (it
                                                        has seen the source, earlier conversation): its games are
                                                        stored but left out of ratings unless --include-unreproducible

Interactive players (human, claude-code) sit in at most one game at a time; other games keep running on the other
workers. Two of them need different ports. In games with a human, random/heuristic act with --bot-delay seconds
between actions so you can follow; it changes pacing only, not play.

A value player is pinned to its snapshot by a hash of the weight files: reusing a name whose weights changed is an
error, so a rating always belongs to exactly one set of weights. Games run to the full 200-round cap (self-play
training stops at 60) and ranks for OpenSkill come from the finishing order: the winner first, survivors at the cap
by army share, then the eliminated, later elimination ranked higher.
"""
