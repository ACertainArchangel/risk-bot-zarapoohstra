riskgamelib is a stripped down python module that runs on a modified version of the logic of AndreasThinks/ai-at-risk. It is intended to provide a high-level way to manage risk games programatically, and to make optional/external many expensive features like fastapi, LLM API management, persistance, and rendering to a map.

## Install

Requires Python 3.11+ and numpy (installed automatically).

From GitHub:

```bash
pip install git+https://github.com/ACertainArchangel/riskgamelib.git
```

From a clone, for development:

```bash
git clone https://github.com/ACertainArchangel/riskgamelib.git
cd riskgamelib
pip install -e .
```

## Examples

### Create a game, finish setup, play a turn as first player, print features, get dry run combat probabilities on the first combat (what more could you possibly want to do)

```python
from riskgamelib.highlevel import *
from pprint import pp
import random as rand
import webbrowser
from pathlib import Path

game = GameHighLevel(4)

players = game.players

print(game.current_player.name)

print("\nBefore Setup:\n")
pp(players[0].get_game_features())

while game.game_phase==GamePhase.SETUP:
    player = game.current_player
    possible_placements = player.get_possible_moves()
    player.place_armies(rand.choice(tuple(possible_placements)), 1)

print("\nAfter Setup:\n")
pp(players[0].get_game_features())

player = game.current_player

has_printed_an_expectation = False
while game.current_player==player:
    if game.game_phase!=GamePhase.ATTACK:
        try:
            possible_moves = tuple(player.get_possible_moves())
            move = rand.choice(possible_moves)
            move_lambda = player.move_to_func(move)
            print(game.game_phase, move)
            move_lambda()
        except:
            player.end_phase()
    else:
        try:
            if rand.randint(1, 10)!=10:
                possible_moves = tuple(player.get_possible_moves())
                move = rand.choice(possible_moves)
                move_lambda = player.move_to_func(move)
                print(game.game_phase, move)

                if not has_printed_an_expectation:
                    print("\nProbabilities before first attack:\n")
                    move_lambda_dry = player.move_to_func(move, dry_run=True)
                    for obj in move_lambda_dry():
                        pp(obj)
                        print()
                    has_printed_an_expectation=True

                move_lambda()
            else:
                assert player.end_phase(specific_phase=GamePhase.ATTACK)
        except:
            assert player.end_phase(specific_phase=GamePhase.ATTACK)

print("\nAfter First Turn:\n")
pp(players[0].get_game_features())

print(game.current_player.name)

map_path = Path("saved_map_renders/example_map_render.html").resolve()
map_path.parent.mkdir(parents=True, exist_ok=True)
game.render_html(path=map_path, show_last_move=True, hover=True, map_only=False) # Map only defaults to false anyway
webbrowser.open_new_tab(map_path.as_uri())

```

## License

MIT; see [LICENSE](LICENSE). riskgamelib is adapted from [AndreasThinks/ai-at-risk](https://github.com/AndreasThinks/ai-at-risk) (MIT, Copyright (c) 2025 Andreas Varotsis).
