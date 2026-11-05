riskgamelib is a stripped down python module that runs on the logic of AndreasThinks/ai-at-risk. It is intended to provide a high-level way to manage risk games programatically, and to make optional/external many expensive features like fastapi, LLM API management, persistance, and rendering to a map.

## Install

```bash
pip install -e riskgamelib
```

## Examples

### Create a game, finish setup, and play a turn as first player

```python
from riskgamelib.highlevel import *

game = HighLevelGame(4)

players = game.players

print(players[0].get_features())

for player in players:

```