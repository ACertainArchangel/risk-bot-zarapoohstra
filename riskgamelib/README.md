riskgamelib is a stripped down python module that runs on the logic of AndreasThinks/ai-at-risk. It is intended to provide a high-level way to manage risk games programatically, and to make optional/external many expensive features like fastapi, LLM API management, persistance, and rendering to a map.

## Install

```bash
pip install -e riskgamelib
```

## Examples

### Create a game

```python
import riskgamelib as rg

game = rg.new_game(num_players=2)
ok, alice, msg = game.add_player("Alice")
ok, bob, msg = game.add_player("Bob")   # setup starts once the game is full
print(game.game_phase)                   # GamePhase.SETUP
```

### Finish setup

Territories are dealt automatically; players then take turns placing one army at a time.

```python
from riskgamelib import GamePhase

tm = game.territory_manager
while game.game_phase == GamePhase.SETUP:
    player = game.get_current_player()
    territory = tm.get_territories_by_owner(player.player_id)[0]
    game.place_armies(player.player_id, territory.name, 1)
```

### Play a turn

```python
pid = game.get_current_player().player_id
print(game.get_available_actions(pid))   # ['place_armies'] (+ 'trade_cards' with 3+ cards)

# Reinforce: put every new army on one territory
mine = tm.get_territories_by_owner(pid)
strongest = max(mine, key=lambda t: t.army_count)
game.place_armies(pid, strongest.name, game.players[pid].army_count)

# Attack a neighbour you don't own
game.start_attack_phase(pid)
for target in strongest.adjacent_territories:
    if not tm.get_territory(target).is_owned_by(pid) and strongest.army_count > 1:
        ok, msg, result = game.attack_territory(pid, strongest.name, target)
        print(msg, result.attacker_dice, result.defender_dice)
        break

# A conquest with armies to spare enters the move-in phase: choose how many occupy it
if game.game_phase == GamePhase.MOVE_IN:
    pending = game.pending_move_in       # {'from', 'to', 'min', 'max'}
    game.move_in(pid, pending['max'])    # anything from min to max (all but one)

# Fortify (optional), then end the turn
game.start_fortify_phase(pid)
ok, msg = game.end_turn(pid)
print(msg)                               # Turn ended. Next player: ...
```

Every action returns `(success, message, ...)` instead of raising, so check `ok` when driving the game from a bot.

### Combat and board data

```python
from riskgamelib import CombatEngine, continents

result = CombatEngine.conduct_battle(attacking_armies=10, defending_armies=4)
print(result.attacker_losses, result.defender_losses)

print(continents["Australia"])           # {'territories': [...], 'bonus': 2}
print(tm.get_territory("Alaska").adjacent_territories)
```
