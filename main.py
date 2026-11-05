from riskgamelib.highlevel import *
import pprint
import random as rand

game = HighLevelGame(4)

players = game.players

print("\nBefore Setup:\n")
pprint.pp(players[0].get_game_features())

while game.game_phase==GamePhase.SETUP:
    if (player:=game.current_player).army_count>0:
        controled_territories = player.territories
        rand_terriroty = rand.choice(controled_territories)
        player.place_armies(rand_terriroty, 1)

print("\nAfter Setup:\n")
pprint.pp(players[0].get_game_features())

player = game.current_player



print("\nAfter First Turn:\n")
pprint.pp(players[0].get_game_features())