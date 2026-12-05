from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from riskgamelib.highlevel import GamePhase, PlayerHighLevel

class Agent(ABC):
    def __init__(self, player: PlayerHighLevel):
        self.player = player
        self.game = player.game
        self._chat_seen = 0  # id of the last chat message new_chat() handed out
        self.game.chat.subscribe(self._hear, viewer=player.player_id)  # only messages this player may see

    @abstractmethod
    def loop(self):
        """Play until it's no longer this player's turn or the game is over, then return."""
        ...

    def my_turn(self) -> bool:
        """Whether it is currently this agent's turn."""
        return self.player.is_my_turn() and self.game.game_phase != GamePhase.GAME_OVER

    # ---- Table chat (riskgamelib/chat.py): public messages everyone (and the browser) sees, plus private DMs ----

    def post_chat(self, text: str) -> Optional[Dict]:
        """Say something to the table. Works on anyone's turn. Returns the message dict, or None if blank."""
        return self.player.post_chat(text)

    def send_private(self, to_player_id: str, text: str) -> Optional[Dict]:
        """Private message only to_player_id (and you) will see. Works on anyone's turn.
        Returns the message dict, or None if text is blank, to_player_id is unknown, or it is yourself."""
        return self.player.send_private(to_player_id, text)

    def chat_history(self, since: Optional[int] = None, limit: Optional[int] = None) -> List[Dict]:
        """Messages this agent may see (public + DMs sent by or to it) with id > since (all if None): dicts with
        id, player_id, name, text, turn, phase, timestamp, to, to_name (to/to_name are None when public)."""
        return self.player.chat_history(since, limit)

    def new_chat(self) -> List[Dict]:
        """Messages posted since the last call (own messages included), for pulling the chat inside loop()."""
        messages = self.chat_history(since=self._chat_seen)
        if messages:
            self._chat_seen = messages[-1]["id"]
        return messages

    def on_chat(self, message: Dict) -> None:
        """Optional hook: called with each new message from someone else that this agent may see, i.e. public
        messages and DMs sent to it (message["to"] == self.player.player_id). Does nothing by default.

        It runs on the poster's thread: the web server's thread for the human, otherwise the main loop
        (possibly in the middle of another player's turn). So keep it quick and don't make moves from it;
        stash the message (or use new_chat() in loop()) and reply when convenient. Calling post_chat or
        send_private is fine.
        """

    def _hear(self, message: Dict) -> None:
        # The ChatLog already drops DMs between other players (subscribed with viewer=our id); check again anyway.
        me = self.player.player_id
        if message["player_id"] != me and message.get("to") in (None, me):
            self.on_chat(message)
