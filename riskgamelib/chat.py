"""Table talk between players (humans in the browser and bots/LLMs in Python): public messages plus
private (direct) messages between two players.

GameHighLevel owns one ChatLog as game.chat; use it through PlayerHighLevel.post_chat / send_private /
chat_history (or the same methods on Agent). Deliberately NOT on GameState: that gets deep-copied for every
hypothetical board, and the chat isn't part of the rules. There is also an older, separate inbox system
(GameState.notepad_manager, PlayerHighLevel.send_message / read_messages); it is unrelated to this file.

Visibility: a message with to=None is public. A message with to=<player_id> is a DM, visible only to its
sender and its recipient. history(viewer=None) returns everything (admin/debug); history(viewer=pid) returns
what that player may see. Message ids are global (shared by public messages and DMs) and increasing, so a
player's view of the ids has gaps where other people's DMs went.
"""
from __future__ import annotations
import threading
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Callable, List, Optional, Tuple

MAX_CHAT_LENGTH = 500  # characters per message; longer text is cut


@dataclass(frozen=True)
class ChatMessage:
    id: int                   # 1, 2, 3, ... in posting order (all messages); pass the last one you saw as `since`
    player_id: Optional[str]  # None for messages from the game itself
    name: str                 # sender's display name ("Game" when player_id is None)
    text: str
    turn: int                 # GameState.turn_number when it was posted
    phase: str                # GamePhase name when it was posted
    timestamp: str            # ISO 8601, local time, seconds
    to: Optional[str] = None       # recipient's player_id for a private message; None = everyone
    to_name: Optional[str] = None  # recipient's display name (None for public messages)

    def to_dict(self) -> dict:
        return asdict(self)

    def visible_to(self, viewer: Optional[str]) -> bool:
        """Whether viewer (a player_id; None = admin, sees everything) may see this message."""
        return viewer is None or self.to is None or viewer == self.to or viewer == self.player_id


def visible_to(message: dict, viewer: Optional[str]) -> bool:
    """ChatMessage.visible_to for a message dict."""
    to = message.get("to")
    return viewer is None or to is None or viewer == to or viewer == message.get("player_id")


class ChatLog:
    """Thread-safe, append-only list of ChatMessages plus listeners that hear about each new one.

    The browser posts from the web server's thread while the main loop runs the bots, hence the lock.
    """

    def __init__(self):
        self._messages: List[ChatMessage] = []
        self._listeners: List[Tuple[Callable[[dict], None], Optional[str]]] = []  # (listener, viewer)
        self._lock = threading.Lock()

    def __deepcopy__(self, memo):
        # Dry runs deep-copy the whole GameHighLevel; hypothetical boards share the one real chat
        # (copying it would copy every listener, i.e. every agent and the human's web server).
        return self

    def __len__(self):
        return len(self._messages)

    def add(self, player_id: Optional[str], name: str, text: str, turn: int, phase: str,
            to: Optional[str] = None, to_name: Optional[str] = None) -> Optional[dict]:
        """Append a message (private to player `to` if given) and tell the listeners allowed to see it.
        Returns it as a dict, or None if text is blank. Validating `to` is the caller's job (GameHighLevel)."""
        text = str(text).strip()[:MAX_CHAT_LENGTH]
        if not text:
            return None
        with self._lock:
            message = ChatMessage(len(self._messages) + 1, player_id, name, text, turn, phase,
                                  datetime.now().isoformat(timespec="seconds"),
                                  to, (to_name if to_name is not None else to) if to is not None else None)
            self._messages.append(message)
            listeners = [listener for listener, viewer in self._listeners if message.visible_to(viewer)]
        data = message.to_dict()
        for listener in listeners:  # outside the lock so a listener may post a reply
            try:
                listener(dict(data))
            except Exception as e:  # one broken agent shouldn't stop the message reaching the others
                print(f"chat listener {listener!r} failed: {type(e).__name__}: {e}")
        return data

    def history(self, since: Optional[int] = None, limit: Optional[int] = None,
                viewer: Optional[str] = None) -> List[dict]:
        """Messages with id > since (all if None) that viewer may see (viewer=None: all of them),
        oldest first, at most the last `limit` of those."""
        with self._lock:
            messages = self._messages[max(int(since or 0), 0):]  # ids are 1-based list positions
        if viewer is not None:
            messages = [m for m in messages if m.visible_to(viewer)]
        if limit is not None:
            messages = messages[-limit:] if limit > 0 else []
        return [m.to_dict() for m in messages]

    def subscribe(self, listener: Callable[[dict], None], viewer: Optional[str] = None) -> None:
        """Call listener(message_dict) after every new message viewer may see (viewer=None: every message),
        on whichever thread posted it."""
        with self._lock:
            self._listeners.append((listener, viewer))

    def unsubscribe(self, listener: Callable[[dict], None]) -> None:
        with self._lock:
            self._listeners = [(l, v) for l, v in self._listeners if l != listener]
