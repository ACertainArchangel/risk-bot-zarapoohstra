"""A human player in the browser. HumanAgent(player).loop() blocks until that player's turn is over.

The page (human_ui.html) polls GET /state for the map and sends clicks/buttons to POST /action.
Actions are queued and run by loop() on the main loop's thread, so only the main loop ever changes the game.
Chat is the exception: POST /chat {"text": ..., "to": <player_id or null>} goes straight into the (thread-safe)
game.chat log, so the human can talk (publicly, or privately to one player) while the bots are moving, and
GET /state?chat_since=<last id> hands back the messages the page hasn't shown yet: public ones plus DMs to or
from the human, never other players' DMs.
"""
import json
import queue
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from .agent import Agent

from riskgamelib.highlevel import GamePhase, PlayerHighLevel
from riskgamelib.render import INK, player_colors

PAGE = Path(__file__).with_name("human_ui.html")
CARD_DRAW = re.compile(r"(.+) receives a (\w+) card$")


def save_game_log(game, name: str = "game") -> str:
    """Write the whole game log (every placement, roll and move) to runs/games/<timestamp>_<name>.log."""
    folder = Path(__file__).resolve().parent.parent / "runs" / "games"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}.log"
    path.write_text("\n".join(game.game.game_log) + "\n")
    print(f"Game log saved to {path}", flush=True)
    return str(path)


def hold_page(prompt: str = "Game over. Press Enter to quit.", seconds: int = 3600):
    """Keep the process (and so the page's server) up after the game so the final board stays visible: until Enter,
    or, with no terminal (started in the background), for `seconds` or until Ctrl-C / kill."""
    try:
        input(prompt)
    except EOFError:
        print(f"\n(no terminal: the page stays up for {seconds // 60} minutes; Ctrl-C or kill to quit)", flush=True)
        try:
            time.sleep(seconds)
        except KeyboardInterrupt:
            pass
    except KeyboardInterrupt:
        pass


class HumanAgent(Agent):
    def __init__(self, player: PlayerHighLevel, port: int = 8000, open_browser: bool = True):
        super().__init__(player)

        self.actions = queue.Queue()  # (action dict, reply queue) from the page
        self.message = ""
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the terminal quiet
                pass

            def _send(self, body, content_type="application/json", status=200):
                data = body if isinstance(body, bytes) else body.encode()
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/":
                    self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/state":
                    query = parse_qs(url.query)
                    hover = query.get("hover", ["1"])[0] != "0"
                    reveal = query.get("reveal", ["0"])[0] == "1"
                    all_dms = query.get("dms", ["0"])[0] == "1"
                    try:
                        chat_since = int(query.get("chat_since", ["0"])[0])
                    except ValueError:
                        chat_since = 0
                    self._send(json.dumps(agent.state(hover=hover, reveal=reveal, chat_since=chat_since, all_dms=all_dms)))
                else:
                    self._send("not found", "text/plain", 404)

            def do_POST(self):
                if self.path not in ("/action", "/chat"):
                    return self._send("not found", "text/plain", 404)
                action = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/chat":  # any time, not just on our turn, and not through the action queue
                    ok, message = agent.chat_from_page(action.get("text", ""), action.get("to"))
                    return self._send(json.dumps({"ok": ok, "message": message}))
                if not agent.my_turn():
                    return self._send(json.dumps({"ok": False, "message": "It's not your turn"}))
                reply = queue.Queue()
                agent.actions.put((action, reply))
                try:
                    ok, message = reply.get(timeout=30)
                except queue.Empty:
                    ok, message = False, "The game didn't answer"
                self._send(json.dumps({"ok": ok, "message": message}))

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{port}/"
        print(f"{self._announce()} at {self.url}")
        if open_browser:
            webbrowser.open_new_tab(self.url)

    def _announce(self) -> str:
        return f"{self.player.name} plays"

    def shutdown(self, linger: float = 15.0):
        """Keep the final board up for `linger` seconds, then free the port (for the next game)."""
        import time
        time.sleep(linger)
        self.server.shutdown()
        self.server.server_close()

    def loop(self):
        """Play this player's turn from the browser; returns once the turn (or the game) is over."""
        while self.my_turn():
            action, reply = self.actions.get()
            try:
                ok, message = self._do(action)
            except Exception as e:  # bad input from the page shouldn't kill the game
                ok, message = False, f"{type(e).__name__}: {e}"
            self.message = message
            reply.put((ok, message))

    def _do(self, action) -> tuple:
        p, kind = self.player, action.get("type")
        if kind == "place":
            result = p.place_armies(action["territory"], int(action.get("count", 1)))
        elif kind == "trade":
            ok, traded = p.trade_cards() or (False, [])
            return ok, "; ".join(traded) if ok else "No set of cards to trade"
        elif kind == "attack":
            src = self.game.game.territory_manager.get_territory(action["from"])
            dice = action.get("dice") # Optional: fewer dice than the most allowed; clamped to 1..max
            if dice is not None and src is not None:
                from riskgamelib.game.combat import CombatEngine
                dice = max(1, min(int(dice), CombatEngine.get_attacker_dice_count(src.army_count)))
            result = p.attack(action["from"], action["to"], num_dice=dice)
            if result and result[0]:
                roll = result[2]
                text = (f"You rolled {roll.attacker_dice}, they rolled {roll.defender_dice}: "
                        f"you lost {roll.attacker_losses}, they lost {roll.defender_losses}")
                return True, text + (". Conquered!" if roll.territory_conquered else "")
        elif kind == "move_in":
            result = p.move_in(int(action["armies"]))
        elif kind == "fortify":
            result = p.fortify(action["from"], action["to"], int(action["armies"]))
        elif kind == "end_phase":
            result = p.end_phase()
        else:
            return False, f"Unknown action {kind!r}"
        if result is None:
            return False, f"Can't {kind.replace('_', ' ')} during {self.game.game_phase.name.lower().replace('_', ' ')}"
        return bool(result[0]), str(result[1])

    def log(self, limit: int = 200, reveal: bool = False) -> list:
        """Recent game log lines without timestamps, hiding which card other players drew unless reveal."""
        lines = []
        for line in self.game.game_log[-limit:]:
            line = " · ".join(part.strip() for part in line.split("] ", 1)[-1].strip().splitlines())  # battles are multi-line
            drew = CARD_DRAW.match(line)
            if drew and drew.group(1) != self.player.name and not reveal:
                line = f"{drew.group(1)} receives a card"
            lines.append(line)
        return lines

    def chat_from_page(self, text, to=None) -> tuple:
        """POST /chat: public message if to is empty, else a DM to player id `to`. Returns (ok, error message)."""
        text = str(text or "").strip()
        if not text:
            return False, "Type a message first"
        if not to:
            return (True, "") if self.post_chat(text) else (False, "Type a message first")
        to = str(to)
        if to == self.player.player_id:
            return False, "You can't send a private message to yourself"
        if to not in self.game.game.players:
            return False, "No such player"
        return (True, "") if self.send_private(to, text) else (False, "Couldn't send the private message")

    def chat(self, since: int = 0, all_dms: bool = False) -> list:
        """Chat messages the human may see with id > since, with the sender's (and recipient's) map colour.
        all_dms (the page's developer checkbox): every message, other players' private messages included."""
        colors = player_colors(self.game.game)
        messages = self.game.chat_history(since=since) if all_dms else self.chat_history(since=since)
        return [dict(m, color=colors.get(m["player_id"], INK), to_color=colors.get(m["to"], INK) if m.get("to") else None)
                for m in messages]

    def chat_players(self) -> list:
        """The other players, for the page's recipient picker."""
        colors = player_colors(self.game.game)
        return [{"id": pl.player_id, "name": pl.name, "color": colors.get(pl.player_id, INK), "eliminated": pl.is_eliminated}
                for pl in self.game.players if pl.player_id != self.player.player_id]

    def state(self, hover: bool = True, reveal: bool = False, chat_since: int = 0, all_dms: bool = False) -> dict:
        """Everything the page needs. Called from the server thread, so it only reads the game.
        reveal adds every player's cards and all_dms every private message (the page's developer checkboxes);
        chat_since is the last chat id the page has."""
        g, p = self.game, self.player
        html = None
        for _ in range(3):  # the main loop may be halfway through a move on the other thread; just try again
            try:
                html = g.render_html(map_only=True, show_last_move=True, hover=hover, clickable=True)
                break
            except Exception:
                pass
        pending = g.pending_move_in
        winner = next((pl.name for pl in g.players if not pl.is_eliminated), None) if g.game_phase == GamePhase.GAME_OVER else None
        return {
            "map": html,
            "me": p.name,
            "current": g.current_player.name,
            "my_turn": self.my_turn(),
            "phase": g.game_phase.name,
            "turn": g.turn_number,
            "armies_to_place": p.army_count,
            "mid_attack": g.game.attack_reinforcement is not None, # Placing a forced trade's armies after an elimination
            "cards": list(p.cards),
            "my_territories": list(p.territories),
            "armies": {name: t.army_count for name, t in g.territory_manager.territories.items()},
            "move_in": {k: pending[k] for k in ("from", "to", "min", "max")} if pending else None,
            "winner": winner,
            "message": self.message,
            "log": self.log(reveal=reveal),
            "all_cards": [{"name": pl.name, "cards": list(pl.cards)} for pl in g.players] if reveal else None,
            # How many cards everyone else holds (public at the table; which cards stays hidden unless reveal)
            "card_counts": [{"name": pl.name, "count": len(pl.cards)} for pl in g.players
                            if pl.player_id != p.player_id and not pl.is_eliminated],
            "chat": self.chat(chat_since, all_dms),
            "me_id": p.player_id,
            "players": self.chat_players(),
        }


class SpectatorAgent(HumanAgent):
    """A read-only page for watching a game nobody is playing in the browser: the same map and log, plus every
    player's cards and every chat message (DMs included). It takes no actions and can't chat. Seated on any player
    only to reach the game; it is not added to the turn loop."""

    def __init__(self, game, port: int = 8000, open_browser: bool = True):
        super().__init__(game.players[0], port=port, open_browser=open_browser)

    def _announce(self) -> str:
        return "Watch the game"

    def loop(self):
        raise RuntimeError("SpectatorAgent doesn't play; don't seat it in the turn loop")

    def my_turn(self) -> bool:
        return False

    def chat_from_page(self, text, to=None) -> tuple:
        return False, "Spectators can't chat"

    def chat(self, since: int = 0, all_dms: bool = True) -> list:
        colors = player_colors(self.game.game)
        return [dict(m, color=colors.get(m["player_id"], INK), to_color=colors.get(m["to"], INK) if m.get("to") else None)
                for m in self.game.chat_history(since=since)]  # viewer=None: everything

    def state(self, hover: bool = True, reveal: bool = False, chat_since: int = 0, all_dms: bool = True) -> dict:
        s = super().state(hover=hover, reveal=True, chat_since=chat_since, all_dms=True)
        s.update(spectator=True, me="Spectator", me_id=None, cards=[], my_territories=[], armies_to_place=0,
                 move_in=None, players=[])
        return s
