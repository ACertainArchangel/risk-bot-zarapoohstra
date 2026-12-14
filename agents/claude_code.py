"""An LLMAgent whose "model" is a Claude Code session (or anyone at a terminal) instead of a chat-completions API.

Every prompt LLMAgent would send to the API is parked on a small local HTTP bridge; the game waits until a reply
comes back through it. So the whole LLM harness (prompts, reply validation and retries, fallbacks, table talk,
notes) is reused unchanged, only the transport differs.

Bridge (127.0.0.1:<port>, default 8765). It explains itself, so a fresh session only needs to be told
"fetch http://127.0.0.1:8765/ and follow the instructions it returns":
- GET / (or /instructions): plain-text instructions for taking the seat, then the game's rules.
- GET /wait?timeout=S[&system=1]: blocks up to S seconds for a pending prompt. Returns JSON
  {"id": n, "messages": [...non-system messages...], "system": "..." (only with system=1), "game_over": bool,
  "eliminated": bool, "instructions": "..."} or {"id": null, ...} on timeout. "eliminated" means this player is
  out: no more prompts will come, though the game itself may go on. "instructions" always says what to do next;
  the rules ("system") also come with the first prompt, whatever the query says.
- POST /reply {"id": n, "content": "<reply text, the JSON object the prompt asks for>"}: answers prompt n.
cc_play.py (repo root) wraps both for the command line.

No reply within reply_timeout seconds -> that decision falls back to the heuristic, like a dead API would.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Tuple
from urllib.parse import parse_qs, urlparse

from .llm import LLMAgent


def session_prompt(port: int = 8765, root: Optional[str] = None) -> str:
    """What to paste into a fresh Claude Code session to have it take this seat. It asks the session not to read
    the project, so its play stays comparable with any other cold session's."""
    import os
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return (f"You are taking a seat in a 4-player Risk game through a local bridge. In {root!r}, run\n"
            f"  python3 cc_play.py wait --system --port {port}\n"
            f"Read the rules and the decision it prints, then answer with\n"
            f"  python3 cc_play.py reply <PROMPT ID> '<the JSON object the prompt asks for>' --port {port}\n"
            f"and run `python3 cc_play.py wait --port {port}` for the next decision (the rules only need reading "
            f"once). Keep going until it prints GAME OVER or ELIMINATED. A wait can block for minutes while other "
            f"players move; that is normal, just run it again if it times out. Play to maximise your score as the "
            f"rules define it. Do not open or search any files in that folder or elsewhere (source code, data, "
            f"logs): play only from what the prompts show you.")


class ClaudeCodeAgent(LLMAgent):
    def __init__(self, player, port: int = 8765, reply_timeout: float = 3600.0, **kwargs):
        kwargs.setdefault("model", "claude-code")
        kwargs.setdefault("max_calls_per_turn", 300)  # A person can take as many decisions as they like
        kwargs.setdefault("max_attack_decisions", 60)
        kwargs.setdefault("max_attempts", 3)
        kwargs.setdefault("talk_per_turn", 10)  # LLMAgent's default of 1 only offers chat on a turn's first decision
        super().__init__(player, **kwargs)
        self.reply_timeout = reply_timeout
        self._cond = threading.Condition()
        self._pending: Optional[dict] = None  # {"id", "messages"} while the game waits for a reply
        self._reply: Optional[str] = None
        self._next_id = 0
        self._rules_sent = False  # the first prompt served carries the rules even without ?system=1
        self.port = port
        self.game_over = False
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj, status=200):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                if url.path in ("/", "/instructions", "/rules"):
                    data = agent.instructions(full=True).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    return self.wfile.write(data)
                if url.path != "/wait":
                    return self._send({"error": "not found: GET / for instructions"}, 404)
                q = parse_qs(url.query)
                timeout = float(q.get("timeout", ["60"])[0])
                with agent._cond:
                    agent._cond.wait_for(lambda: agent._pending is not None or agent.game_over
                                         or agent.player.is_eliminated, timeout=timeout)
                    pending = agent._pending
                    out = {"id": None, "messages": [], "game_over": agent.game_over,
                           "eliminated": bool(agent.player.is_eliminated and pending is None)}
                    if pending is not None:
                        out["id"] = pending["id"]
                        out["messages"] = [m for m in pending["messages"] if m["role"] != "system"]
                        if q.get("system", ["0"])[0] == "1" or not agent._rules_sent:
                            agent._rules_sent = True
                            out["system"] = next((m["content"] for m in pending["messages"]
                                                  if m["role"] == "system"), "")
                    out["instructions"] = agent.next_step(out)
                self._send(out)

            def do_POST(self):
                if self.path != "/reply":
                    return self._send({"error": "not found"}, 404)
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with agent._cond:
                    if agent._pending is None or body.get("id") != agent._pending["id"]:
                        return self._send({"ok": False, "error": "No pending prompt with that id"})
                    agent._reply = str(body.get("content", ""))
                    agent._cond.notify_all()
                self._send({"ok": True})

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        print(f"{player.name} (Claude Code): tell a Claude Code session to fetch http://127.0.0.1:{port}/ "
              f"and follow the instructions it returns")

    def instructions(self, full: bool = True) -> str:
        """What a session needs to take this seat (GET /), followed by the rules when full."""
        base = f"http://127.0.0.1:{self.port}"
        text = (f"You are taking the seat of {self.player.name} in a 4-player Risk game, through a local HTTP bridge "
                f"at {base}. Use your shell (curl) for every request.\n\n"
                f"1. Get your next decision: curl -s '{base}/wait?timeout=60'\n"
                f"   It returns JSON. If \"id\" is null it isn't your decision yet (other players are moving): run "
                f"the same command again. A wait can block for up to a minute; that is normal.\n"
                f"   Otherwise \"messages\" hold the board and the decision to make (the first one also brings the "
                f"rules, as \"system\").\n"
                f"2. Answer it with the JSON object the prompt asks for, as a string in \"content\":\n"
                f"   curl -s -X POST {base}/reply -H 'Content-Type: application/json' "
                f"-d '{{\"id\": <id>, \"content\": \"<your JSON object, quotes escaped>\"}}'\n"
                f"   (python3 is easiest for the escaping: build the body with json.dumps and POST it with urllib.)\n"
                f"3. Go back to step 1. Stop when the reply says \"game_over\": true, or \"eliminated\": true (you "
                f"are out; the game may go on without you).\n\n"
                f"Play to maximise your score as the rules define it. Every \"/wait\" reply also carries "
                f"\"instructions\" saying what to do next. Do not open or search any files (source code, data, "
                f"logs): play only from what the bridge shows you.\n")
        if full:
            text += "\n==== RULES ====\n" + self._system_prompt + "\n"
        return text

    def next_step(self, out: dict) -> str:
        """The one-line "what now" in every /wait reply."""
        base = f"http://127.0.0.1:{self.port}"
        if out["game_over"]:
            return "The game is over. You can stop."
        if out["eliminated"]:
            return "You have been eliminated; no more decisions will come. You can stop."
        if out["id"] is None:
            return f"Not your decision yet: GET {base}/wait?timeout=60 again."
        return (f"Decide, then POST {base}/reply with JSON {{\"id\": {out['id']}, \"content\": \"<the JSON object the "
                f"prompt asks for, as a string>\"}}, then GET {base}/wait again. Full instructions: GET {base}/")

    def _chat(self, messages) -> Tuple[Optional[str], dict]:
        """Park the prompt on the bridge and wait for the reply (replaces the HTTP call to a chat API)."""
        self._calls_this_turn += 1
        self.stats["calls"] += 1
        t0 = time.monotonic()
        with self._cond:
            self._next_id += 1
            self._pending = {"id": self._next_id, "messages": messages}
            self._reply = None
            self._cond.notify_all()
            self._cond.wait_for(lambda: self._reply is not None, timeout=self.reply_timeout)
            reply, self._pending = self._reply, None
        meta = {"latency_s": round(time.monotonic() - t0, 3)}
        if reply is None:
            meta["error"] = f"No reply within {self.reply_timeout:.0f} s"
        return reply, meta

    def close(self):
        """Tell anyone waiting on the bridge that the game is over."""
        with self._cond:
            self.game_over = True
            self._cond.notify_all()

    def shutdown(self, linger: float = 3.0):
        """close(), give waiting clients `linger` seconds to hear it, then free the port (for the next game)."""
        self.close()
        time.sleep(linger)
        self._server.shutdown()
        self._server.server_close()
