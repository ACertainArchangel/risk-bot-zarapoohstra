"""An LLMAgent whose "model" is a Claude Code session (or anyone at a terminal) instead of a chat-completions API.

Every prompt LLMAgent would send to the API is parked on a small local HTTP bridge; the game waits until a reply
comes back through it. So the whole LLM harness (prompts, reply validation and retries, fallbacks, table talk,
notes) is reused unchanged, only the transport differs.

Bridge (127.0.0.1:<port>, default 8765):
- GET /wait?timeout=S[&system=1]: blocks up to S seconds for a pending prompt. Returns JSON
  {"id": n, "messages": [...non-system messages...], "system": "..." (only with system=1), "game_over": bool,
  "eliminated": bool} or {"id": null, ...} on timeout. "eliminated" means this player is out: no more prompts
  will come, though the game itself may go on.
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
                if url.path != "/wait":
                    return self._send({"error": "not found"}, 404)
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
                        if q.get("system", ["0"])[0] == "1":
                            out["system"] = next((m["content"] for m in pending["messages"]
                                                  if m["role"] == "system"), "")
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
        print(f"{player.name} (Claude Code) takes prompts at http://127.0.0.1:{port}/wait")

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
