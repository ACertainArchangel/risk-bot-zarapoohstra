"""An LLMAgent whose model is reached through the Claude Code CLI (`claude -p`), one stateless call per decision.

Same prompts, validation, retries and fallbacks as LLMAgent; only the transport differs. Each call runs with the
agent's own system prompt in place of Claude Code's, no tools, no MCP servers, no hooks or user settings and no
saved session, from a neutral
working directory (so no CLAUDE.md or project files leak in). Unlike claude_code.py (a live session behind a local
bridge), nothing here is interactive, so the tournament runner can seat it in parallel worker processes.

Fails loudly: if the CLI keeps erroring (usage limit, outage, logged out) for outage_wait seconds, the agent raises
ClaudeCLIUnavailable at the end of that turn, so the tournament runner records the game as failed. Without that,
LLMAgent's fallback would quietly play the rest of the game and it would be stored as one of the model's games.
The CLI's error text is kept in stats["cli_errors"] (last few).

Usage counts against whatever account the `claude` CLI is logged in to. Token counts and the CLI's list-price cost
are added to self.stats (prompt_tokens counts cache reads and writes too).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from typing import Optional, Tuple

from .llm import LLMAgent


class ClaudeCLIUnavailable(RuntimeError):
    pass


class ClaudeCLIAgent(LLMAgent):
    def __init__(self, player, model: str = "claude-sonnet-5-5", cli: str = "claude", call_timeout: float = 300.0,
                 outage_wait: float = 900.0, **kwargs):
        kwargs.setdefault("max_calls_per_turn", 300)  # Same budget as a Claude Code session in the seat
        kwargs.setdefault("max_attack_decisions", 60)
        kwargs.setdefault("max_attempts", 3)
        kwargs.setdefault("timeout", call_timeout)
        super().__init__(player, model=model, **kwargs)
        self.cli = cli
        self.outage_wait = outage_wait
        self.stats["cli_cost_usd"] = 0.0
        self.stats["cli_errors"] = []
        self._outage: Optional[str] = None
        self._cwd = tempfile.mkdtemp(prefix="risk-claude-cli-")

    @staticmethod
    def _flatten(messages) -> Tuple[str, str]:
        """(system, user text). A retry's history (reply, correction) is folded into the one user message."""
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        rest = [m for m in messages if m["role"] != "system"]
        if len(rest) == 1:
            return system, rest[0]["content"]
        parts = []
        for m in rest:
            parts.append(m["content"] if m["role"] == "user" else f"[Your previous reply]\n{m['content']}")
        return system, "\n\n".join(parts)

    def _chat(self, messages) -> Tuple[Optional[str], dict]:
        # Anything unexpected (a bug, a bad setting) also ends the game: LLMAgent.loop would otherwise catch it and
        # let the fallback play the seat silently
        try:
            return self._chat_cli(messages)
        except Exception as e:
            self._outage = self._outage or f"{type(e).__name__}: {e}"
            self.stats["cli_errors"] = (self.stats["cli_errors"] + [self._outage[:300]])[-5:]
            return None, {"error": self._outage}

    def _chat_cli(self, messages) -> Tuple[Optional[str], dict]:
        if self._outage:  # already given up: don't wait out outage_wait again for every decision left this turn
            return None, {"error": self._outage}
        self._calls_this_turn += 1
        self.stats["calls"] += 1
        system, user = self._flatten(messages)
        cmd = [self.cli, "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
               "--strict-mcp-config", "--no-session-persistence", "--output-format", "json",
               # No user/local settings: their hooks (e.g. desktop notifiers) would fire on every decision
               "--setting-sources", "project", "--settings", '{"disableAllHooks": true}']
        meta: dict = {"retries": 0}
        t0 = time.monotonic()
        last_err = None
        attempt = 0
        while True:
            try:
                proc = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout,
                                      cwd=self._cwd, env={**os.environ, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"})
                data = json.loads(proc.stdout) if proc.stdout.strip() else {}
                if proc.returncode != 0 or data.get("is_error") or "result" not in data:
                    raise RuntimeError(f"exit {proc.returncode}: {(data.get('result') or proc.stderr or proc.stdout)[:500]}")
                usage = data.get("usage") or {}
                pt = sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                      "cache_read_input_tokens"))
                ct = usage.get("output_tokens") or 0
                cost = data.get("total_cost_usd") or 0.0
                self.stats["prompt_tokens"] += pt
                self.stats["completion_tokens"] += ct
                self.stats["cli_cost_usd"] += cost
                self.stats["cost_usd"] += cost
                meta.update({"usage": {k: usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens",
                                                                 "cache_read_input_tokens", "output_tokens")},
                             "cost_usd": cost, "latency_s": round(time.monotonic() - t0, 3)})
                self.stats["latency_s"] += meta["latency_s"]
                return data["result"], meta
            except (subprocess.TimeoutExpired, json.JSONDecodeError, RuntimeError, OSError) as e:
                self.stats["http_errors"] += 1
                last_err = f"{type(e).__name__}: {e}"
                self.stats["cli_errors"] = (self.stats["cli_errors"] + [last_err[:300]])[-5:]
                meta["retries"] += 1
                attempt += 1
                # Quick retries for blips, then keep waiting (up to outage_wait) in case a rate limit lifts
                if time.monotonic() - t0 >= self.outage_wait:
                    break
                time.sleep(min(120.0, self.backoff * 4 ** min(attempt - 1, 5)))
        meta["latency_s"] = round(time.monotonic() - t0, 3)
        meta["error"] = last_err
        self._outage = last_err
        return None, meta

    def loop(self):
        super().loop()  # LLMAgent.loop catches everything, so the outage is raised here, after the turn
        if self._outage:
            raise ClaudeCLIUnavailable(f"claude CLI unavailable: {self._outage}")
