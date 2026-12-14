"""Player specs -> pinned, reproducible agent configs (resolve, in the main process) -> agents (build, in a worker)."""

from __future__ import annotations

import hashlib
import json
import os

from .db import ROOT

VALUE_KINDS = ("linear", "mlp", "extratrees", "oblique")
# Interactive players: one person / one Claude Code session behind a fixed port, so at most one game at a time.
# The port is runtime plumbing, not identity: it is left out of the name and the stored config.
INTERACTIVE = {"human": 8000, "claude-code": 8765}
WEIGHTS_DIR = os.path.join(ROOT, "weights")

# Evaluation settings for value agents: greedy (no exploration), same search as in training
# battles / stages / packages / follow_through: extra attack candidates and rules (agents/value_agent.py docstring)
VALUE_EVAL = {"top_k": 4, "temperature": 0.0, "expectation": "outcomes", "placement_chunks": 3, "battles": False,
              "stages": False, "packages": False, "follow_through": False,
              "package_abort": 0.8, "plans": False, "combos": False}
# Settings added after players were stored: left out of a player's config while at their default (ValueAgent's own
# default is the same), so existing players keep matching their stored config
LATE_SETTINGS = ("plans", "combos")


def _params(text: str) -> dict:
    """'a=1,b=x,c=true' -> {'a': 1, 'b': 'x', 'c': True}"""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        k, _, v = part.partition("=")
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v.strip()
    return out


def _canonical(base: str, params: dict) -> str:
    return base + (":" + ",".join(f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in sorted(params.items()))
                   if params else "")


def weights_sha(path: str) -> str:
    h = hashlib.sha256()
    for dirpath, _, files in sorted(os.walk(path)):
        for f in sorted(files):
            full = os.path.join(dirpath, f)
            h.update(os.path.relpath(full, path).encode() + b"\0")
            with open(full, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def resolve(spec: str, weights_dir: str = WEIGHTS_DIR) -> dict:
    """Spec string -> {name, kind, config, weights_path, weights_sha}. The name is canonical, so the same agent
    always maps to the same database row ('mlp@latest' becomes e.g. 'mlp@iter012')."""
    spec = spec.strip()
    if spec.startswith("llm:"):
        rest = spec[4:]
        # Model ids may contain ':' (e.g. 'qwen3:8b'); params, if any, are the part after the last ':'
        model, ptext = (rest.rpartition(":")[0], rest.rpartition(":")[2]) if "=" in rest else (rest, "")
        params = _params(ptext)
        params.setdefault("base_url", os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        params.pop("api_key", None)
        name = _canonical(f"llm:{model}", {k: v for k, v in params.items() if k != "base_url"})
        return {"name": name, "kind": "llm", "config": {"model": model, **params}}
    if spec.startswith("claude-cli:"):
        # claude-cli:<model>[:params], e.g. claude-cli:claude-sonnet-5-5 (one `claude -p` call per decision)
        model, _, ptext = spec[len("claude-cli:"):].partition(":")
        params = _params(ptext)
        return {"name": _canonical(f"claude-cli:{model}", params), "kind": "claude-cli",
                "config": {"model": model, **params}}
    if "@" in spec:
        name_kind, _, tag = spec.partition("@")
        tag, _, ptext = tag.partition(":") # mlp-lite@iter210:top_k=8 overrides the evaluation settings
        params = {k: v for k, v in _params(ptext).items() if VALUE_EVAL.get(k, object()) != v} # Defaults: same player
        unknown = set(params) - set(VALUE_EVAL)
        if unknown:
            raise ValueError(f"unknown value agent setting(s) {sorted(unknown)} (allowed: {sorted(VALUE_EVAL)})")
        lite = name_kind.endswith("-lite") # e.g. mlp-lite@iter003: the search-free feature set, from weights-lite/
        kind = name_kind[:-len("-lite")] if lite else name_kind
        if kind not in VALUE_KINDS:
            raise ValueError(f"unknown value model kind {kind!r} (expected one of {VALUE_KINDS}, optionally with -lite)")
        if lite:
            weights_dir = os.path.join(os.path.dirname(weights_dir), "weights-lite")
        from agents import models as M
        tags = M.list_snapshots(kind, weights_dir)
        if tag == "latest":
            if not tags:
                raise ValueError(f"no snapshots for {kind} in {weights_dir}")
            tag = tags[-1]
        if tag not in tags:
            raise ValueError(f"no snapshot {name_kind}@{tag} (have: {', '.join(tags) or 'none'})")
        path = os.path.join(weights_dir, kind, "snapshots", tag)
        base = {k: v for k, v in VALUE_EVAL.items() if k not in LATE_SETTINGS}
        config = {"model_kind": kind, "tag": tag, **base, **params, **({"lite": True} if lite else {})}
        return {"name": _canonical(f"{name_kind}@{tag}", params), "kind": "value", "config": config,
                "weights_path": os.path.relpath(path, ROOT), "weights_sha": weights_sha(path)}
    base, _, rest = spec.partition(":")
    if base in INTERACTIVE:
        # human[:label][:params], claude-code[:label][:params], e.g. human:gabriel, claude-code:opus:port=8766
        parts = rest.split(":") if rest else []
        label = next((x for x in parts if x and "=" not in x), None)
        params = _params(",".join(x for x in parts if "=" in x))
        port = int(params.pop("port", INTERACTIVE[base]))
        if base == "human":
            params.pop("unreproducible", None)  # always, see ratings.load_games
        elif "unreproducible" in params:
            params["unreproducible"] = bool(params["unreproducible"])
            if not params["unreproducible"]:
                del params["unreproducible"]
        name = _canonical(base + (f":{label}" if label else ""), params)
        return {"name": name, "kind": base, "config": params, "runtime": {"port": port}, "exclusive": True}
    if base not in ("random", "heuristic"):
        raise ValueError(f"unknown player spec {spec!r}")
    params = _params(rest)
    return {"name": _canonical(base, params), "kind": base, "config": params}


def build(player, kind: str, config: dict, seed: int, round_cap: int, runtime: dict | None = None):
    """The agent for one seat. Runs inside a worker process. runtime: port (interactive players), bot_delay
    (seconds per random/heuristic action, so a human at the table can follow along)."""
    import numpy as np
    runtime = runtime or {}
    if kind == "random":
        from agents.random import RandomAgent
        return RandomAgent(player, **{"delay": runtime.get("bot_delay", 0.0), **config})
    if kind == "heuristic":
        from agents.heuristic import HeuristicAgent
        return HeuristicAgent(player, **{"seed": seed, "delay": runtime.get("bot_delay", 0.0), **config})
    if kind == "human":
        from agents.human import HumanAgent
        return HumanAgent(player, port=runtime["port"], **config)
    if kind == "claude-code":
        from agents.claude_code import ClaudeCodeAgent
        config = {k: v for k, v in config.items() if k != "unreproducible"}  # bookkeeping, not an agent argument
        return ClaudeCodeAgent(player, port=runtime["port"], **{"seed": seed, "max_rounds": round_cap, **config})
    if kind == "value":
        from agents import models as M
        from agents.value_agent import ValueAgent
        cfg = dict(config)
        model_kind, tag, lite = cfg.pop("model_kind"), cfg.pop("tag"), cfg.pop("lite", False)
        model = M.load_model(model_kind, os.path.join(ROOT, "weights-lite" if lite else "weights"), tag=tag)
        return ValueAgent(player, model=model, kind=model_kind, chatter=False, rng=np.random.default_rng(seed),
                          lite=lite, **cfg)
    # run.py --save-logs: LLM seats log every prompt and reply (game seed = seed // 10, seat = seed % 10)
    log_dir = os.environ.get("RISK_TOURNAMENT_LOG_DIR")
    llm_log = {"log_path": os.path.join(log_dir, f"{seed // 10}_seat{seed % 10}_llm.jsonl")} if log_dir else {}
    if kind == "claude-cli":
        from agents.claude_cli import ClaudeCLIAgent
        return ClaudeCLIAgent(player, **{"seed": seed, "max_rounds": round_cap, **llm_log, **config})
    if kind == "llm":
        from agents.llm import LLMAgent
        return LLMAgent(player, **{"seed": seed, "max_rounds": round_cap, **llm_log, **config})
    raise ValueError(f"unknown player kind {kind!r}")
