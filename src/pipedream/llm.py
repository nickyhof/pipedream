"""Model backends: the Anthropic Messages API, and a recorder that replays it offline.

`Recording` wraps a live backend to capture every model response, or replays
captured responses with no network and no API key. A process's cases are run
live once (`pipedream test --live`), and CI replays the recording. If a prompt
changes — because a step, a case or the runtime changed — replay fails as stale
instead of silently passing.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Protocol


class LLM(Protocol):
    def agent_turn(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        """→ {"tool", "args", "id", "tokens"} for a tool call, or {"text", "tokens"}."""
    def complete(self, system: str, prompt: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    @staticmethod
    def _api_name(name: str) -> str:
        # The API allows only [a-zA-Z0-9_-] in tool names; `pdf.read` → `pdf__read`.
        return re.sub(r"[^a-zA-Z0-9_-]", "__", name)[:64]

    def agent_turn(self, system, messages, tools):
        back = {self._api_name(t["name"]): t["name"] for t in tools}
        tools = [{**t, "name": self._api_name(t["name"])} for t in tools]
        messages = [
            {**m, "content": [{**b, "name": self._api_name(b["name"])} if b.get("type") == "tool_use" else b
                              for b in m["content"]]} if isinstance(m["content"], list) else m
            for m in messages]
        r = self.client.messages.create(model=self.model, system=system, max_tokens=2048,
                                        messages=messages, tools=tools)
        used = r.usage.input_tokens + r.usage.output_tokens
        for b in r.content:
            if b.type == "tool_use":
                return {"tool": back.get(b.name, b.name), "args": b.input, "id": b.id, "tokens": used}
        return {"text": "".join(b.text for b in r.content if b.type == "text"), "tokens": used}

    def complete(self, system, prompt):
        r = self.client.messages.create(model=self.model, system=system, max_tokens=4096,
                                        messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if b.type == "text")


class StaleRecording(Exception):
    """Replay asked for a response that was never recorded."""


class Recording:
    """Record a live backend's responses, or replay them (live=None)."""

    def __init__(self, path: str | Path, live: LLM | None = None):
        self.path, self.live = Path(path), live
        self.entries: dict[str, list] = {}
        if live is None:
            self.entries = json.loads(self.path.read_text())["entries"]
        self._cursor: dict[str, int] = {}

    @staticmethod
    def key(kind: str, payload: dict) -> str:
        blob = json.dumps({"kind": kind, **payload}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def _next(self, key: str, call):
        i = self._cursor.get(key, 0)
        self._cursor[key] = i + 1
        if self.live is None:
            try:
                return self.entries[key][i]
            except (KeyError, IndexError):
                raise StaleRecording(f"{self.path.name}: no recorded response for this prompt — "
                                     f"a step, case or the runtime changed; re-record with --live") from None
        resp = call()
        self.entries.setdefault(key, []).append(resp)
        return resp

    def agent_turn(self, system, messages, tools):
        k = self.key("turn", {"system": system, "messages": messages, "tools": tools})
        return self._next(k, lambda: self.live.agent_turn(system, messages, tools))

    def complete(self, system, prompt):
        k = self.key("complete", {"system": system, "prompt": prompt})
        return self._next(k, lambda: self.live.complete(system, prompt))

    def save(self, model: str = "") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"version": 1, "model": model, "entries": self.entries},
                                        indent=1, sort_keys=True) + "\n")
