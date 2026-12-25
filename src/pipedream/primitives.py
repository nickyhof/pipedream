"""The only way a process touches the world: three built-in tools.

  files.read     relative paths read the skill's own folder (references/…);
                 paths starting with / read the repo, only under `files.read`
  files.write    repo paths under `files.write` only; never inside .claude/; held;
                 `append: true` adds to the end of the file
  http.request   HTTPS to `hosts` only; GET/HEAD return, other methods are held
  approval.request  ask a person to approve the run; it parks after passing its
                 contracts, with every write held, until someone approves or rejects

Secrets are written as ${NAME}. The model, the prompts, the journal and the
recordings only ever contain the placeholder; the value is substituted when the
request is actually made, and scrubbed from anything that comes back.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .process import SECRET_REF, Spec

Transport = Callable[[str, str, dict, bytes | None], tuple[int, str, str]]   # → status, content-type, body
MAX_BODY = 20_000


class PolicyError(Exception):
    """A call outside what the process declared."""


def http_is_write(args: dict) -> bool:
    return str(args.get("method", "GET")).upper() not in ("GET", "HEAD")


def check_http(spec: Spec, args: dict) -> None:
    url = str(args.get("url", ""))
    u = urlparse(url)
    if u.scheme != "https":
        raise PolicyError(f"only https URLs are allowed, got `{url}`")
    if u.hostname not in spec.hosts:
        raise PolicyError(f"host `{u.hostname}` is not in `hosts` {spec.hosts}")
    for name in SECRET_REF.findall(json.dumps(args)):
        if name not in spec.secrets:
            raise PolicyError(f"${{{name}}} is not in `secrets`")
    if u.hostname and SECRET_REF.search(u.hostname or ""):
        raise PolicyError("secrets may not appear in the host name")


def check_path(spec: Spec, path: str, write: bool, root: Path | None = None) -> Path:
    """Resolve a path under the policy; returns the real path."""
    root = (root or Path.cwd()).resolve()
    if path.startswith("/"):
        # Compare resolved paths, never strings: `/inbox/../secret` must not pass as `/inbox/`.
        real = (root / path.lstrip("/")).resolve()
        if not real.is_relative_to(root):
            raise PolicyError(f"`{path}` escapes the repository")
        if write and real.is_relative_to(root / ".claude"):
            raise PolicyError("processes may not write inside .claude/")
        allowed = spec.files_write if write else spec.files_read
        if not any(real.is_relative_to((root / p.strip("/")).resolve()) for p in allowed):
            raise PolicyError(f"`{path}` is not under `files.{'write' if write else 'read'}` {allowed}")
        return real
    if write:
        raise PolicyError("files.write takes a repo path starting with /; the skill folder is read-only")
    skill = spec.dir.resolve()
    real = (skill / path).resolve()
    if not real.is_relative_to(skill):
        raise PolicyError(f"`{path}` escapes the skill folder")
    return real


def substitute(obj: Any, env: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return SECRET_REF.sub(lambda m: env[m.group(1)], obj)
    if isinstance(obj, dict):
        return {k: substitute(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [substitute(v, env) for v in obj]
    return obj


def scrub(obj: Any, env: dict[str, str]) -> Any:
    """Replace any secret value that comes back with its placeholder."""
    if isinstance(obj, str):
        for name, value in env.items():
            if value:
                obj = obj.replace(value, "${" + name + "}")
        return obj
    if isinstance(obj, dict):
        return {k: scrub(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, env) for v in obj]
    return obj


def urllib_transport(method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, str, str]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.headers.get("content-type", ""), r.read(MAX_BODY).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type", ""), e.read(MAX_BODY).decode("utf-8", "replace")


def response(status: int, content_type: str, text: str) -> dict:
    if "json" in content_type:
        try:
            return {"status": status, "json": json.loads(text)}
        except ValueError:
            pass
    return {"status": status, "text": text[:MAX_BODY]}


def docs(spec: Spec) -> dict[str, tuple[str, dict]]:
    """What the model is told about each primitive: description and JSON schema."""
    secrets = ", ".join("${" + s + "}" for s in spec.secrets) or "none"
    return {
        "files.read": (
            "Read a text file. Relative paths are in this skill's folder (e.g. references/notes.md). "
            f"Paths starting with / are repository paths, allowed under: {spec.files_read or 'none'}.",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
        "files.write": (
            f"Write a text file at a repository path (starting with /) under: {spec.files_write or 'none'}. "
            "Set append to true to add to the end of the file instead of replacing it. "
            "Held until the whole run passes; returns {status: staged}.",
            {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"},
                                              "append": {"type": "boolean"}},
             "required": ["path", "text"]}),
        "http.request": (
            f"Make an HTTPS request to: {', '.join(spec.hosts) or 'no hosts'}. "
            f"Write secrets as placeholders, never values: {secrets}. "
            "GET and HEAD return {status, json|text}. Other methods are held until the whole run passes "
            "and return {status: staged}.",
            {"type": "object", "properties": {
                "method": {"type": "string"}, "url": {"type": "string"},
                "headers": {"type": "object"}, "json": {}, "body": {"type": "string"}},
             "required": ["method", "url"]}),
        "approval.request": (
            "Ask a person to approve this run. Give a one-line summary of what will happen. "
            "The run continues and must still finish; nothing it writes happens until it is approved. "
            "Returns {status: staged}.",
            {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}),
    }


def approval_tool(spec: Spec):
    """The approval primitive: journaled like a write, so the decision is about every write the run made."""
    from .runtime import Tool
    d = docs(spec)["approval.request"]
    return Tool("approval.request", lambda summary: {"status": "requested"}, d[1], d[0], effect=True)


def make_primitives(spec: Spec, root: Path, env: dict[str, str] | None = None,
                    transport: Transport = urllib_transport) -> list:
    """The real primitives for production runs."""
    from .runtime import Tool

    env = {k: v for k, v in (env if env is not None else os.environ).items() if k in spec.secrets}
    d = docs(spec)

    def read(path: str) -> dict:
        real = check_path(spec, path, write=False, root=root)
        return {"path": path, "text": scrub(real.read_text(), env)}

    def write(path: str, text: str, append: bool = False) -> dict:
        real = check_path(spec, path, write=True, root=root)
        real.parent.mkdir(parents=True, exist_ok=True)
        with real.open("a" if append else "w") as f:
            f.write(text)
        return {"path": path, "written": len(text)}

    def http_check(args: dict) -> None:
        check_http(spec, args)
        if missing := sorted({n for n in SECRET_REF.findall(_dumps(args)) if n not in env}):
            raise PolicyError(f"secrets not set in the environment: {missing}")

    def http(method: str, url: str, headers: dict | None = None, json: Any = None, body: str | None = None) -> dict:
        args = {"method": method, "url": url, "headers": headers or {}}
        http_check({**args, "json": json, "body": body})
        real = substitute({**args, "json": json, "body": body}, env)
        data = None
        hdrs = dict(real["headers"])
        if real["json"] is not None:
            data = _json.dumps(real["json"]).encode()
            hdrs.setdefault("Content-Type", "application/json")
        elif real["body"] is not None:
            data = real["body"].encode()
        status, ctype, text = transport(method.upper(), real["url"], hdrs, data)
        return scrub(response(status, ctype, text), env)

    return [
        Tool("files.read", read, d["files.read"][1], d["files.read"][0],
             check=lambda a: check_path(spec, a.get("path", ""), write=False, root=root)),
        Tool("files.write", write, d["files.write"][1], d["files.write"][0], effect=True,
             check=lambda a: check_path(spec, a.get("path", ""), write=True, root=root)),
        Tool("http.request", http, d["http.request"][1], d["http.request"][0], effect=http_is_write,
             check=http_check),
        approval_tool(spec),
    ]


_json = json


def _dumps(*parts: Any) -> str:
    return _json.dumps(parts, default=str)
