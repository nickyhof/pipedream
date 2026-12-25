"""`pipedream serve`: run skills on their triggers, log every run, and turn
production failures into draft cases.

Triggers, in process.yaml:

    trigger: { files: "/inbox/*.txt", input: { attachment: "{path}", received: "{today}" } }
    trigger: { every: 1h, input: { … } }          # s, m, h or d
    trigger: { event: invoice.received }          # POST /events/invoice.received, or Runtime.dispatch

Input templates may use {path}, {name}, {today} and {now}; values are then
checked against the skill's declared `input` types.

State lives in one folder (default .pipedream/, which should not be committed):
a SQLite store per skill, runs.jsonl (one line per run), and seen.json (which
files and schedules have run). Each file is processed once.

When a run fails its contracts or errors, its input and every read it made
become a draft case in the skill's drafts.md, ready to move into cases.md once
someone decides what the right outcome is.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import yaml

from .llm import LLM
from .process import Spec
from .runtime import Runtime, RunResult, Store, norm

DRAFTS_HEADER = ("# Draft cases\n\nRuns that failed in production, with the input and every read they made.\n"
                 "Decide the right outcome for each, fix the skill if needed, then move the case into cases.md.\n")


def every_seconds(spec: str) -> int:
    m = re.fullmatch(r"(\d+)\s*([smhd])", str(spec).strip())
    if not m:
        raise ValueError(f"`every: {spec}` — use a number and s, m, h or d, like `every: 1h`")
    return int(m.group(1)) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def render_input(template: dict, path: str | None, now: datetime) -> dict:
    values = {"path": path or "", "name": Path(path).name if path else "",
              "today": now.date().isoformat(), "now": now.isoformat(timespec="seconds")}
    out = {}
    for k, v in (template or {}).items():
        if isinstance(v, str):
            for token, value in values.items():
                v = v.replace("{" + token + "}", value)
        out[k] = v
    return out


def summary(r: RunResult) -> dict:
    return {"skill": r.process, "steps": r.steps, "ok": r.ok, "output": norm(r.output), "violations": r.violations,
            "error": r.error, "pending": r.pending, "approvals": r.approvals, "write_errors": r.write_errors,
            "evicted": r.evicted, "tokens": r.tokens}


def draft_case(spec: Spec, inp: dict, r: RunResult, when: str) -> str | None:
    """Append a failed run to drafts.md as a case. Returns the title, or None if already drafted."""
    case: dict[str, Any] = {"input": norm(inp)}
    files, http, tools = {}, {}, {}
    for entry in r.reads:
        name, args, result = entry[:3]
        if name == "files.read" and str(args.get("path", "")).startswith("/"):
            files[args["path"]] = (result or {}).get("text", "")
        elif name == "http.request":
            http[f"{str(args.get('method', 'GET')).upper()} {args.get('url')}"] = result
        elif not name.startswith("skills.") and name not in ("files.read",):
            tools[name] = result
    for key, value in (("files", files), ("http", http), ("tools", tools)):
        if value:
            case[key] = value
    if r.violations:
        case["expect"] = {"violations": r.violations, "writes": []}
    body = yaml.safe_dump(case, sort_keys=False, default_flow_style=None, width=88, allow_unicode=True)
    digest = hashlib.sha256(body.encode()).hexdigest()[:12]
    path = spec.dir / "drafts.md"
    existing = path.read_text() if path.exists() else DRAFTS_HEADER
    if f"draft:{digest}" in existing:
        return None
    reason = f"violations: {', '.join(r.violations)}" if r.violations else f"error: {r.error}"
    title = f"Production failure {when} — {reason}"[:160]
    note = ("The expectation below is what happened. Keep it if rejecting was right; otherwise change it "
            "to the right outcome and fix the skill." if r.violations else
            "The run errored. Add the expected `output` and `writes`, then fix the skill.")
    path.write_text(existing.rstrip("\n") + f"\n\n### {title}\n<!-- draft:{digest} — {note} -->\n"
                    f"```yaml\n{body}```\n")
    return title


class Server:
    def __init__(self, skills: list[Path], llm: LLM | None, root: str | Path = ".",
                 state: str | Path = ".pipedream", env: dict[str, str] | None = None, transport=None):
        self.root, self.state = Path(root), Path(state)
        self.state.mkdir(parents=True, exist_ok=True)
        self.runtime = Runtime(llm, root=self.root, env=env, transport=transport,
                               store_for=lambda s: Store(s.state_path or str(self.state / f"{s.name}.sqlite")))
        self.lock = threading.Lock()
        self.specs: dict[str, Spec] = {}
        for d in skills:
            spec = Spec.load(d)
            if spec.status == "draft":
                continue
            if "every" in spec.trigger:
                every_seconds(spec.trigger["every"])        # fail fast on a bad schedule
            self.specs[spec.name] = self.runtime.register(spec)
        self.seen_path = self.state / "seen.json"
        self.seen = json.loads(self.seen_path.read_text()) if self.seen_path.exists() else {"files": {}, "every": {}}

    # ---- running ----
    def run(self, spec: Spec, inp: dict, trigger: str) -> RunResult:
        with self.lock:
            r = self.runtime.run(spec, inp)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with (self.state / "runs.jsonl").open("a") as f:
            f.write(json.dumps({"at": now, "trigger": trigger, "input": norm(inp), **summary(r)}) + "\n")
        if not r.ok and not r.pending:
            draft_case(spec, inp, r, now)
        return r

    def handle_event(self, event: str, payload: dict) -> list[RunResult]:
        return [self.run(s, payload, f"event:{event}") for s in self.specs.values() if s.matches(event, payload)]

    def tick(self, now: datetime | None = None) -> list[RunResult]:
        """One pass over file and schedule triggers."""
        now = now or datetime.now(timezone.utc)
        results = []
        for spec in self.specs.values():
            t = spec.trigger
            if "files" in t:
                done = set(self.seen["files"].get(spec.name, []))
                for p in sorted(self.root.glob(str(t["files"]).lstrip("/"))):
                    rel = "/" + p.relative_to(self.root).as_posix()
                    if p.is_file() and rel not in done:
                        results.append(self.run(spec, render_input(t.get("input") or {"path": "{path}"}, rel, now),
                                                f"files:{rel}"))
                        done.add(rel)
                self.seen["files"][spec.name] = sorted(done)
            if "every" in t:
                last = self.seen["every"].get(spec.name)
                due = last is None or now - datetime.fromisoformat(last) >= timedelta(seconds=every_seconds(t["every"]))
                if due:
                    results.append(self.run(spec, render_input(t.get("input") or {}, None, now), f"every:{t['every']}"))
                    self.seen["every"][spec.name] = now.isoformat()
        self.seen_path.write_text(json.dumps(self.seen, indent=1))
        return results

    # ---- approvals ----
    def pending(self) -> list[dict]:
        with self.lock:
            return [{"skill": name, **p} for name, s in self.specs.items() for p in self.runtime.pending(s)]

    def _owner(self, pid: str) -> Spec:
        for p in self.pending():
            if p["id"] == pid:
                return self.specs[p["skill"]]
        raise KeyError(f"no pending approval {pid}")

    def approve(self, pid: str) -> list[str]:
        spec = self._owner(pid)
        with self.lock:
            errors = self.runtime.approve(spec, pid)
        self._log_decision(spec, pid, "approved", errors)
        return errors

    def reject(self, pid: str) -> None:
        spec = self._owner(pid)
        with self.lock:
            self.runtime.reject(spec, pid)
        self._log_decision(spec, pid, "rejected", [])

    def _log_decision(self, spec: Spec, pid: str, decision: str, errors: list[str]) -> None:
        with (self.state / "runs.jsonl").open("a") as f:
            f.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "skill": spec.name,
                                "approval": pid, "decision": decision, "write_errors": errors}) + "\n")

    # ---- serving ----
    def http_server(self, host: str = "127.0.0.1", port: int = 8787, token: str | None = None) -> HTTPServer:
        """Webhook + approvals API. With no token, only localhost may bind."""
        if not token and host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("set PIPEDREAM_TOKEN to listen on anything but localhost")
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code: int, body: Any) -> None:
                data = json.dumps(body, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def authorized(self) -> bool:
                if token and self.headers.get("Authorization") != f"Bearer {token}":
                    self.reply(401, {"error": "unauthorized"})
                    return False
                return True

            def do_GET(self):
                if self.path == "/health":
                    return self.reply(200, {"ok": True, "skills": sorted(server.specs)})
                if not self.authorized():
                    return
                if self.path == "/pending":
                    return self.reply(200, server.pending())
                self.reply(404, {"error": "not found"})

            def do_POST(self):
                if not self.authorized():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self.reply(400, {"error": "body must be JSON"})
                if m := re.fullmatch(r"/events/([\w.-]+)", self.path):
                    return self.reply(200, [summary(r) for r in server.handle_event(m.group(1), body)])
                if m := re.fullmatch(r"/pending/(\w+)/(approve|reject)", self.path):
                    try:
                        if m.group(2) == "approve":
                            return self.reply(200, {"approved": m.group(1), "write_errors": server.approve(m.group(1))})
                        server.reject(m.group(1))
                        return self.reply(200, {"rejected": m.group(1)})
                    except KeyError as e:
                        return self.reply(404, {"error": str(e)})
                self.reply(404, {"error": "not found"})

        return HTTPServer((host, port), Handler)

    def serve_forever(self, interval: float = 5, host: str = "127.0.0.1", port: int | None = None) -> None:
        if port:
            httpd = self.http_server(host, port, os.environ.get("PIPEDREAM_TOKEN"))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            print(f"listening on http://{host}:{port}")
        print(f"serving {', '.join(sorted(self.specs)) or 'no skills'}; state in {self.state}/")
        while True:
            for r in self.tick():
                print(r)
            time.sleep(interval)
