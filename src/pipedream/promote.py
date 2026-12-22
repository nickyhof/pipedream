"""Turn an interactive Claude Code session into a draft skill.

    session.jsonl ─► parse ─► prune ─► distill (model) ─► .claude/skills/<name>/  (draft)

  parse      Tool calls paired with results, with the prompts around them.
  prune      Deterministic: drop errored, rejected/interrupted, bookkeeping, retried calls.
  distill    The model writes the steps, output and contracts, citing session calls.
  references Files the session read that the steps rely on are copied into references/.
  case       The session becomes the first case: its files as fixtures, its writes, its output.
  policy     hosts, files.read and secrets are derived from the steps and fixtures.
  review     REVIEW.md lists what a person must confirm; process.yaml says `status: draft`.

Claude Code's Read, Write and WebFetch map onto files.read, files.write and
http.request. Anything else (MCP tools, Bash) has no equivalent until the steps
describe it with a primitive; those show up as review items.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field

from .llm import LLM
from .process import PRIMITIVES, SECRET_REF, Spec, named_tools

REJECT_MARKERS = ("doesn't want to proceed", "tool use was rejected", "[Request interrupted")
BOOKKEEPING = {"TodoWrite", "Task", "Agent"}
BUILTIN = {"Read": "files.read", "Write": "files.write", "WebFetch": "http.request"}


# ─────────────────────────── parse ──────────────────────────────

@dataclass
class Call:
    id: str
    name: str
    input: dict
    result: Any = None
    is_error: bool = False
    rejected: bool = False


@dataclass
class Event:
    kind: str
    text: str = ""
    call: Call | None = None


@dataclass
class Session:
    path: str
    cwd: str = ""
    events: list[Event] = field(default_factory=list)

    @property
    def calls(self) -> list[Call]:
        return [e.call for e in self.events if e.call]


def _result(content: Any) -> Any:
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    return content


def parse_transcript(path: str | Path) -> Session:
    """Claude Code session JSONL, one message per line; unknown lines are skipped."""
    s, calls = Session(str(path)), {}
    for line in Path(path).read_text().splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        s.cwd = s.cwd or obj.get("cwd", "")
        if obj.get("type") not in ("user", "assistant") or obj.get("isSidechain") or obj.get("isMeta"):
            continue
        msg = obj.get("message") or {}
        role, content = msg.get("role", obj["type"]), msg.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b in content or []:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "text" and (txt := b.get("text", "").strip()):
                if role == "user" and txt.startswith("[Request interrupted"):
                    if s.calls:
                        s.calls[-1].rejected = True
                elif not (role == "user" and txt.startswith("<")):
                    s.events.append(Event(role, txt))
            elif t == "tool_use":
                c = Call(b.get("id", f"c{len(calls)}"), b.get("name", "?"), b.get("input") or {})
                calls[c.id] = c
                s.events.append(Event("call", call=c))
            elif t == "tool_result" and (c := calls.get(b.get("tool_use_id"))):
                c.result, c.is_error = _result(b.get("content")), bool(b.get("is_error"))
                if isinstance(c.result, str) and any(m in c.result for m in REJECT_MARKERS):
                    c.rejected = True
    return s


def prune(session: Session) -> tuple[list[Call], list[tuple[Call, str]]]:
    last = {(c.name, json.dumps(c.input, sort_keys=True)): c.id for c in session.calls}
    kept, dropped = [], []
    for c in session.calls:
        why = ("errored" if c.is_error else
               "rejected/interrupted by user" if c.rejected else
               "bookkeeping" if c.name in BOOKKEEPING else
               "retried later" if last[(c.name, json.dumps(c.input, sort_keys=True))] != c.id else None)
        (dropped.append((c, why)) if why else kept.append(c))
    return kept, dropped


def map_tool(name: str, tool_map: dict[str, str]) -> str | None:
    """Session tool → runtime tool. Read/Write/WebFetch map to primitives; others need --tool-map."""
    return tool_map.get(name) or BUILTIN.get(name)


def repo_path(file_path: str, cwd: str) -> str | None:
    """Absolute session path → `/repo/relative` path, if it's inside the session's repo."""
    try:
        rel = Path(file_path).resolve().relative_to(Path(cwd).resolve()) if cwd else None
    except ValueError:
        return None
    return "/" + rel.as_posix() if rel else None


def file_text(result: Any) -> str:
    """Claude Code's Read returns `cat -n` style text; strip the line numbers."""
    text = result if isinstance(result, str) else json.dumps(result)
    return "\n".join(re.sub(r"^\s*\d+\t", "", line) for line in text.splitlines()) + "\n"


# ─────────────────────────── distill ────────────────────────────

class DistilledStep(BaseModel):
    text: str
    judgment: bool = False
    evidence: list[str] = Field(default_factory=list)
    set: dict[str, Any] = Field(default_factory=dict)
    halt: bool = False


class Distilled(BaseModel):
    name: str
    description: str
    trigger: dict[str, Any]
    inputs: dict[str, Any]
    references: dict[str, str] = Field(default_factory=dict)   # references/<name> ← repo path read in session
    output: dict[str, str]
    ensures: list[str]
    steps: list[DistilledStep]
    dropped: list[dict[str, str]] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


DISTILL_SYSTEM = """You turn an interactive agent session into a skill that runs on
its own. The session is exploration; the skill is what should happen every time
the trigger fires. The skill can only use these tools:
  files.read   — relative paths read the skill's own folder (references/…),
                 paths starting with / read the repository
  files.write  — repository paths starting with /
  http.request — HTTPS; write secrets as ${NAME} placeholders, never values
Return JSON only:
{
  "name": kebab-case, "description": one sentence: what it does and when to use it,
  "trigger": {"event": str},
  "inputs": {field: example value from the session},
  "references": {"vendors.md": "/repo/path/the/session/read"}  — files the steps
                should read from the skill's references/ folder,
  "output": {field: "str"|"int"|"float"|"bool"|"Decimal"|"date"|"datetime"},
  "ensures": [predicates over inputs+output: comparisons, and/or/not, literals, in],
  "steps": [{"text": one step in plain prose, naming tools in `backticks`; add
                     "[judgment]" if it needs discretion every time,
             "judgment": bool, "evidence": [ids of the calls it is based on],
             "set": {context vars it produced, with session values}, "halt": false}],
  "dropped": [{"what": ..., "why": ...}], "open_questions": [...]
}
Every step cites evidence. Prefer what the user corrected or confirmed over what
the agent first tried. Drop steps the trigger makes unnecessary. If the session
used a tool with no equivalent, describe the step with http.request and add an
open question. Values must be JSON (dates as ISO strings, money as decimal strings)."""


def condense(session: Session, kept: list[Call], dropped: list, names: dict) -> str:
    ids, lines = {c.id for c in kept}, []
    for e in session.events:
        if e.kind == "user":
            lines.append(f"USER: {e.text}")
        elif e.kind == "assistant":
            lines.append(f"AGENT: {e.text[:400]}")
        elif e.call and e.call.id in ids:
            res = json.dumps(e.call.result, default=str)
            res = res if len(res) <= 600 else res[:600] + " …"
            args = dict(e.call.input)
            if "file_path" in args and (rp := repo_path(args["file_path"], session.cwd)):
                args["file_path"] = rp
            lines.append(f"CALL {e.call.id} {e.call.name} (as: {names.get(e.call.name) or 'no equivalent'}) "
                         f"{json.dumps(args)} → {res}")
    if dropped:
        lines.append(f"\n({len(dropped)} calls pruned: " + ", ".join(sorted({w for _, w in dropped})) + ")")
    return "\n".join(lines)


# ─────────────────────────── render ─────────────────────────────

@dataclass
class Promotion:
    dir: Path
    review: list[str]
    kept: int
    dropped: int


def promote(session_path: str | Path, out_dir: str | Path, llm: LLM,
            tool_map: dict[str, str] | None = None) -> Promotion:
    session = parse_transcript(session_path)
    kept, dropped = prune(session)
    names = {c.name: map_tool(c.name, tool_map or {}) for c in kept}

    raw = llm.complete(DISTILL_SYSTEM, "# Session\n" + condense(session, kept, dropped, names))
    d = Distilled.model_validate_json(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())

    cited = [c for c in kept if any(c.id in s.evidence for s in d.steps)]
    available = PRIMITIVES | {v for v in names.values() if v}
    tools = sorted({t for st in d.steps for t in named_tools(st.text)} & available)
    text = "\n".join(st.text for st in d.steps)

    # Files the session read: those mapped into references/ are copied, other repo files become fixtures.
    reads = {repo_path(c.input.get("file_path", ""), session.cwd): file_text(c.result)
             for c in cited if c.name == "Read"}
    reads.pop(None, None)
    references = {n: reads[p] for n, p in d.references.items() if p in reads}
    fixtures = {p: t for p, t in reads.items() if p not in d.references.values()}

    # The session as a case.
    ctx = dict(d.inputs)
    for st in d.steps:
        ctx.update(st.set)
        if st.halt:
            break
    writes, unmapped = [], []
    for c in cited:
        rn = names.get(c.name)
        if c.name == "Write" and (rp := repo_path(c.input.get("file_path", ""), session.cwd)):
            writes.append({"files.write": {"path": rp, "text": c.input.get("content", "")}})
        elif rn and rn not in PRIMITIVES:
            writes.append({rn: c.input})
        elif not rn:
            unmapped.append(c)
    case = {"input": d.inputs, "files": fixtures,
            "expect": {"output": {k: ctx[k] for k in d.output if k in ctx}}}
    if not unmapped:
        case["expect"]["writes"] = writes

    # Policy, derived from what the steps say and the fixtures need.
    hosts = sorted({urlparse(u).hostname for u in re.findall(r"https://[^\s`\"']+", text)} - {None})
    secrets = sorted(set(SECRET_REF.findall(text)))
    read_dirs = sorted({"/" + p.strip("/").split("/")[0] + "/" for p in fixtures})
    write_dirs = sorted({"/" + p.strip("/").split("/")[0] + "/" for st in d.steps if "files.write" in st.text
                         for p in re.findall(r"`(/[^`\s]+)`", st.text)})

    items = []
    by_id = {c.id: c for c in kept}
    for i, st in enumerate(d.steps, 1):
        if not st.evidence:
            items.append(f"Step {i} cites no session evidence — was it inferred?")
        for cid in st.evidence:
            if cid not in by_id:
                items.append(f"Step {i} cites `{cid}`, which isn't in the pruned session")
    for c in unmapped:
        items.append(f"The session used `{c.name}`, which has no equivalent here. Check the step that "
                     f"replaces it, then add its expected writes to the case")
    for n, p in d.references.items():
        if p not in reads:
            items.append(f"references/{n} should come from `{p}`, which the session didn't read — add it by hand")
    items.append(f"Permissions derived from the steps: hosts {hosts or 'none'}, secrets {secrets or 'none'}, "
                 f"files.read {read_dirs or 'none'}, files.write {write_dirs or 'none'} — confirm each")
    items += [f"Contract `{e}` was proposed — confirm it" for e in d.ensures]
    items += [f"Dropped: {x.get('what')} — {x.get('why')}" for x in d.dropped]
    items += [f"Open question: {q}" for q in d.open_questions]
    items.append("The case is the session itself. Add cases for paths it didn't take (other branches, "
                 "bad input) before setting `status: active`.")

    skill = Path(out_dir) / d.name
    (skill / "references").mkdir(parents=True, exist_ok=True)
    dump = lambda x: yaml.safe_dump(x, sort_keys=False, default_flow_style=None, width=88, allow_unicode=True)
    steps = [f"{i}. {st.text.strip()}" + (" [judgment]" if st.judgment and "[judgment]" not in st.text else "")
             for i, st in enumerate(d.steps, 1)]
    (skill / "SKILL.md").write_text(
        "---\n" + dump({"name": d.name, "description": d.description, "allowed-tools": " ".join(tools)}) +
        f"---\n# {d.name}\n\n{d.description}\n\n## Steps\n\n" + "\n".join(steps) + "\n")
    proc = {"status": "draft",
            "promoted_from": f"{Path(session_path).name} @ {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
            "trigger": d.trigger, "output": d.output, "ensures": d.ensures}
    proc |= {k: v for k, v in [("hosts", hosts), ("secrets", secrets)] if v}
    files = {k: v for k, v in [("read", read_dirs), ("write", write_dirs)] if v}
    if files:
        proc["files"] = files
    (skill / "process.yaml").write_text(dump(proc))
    (skill / "cases.md").write_text("# Cases\n\n### Recorded session\n```yaml\n" + dump(case) + "```\n")
    for n, body in references.items():
        (skill / "references" / n).write_text(body)
    (skill / "REVIEW.md").write_text("# Review\n\nResolve each item, then set `status: active` in "
                                     "process.yaml and delete this file.\n\n" +
                                     "\n".join(f"- [ ] {x}" for x in items) + "\n")
    if len(Spec.load(skill).steps) != len(d.steps):
        raise ValueError(f"{skill}: rendered step count differs from the distilled steps")
    return Promotion(skill, items, len(kept), len(dropped))
