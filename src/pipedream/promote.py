"""Turn an interactive Claude Code session into a draft process.

    session.jsonl ─► parse ─► prune ─► distill (LLM) ─► process.md  (status: draft)

  parse    Pair every tool call with its result, in order, with the prompts around them.
  prune    Deterministic: drop errored calls, calls the user rejected or interrupted,
           bookkeeping, and exact retries (keep the last).
  distill  The model writes numbered steps, output schema and proposed contracts,
           citing the session calls behind each step.
  case     The session itself becomes the first case under `## Cases`: its inputs,
           the read results as fixtures, the writes it made, the output it reached.
  review   Written as `status: draft` with a `## Review` checklist. The runtime
           refuses drafts; `pipedream test` runs them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .llm import LLM
from .process import Spec, named_tools

REJECT_MARKERS = ("doesn't want to proceed", "tool use was rejected", "[Request interrupted")
BOOKKEEPING = {"TodoWrite", "Task", "Agent"}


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
    kind: str                      # "user" | "assistant" | "call"
    text: str = ""
    call: Call | None = None


@dataclass
class Session:
    path: str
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
    """Claude Code session JSONL: one message per line. Unknown lines are skipped."""
    s, calls = Session(str(path)), {}
    for line in Path(path).read_text().splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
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
                elif not (role == "user" and txt.startswith("<")):     # skip command/hook wrappers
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


# ─────────────────────────── prune ──────────────────────────────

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
    """`mcp__server__tool` → `server.tool`; built-ins need an explicit mapping."""
    if name in tool_map:
        return tool_map[name]
    m = re.match(r"^mcp__([^_].*?)__(.+)$", name)
    return f"{m.group(1)}.{m.group(2)}" if m else None


# ─────────────────────────── distill ────────────────────────────

class DistilledStep(BaseModel):
    text: str
    judgment: bool = False
    evidence: list[str] = Field(default_factory=list)
    set: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    halt: bool = False


class Distilled(BaseModel):
    name: str
    trigger: dict[str, Any]
    inputs: dict[str, Any]
    initial_state: dict[str, Any] = Field(default_factory=dict)
    writes: list[str] = Field(default_factory=list)
    output: dict[str, str]
    ensures: list[str]
    steps: list[DistilledStep]
    dropped: list[dict[str, str]] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


DISTILL_SYSTEM = """You turn an interactive agent session into a production process
for a markdown runtime. The session is exploration; the process is what should
happen every time the trigger fires. Return JSON only:
{
  "name": kebab-case,
  "trigger": {"event": str, "filter": str|null},
  "inputs": {field: example value}       — what the trigger payload provides,
  "initial_state": {...}                 — persistent data the session relied on,
  "writes": [runtime tool names that have side effects],
  "output": {field: "str"|"int"|"float"|"bool"|"Decimal"|"date"|"datetime"},
  "ensures": [predicates over inputs+output: comparisons, and/or/not, literals, in],
  "steps": [{"text": one step in plain prose, naming tools in `backticks` with ONLY
                     the runtime names given; add "[judgment]" if it needs discretion
                     every time (fuzzy matching, classification, wording),
             "judgment": bool, "evidence": [ids of the calls it is based on],
             "set": {context vars the step produced, with their session values},
             "state": {...}, "halt": false}],
  "dropped": [{"what": ..., "why": ...}],
  "open_questions": [...]
}
Every step cites evidence; never invent calls. Prefer what the user corrected or
confirmed over what the agent first tried. Drop steps the trigger makes
unnecessary. Values must be JSON (dates as ISO strings, money as decimal strings)."""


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
            lines.append(f"CALL {e.call.id} {e.call.name} (runtime: {names.get(e.call.name) or 'UNMAPPED'}) "
                         f"{json.dumps(e.call.input)} → {res}")
    if dropped:
        lines.append(f"\n({len(dropped)} calls pruned: " + ", ".join(sorted({w for _, w in dropped})) + ")")
    return "\n".join(lines)


# ─────────────────────────── render ─────────────────────────────

def session_case(d: Distilled, kept: list[Call], names: dict, tools: list[str]) -> dict:
    """The session as a case: its inputs, read results as fixtures, its writes, its output."""
    cited = [c for c in kept if any(c.id in s.evidence for s in d.steps)]
    fixtures, writes, ctx = {}, [], dict(d.inputs)
    for c in cited:
        rn = names.get(c.name)
        if rn in d.writes:
            writes.append({rn: c.input})
        elif rn in tools:
            fixtures[rn] = c.result
    for st in d.steps:
        ctx.update(st.set)
        if st.halt:
            break
    case = {"input": d.inputs, "tools": fixtures,
            "expect": {"output": {k: ctx[k] for k in d.output if k in ctx}, "writes": writes}}
    if d.initial_state:
        case["state"] = d.initial_state
    return case


def review_items(d: Distilled, kept: list[Call], names: dict) -> list[str]:
    items, by_id = [], {c.id: c for c in kept}
    for i, st in enumerate(d.steps, 1):
        if not st.evidence:
            items.append(f"Step {i} cites no session evidence — was it inferred?")
        for cid in st.evidence:
            if cid not in by_id:
                items.append(f"Step {i} cites `{cid}`, which isn't in the pruned session")
                continue
            rn = names.get(by_id[cid].name)
            if not rn:
                items.append(f"Step {i} is based on `{by_id[cid].name}`, which has no runtime tool — "
                             f"map it with --tool-map or rewrite the step")
            elif rn not in named_tools(st.text):
                items.append(f"Step {i} is based on a `{rn}` call but doesn't make one; intended?")
    items += [f"Contract `{e}` was proposed by the distiller — confirm it" for e in d.ensures]
    items += [f"Dropped: {x.get('what')} — {x.get('why')}" for x in d.dropped]
    items += [f"Open question: {q}" for q in d.open_questions]
    items.append("The case below is the session itself. Add cases for paths it didn't take "
                 "(other branches, bad input) before activating.")
    return items


def render(d: Distilled, session_path: str, tool_docs: dict[str, str], items: list[str], case: dict) -> str:
    meta = {"name": d.name, "status": "draft",
            "promoted_from": f"{Path(session_path).name} @ {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
            "trigger": d.trigger, "tools": tool_docs, "writes": [w for w in d.writes if w in tool_docs],
            "output": d.output, "ensures": d.ensures}
    fm = yaml.safe_dump(meta, sort_keys=False, default_flow_style=None, width=88, allow_unicode=True)
    steps = [f"{i}. {st.text.strip()}" + (" [judgment]" if st.judgment and "[judgment]" not in st.text else "")
             for i, st in enumerate(d.steps, 1)]
    case_yaml = yaml.safe_dump(case, sort_keys=False, default_flow_style=None, width=88, allow_unicode=True)
    return (f"---\n{fm}---\n" + "\n".join(steps) +
            "\n\n## Review\n\nResolve each item, then set `status: active`.\n\n" +
            "\n".join(f"- [ ] {x}" for x in items) +
            f"\n\n## Cases\n\n### Recorded session\n```yaml\n{case_yaml}```\n")


@dataclass
class Promotion:
    path: Path
    review: list[str]
    kept: int
    dropped: int


def promote(session_path: str | Path, out_dir: str | Path, llm: LLM,
            tool_map: dict[str, str] | None = None) -> Promotion:
    session = parse_transcript(session_path)
    kept, dropped = prune(session)
    names = {c.name: map_tool(c.name, tool_map or {}) for c in kept}

    table = "\n".join(f"  {k} → {v or 'UNMAPPED (do not use; raise an open question)'}" for k, v in names.items())
    raw = llm.complete(DISTILL_SYSTEM, f"Runtime tool names:\n{table}\n\n# Session\n"
                                       f"{condense(session, kept, dropped, names)}")
    d = Distilled.model_validate_json(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())

    # The allowlist comes from what the prose calls, not from what the session did.
    used = sorted({t for st in d.steps for t in named_tools(st.text)} & {v for v in names.values() if v})
    first_call = {names[c.name]: c for c in reversed(kept) if names.get(c.name)}
    tool_docs = {t: "Args: " + (", ".join(first_call[t].input) or "none") for t in used}
    case = session_case(d, kept, names, used)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{d.name}.md"
    items = review_items(d, kept, names)
    path.write_text(render(d, str(session_path), tool_docs, items, case))
    if len(Spec.load(path).steps) != len(d.steps):
        raise ValueError(f"{path}: rendered step count differs from the distilled steps")
    return Promotion(path, items, len(kept), len(dropped))
