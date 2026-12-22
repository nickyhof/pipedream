"""
promote — turn an interactive Claude Code session into a md_runtime process.

    session.jsonl ─► parse ─► prune ─► distill (LLM) ─► process.md  (status: draft)
                                                    └─► process.seeds.json

  parse    Pair every tool_use with its tool_result, in order, with the user
           prompts and assistant text around them.
  prune    Deterministic: drop errored calls, calls the user rejected or
           interrupted, and exact retries (keep the last). What's left is
           what actually happened.
  distill  The LLM turns the pruned session into numbered prose steps,
           output schema and proposed contracts — and must cite which
           calls back each step. Steps it can't back with evidence are
           flagged. Exploration the trigger makes unnecessary (e.g. "search
           my inbox") is dropped with a reason.
  seeds    Each backed step gets a starting trace (entry context → result)
           taken from the session, so it starts one win toward JIT
           compilation, with a real example to compile from.
  review   The process is written as `status: draft` with a `## Review`
           section. md_runtime refuses drafts. A person reads it, fixes the
           prose/contracts, maps any unmapped tools, and flips it to
           `status: active`. Seeds survive review for every step whose text
           wasn't edited.

Transcript format: Claude Code session JSONL (~/.claude/projects/<proj>/<id>.jsonl),
one message per line with `type`, `message.role`, `message.content` blocks.
The parser is tolerant of unknown line types and missing fields.

    python promote.py SESSION.jsonl -o processes/ [--tool-map map.json]
    python promote.py --demo
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

import md_runtime as rt

# ─────────────────────────── parse ──────────────────────────────

REJECT_MARKERS = ("doesn't want to proceed", "tool use was rejected", "[Request interrupted")
BUILTIN_TOOLS = {"Bash", "Read", "Write", "Edit", "MultiEdit", "Grep", "Glob", "LS",
                 "WebFetch", "WebSearch", "NotebookEdit", "TodoWrite", "Task", "Agent"}
NO_PRODUCTION_VALUE = {"TodoWrite", "Task", "Agent"}       # bookkeeping, never a step


@dataclass
class Call:
    id: str
    name: str
    input: dict
    seq: int                                 # position in the session
    result: Any = None
    is_error: bool = False
    rejected: bool = False


@dataclass
class Event:
    seq: int
    kind: str                                # "user" | "assistant" | "call"
    text: str = ""
    call: Call | None = None


@dataclass
class Session:
    path: str
    events: list[Event] = field(default_factory=list)

    @property
    def calls(self) -> list[Call]:
        return [e.call for e in self.events if e.call]


def _result_text(content: Any) -> Any:
    """tool_result content can be a string, a list of blocks, or JSON-in-text."""
    if isinstance(content, list):
        content = "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return content
    return content


def parse_transcript(path: str | Path) -> Session:
    s = Session(str(path))
    calls: dict[str, Call] = {}
    seq = 0
    for line in Path(path).read_text().splitlines():
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") not in ("user", "assistant") or obj.get("isSidechain") or obj.get("isMeta"):
            continue
        msg = obj.get("message") or {}
        content = msg.get("content")
        role = msg.get("role", obj["type"])

        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b in content or []:
            if not isinstance(b, dict):
                continue
            seq += 1
            t = b.get("type")
            if t == "text" and b.get("text", "").strip():
                txt = b["text"].strip()
                if role == "user" and txt.startswith("[Request interrupted"):
                    if s.calls:
                        s.calls[-1].rejected = True
                    continue
                if role == "user" and txt.startswith("<"):   # slash-command / hook wrappers
                    continue
                s.events.append(Event(seq, role, txt))
            elif t == "tool_use":
                c = Call(b.get("id", f"c{seq}"), b.get("name", "?"), b.get("input") or {}, seq)
                calls[c.id] = c
                s.events.append(Event(seq, "call", call=c))
            elif t == "tool_result" and (c := calls.get(b.get("tool_use_id"))):
                c.result = _result_text(b.get("content"))
                c.is_error = bool(b.get("is_error"))
                if isinstance(c.result, str) and any(m in c.result for m in REJECT_MARKERS):
                    c.rejected = True
    return s


# ─────────────────────────── prune ──────────────────────────────

@dataclass
class Pruned:
    kept: list[Call]
    dropped: list[tuple[Call, str]]


def prune(session: Session) -> Pruned:
    kept, dropped = [], []
    calls = session.calls
    last_of = {}
    for c in calls:
        last_of[(c.name, json.dumps(c.input, sort_keys=True))] = c.id
    for c in calls:
        key = (c.name, json.dumps(c.input, sort_keys=True))
        if c.is_error:
            dropped.append((c, "errored"))
        elif c.rejected:
            dropped.append((c, "rejected/interrupted by user"))
        elif c.name in NO_PRODUCTION_VALUE:
            dropped.append((c, "bookkeeping"))
        elif last_of[key] != c.id:
            dropped.append((c, "retried later"))
        else:
            kept.append(c)
    return Pruned(kept, dropped)


# ─────────────────────────── tools ──────────────────────────────

def map_tool(name: str, tool_map: dict[str, str]) -> str | None:
    """Session tool name → runtime tool name, or None if it needs a human."""
    if name in tool_map:
        return tool_map[name]
    if m := re.match(r"^mcp__([^_].*?)__(.+)$", name):
        return f"{m.group(1)}.{m.group(2)}"
    return None                                   # builtins (Bash, Read, …) need an explicit mapping


# ─────────────────────────── distill ────────────────────────────

class DistilledStep(BaseModel):
    text: str
    judgment: bool = False
    evidence: list[str] = Field(default_factory=list)   # call ids
    set: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    halt: bool = False


class Distilled(BaseModel):
    name: str
    trigger: dict[str, Any]
    inputs: dict[str, Any]                  # example trigger payload, from the session
    initial_state: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, str]
    ensures: list[str]
    steps: list[DistilledStep]
    dropped: list[dict[str, str]] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


DISTILL_SYSTEM = """You turn an interactive agent session into a production process
for a markdown runtime. The session is exploration; the process is what should
happen every time the trigger fires.

Return JSON only, matching:
{
  "name": kebab-case,
  "trigger": {"event": str, "filter": str|null},
  "inputs": {field: example value}      — what the trigger payload provides,
  "initial_state": {...}                — persistent data the session relied on,
  "output": {field: "str"|"int"|"float"|"bool"|"Decimal"|"date"|"datetime"},
  "ensures": [predicates over inputs+output — comparisons, and/or/not, literals],
  "steps": [{
      "text": one numbered step in plain prose; name tools in `backticks` using
              ONLY the runtime tool names given; tag "[judgment]" if it needs
              discretion every time (fuzzy matching, classification, wording),
      "judgment": bool,
      "evidence": [ids of the calls this step is based on],
      "set": {context vars the step produced in the session, with their values},
      "state": {state updates}, "halt": false }],
  "dropped": [{"what": ..., "why": ...}]  — exploration you deliberately left out,
  "open_questions": [...]                 — anything a reviewer must decide
}

Rules: every step should cite evidence; never invent calls. Prefer what the
user corrected or confirmed over what the agent first tried. Steps the trigger
makes unnecessary (finding the input) are dropped, not kept. Values in `set`
must be JSON (dates as ISO strings, money as decimal strings)."""


def condense(session: Session, pruned: Pruned, tool_names: dict[str, str | None],
             max_result: int = 600) -> str:
    kept = {c.id for c in pruned.kept}
    lines = []
    for e in session.events:
        if e.kind == "user":
            lines.append(f"USER: {e.text}")
        elif e.kind == "assistant":
            lines.append(f"AGENT: {e.text[:400]}")
        elif e.call and e.call.id in kept:
            res = json.dumps(e.call.result, default=str)
            res = res if len(res) <= max_result else res[:max_result] + " …"
            rn = tool_names.get(e.call.name) or "UNMAPPED"
            lines.append(f"CALL {e.call.id} {e.call.name} (runtime: {rn}) "
                         f"{json.dumps(e.call.input)} → {res}")
    lines.append(f"\n({len(pruned.dropped)} calls pruned before distilling: "
                 + ", ".join(sorted({why for _, why in pruned.dropped})) + ")")
    return "\n".join(lines)


def distill(llm: rt.LLM, condensed: str, tool_names: dict[str, str | None]) -> Distilled:
    table = "\n".join(f"  {k} → {v or 'UNMAPPED (do not use; raise an open question)'}"
                      for k, v in tool_names.items())
    raw = llm.complete(DISTILL_SYSTEM, f"Runtime tool names:\n{table}\n\n# Session\n{condensed}")
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    return Distilled.model_validate_json(raw)


# ─────────────────────────── render ─────────────────────────────

def named_tools(d: Distilled, tool_names: dict[str, str | None]) -> list[str]:
    """Runtime tools the steps name in `backticks`. The allowlist comes from
    the prose, not from evidence: a step can cite a call it no longer makes."""
    known = {v for v in tool_names.values() if v}
    named = {m for st in d.steps for m in re.findall(r"`([^`]+)`", st.text)}
    return sorted(named & known)

def review_items(d: Distilled, pruned: Pruned, tool_names: dict[str, str | None]) -> list[str]:
    items = []
    known_ids = {c.id for c in pruned.kept}
    for i, st in enumerate(d.steps, 1):
        if not st.evidence:
            items.append(f"Step {i} cites no session evidence — was it inferred?")
        elif bad := [e for e in st.evidence if e not in known_ids]:
            items.append(f"Step {i} cites calls not in the pruned session: {bad}")
    by_id = {c.id: c for c in pruned.kept}
    for i, st in enumerate(d.steps, 1):
        named = set(re.findall(r"`([^`]+)`", st.text))
        for cid in st.evidence:
            if not (c := by_id.get(cid)):
                continue
            rn = tool_names.get(c.name)
            if not rn:
                items.append(f"Step {i} is based on `{c.name}`, which has no runtime tool — "
                             f"map it (`--tool-map`) or rewrite the step")
            elif rn not in named:
                items.append(f"Step {i} is based on a `{rn}` call but doesn't make one — "
                             f"production won't have that tool for this step; intended?")
    items += [f"Contract `{e}` was proposed by the distiller — confirm it" for e in d.ensures]
    items += [f"Dropped: {x.get('what')} — {x.get('why')}" for x in d.dropped]
    items += [f"Open question: {q}" for q in d.open_questions]
    return items


def render(d: Distilled, session_path: str, tools: list[str], items: list[str],
           jit_after: int = 3) -> str:
    meta = {
        "name": d.name,
        "status": "draft",
        "promoted_from": f"{Path(session_path).name} @ {datetime.now(timezone.utc):%Y-%m-%dT%H:%MZ}",
        "trigger": d.trigger,
        "tools": tools,
        "output": d.output,
        "ensures": d.ensures,
        "jit_after": jit_after,
    }
    fm = yaml.safe_dump(meta, sort_keys=False, default_flow_style=None, width=88, allow_unicode=True)
    steps = []
    for i, st in enumerate(d.steps, 1):
        text = st.text.strip()
        if st.judgment and "[judgment]" not in text:
            text += " [judgment]"
        steps.append(f"{i}. {text}")
    review = "\n".join(f"- [ ] {x}" for x in items) or "- [ ] Nothing flagged; read it anyway."
    return (f"---\n{fm}---\n" + "\n".join(steps) +
            "\n\n## Review\n\nSet `status: active` once every box is resolved.\n\n" + review + "\n")


def build_seeds(d: Distilled, spec: rt.Spec) -> dict:
    """Walk the distilled steps with the session's values to get entry → result
    traces, keyed by the canonical step text the runtime will parse."""
    ctx = {**d.inputs, "state": dict(d.initial_state)}
    out = []
    for st, parsed in zip(d.steps, spec.steps):
        if st.evidence:
            out.append({"text": parsed.text, "entry": rt.norm(ctx),
                        "result": rt.norm({"set": st.set, "state": st.state, "halt": st.halt})})
        ctx.update(st.set)
        ctx["state"] = {**ctx["state"], **st.state}
        if st.halt:
            break
    return {"initial_state": rt.norm(d.initial_state), "steps": out}


# ─────────────────────────── promote ────────────────────────────

@dataclass
class Promotion:
    md_path: Path
    seeds_path: Path
    review: list[str]
    kept: int
    dropped: int


def promote(session_path: str | Path, out_dir: str | Path, llm: rt.LLM,
            tool_map: dict[str, str] | None = None, jit_after: int = 3) -> Promotion:
    session = parse_transcript(session_path)
    pruned = prune(session)
    tool_names = {c.name: map_tool(c.name, tool_map or {}) for c in pruned.kept}

    d = distill(llm, condense(session, pruned, tool_names), tool_names)
    tools = named_tools(d, tool_names)          # allowlist = what the prose calls, nothing more
    items = review_items(d, pruned, tool_names)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{d.name}.md"
    md_path.write_text(render(d, str(session_path), tools, items, jit_after))

    spec = rt.Spec.load(md_path)
    if len(spec.steps) != len(d.steps):
        raise ValueError(f"rendered {len(spec.steps)} steps but distilled {len(d.steps)} — "
                         f"a step's text probably starts with '## ' or a number")
    seeds_path = md_path.with_suffix(".seeds.json")
    seeds_path.write_text(json.dumps(build_seeds(d, spec), indent=2))
    return Promotion(md_path, seeds_path, items, len(pruned.kept), len(pruned.dropped))


# ─────────────────────────── demo ───────────────────────────────

def _demo_session(path: Path) -> None:
    """A realistic exploratory session in Claude Code's JSONL shape: a search,
    a failed pdftotext attempt, a rejected write, a user correction, a retry."""
    lines: list[dict] = []
    u = lambda c: lines.append({"type": "user", "message": {"role": "user", "content": c}})
    a = lambda c: lines.append({"type": "assistant", "message": {"role": "assistant", "content": c}})
    use = lambda i, n, inp: {"type": "tool_use", "id": i, "name": n, "input": inp}
    res = lambda i, c, err=False: {"type": "tool_result", "tool_use_id": i, "content": c, "is_error": err}
    pdf = {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"}

    u("Find my latest invoice email and log it in the AP sheet.")
    a([{"type": "text", "text": "I'll find the most recent invoice email."},
       use("c1", "mcp__gmail__search", {"q": "invoice has:attachment", "max": 1})])
    u([res("c1", json.dumps([{"id": "m_31", "from": "billing@acme.example", "attachment": "a.pdf"}]))])
    a([use("c2", "Bash", {"command": "pdftotext a.pdf -"})])
    u([res("c2", "bash: pdftotext: command not found", err=True)])
    a([use("c3", "mcp__pdf__read", {"ref": "a.pdf"})])
    u([res("c3", json.dumps(pdf))])
    a([use("c4", "TodoWrite", {"todos": [{"content": "log invoice", "status": "in_progress"}]})])
    u([res("c4", "ok")])
    a([{"type": "text", "text": "Acme Corp, $120.50, due Jan 15. Adding it to the sheet."},
       use("c5", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c5", "The user doesn't want to proceed with this tool use. The tool use was rejected.")])
    u("Wait — check the vendor against our vendor list first. ACME Inc. on some invoices is "
      "the same as Acme Corp. Anything not on the list goes to review, not the sheet.")
    a([use("c6", "mcp__sheets__read", {"range": "Vendors!A:A"})])
    u([res("c6", json.dumps(["Acme Corp", "Globex"]))])
    a([{"type": "text", "text": "Acme Corp is on the list."},
       use("c7", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c7", json.dumps({"status": "appended", "row": 42}))])
    u("Perfect. That's what should happen for every invoice email.")
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


class FakeDistiller:
    """Stands in for the LLM. Returns what a good distillation of the demo
    session looks like; the real path sends `condense()` output to Claude."""

    def complete(self, system, prompt):
        self.prompt = prompt
        return json.dumps({
            "name": "invoice-triage",
            "trigger": {"event": "email.received", "filter": "has_attachment"},
            "inputs": {"has_attachment": True, "attachment": "a.pdf", "received": "2026-12-19"},
            "initial_state": {"vendors": ["Acme Corp", "Globex"]},
            "output": {"vendor": "str", "amount": "Decimal", "due": "date", "status": "str"},
            "ensures": ["amount > 0", "due >= received", 'status in ["booked", "review"]'],
            "steps": [
                {"text": "Read the attached PDF with `pdf.read`. Set `vendor`, `amount` (plain "
                         "decimal string) and `due` (ISO date).",
                 "evidence": ["c3"],
                 "set": {"vendor": "Acme Corp", "amount": "120.50", "due": "2027-01-15"}},
                {"text": "Match `vendor` against `state.vendors`, allowing for name variants like "
                         "\"ACME Inc.\" vs \"Acme Corp\". If it matches, set `vendor` to the canonical "
                         "name. If not, set `status` to \"review\" and stop.",
                 "judgment": True, "evidence": ["c6"],
                 "set": {"vendor": "Acme Corp", "match_reason": "exact match"}},
                {"text": "Append (vendor, amount, due) to the AP sheet with `sheets.append`. Set "
                         "`status` to \"booked\" and record `last_vendor` in state.",
                 "evidence": ["c7"],
                 "set": {"status": "booked"}, "state": {"last_vendor": "Acme Corp"}},
            ],
            "dropped": [
                {"what": "gmail.search for the latest invoice",
                 "why": "the email.received trigger supplies the attachment"},
                {"what": "first sheets.append before vendor check",
                 "why": "user rejected it and asked for the vendor check first"},
            ],
            "open_questions": [
                "The session read vendors from Vendors!A:A once; should production re-read the "
                "sheet each run (add `sheets.read` to step 2) or keep `state.vendors`?"],
        })


def demo() -> None:
    import shutil
    import tempfile
    from datetime import date

    work = Path(tempfile.mkdtemp(prefix="promote-demo-"))
    sess = work / "session.jsonl"
    _demo_session(sess)

    print("── 1. parse + prune ─────────────────────────────────────────")
    s = parse_transcript(sess)
    p = prune(s)
    print(f"{len(s.calls)} calls in session, {len(p.kept)} kept")
    for c, why in p.dropped:
        print(f"  dropped {c.id} {c.name:<22} {why}")

    print("\n── 2. what the distiller sees ───────────────────────────────")
    fake = FakeDistiller()
    promo = promote(sess, work / "processes", fake, jit_after=2)
    print(fake.prompt.split("# Session\n", 1)[1])

    print("\n── 3. promoted draft:", promo.md_path.name, "─────────────────────")
    print(promo.md_path.read_text())

    print("── 4. runtime refuses the draft ─────────────────────────────")
    sheet: list = []
    pdfs = {"a.pdf": {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"},
            "b.pdf": {"vendor": "ACME Inc.", "total": "75.00", "due": "2027-01-20"}}
    tools = [
        rt.Tool("pdf.read", lambda ref: dict(pdfs[ref]),
                {"type": "object", "properties": {"ref": {"type": "string"}}}),
        rt.Tool("sheets.append", lambda row: sheet.append(row),
                {"type": "object", "properties": {"row": {"type": "array"}}}, effect=True),
    ]
    runtime = rt.Runtime(rt_fake := __import__("md_runtime").FakeLLM(), tools)
    try:
        runtime.register(promo.md_path)
    except rt.DraftSpec as e:
        print("  ", e)

    print("\n── 5. review: answer the open question, activate ────────────")
    text = promo.md_path.read_text().replace("status: draft", "status: active")
    promo.md_path.write_text(text)
    print("   kept state.vendors; status → active; step text untouched, so seeds still apply")

    spec = runtime.register(promo.md_path)
    store = runtime.stores[spec.name]
    for st in spec.steps:
        r = store.row(st.hash)
        tag = "judgment, never seeded" if st.judgment else f"{r['wins']} seeded win(s)"
        print(f"   step {st.index}: {tag}")

    print("\n── 6. production ────────────────────────────────────────────")
    for i, pdf in enumerate(["a.pdf", "b.pdf"], 1):
        r = runtime.dispatch("email.received", {"has_attachment": True, "attachment": pdf,
                                                "received": date(2026, 12, 19)})[0]
        print(f"   run {i}: {r}")
    print(f"   sheet rows: {len(sheet)}")
    print("   (steps 1 and 3 compiled after ONE production run — the session counted as the first)")
    shutil.rmtree(work)


# ─────────────────────────── cli ────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", nargs="?", help="Claude Code session .jsonl")
    ap.add_argument("-o", "--out", default="processes")
    ap.add_argument("--tool-map", help='JSON file: {"Bash": "shell.run", ...}')
    ap.add_argument("--jit-after", type=int, default=3)
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args(argv)

    if args.demo:
        demo()
        return 0
    if not args.session:
        ap.error("session path required (or --demo)")
    tool_map = json.loads(Path(args.tool_map).read_text()) if args.tool_map else {}
    try:
        promo = promote(args.session, args.out, rt.AnthropicLLM(args.model), tool_map, args.jit_after)
    except ValidationError as e:
        print(f"distiller returned malformed JSON:\n{e}", file=sys.stderr)
        return 1
    print(f"{promo.md_path}  ({promo.kept} calls kept, {promo.dropped} pruned)")
    print(f"{promo.seeds_path}")
    print(f"{len(promo.review)} review item(s):")
    for x in promo.review:
        print(f"  - {x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
