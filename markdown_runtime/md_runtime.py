"""
md_runtime — markdown files as runtime processes, with the LLM as interpreter
and a per-step JIT.

A process is a markdown file: YAML frontmatter (trigger, tools, output schema,
contracts, budget) + numbered prose steps. Each step is its own unit:

    event ─► match trigger ─► for each step:
                                 compiled? ── run code ──┐  (raise / bad shape
                                 else ─── LLM interprets ┤   → evict, interpret)
                                                         ▼
                                 ctx.update(step.set);  halt? → stop
                             ─► validate output schema ─► check `ensures`
                             ─► pass:  commit state + flush deferred effects
                                       count wins → compile stable steps
                             ─► fail & compiled steps ran:
                                       re-run fully interpreted (reference)
                                       ref passes → evict first compiled step
                                                    whose output diverged
                                       ref fails  → input is bad; keep code

Rules:
  * Markdown is the only source. A step's cache key hashes the process header
    plus every step text up to and including it, so editing step k
    invalidates steps k..n and leaves earlier ones compiled.
  * Steps tagged [judgment] are never compiled.
  * Step context is JSON-normalized after every step, so compiled code and
    the LLM see identical values and traces can be diffed exactly.
  * Read tools run immediately; write tools are journaled per step and only
    flushed at commit. A failed compiled step's staged writes are discarded.
  * The tool allowlist is enforced by the runtime, not the prompt.

Sketch caveat: compiled code runs via exec() with stripped builtins. A real
version runs it in a subprocess / WASM sandbox.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml
from pydantic import BaseModel, ValidationError, create_model

TYPE_MAP = {"str": str, "int": int, "float": float, "bool": bool,
            "Decimal": Decimal, "date": date, "datetime": datetime}


def _sha(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def norm(obj: Any) -> Any:
    """JSON round-trip: what the LLM sees is exactly what code sees."""
    return json.loads(json.dumps(obj, default=str))


def shape(result: dict) -> str:
    """Structural fingerprint of a step result: keys + value types."""
    s = sorted((k, type(v).__name__) for k, v in result.get("set", {}).items())
    return json.dumps([s, bool(result.get("halt"))])


# ───────────────────────────── spec ─────────────────────────────

@dataclass
class Step:
    index: int                    # 1-based
    text: str
    judgment: bool
    hash: str


@dataclass
class Spec:
    name: str
    trigger: dict
    tools: list[str]
    output_model: type[BaseModel]
    ensures: list[str]
    budget: dict
    state_path: str | None
    steps: list[Step]
    jit_after: int
    shadow_rate: float
    status: str = "active"   # "draft" specs are refused until reviewed
    path: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "Spec":
        text = Path(path).read_text()
        _, fm, body = text.split("---", 2)
        meta = yaml.safe_load(fm)
        out = meta["output"]
        header = _sha(meta["name"], json.dumps(meta.get("tools", [])), json.dumps(out))

        raw: list[str] = []
        for line in body.strip().splitlines():
            if line.startswith("## "):      # steps end at the first section (Review, Notes, ...)
                break
            if re.match(r"^\d+\.\s", line):
                raw.append(re.sub(r"^\d+\.\s+", "", line))
            elif raw and line.strip():
                raw[-1] += " " + line.strip()
        steps = [Step(i + 1, t, "[judgment]" in t, _sha(header, *raw[: i + 1]))
                 for i, t in enumerate(raw)]

        return cls(
            name=meta["name"],
            trigger=meta.get("trigger", {}),
            tools=meta.get("tools", []),
            output_model=create_model(f"{meta['name']}_out",
                                      **{k: (TYPE_MAP[v], ...) for k, v in out.items()}),
            ensures=meta.get("ensures", []),
            budget={"tokens": 50_000, "wall": 120, "turns": 8, **meta.get("budget", {})},
            state_path=meta.get("state"),
            steps=steps,
            jit_after=meta.get("jit_after", 3),
            shadow_rate=meta.get("shadow_rate", 0.0),
            status=meta.get("status", "active"),
            path=str(path),
        )

    def matches(self, event: str, payload: dict) -> bool:
        # NB: the key is `event`, not `on` — YAML 1.1 parses `on` as True.
        if self.trigger.get("event") != event:
            return False
        flt = self.trigger.get("filter")
        return not flt or bool(payload.get(flt))


# ─────────────────────────── contracts ──────────────────────────
# Safe predicate language: comparisons, and/or/not, arithmetic, literals,
# list/tuple literals, names. No calls, attributes or subscripts.

_OPS = {ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Eq: operator.eq, ast.NotEq: operator.ne,
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.In: lambda a, b: a in b,
        ast.NotIn: lambda a, b: a not in b}


def _eval(node: ast.AST, env: dict) -> Any:
    match node:
        case ast.Expression(body=b):
            return _eval(b, env)
        case ast.Constant(value=v):
            return v
        case ast.List(elts=es) | ast.Tuple(elts=es):
            return [_eval(e, env) for e in es]
        case ast.Name(id=n):
            if n not in env:
                raise NameError(f"contract references unknown name {n!r}")
            return env[n]
        case ast.BoolOp(op=ast.And(), values=vs):
            return all(_eval(v, env) for v in vs)
        case ast.BoolOp(op=ast.Or(), values=vs):
            return any(_eval(v, env) for v in vs)
        case ast.UnaryOp(op=ast.Not(), operand=o):
            return not _eval(o, env)
        case ast.UnaryOp(op=ast.USub(), operand=o):
            return -_eval(o, env)
        case ast.BinOp(left=l, op=op, right=r) if type(op) in _OPS:
            return _OPS[type(op)](_eval(l, env), _eval(r, env))
        case ast.Compare(left=l, ops=ops, comparators=cs):
            left = _eval(l, env)
            for op, c in zip(ops, cs):
                right = _eval(c, env)
                if not _OPS[type(op)](left, right):
                    return False
                left = right
            return True
    raise ValueError(f"disallowed syntax in contract: {ast.dump(node)[:60]}")


def check_contracts(exprs: list[str], env: dict) -> list[str]:
    return [e for e in exprs if not _eval(ast.parse(e, mode="eval"), env)]


# ───────────────────────── tools & effects ──────────────────────

@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    schema: dict
    effect: bool = False          # True → deferred until commit


class PermissionDenied(Exception): ...


class DraftSpec(Exception): ...


@dataclass
class ToolGate:
    registry: dict[str, Tool]
    allowed: set[str]
    journal: list[tuple[str, dict]] = field(default_factory=list)

    def call(self, name: str, args: dict) -> Any:
        if name not in self.allowed:
            raise PermissionDenied(f"{name} not in spec's tools allowlist")
        tool = self.registry[name]
        if tool.effect:
            self.journal.append((name, norm(args)))
            return {"status": "staged"}
        return norm(tool.fn(**args))

    def checkpoint(self) -> int:
        return len(self.journal)

    def rollback(self, mark: int) -> None:
        del self.journal[mark:]

    def flush(self) -> None:
        for name, args in self.journal:
            self.registry[name].fn(**args)
        self.journal.clear()

    def visible(self) -> list[Tool]:
        return [t for n, t in self.registry.items() if n in self.allowed]


# ───────────────────────────── store ────────────────────────────

class Store:
    """Per-process state + per-step JIT cache + recent traces."""

    def __init__(self, path: str | None):
        self.db = sqlite3.connect(path or ":memory:")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS steps (
                hash TEXT PRIMARY KEY, code TEXT, wins INT DEFAULT 0,
                shapes TEXT DEFAULT '[]', compiles INT DEFAULT 0);
            CREATE TABLE IF NOT EXISTS traces (hash TEXT, entry TEXT, result TEXT);
        """)

    # state
    def snapshot(self) -> dict:
        return {k: json.loads(v) for k, v in self.db.execute("SELECT k, v FROM kv")}

    def commit_state(self, new: dict) -> None:
        with self.db:
            for k, v in new.items():
                self.db.execute("REPLACE INTO kv VALUES (?, ?)", (k, json.dumps(v, default=str)))

    # jit cache
    def row(self, h: str) -> dict:
        r = self.db.execute("SELECT code, wins, shapes, compiles FROM steps WHERE hash=?", (h,)).fetchone()
        if not r:
            return {"code": None, "wins": 0, "shapes": [], "compiles": 0}
        return {"code": r[0], "wins": r[1], "shapes": json.loads(r[2]), "compiles": r[3]}

    def record_win(self, h: str, entry: dict, result: dict) -> int:
        r = self.row(h)
        shapes = sorted(set(r["shapes"]) | {shape(result)})
        with self.db:
            self.db.execute("INSERT INTO steps (hash, wins, shapes) VALUES (?, 1, ?) "
                            "ON CONFLICT(hash) DO UPDATE SET wins = wins + 1, shapes = ?",
                            (h, json.dumps(shapes), json.dumps(shapes)))
            self.db.execute("INSERT INTO traces VALUES (?, ?, ?)", (h, json.dumps(entry), json.dumps(result)))
            self.db.execute("DELETE FROM traces WHERE hash=? AND rowid NOT IN "
                            "(SELECT rowid FROM traces WHERE hash=? ORDER BY rowid DESC LIMIT 5)", (h, h))
        return r["wins"] + 1

    def traces(self, h: str) -> list[tuple[dict, dict]]:
        return [(json.loads(e), json.loads(r))
                for e, r in self.db.execute("SELECT entry, result FROM traces WHERE hash=?", (h,))]

    def set_code(self, h: str, code: str) -> None:
        with self.db:
            self.db.execute("UPDATE steps SET code=?, compiles = compiles + 1 WHERE hash=?", (code, h))

    def evict(self, h: str) -> None:
        # drop code and reset wins: the step must re-earn compilation
        with self.db:
            self.db.execute("UPDATE steps SET code=NULL, wins=0 WHERE hash=?", (h,))


# ───────────────────────────── LLM ──────────────────────────────

class LLM(Protocol):
    def agent_turn(self, system: str, messages: list[dict], tools: list[dict]) -> dict:
        """→ {"tool": name, "args": {...}, "id": str, "tokens": int} or {"text": str, "tokens": int}"""
    def complete(self, system: str, prompt: str) -> str: ...


class AnthropicLLM:
    def __init__(self, model: str = "claude-sonnet-5-5"):
        import anthropic
        self.client, self.model = anthropic.Anthropic(), model

    @staticmethod
    def _api_name(name: str) -> str:
        # The Messages API allows only [a-zA-Z0-9_-] in tool names; runtime
        # names like `pdf.read` are translated on the way out and back.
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


# ───────────────────────── step interpreter ─────────────────────

class BudgetExceeded(Exception): ...


@dataclass
class Budget:
    tokens: int
    wall: float
    used: int = 0
    t0: float = field(default_factory=time.monotonic)

    def charge(self, n: int) -> None:
        self.used += n
        if self.used > self.tokens or time.monotonic() - self.t0 > self.wall:
            raise BudgetExceeded(f"tokens={self.used}")


STEP_SYSTEM = """You are the runtime executing ONE step of a process written in
markdown. Do only the current step. Use only the tools provided. When the step
is complete, call `done` with:
  set:   new or updated context variables (use short snake_case names that
         later steps and the output schema refer to)
  state: persistent state updates, if the step calls for any
  halt:  true only if the step says to stop
Do not invent data."""

DONE_SCHEMA = {"type": "object", "properties": {
    "set": {"type": "object"}, "state": {"type": "object"}, "halt": {"type": "boolean"}},
    "required": ["set"]}


def interpret_step(spec: Spec, step: Step, ctx: dict, llm: LLM, gate: ToolGate, budget: Budget) -> dict:
    outline = "\n".join(f"{'→' if s.index == step.index else ' '} {s.index}. {s.text}" for s in spec.steps)
    tools = [{"name": t.name, "description": t.name, "input_schema": t.schema} for t in gate.visible()]
    tools.append({"name": "done", "description": "Finish this step", "input_schema": DONE_SCHEMA})
    messages: list[dict] = [{"role": "user", "content":
        f"# Process: {spec.name}\n{outline}\n\nCURRENT STEP {step.index}\n"
        f"Output fields the process must end with: {list(spec.output_model.model_fields)}\n\n"
        f"# Context\n{json.dumps(ctx)}"}]

    for _ in range(spec.budget["turns"]):
        turn = llm.agent_turn(STEP_SYSTEM, messages, tools)
        budget.charge(turn.get("tokens", 0))
        if "tool" not in turn:
            messages += [{"role": "assistant", "content": turn["text"]},
                         {"role": "user", "content": "Call a tool or `done`."}]
            continue
        if turn["tool"] == "done":
            a = turn["args"]
            return {"set": a.get("set", {}), "state": a.get("state", {}), "halt": bool(a.get("halt"))}
        try:
            result = gate.call(turn["tool"], turn["args"])
        except PermissionDenied as e:
            result = {"error": str(e)}
        tid = turn.get("id", f"t{len(messages)}")
        messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": tid,
                                               "name": turn["tool"], "input": turn["args"]}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                          "content": json.dumps(result)}]}]
    raise BudgetExceeded(f"step {step.index}: out of turns")


# ─────────────────────────────── JIT ────────────────────────────

COMPILE_SYSTEM = """Compile ONE step of a markdown process into Python:

    def step(ctx: dict, tool) -> dict

`ctx` holds JSON values (str/int/float/bool/list/dict/None); `ctx["state"]` is
persistent state. Call tools only as tool(name, args). Return
{"set": {...}, "state": {...}, "halt": bool} with exactly the keys and value
types shown in the traces. `Decimal`, `date`, `datetime` are in scope.
No imports, no I/O, no eval/exec. Output only the code."""

_BANNED = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr",
           "delattr", "globals", "locals", "vars", "breakpoint", "input"}
_B = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
_SAFE_BUILTINS = {n: _B[n] for n in (
    "len", "str", "int", "float", "bool", "dict", "list", "tuple", "set", "min", "max",
    "sum", "sorted", "any", "all", "round", "abs", "isinstance", "enumerate", "zip",
    "range", "ValueError", "KeyError", "Exception")}


def validate_compiled(code: str) -> None:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError(f"{type(node).__name__} not allowed")
        if isinstance(node, ast.Name) and node.id in _BANNED:
            raise ValueError(f"banned name {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private/dunder attribute access not allowed")
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "step"]
    if len(fns) != 1 or [a.arg for a in fns[0].args.args] != ["ctx", "tool"]:
        raise ValueError("must define step(ctx, tool)")


def load_compiled(code: str) -> Callable:
    ns: dict = {"__builtins__": _SAFE_BUILTINS, "Decimal": Decimal, "date": date, "datetime": datetime}
    exec(code, ns)  # sketch only — sandbox this for real
    return ns["step"]


class ShapeMismatch(Exception): ...


# ───────────────────────────── runtime ──────────────────────────

@dataclass
class StepTrace:
    index: int
    hash: str
    mode: str                     # C compiled | I interpreted | I* evicted→interpreted | J judgment | R replayed
    entry: dict
    result: dict
    effects: list = field(default_factory=list)   # writes this step staged


@dataclass
class Attempt:
    trace: list[StepTrace]
    gate: ToolGate
    state_updates: dict
    output: dict | None = None
    violations: list[str] = field(default_factory=list)
    error: str | None = None
    budget: Budget | None = None

    @property
    def tokens(self) -> int:
        return self.budget.used if self.budget else 0

    @property
    def ok(self) -> bool:
        return self.output is not None

    @property
    def used_compiled(self) -> bool:
        return any(t.mode == "C" for t in self.trace)


@dataclass
class RunResult:
    process: str
    steps: str                    # e.g. "C J C"
    output: dict | None
    violations: list[str] = field(default_factory=list)
    error: str | None = None
    evicted: list[int] = field(default_factory=list)
    note: str = ""
    tokens: int = 0               # LLM tokens spent on this run, blame/shadow runs included

    def __str__(self) -> str:
        bits = [f"[{self.steps}]", f"tok={self.tokens}"]
        if self.output:
            bits.append(f"status={self.output.get('status')} amount={self.output.get('amount')}")
        if self.violations:
            bits.append(f"violations={self.violations}")
        if self.error:
            bits.append(f"error={self.error}")
        if self.evicted:
            bits.append(f"evicted steps {self.evicted}")
        if self.note:
            bits.append(self.note)
        return "  ".join(bits)


class Runtime:
    def __init__(self, llm: LLM, tools: list[Tool], seed: int = 0, replay: bool = True):
        self.llm = llm
        self.replay = replay      # replay non-compiled steps during blame runs
        self.tools = {t.name: t for t in tools}
        self.specs: list[Spec] = []
        self.stores: dict[str, Store] = {}
        self.rng = random.Random(seed)

    def register(self, path: str | Path, allow_draft: bool = False) -> Spec:
        spec = Spec.load(path)
        if spec.status == "draft" and not allow_draft:
            raise DraftSpec(f"{spec.name} is a draft — review it, then set `status: active`")
        if unknown := set(spec.tools) - self.tools.keys():
            raise ValueError(f"{spec.name}: unknown tools {unknown}")
        self.specs.append(spec)
        self.stores[spec.name] = Store(spec.state_path)
        self._load_seeds(spec)
        return spec

    def _load_seeds(self, spec: Spec) -> None:
        """Seed traces from `<name>.seeds.json` (written by promote.py).
        A seed applies only if its step text is unchanged since promotion —
        an edited step was edited for a reason and must earn its own runs.
        Each applied seed counts as one win and one compile example."""
        side = Path(spec.path).with_suffix(".seeds.json")
        if not side.exists():
            return
        seeds = json.loads(side.read_text())
        store = self.stores[spec.name]
        if seeds.get("initial_state") and not store.snapshot():
            store.commit_state(seeds["initial_state"])
        by_text = {sd["text"]: sd for sd in seeds["steps"]}
        for step in spec.steps:
            sd = by_text.get(step.text)
            if step.judgment or not sd or store.traces(step.hash):
                continue
            store.record_win(step.hash, sd["entry"], sd["result"])

    def dispatch(self, event: str, payload: dict) -> list[RunResult]:
        return [self.run(s, payload) for s in self.specs if s.matches(event, payload)]

    # ---- one triggered run ----
    def run(self, spec: Spec, inp: dict) -> RunResult:
        store = self.stores[spec.name]
        att = self._execute(spec, store, inp, use_compiled=True)
        inline_evicted = [t.index for t in att.trace if t.mode == "I*"]

        if att.ok:
            self._commit(spec, store, att)
            note, extra = self._maybe_shadow(spec, store, inp, att)
            return self._result(spec, att, evicted=inline_evicted, note=note,
                                tokens=att.tokens + extra)

        if not att.used_compiled:
            return self._result(spec, att, evicted=inline_evicted)

        # Differential blame: was it the compiled code or the input?
        # The reference run re-interprets compiled steps and replays the rest.
        ref = self._reference(spec, store, inp, att)
        tried = " ".join(t.mode for t in att.trace) + " → "
        if not ref.ok:
            r = self._result(spec, ref, evicted=inline_evicted,
                             note="fails without compiled code too → not the JIT's fault, code kept",
                             tokens=att.tokens + ref.tokens)
            r.steps = tried + r.steps
            return r
        blamed = self._first_divergence(att, ref)
        if blamed:
            store.evict(blamed.hash)
        self._commit(spec, store, ref)
        why = (f"blamed step {blamed.index}" if blamed else
               "first divergence was at an LLM step (noise) → nothing blamed, bad code survives")
        r = self._result(spec, ref, evicted=inline_evicted + ([blamed.index] if blamed else []),
                         note=f"compiled run failed {att.violations or att.error}; {why}",
                         tokens=att.tokens + ref.tokens)
        r.steps = tried + r.steps
        return r

    def _reference(self, spec: Spec, store: Store, inp: dict, att: Attempt) -> Attempt:
        """Interpret-only run. With replay on, any step the attempt did NOT run
        compiled is reused verbatim (result + staged writes) as long as its
        entry context is identical — so only compiled steps get a second
        opinion, and LLM noise elsewhere can't mask or fake a divergence.
        Once an entry differs (downstream of a real divergence), steps are
        interpreted fresh, because the earlier answer was for other input."""
        replay = {t.index: t for t in att.trace if t.mode != "C"} if self.replay else None
        return self._execute(spec, store, inp, use_compiled=False, replay=replay)

    # ---- execution ----
    def _execute(self, spec: Spec, store: Store, inp: dict, use_compiled: bool,
                 replay: dict[int, StepTrace] | None = None) -> Attempt:
        gate = ToolGate(self.tools, set(spec.tools))
        budget = Budget(spec.budget["tokens"], spec.budget["wall"])
        ctx: dict = {**norm(inp), "state": store.snapshot()}   # typed `inp` kept for contracts
        att = Attempt(trace=[], gate=gate, state_updates={}, budget=budget)

        try:
            for step in spec.steps:
                entry = norm(ctx)
                row = store.row(step.hash)
                mode = "J" if step.judgment else "I"
                result = None
                step_mark = gate.checkpoint()

                if replay and (prev := replay.get(step.index)) and prev.entry == entry:
                    result, mode = prev.result, "R"
                    gate.journal.extend(prev.effects)

                elif use_compiled and row["code"] and not step.judgment:
                    mark = gate.checkpoint()
                    try:
                        result = norm(load_compiled(row["code"])(dict(entry), gate.call))
                        if shape(result) not in row["shapes"]:
                            raise ShapeMismatch(shape(result))
                        mode = "C"
                    except Exception:
                        gate.rollback(mark)          # discard staged writes
                        store.evict(step.hash)
                        result, mode = None, "I*"

                if result is None:
                    result = norm(interpret_step(spec, step, entry, self.llm, gate, budget))

                ctx.update(result.get("set", {}))
                att.state_updates.update(result.get("state", {}))
                ctx["state"] = {**ctx["state"], **result.get("state", {})}
                att.trace.append(StepTrace(step.index, step.hash, mode, entry, result,
                                           effects=list(gate.journal[step_mark:])))
                if result.get("halt"):
                    break

            fields = spec.output_model.model_fields
            out = spec.output_model.model_validate({k: ctx.get(k) for k in fields})
        except (ValidationError, BudgetExceeded, PermissionDenied) as e:
            att.error = f"{type(e).__name__}: {str(e).splitlines()[0]}"
            return att

        if violations := check_contracts(spec.ensures, {**inp, **out.model_dump()}):
            att.violations = violations
            return att
        att.output = out.model_dump()
        return att

    def _commit(self, spec: Spec, store: Store, att: Attempt) -> None:
        store.commit_state(att.state_updates)
        att.gate.flush()
        for t in att.trace:
            if t.mode in ("I", "I*", "R") and not spec.steps[t.index - 1].judgment:
                wins = store.record_win(t.hash, t.entry, t.result)
                if wins >= spec.jit_after and not store.row(t.hash)["code"]:
                    self._compile(spec, store, spec.steps[t.index - 1])

    @staticmethod
    def _first_divergence(att: Attempt, ref: Attempt) -> StepTrace | None:
        # With replay, non-compiled steps are identical until a compiled step
        # diverges, so the first divergence is always a compiled step. Without
        # replay, a noisy LLM step can diverge first and nothing gets blamed.
        for a, r in zip(att.trace, ref.trace):
            if a.result != r.result:
                return a if a.mode == "C" else None
        return None

    def _maybe_shadow(self, spec: Spec, store: Store, inp: dict, att: Attempt) -> tuple[str, int]:
        """Occasionally re-run interpreted (effects never flushed) to catch drift.
        Runs AFTER commit: it catches a wrong-but-contract-passing compiled step
        for next time; it cannot undo this run's writes."""
        if not att.used_compiled or self.rng.random() >= spec.shadow_rate:
            return "", 0
        ref = self._reference(spec, store, inp, att)
        if ref.ok and (blamed := self._first_divergence(att, ref)):
            store.evict(blamed.hash)
            return f"shadow run: step {blamed.index} drifted, evicted", ref.tokens
        return "shadow run: agrees", ref.tokens

    def _compile(self, spec: Spec, store: Store, step: Step) -> None:
        examples = "\n".join(f"entry: {json.dumps(e)}\nresult: {json.dumps(r)}"
                             for e, r in store.traces(step.hash))
        code = self.llm.complete(COMPILE_SYSTEM,
            f"# Process: {spec.name}\nTools: {spec.tools}\n\nSTEP {step.index}: {step.text}\n\n"
            f"# Traces\n{examples}")
        code = re.sub(r"^```(?:python)?|```$", "", code.strip(), flags=re.M).strip()
        try:
            validate_compiled(code)
            # replay recorded traces before trusting the code
            for entry, expected in store.traces(step.hash):
                stub = ToolGate(self.tools, set(spec.tools))
                if norm(load_compiled(code)(dict(entry), stub.call)) != expected:
                    return
        except Exception:
            return                               # keep interpreting; retry after more wins
        store.set_code(step.hash, code)

    @staticmethod
    def _result(spec: Spec, att: Attempt, evicted: list[int], note: str = "",
                tokens: int | None = None) -> RunResult:
        return RunResult(spec.name, " ".join(t.mode for t in att.trace), att.output,
                         att.violations, att.error, sorted(set(evicted)), note,
                         att.tokens if tokens is None else tokens)


# ───────────────────────────── demo ─────────────────────────────

DEMO_SPEC = """---
name: invoice-triage
trigger: { event: email.received, filter: has_attachment }
tools: [pdf.read, sheets.append]
output: { vendor: str, amount: Decimal, due: date, status: str }
ensures:
  - amount > 0
  - due >= received
  - status in ['booked', 'review']
jit_after: 2
---
1. Read the attached PDF with `pdf.read`. Set `vendor`, `amount` (plain decimal
   string) and `due` (ISO date).
2. Match `vendor` against `state.vendors`, allowing for name variants like
   "ACME Inc." vs "Acme Corp". If it matches, set `vendor` to the canonical
   name. If not, set `status` to "review" and stop. [judgment]
3. Append (vendor, amount, due) to the AP sheet with `sheets.append`. Set
   `status` to "booked" and record `last_vendor` in state.
"""


class FakeLLM:
    """Scripted backend so the demo runs offline. Its 'interpretation' is
    robust (handles $ and commas); its first compile of step 1 is naive."""

    def agent_turn(self, system, messages, tools):
        first = messages[0]["content"]
        n = int(re.search(r"CURRENT STEP (\d+)", first).group(1))
        ctx = json.loads(first.split("# Context\n", 1)[1])
        results = [json.loads(m["content"][0]["content"]) for m in messages[1:]
                   if m["role"] == "user" and isinstance(m["content"], list)]
        done = lambda **a: {"tool": "done", "args": a, "id": "d", "tokens": 150}

        if n == 1:
            if not results:
                return {"tool": "pdf.read", "args": {"ref": ctx["attachment"]}, "id": "r", "tokens": 300}
            doc = results[0]
            amount = str(Decimal(doc["total"].replace("$", "").replace(",", "")))
            return done(set={"vendor": doc["vendor"], "amount": amount, "due": doc["due"]})
        if n == 2:
            key = lambda s: s.lower().split()[0].strip(".,")
            match = next((v for v in ctx["state"]["vendors"] if key(v) == key(ctx["vendor"])), None)
            if match:
                # realistic LLM noise: same decision, different wording each call
                self.calls += 1
                reason = ["first word matches", "same company, different suffix",
                          "name variant of a known vendor"][self.calls % 3]
                return done(set={"vendor": match, "match_reason": reason})
            return done(set={"status": "review"}, halt=True)
        if n == 3:
            if not results:
                return {"tool": "sheets.append", "args": {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]},
                        "id": "a", "tokens": 200}
            return done(set={"status": "booked"}, state={"last_vendor": ctx["vendor"]})

    def __init__(self):
        self.compiles = {1: 0}     # per instance, so separate runtimes don't share state
        self.calls = 0

    def complete(self, system, prompt):
        n = int(re.search(r"STEP (\d+):", prompt).group(1))
        if n == 1:
            self.compiles[1] += 1
            clean = ('doc["total"]' if self.compiles[1] == 1           # naive first compile
                     else 'doc["total"].replace("$", "").replace(",", "")')
            return f'''```python
def step(ctx, tool):
    doc = tool("pdf.read", {{"ref": ctx["attachment"]}})
    return {{"set": {{"vendor": doc["vendor"], "amount": str(Decimal({clean})),
                      "due": doc["due"]}}, "state": {{}}, "halt": False}}
```'''
        if n == 3:
            return '''def step(ctx, tool):
    tool("sheets.append", {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]})
    return {"set": {"status": "booked"}, "state": {"last_vendor": ctx["vendor"]}, "halt": False}'''
        return "raise ValueError('judgment steps are never compiled')"


if __name__ == "__main__":
    import tempfile

    sheet: list = []
    pdfs = {
        "a.pdf": {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"},
        "b.pdf": {"vendor": "ACME Inc.", "total": "75.00", "due": "2027-01-20"},
        "c.pdf": {"vendor": "Initech", "total": "300.00", "due": "2027-02-01"},
        "d.pdf": {"vendor": "Globex", "total": "$1,200.50", "due": "2027-01-31"},
        "e.pdf": {"vendor": "Globex", "total": "-5.00", "due": "2027-01-31"},
    }
    tools = [
        Tool("pdf.read", lambda ref: dict(pdfs[ref]),
             {"type": "object", "properties": {"ref": {"type": "string"}}}),
        Tool("sheets.append", lambda row: sheet.append(row),
             {"type": "object", "properties": {"row": {"type": "array"}}}, effect=True),
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(DEMO_SPEC)

    rt = Runtime(FakeLLM(), tools)
    spec = rt.register(f.name)
    store = rt.stores[spec.name]
    store.commit_state({"vendors": ["Acme Corp", "Globex"]})

    def fire(label: str, pdf: str) -> None:
        r = rt.dispatch("email.received", {"has_attachment": True, "attachment": pdf,
                                           "received": date(2026, 12, 19)})[0]
        print(f"{label:<34} {r}")

    print("legend: C compiled · I interpreted · J judgment (always LLM) · I* compiled failed → interpreted · R replayed\n")
    fire("1  Acme Corp", "a.pdf")
    fire("2  Acme Corp (steps 1,3 compile)", "a.pdf")
    fire("3  'ACME Inc.' variant", "b.pdf")
    fire("4  unknown vendor → halts", "c.pdf")
    fire("5  '$1,200.50' breaks naive step 1", "d.pdf")
    fire("6  (step 1 re-earning)", "a.pdf")
    fire("7  step 1 recompiled, robust", "d.pdf")

    # Plant a bad compile of step 3: right shape, wrong status. The contract
    # catches it; the question is whether blame lands on step 3.
    store.db.execute("UPDATE steps SET code=? WHERE hash=?", (
        'def step(ctx, tool):\n'
        '    tool("sheets.append", {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]})\n'
        '    return {"set": {"status": "paid"}, "state": {"last_vendor": ctx["vendor"]}, "halt": False}',
        spec.steps[2].hash))

    rt.replay = False
    fire("8a bad step 3, replay OFF", "a.pdf")
    rt.replay = True
    fire("8b same bad step 3, replay ON", "a.pdf")
    fire("9  negative amount on invoice", "e.pdf")

    print(f"\nsheet rows: {len(sheet)}  (runs 4 and 9 wrote nothing; 8a/8b each wrote once, "
          f"from the reference run)")
