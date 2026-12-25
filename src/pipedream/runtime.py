"""The runtime: interpret steps with an LLM, compile the stable ones, prove every run.

    for each step:
        compiled?  run the code; on exception or unseen output shape → evict, interpret
        else       the LLM interprets the step with the allowed tools
    validate output ─► check `ensures`
    pass  → commit state, flush journaled writes, count wins, compile stable steps
    fail  → if compiled steps ran: reference run (compiled steps re-interpreted,
            everything else replayed) → evict the first compiled step that diverged,
            or keep the code if the reference run fails too (bad input)

A failed run has no side effects: writes are journaled and flushed only after
the output passes the schema and every contract.

A step can call another skill as the tool `skills.<name>`. The callee runs with
its own permissions, steps and JIT, but it doesn't commit: its held writes join
the caller's journal, and its state and wins are settled only when the
outermost run commits. So nothing anywhere is written unless everything passes.
"""
from __future__ import annotations

import ast
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from .llm import LLM
from .process import Spec, Step, check_contracts


def norm(obj: Any) -> Any:
    """JSON round-trip, so the LLM and compiled code see identical values."""
    return json.loads(json.dumps(obj, default=str))


def shape(result: dict) -> str:
    """Structural fingerprint of a step result: keys, value types, halt."""
    s = sorted((k, type(v).__name__) for k, v in result.get("set", {}).items())
    return json.dumps([s, bool(result.get("halt"))])


# ─────────────────────────── tools ──────────────────────────────

@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    schema: dict = field(default_factory=lambda: {"type": "object"})
    description: str = ""
    effect: bool | Callable[[dict], bool] = False   # True, or decided per call (http: POST yes, GET no)
    check: Callable[[dict], Any] | None = None      # policy check, run before the call is made or held
    skill: Spec | None = None                       # set for `skills.<name>` tools
    owner: str | None = None                        # skill whose policy this tool enforces

    def is_write(self, args: dict, writes: set[str] = frozenset()) -> bool:
        return self.name in writes or (self.effect(args) if callable(self.effect) else bool(self.effect))


class PermissionDenied(Exception): ...


class DraftSpec(Exception): ...


class SkillFailed(Exception):
    """A called skill failed its schema or contracts; the caller sees this as a tool error."""


@dataclass
class ToolGate:
    """Enforces the allowlist and journals writes until commit.

    Journal entries carry the tool that will perform them, so a write staged by
    a called skill is later sent with that skill's own policy."""
    registry: dict[str, Tool]
    allowed: set[str]
    writes: set[str]
    call_skill: Callable | None = None
    budget: Budget | None = None
    journal: list[tuple[str, dict, Tool]] = field(default_factory=list)
    reads: list[list] = field(default_factory=list)        # [name, args, result(, nested writes)]
    settles: list[Callable[[], None]] = field(default_factory=list)   # called skills, settled at commit

    def call(self, name: str, args: dict) -> Any:
        if name not in self.allowed:
            raise PermissionDenied(f"`{name}` is not in this process's `allowed-tools`")
        tool = self.registry[name]
        if tool.skill is not None:
            result, entries, settle, tokens = self.call_skill(tool.skill, norm(args))
            self.journal.extend(entries)
            self.settles.append(settle)
            if self.budget:
                self.budget.used += tokens
            self.reads.append([name, norm(args), result, [[n, a] for n, a, _ in entries]])
            return result
        if tool.check:
            tool.check(args)                              # PolicyError goes back to the caller
        if tool.is_write(args, self.writes):
            self.journal.append((name, norm(args), tool))
            return {"status": "staged"}
        result = norm(tool.fn(**args))
        self.reads.append([name, norm(args), result])
        return result

    def checkpoint(self) -> tuple[int, int]:
        return len(self.journal), len(self.settles)

    def rollback(self, mark: tuple[int, int]) -> None:
        del self.journal[mark[0]:]
        del self.settles[mark[1]:]

    def flush(self) -> list[str]:
        """Run the held writes, in order. Returns errors; a write that fails stops the rest."""
        errors = send([(n, a, t) for n, a, t in self.journal if n != "approval.request"])
        self.journal.clear()
        return errors

    def visible(self) -> list[Tool]:
        return [t for n, t in self.registry.items() if n in self.allowed]


def send(entries: list[tuple[str, dict, Tool]]) -> list[str]:
    """Perform held writes in order; the first failure stops the rest."""
    errors = []
    for i, (name, args, tool) in enumerate(entries):
        try:
            result = tool.fn(**args)
        except Exception as e:
            errors.append(f"{name} failed: {type(e).__name__}: {e}")
            errors += [f"{n} not run" for n, _, _ in entries[i + 1:]]
            break
        if isinstance(result, dict) and isinstance(result.get("status"), int) and result["status"] >= 400:
            errors.append(f"{name} returned HTTP {result['status']}")
            errors += [f"{n} not run" for n, _, _ in entries[i + 1:]]
            break
    return errors



# ─────────────────────────── store ──────────────────────────────

class Store:
    """Per-process SQLite: persistent state, per-step JIT cache, recent traces."""

    def __init__(self, path: str | None = None):
        self.db = sqlite3.connect(path or ":memory:", check_same_thread=False)   # callers serialize access
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT);
            CREATE TABLE IF NOT EXISTS steps (
                hash TEXT PRIMARY KEY, code TEXT, wins INT DEFAULT 0, shapes TEXT DEFAULT '[]');
            CREATE TABLE IF NOT EXISTS traces (hash TEXT, entry TEXT, result TEXT, reads TEXT, writes TEXT);
            CREATE TABLE IF NOT EXISTS pending (id TEXT PRIMARY KEY, created TEXT, input TEXT,
                                                writes TEXT, state TEXT, requests TEXT);
        """)

    def snapshot(self) -> dict:
        return {k: json.loads(v) for k, v in self.db.execute("SELECT k, v FROM kv")}

    def commit_state(self, new: dict) -> None:
        with self.db:
            for k, v in new.items():
                self.db.execute("REPLACE INTO kv VALUES (?, ?)", (k, json.dumps(v, default=str)))

    def reset_state(self, state: dict) -> None:
        with self.db:
            self.db.execute("DELETE FROM kv")
        self.commit_state(state)

    def row(self, h: str) -> dict:
        r = self.db.execute("SELECT code, wins, shapes FROM steps WHERE hash=?", (h,)).fetchone()
        return {"code": r[0], "wins": r[1], "shapes": json.loads(r[2])} if r else \
               {"code": None, "wins": 0, "shapes": []}

    def record_win(self, h: str, entry: dict, result: dict, reads: list | None = None,
                   writes: list | None = None) -> int:
        shapes = json.dumps(sorted(set(self.row(h)["shapes"]) | {shape(result)}))
        with self.db:
            self.db.execute("INSERT INTO steps (hash, wins, shapes) VALUES (?, 1, ?) "
                            "ON CONFLICT(hash) DO UPDATE SET wins = wins + 1, shapes = ?", (h, shapes, shapes))
            self.db.execute("INSERT INTO traces VALUES (?, ?, ?, ?, ?)",
                            (h, json.dumps(entry), json.dumps(result), json.dumps(reads or []),
                             json.dumps(writes or [])))
            self.db.execute("DELETE FROM traces WHERE hash=? AND rowid NOT IN "
                            "(SELECT rowid FROM traces WHERE hash=? ORDER BY rowid DESC LIMIT 10)", (h, h))
        return self.row(h)["wins"]

    def traces(self, h: str) -> list[tuple[dict, dict, list, list]]:
        """(entry context, result, tool reads, held writes) for the step's recent successful runs."""
        return [(json.loads(e), json.loads(r), json.loads(rd), json.loads(w)) for e, r, rd, w in
                self.db.execute("SELECT entry, result, reads, writes FROM traces WHERE hash=?", (h,))]

    def install(self, h: str, code: str, shapes: list[str]) -> None:
        """Install reviewed code (a committed script) for a step, keeping its history."""
        with self.db:
            self.db.execute("INSERT INTO steps (hash, code, wins, shapes) VALUES (?, ?, 0, ?) "
                            "ON CONFLICT(hash) DO UPDATE SET code = ?, shapes = ?",
                            (h, code, json.dumps(shapes), code, json.dumps(shapes)))

    def set_code(self, h: str, code: str | None) -> None:
        with self.db:
            self.db.execute("UPDATE steps SET code=? WHERE hash=?", (code, h))

    def park(self, inp: dict, writes: list, state: dict, requests: list) -> str:
        import uuid
        from datetime import datetime, timezone
        pid = uuid.uuid4().hex[:8]
        with self.db:
            self.db.execute("INSERT INTO pending VALUES (?, ?, ?, ?, ?, ?)",
                            (pid, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             json.dumps(inp, default=str), json.dumps(writes), json.dumps(state), json.dumps(requests)))
        return pid

    def pending(self) -> list[dict]:
        cols = ("id", "created", "input", "writes", "state", "requests")
        return [{c: (json.loads(v) if c in ("input", "writes", "state", "requests") else v) for c, v in zip(cols, row)}
                for row in self.db.execute("SELECT * FROM pending ORDER BY created")]

    def take_pending(self, pid: str) -> dict | None:
        row = next((p for p in self.pending() if p["id"] == pid), None)
        if row:
            with self.db:
                self.db.execute("DELETE FROM pending WHERE id=?", (pid,))
        return row

    def evict(self, h: str) -> None:
        """Drop compiled code and reset wins: the step must earn compilation again."""
        with self.db:
            self.db.execute("UPDATE steps SET code=NULL, wins=0 WHERE hash=?", (h,))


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
  set:   new or updated context variables (use the names the step and the
         output fields use)
  state: persistent state updates, if the step calls for any
  halt:  true only if the step says to stop
Do not invent data."""

DONE_SCHEMA = {"type": "object", "properties": {
    "set": {"type": "object"}, "state": {"type": "object"}, "halt": {"type": "boolean"}},
    "required": ["set"]}


def interpret_step(spec: Spec, step: Step, ctx: dict, llm: LLM, gate: ToolGate, budget: Budget) -> dict:
    outline = "\n".join(f"{'→' if s.index == step.index else ' '} {s.index}. {s.text}" for s in spec.steps)
    tools = [{"name": t.name, "description": spec.tool_docs.get(t.name) or t.description or t.name,
              "input_schema": t.schema} for t in gate.visible()]
    tools.append({"name": "done", "description": "Finish this step", "input_schema": DONE_SCHEMA})
    messages: list[dict] = [{"role": "user", "content":
        f"# Process: {spec.name}\n{outline}\n\nCURRENT STEP {step.index}\n"
        f"Output fields the process must end with: {list(spec.output)}\n"
        f"Secrets are placeholders like ${{NAME}}; you never see their values.\n\n"
        f"# Context\n{json.dumps(ctx, sort_keys=True)}"}]

    for _ in range(spec.budget["turns"]):
        turn = llm.agent_turn(STEP_SYSTEM, messages, tools)
        budget.charge(turn.get("tokens", 0))
        if "tool" not in turn:
            messages += [{"role": "assistant", "content": turn.get("text") or "(no text)"},
                         {"role": "user", "content": "Call a tool or `done`."}]
            continue
        if turn["tool"] == "done":
            a = turn["args"]
            return {"set": a.get("set", {}), "state": a.get("state", {}), "halt": bool(a.get("halt"))}
        try:
            result = gate.call(turn["tool"], turn["args"])
        except Exception as e:                          # tool errors go back to the model
            result = {"error": f"{type(e).__name__}: {e}"}
        tid = turn.get("id") or f"t{len(messages)}"
        messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": tid,
                                               "name": turn["tool"], "input": turn["args"]}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                          "content": json.dumps(result, sort_keys=True)}]}]
    raise BudgetExceeded(f"step {step.index}: out of turns")


# ─────────────────────────────── JIT ────────────────────────────

COMPILE_SYSTEM = """Compile ONE step of a markdown process into Python:

    def step(ctx: dict, tool) -> dict

`ctx` holds JSON values; `ctx["state"]` is persistent state. Call tools only as
tool(name, args). Return {"set": {...}, "state": {...}, "halt": bool} with the
same keys and value types as the traces. `Decimal`, `date` and `datetime` are
in scope. No imports, no I/O, no eval/exec. Output only the code."""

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
    exec(code, ns)   # stripped builtins + static checks; not a sandbox — see DESIGN.md
    return ns["step"]


class ShapeMismatch(Exception): ...


def recorded_tools(spec: Spec, tools: dict[str, Tool], reads: list,
                   staged: list) -> Callable[[str, dict], Any]:
    """A tool function for checking compiled code against a recorded run: reads
    return what the interpreter saw then (live data may have changed since);
    a read the interpreter never made is an error; writes are collected into
    `staged` so they can be compared with the writes the interpreter made."""
    def call(name: str, args: dict) -> Any:
        if name not in spec.tools:
            raise PermissionDenied(f"`{name}` is not in this process's `allowed-tools`")
        if tools[name].check:
            tools[name].check(args)
        if tools[name].skill is None and tools[name].is_write(args, set(spec.writes)):
            staged.append([name, norm(args)])
            return {"status": "staged"}
        for entry in reads:
            n, a, result = entry[:3]
            if n == name and a == norm(args):
                staged.extend(entry[3] if len(entry) > 3 else [])   # a called skill's writes
                return result
        raise LookupError(f"compiled code called `{name}` {args}, which the recorded run never did")
    return call


# ───────────────────────────── results ──────────────────────────

@dataclass
class StepTrace:
    index: int
    hash: str
    mode: str                     # C compiled | I interpreted | I* compiled failed → interpreted
    entry: dict                   # J judgment | R replayed from the attempt
    result: dict
    effects: list = field(default_factory=list)   # writes this step staged (name, args, tool)
    reads: list = field(default_factory=list)     # reads and skill calls this step made
    settles: list = field(default_factory=list)   # called skills to settle at commit


@dataclass
class Attempt:
    trace: list[StepTrace]
    gate: ToolGate
    budget: Budget
    state_updates: dict = field(default_factory=dict)
    output: dict | None = None
    violations: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.output is not None

    @property
    def modes(self) -> str:
        return " ".join(t.mode for t in self.trace)


@dataclass
class RunResult:
    process: str
    steps: str                    # e.g. "C J C", or "C J C → I R I" after a reference run
    output: dict | None
    violations: list[str] = field(default_factory=list)
    error: str | None = None
    evicted: list[int] = field(default_factory=list)
    note: str = ""
    tokens: int = 0               # LLM tokens, reference runs included
    write_errors: list[str] = field(default_factory=list)   # held writes that failed when flushed
    reads: list = field(default_factory=list)       # every read and skill call the run made
    pending: str | None = None                      # approval id, if the run is waiting for a person
    approvals: list = field(default_factory=list)   # what was asked
    held: list = field(default_factory=list)        # writes waiting for approval, as {tool: args}

    @property
    def ok(self) -> bool:
        return self.output is not None

    def __str__(self) -> str:
        bits = [f"[{self.steps}]", f"tok={self.tokens}"]
        if self.output:
            bits.append(json.dumps(norm(self.output)))
        if self.violations:
            bits.append(f"violations={self.violations}")
        if self.error:
            bits.append(f"error={self.error}")
        if self.evicted:
            bits.append(f"evicted steps {self.evicted}")
        if self.write_errors:
            bits.append(f"write errors={self.write_errors}")
        if self.pending:
            bits.append(f"waiting for approval {self.pending}: {[a.get('summary') for a in self.approvals]}")
        if self.note:
            bits.append(self.note)
        return "  ".join(bits)


# ───────────────────────────── runtime ──────────────────────────

class Runtime:
    """Runs registered processes. Each gets the built-in primitives, bound to its
    own `hosts`, `files` and `secrets`, plus any extra tools passed in here."""

    def __init__(self, llm: LLM, tools: list[Tool] = (), root: str | Path = ".",
                 env: dict[str, str] | None = None, transport=None, auto_compile: bool = True,
                 primitives_for: Callable[[Spec], list[Tool]] | None = None,
                 store_for: Callable[[Spec], Store] | None = None):
        self.llm = llm
        self.extra = {t.name: t for t in tools}
        self.root, self.env, self.transport = Path(root), env, transport
        self.auto_compile = auto_compile      # False: collect traces, compile via compile_steps()
        self.primitives_for = primitives_for  # override how primitives are built (cases use fixtures)
        self.use_compiled = True              # False: interpret every step (the first pass of a test)
        self.store_for = store_for or (lambda s: Store(s.state_path))
        self.scripts: dict[str, dict[int, Any]] = {}   # skill → committed scripts installed at register
        self.specs: list[Spec] = []
        self.stores: dict[str, Store] = {}
        self.toolsets: dict[str, dict[str, Tool]] = {}

    def register(self, spec: Spec | str | Path, allow_draft: bool = False, store: Store | None = None,
                 primitives: list[Tool] | None = None, _calling: tuple[str, ...] = ()) -> Spec:
        """Register a skill, and every skill it calls (found next to it as `../<name>/`)."""
        from .primitives import make_primitives, urllib_transport
        spec = spec if isinstance(spec, Spec) else Spec.load(spec)
        if spec.name in _calling:
            raise ValueError(f"skills call each other in a cycle: {' → '.join(_calling + (spec.name,))}")
        if spec.name in self.toolsets:
            return next(s for s in self.specs if s.name == spec.name)
        if spec.status == "draft" and not allow_draft:
            raise DraftSpec(f"{spec.name} is a draft — review it, then set `status: active`")
        if primitives is None:
            primitives = (self.primitives_for(spec) if self.primitives_for else
                          make_primitives(spec, self.root, self.env, self.transport or urllib_transport))
        for t in primitives:
            t.owner = spec.name
        skills = {}
        for t in spec.tools:
            if t.startswith("skills."):
                callee = self.register(spec.dir.parent / t.removeprefix("skills."), allow_draft,
                                       _calling=_calling + (spec.name,))
                skills[t] = Tool(t, None, callee.input_schema(), callee.description, skill=callee)
        toolset = {**{t.name: t for t in primitives}, **skills, **self.extra}
        if missing := set(spec.tools) - toolset.keys():
            raise ValueError(f"{spec.name}: no implementation for tools {sorted(missing)}")
        self.specs.append(spec)
        self.toolsets[spec.name] = toolset
        self.stores[spec.name] = store or self.store_for(spec)
        self.install_scripts(spec)
        return spec

    def install_scripts(self, spec: Spec) -> dict[int, Any]:
        """Install every committed script whose step-hash matches the step as written now."""
        from .scripts import fresh_scripts
        found = fresh_scripts(spec)
        for index, script in found.items():
            try:
                validate_compiled(script.code)
            except (ValueError, SyntaxError):
                continue
            self.stores[spec.name].install(spec.steps[index - 1].hash, script.code, script.shapes)
        self.scripts[spec.name] = found
        return found

    def dispatch(self, event: str, payload: dict) -> list[RunResult]:
        return [self.run(s, payload) for s in self.specs if s.matches(event, payload)]

    # ---- one run ----
    def run(self, spec: Spec, inp: dict) -> RunResult:
        final, r = self._run(spec, inp)
        if not final:
            return r
        store = self.stores[spec.name]
        approvals = [a for n, a, _ in final.gate.journal if n == "approval.request"]
        if approvals:
            held = [(t.owner or spec.name, n, a) for n, a, t in final.gate.journal if n != "approval.request"]
            r.pending = store.park(norm(inp), held, final.state_updates, approvals)
            r.approvals, r.held = approvals, [{n: a} for _, n, a in held]
        else:
            r.write_errors = self._commit(spec, store, final)
        return r

    def pending(self, spec: Spec) -> list[dict]:
        return self.stores[spec.name].pending()

    def approve(self, spec: Spec, pid: str) -> list[str]:
        """Send a parked run's writes, each with the policy of the skill that staged it."""
        row = self.stores[spec.name].take_pending(pid)
        if row is None:
            raise KeyError(f"no pending approval {pid} for {spec.name}")
        errors = send([(n, a, self.toolsets[owner][n]) for owner, n, a in row["writes"]])
        self.stores[spec.name].commit_state(row["state"])
        return errors

    def reject(self, spec: Spec, pid: str) -> None:
        if self.stores[spec.name].take_pending(pid) is None:
            raise KeyError(f"no pending approval {pid} for {spec.name}")

    def _call_skill(self, callee: Spec, args: dict):
        """Run a called skill without committing. Returns its output, its held writes,
        a function that settles it when the caller commits, and the tokens it used."""
        try:
            typed = callee.input_model.model_validate(args).model_dump() if callee.input else args
        except ValidationError as e:
            raise SkillFailed(f"`skills.{callee.name}` input: {str(e).splitlines()[0]}") from None
        final, r = self._run(callee, typed)
        if not final:
            raise SkillFailed(f"`skills.{callee.name}` failed: {r.violations or r.error}")
        store = self.stores[callee.name]
        return norm(final.output), list(final.gate.journal), lambda: self._settle(callee, store, final), r.tokens

    def _run(self, spec: Spec, inp: dict) -> tuple[Attempt | None, RunResult]:
        """Execute, with blame if compiled steps broke a contract. Returns the attempt
        to commit (None if the run failed) and the result. Commits nothing."""
        store = self.stores[spec.name]
        if spec.input:
            try:
                inp = {**inp, **spec.input_model.model_validate(inp).model_dump()}
            except ValidationError as e:
                return None, RunResult(spec.name, "", None, error=f"input: {str(e).splitlines()[0]}")
        att = self._execute(spec, store, inp, use_compiled=self.use_compiled)
        evicted = [t.index for t in att.trace if t.mode == "I*"]

        if att.ok:
            return att, self._result(spec, att, evicted)
        if not any(t.mode == "C" for t in att.trace):
            return None, self._result(spec, att, evicted)

        # Blame: re-interpret the compiled steps, replay everything else.
        ref = self._execute(spec, store, inp, use_compiled=False,
                            replay={t.index: t for t in att.trace if t.mode != "C"})
        tokens = att.budget.used + ref.budget.used
        final = None
        if not ref.ok:
            r = self._result(spec, ref, evicted, tokens=tokens,
                             note="fails without compiled code too → input, not the JIT; code kept")
        else:
            blamed = next((a for a, b in zip(att.trace, ref.trace) if a.result != b.result), None)
            if blamed and blamed.mode == "C":
                store.evict(blamed.hash)
                evicted.append(blamed.index)
            final = ref
            r = self._result(spec, ref, evicted, tokens=tokens,
                             note=f"compiled run failed {att.violations or att.error}; "
                                  f"committed the reference run")
        r.steps = f"{att.modes} → {r.steps}"
        return final, r

    def _execute(self, spec: Spec, store: Store, inp: dict, use_compiled: bool = True,
                 replay: dict[int, StepTrace] | None = None) -> Attempt:
        budget = Budget(spec.budget["tokens"], spec.budget["wall"])
        gate = ToolGate(self.toolsets[spec.name], set(spec.tools), set(spec.writes), self._call_skill, budget)
        att = Attempt([], gate, budget)
        ctx: dict = {**norm(inp), "state": store.snapshot()}   # typed `inp` kept for contracts

        try:
            for step in spec.steps:
                entry = norm(ctx)
                mark, rmark = gate.checkpoint(), len(gate.reads)
                mode, result = ("J" if step.judgment else "I"), None
                code = store.row(step.hash)["code"] if use_compiled and not step.judgment else None

                if replay and (prev := replay.get(step.index)) and prev.entry == entry:
                    result, mode = prev.result, "R"
                    gate.journal.extend(prev.effects)
                    gate.settles.extend(prev.settles)
                elif code:
                    try:
                        result = norm(load_compiled(code)(dict(entry), gate.call))
                        if shape(result) not in store.row(step.hash)["shapes"]:
                            raise ShapeMismatch(shape(result))
                        mode = "C"
                    except Exception:
                        gate.rollback(mark)                    # discard this step's staged writes
                        store.evict(step.hash)
                        result, mode = None, "I*"
                if result is None:
                    result = norm(interpret_step(spec, step, entry, self.llm, gate, att.budget))

                ctx.update(result.get("set", {}))
                att.state_updates.update(result.get("state", {}))
                ctx["state"] = {**ctx["state"], **result.get("state", {})}
                att.trace.append(StepTrace(step.index, step.hash, mode, entry, result,
                                           list(gate.journal[mark[0]:]), list(gate.reads[rmark:]),
                                           list(gate.settles[mark[1]:])))
                if result.get("halt"):
                    break
            out = spec.output_model.model_validate({k: ctx.get(k) for k in spec.output})
        except (ValidationError, BudgetExceeded) as e:
            att.error = f"{type(e).__name__}: {str(e).splitlines()[0]}"
            return att

        att.violations = check_contracts(spec.ensures, {**inp, **out.model_dump()})
        if not att.violations:
            att.output = out.model_dump()
        return att

    def _commit(self, spec: Spec, store: Store, att: Attempt) -> list[str]:
        """Send every held write (called skills' included), then settle state and wins."""
        errors = att.gate.flush()
        self._settle(spec, store, att)
        return errors

    def _settle(self, spec: Spec, store: Store, att: Attempt) -> None:
        store.commit_state(att.state_updates)
        for settle in att.gate.settles:
            settle()
        for t in att.trace:
            step = spec.steps[t.index - 1]
            if t.mode in ("I", "I*", "R") and not step.judgment:
                writes = norm([[n, a] for n, a, _ in t.effects])
                wins = store.record_win(t.hash, t.entry, t.result, t.reads, writes)
                if (self.auto_compile and spec.jit == "runtime" and wins >= spec.jit_after
                        and not store.row(t.hash)["code"]):
                    self.compile_step(spec, step)

    def compile_step(self, spec: Spec, step: Step) -> bool:
        """Ask the LLM for code; install it only if it reproduces every recorded trace."""
        store = self.stores[spec.name]
        traces = store.traces(step.hash)
        if step.judgment or not traces:
            return False
        dump = lambda x: json.dumps(x, sort_keys=True)       # prompts must be byte-stable for recordings
        examples = "\n".join(f"entry: {dump(e)}\ntool reads: {dump(rd)}\nwrites: {dump(w)}\nresult: {dump(r)}"
                             for e, r, rd, w in traces)
        code = self.llm.complete(COMPILE_SYSTEM,
            f"# Process: {spec.name}\nTools: {spec.tools}\n\nSTEP {step.index}: {step.text}\n\n"
            f"# Traces\n{examples}")
        code = re.sub(r"^```(?:python)?|```$", "", code.strip(), flags=re.M).strip()
        try:
            validate_compiled(code)
            fn = load_compiled(code)
            for entry, expected, reads, writes in traces:
                staged: list = []
                result = norm(fn(dict(entry), recorded_tools(spec, self.toolsets[spec.name], reads, staged)))
                if result != expected or norm(staged) != writes:   # same result AND the same writes
                    return False
        except Exception:
            return False
        store.set_code(step.hash, code)
        return True

    def compile_steps(self, spec: Spec) -> list[int]:
        """Compile every non-judgment step that has traces. Returns the compiled step numbers."""
        return [s.index for s in spec.steps if self.compile_step(spec, s)]

    @staticmethod
    def _result(spec: Spec, att: Attempt, evicted: list[int], note: str = "",
                tokens: int | None = None) -> RunResult:
        return RunResult(spec.name, att.modes, att.output, att.violations, att.error,
                         sorted(set(evicted)), note, att.budget.used if tokens is None else tokens,
                         reads=[r for t in att.trace for r in t.reads])
