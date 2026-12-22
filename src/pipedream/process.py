"""Process files: markdown with YAML frontmatter, numbered steps, and test cases.

    ---
    name: invoice-triage
    trigger: { event: email.received }
    tools:
      pdf.read: "Read a PDF. Args: ref"
      sheets.append: "Append a row. Args: row (list)"
    writes: [sheets.append]
    output: { vendor: str, amount: Decimal, status: str }
    ensures: [amount > 0]
    ---
    1. Read the PDF with `pdf.read`. Set `vendor` and `amount`.
    2. Match `vendor` against `state.vendors`. [judgment]

    ## Cases

    ### Known vendor is booked
    ```yaml
    input: { attachment: a.pdf }
    tools: { pdf.read: { vendor: Acme Corp, total: "120.50" } }
    expect: { output: { status: booked } }
    ```

Steps end at the first `##` heading, so cases and notes never change a step's hash.
"""
from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model

TYPES = {"str": str, "int": int, "float": float, "bool": bool,
         "Decimal": Decimal, "date": date, "datetime": datetime}


def sha(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


# ─────────────────────────── cases ──────────────────────────────

class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output: dict[str, Any] = Field(default_factory=dict)   # subset of fields that must match
    violations: list[str] | None = None                    # contracts expected to fail
    writes: list[dict[str, Any]] | None = None             # exact committed writes, in order


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    input: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    tools: dict[str, Any] = Field(default_factory=dict)    # read tool → canned response
    expect: Expect = Field(default_factory=Expect)


def parse_cases(text: str) -> list[Case]:
    """`### title` followed by a ```yaml block, repeated."""
    cases = []
    for m in re.finditer(r"^###\s+(.+?)\s*\n+```ya?ml\n(.*?)^```", text, flags=re.M | re.S):
        cases.append(Case(title=m.group(1), **(yaml.safe_load(m.group(2)) or {})))
    return cases


# ─────────────────────────── spec ───────────────────────────────

@dataclass
class Step:
    index: int                    # 1-based
    text: str
    judgment: bool
    hash: str


@dataclass
class Spec:
    name: str
    path: str
    status: str                   # "active" | "draft"
    trigger: dict
    tools: list[str]
    tool_docs: dict[str, str]     # optional description per tool, shown to the model
    writes: list[str]             # tools with side effects: journaled, flushed at commit
    output: dict[str, str]
    output_model: type[BaseModel]
    ensures: list[str]
    budget: dict
    state_path: str | None
    jit_after: int
    steps: list[Step]
    cases: list[Case] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Spec":
        text = Path(path).read_text()
        try:
            _, fm, body = text.split("---", 2)
        except ValueError:
            raise ValueError(f"{path}: missing YAML frontmatter") from None
        meta = yaml.safe_load(fm) or {}
        for key in ("name", "output"):
            if key not in meta:
                raise ValueError(f"{path}: frontmatter needs `{key}`")
        unknown = {v for v in meta["output"].values() if v not in TYPES}
        if unknown:
            raise ValueError(f"{path}: unknown output types {unknown}; use {sorted(TYPES)}")

        tools = meta.get("tools") or []
        tool_docs = {k: str(v) for k, v in tools.items()} if isinstance(tools, dict) else {}
        steps_text, sections = split_sections(body)
        header = sha(meta["name"], json.dumps(meta.get("tools", [])), json.dumps(meta["output"]))
        raw = parse_steps(steps_text)
        steps = [Step(i + 1, t, "[judgment]" in t, sha(header, *raw[: i + 1])) for i, t in enumerate(raw)]

        return cls(
            name=meta["name"],
            path=str(path),
            status=meta.get("status", "active"),
            trigger=meta.get("trigger", {}),
            tools=list(tools),
            tool_docs=tool_docs,
            writes=meta.get("writes", []),
            output=meta["output"],
            output_model=create_model(f"{meta['name']}_out",
                                      **{k: (TYPES[v], ...) for k, v in meta["output"].items()}),
            ensures=meta.get("ensures", []),
            budget={"tokens": 50_000, "wall": 120, "turns": 8, **meta.get("budget", {})},
            state_path=meta.get("state"),
            jit_after=meta.get("jit_after", 3),
            steps=steps,
            cases=parse_cases(sections.get("cases", "")),
        )

    def matches(self, event: str, payload: dict) -> bool:
        # The key is `event`, not `on`: YAML 1.1 reads `on` as the boolean true.
        if self.trigger.get("event") != event:
            return False
        flt = self.trigger.get("filter")
        return not flt or bool(payload.get(flt))


def split_sections(body: str) -> tuple[str, dict[str, str]]:
    """Steps are everything before the first `## ` heading; then named sections."""
    parts = re.split(r"^## +(.+?)\s*$", body, flags=re.M)
    sections = {parts[i].strip().lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}
    return parts[0], sections


def parse_steps(text: str) -> list[str]:
    raw: list[str] = []
    for line in text.strip().splitlines():
        if re.match(r"^\d+\.\s", line):
            raw.append(re.sub(r"^\d+\.\s+", "", line))
        elif raw and line.strip():
            raw[-1] += " " + line.strip()
    return raw


def named_tools(text: str) -> set[str]:
    """Dotted names in `backticks` are tools, except references into `state.`."""
    return {t for t in re.findall(r"`([a-zA-Z_]\w*\.[\w.]+)`", text) if not t.startswith("state.")}


# ─────────────────────────── contracts ──────────────────────────
# A small, safe predicate language: comparisons, and/or/not, arithmetic,
# literals, list literals, `in`, names. No calls, attributes or subscripts.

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
    """Return the contracts that do not hold."""
    return [e for e in exprs if not _eval(ast.parse(e, mode="eval"), env)]


def contract_names(expr: str) -> set[str]:
    """Names a contract uses; raises ValueError if the syntax isn't allowed."""
    tree = ast.parse(expr, mode="eval")
    allowed = (ast.Expression, ast.Constant, ast.List, ast.Tuple, ast.Name, ast.Load, ast.BoolOp,
               ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.BinOp, ast.Compare, *_OPS)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"`{expr}`: {type(node).__name__} is not allowed in contracts")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


# ─────────────────────────── static check ───────────────────────

def check(spec: Spec) -> list[str]:
    """Problems a reader could find without running anything."""
    problems = []
    if not spec.steps:
        problems.append("no numbered steps")
    for w in spec.writes:
        if w not in spec.tools:
            problems.append(f"`{w}` is in `writes` but not in `tools`")
    for st in spec.steps:
        for t in sorted(named_tools(st.text) - set(spec.tools)):
            problems.append(f"step {st.index} uses `{t}`, which is not in `tools`")

    known = set(spec.output) | {k for c in spec.cases for k in c.input}
    for e in spec.ensures:
        try:
            names = contract_names(e)
        except (SyntaxError, ValueError) as err:
            problems.append(f"contract `{e}`: {err}")
            continue
        if spec.cases and (missing := names - known):
            problems.append(f"contract `{e}` uses {sorted(missing)}, which no output field or case input provides")

    if not spec.cases:
        problems.append("no cases under `## Cases` — nothing proves this process works")
    reads = set(spec.tools) - set(spec.writes)
    for c in spec.cases:
        for t in c.tools:
            if t not in reads:
                problems.append(f"case '{c.title}': fixture for `{t}`, which is not a read tool in `tools`")
        for k in c.expect.output:
            if k not in spec.output:
                problems.append(f"case '{c.title}': expects `{k}`, which is not an output field")
        for w in c.expect.writes or []:
            for t in w:
                if t not in spec.writes:
                    problems.append(f"case '{c.title}': expects a write to `{t}`, which is not in `writes`")
        for v in c.expect.violations or []:
            if v not in spec.ensures:
                problems.append(f"case '{c.title}': expects violation `{v}`, which is not in `ensures`")
    return problems
