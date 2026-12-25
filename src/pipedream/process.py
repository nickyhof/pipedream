"""Skills as processes.

A process is an Agent Skills folder (https://agentskills.io/specification):

    .claude/skills/invoice-triage/
      SKILL.md        standard skill: name, description, allowed-tools + numbered steps
      process.yaml    what makes it runnable: output, contracts, hosts, files, secrets
      cases.md        what "right" means: `### title` + a YAML block per case
      references/     context the steps read with `files.read`
      recordings/     recorded model responses, replayed by `pipedream test`

SKILL.md stays a valid skill, so interactive agents load the same folder.
Steps are the numbered list under `## Steps`, or before the first `##` heading
if there is no `## Steps` section. Other sections never change a step's hash.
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
         "Decimal": Decimal, "date": date, "datetime": datetime, "list": list, "dict": dict}
JSON_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean",
              "Decimal": "string", "date": "string", "datetime": "string", "list": "array", "dict": "object"}
PRIMITIVES = {"files.read", "files.write", "http.request", "approval.request"}
SKILL_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SECRET_REF = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def sha(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def frontmatter(text: str, where: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise ValueError(f"{where}: missing YAML frontmatter")
    _, fm, body = text.split("---", 2)
    return yaml.safe_load(fm) or {}, body


# ─────────────────────────── cases ──────────────────────────────

class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    output: dict[str, Any] = Field(default_factory=dict)   # listed fields must match
    violations: list[str] | None = None                    # contracts expected to fail
    pending: bool | None = None                            # true: the run must park for approval
    writes: list[dict[str, Any]] | None = None             # committed writes, in order; listed fields must match


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    input: dict[str, Any] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)
    files: dict[str, str] = Field(default_factory=dict)    # "/repo/path" → text, for files.read
    http: dict[str, Any] = Field(default_factory=dict)     # "GET https://…" → response, for http.request
    tools: dict[str, Any] = Field(default_factory=dict)    # other tool → canned response
    expect: Expect = Field(default_factory=Expect)


def parse_cases(text: str) -> list[Case]:
    return [Case(title=m.group(1), **(yaml.safe_load(m.group(2)) or {}))
            for m in re.finditer(r"^###\s+(.+?)\s*\n+```ya?ml\n(.*?)^```", text, flags=re.M | re.S)]


# ─────────────────────────── spec ───────────────────────────────

@dataclass
class Step:
    index: int
    text: str
    judgment: bool
    hash: str


@dataclass
class Spec:
    name: str
    description: str
    dir: Path
    status: str
    trigger: dict
    tools: list[str]              # allowed-tools: primitives and any host-provided tools
    tool_docs: dict[str, str]     # descriptions for host-provided tools
    writes: list[str]             # host-provided tools with side effects
    input: dict[str, str]         # typed input; required for skills that other skills call
    input_model: type[BaseModel]
    output: dict[str, str]
    output_model: type[BaseModel]
    ensures: list[str]
    hosts: list[str]              # http.request may only reach these
    files_read: list[str]         # repo paths (from /) files.read may read, besides the skill folder
    files_write: list[str]        # repo paths files.write may write
    secrets: list[str]            # ${NAME} placeholders http.request may use
    budget: dict
    state_path: str | None
    jit_after: int
    jit: str                      # "runtime": compile in production; "reviewed": only committed scripts
    steps: list[Step]
    cases: list[Case] = field(default_factory=list)

    @property
    def path(self) -> str:
        return str(self.dir / "SKILL.md")

    @property
    def recording(self) -> Path:
        return self.dir / "recordings" / "cases.json"

    @classmethod
    def load(cls, path: str | Path) -> "Spec":
        path = Path(path)
        d = path.parent if path.name == "SKILL.md" else path
        skill = d / "SKILL.md"
        if not skill.exists():
            raise ValueError(f"{d}: no SKILL.md")
        meta, body = frontmatter(skill.read_text(), str(skill))
        proc = d / "process.yaml"
        if not proc.exists():
            raise ValueError(f"{d}: no process.yaml — this is a plain skill, not a runnable process")
        p = yaml.safe_load(proc.read_text()) or {}

        name = meta.get("name", "")
        if not SKILL_NAME.match(name) or len(name) > 64:
            raise ValueError(f"{skill}: `name` must be lowercase letters, digits and hyphens, at most 64 chars")
        if name != d.name:
            raise ValueError(f"{skill}: `name` ({name}) must match the folder name ({d.name})")
        if not meta.get("description") or len(meta["description"]) > 1024:
            raise ValueError(f"{skill}: `description` is required, at most 1024 chars")
        if "output" not in p:
            raise ValueError(f"{proc}: needs `output`")
        if p.get("jit", "runtime") not in ("runtime", "reviewed"):
            raise ValueError(f"{proc}: `jit` must be `runtime` or `reviewed`")
        for key in ("input", "output"):
            if bad := {v for v in (p.get(key) or {}).values() if v not in TYPES}:
                raise ValueError(f"{proc}: unknown {key} types {bad}; use {sorted(TYPES)}")

        tools = str(meta.get("allowed-tools", "")).split()
        docs = {k: str(v) for k, v in (p.get("tools") or {}).items()}
        files = p.get("files") or {}
        header = sha(name, json.dumps(tools), json.dumps(docs, sort_keys=True), json.dumps(p["output"]))
        raw = parse_steps(steps_text(body))
        cases_md = d / "cases.md"

        return cls(
            name=name, description=meta["description"], dir=d,
            status=p.get("status", "active"),
            trigger=p.get("trigger", {}),
            tools=tools, tool_docs=docs, writes=p.get("writes", []),
            input=p.get("input") or {},
            input_model=create_model(f"{name}_in", **{k: (TYPES[v], ...) for k, v in (p.get("input") or {}).items()}),
            output=p["output"],
            output_model=create_model(f"{name}_out", **{k: (TYPES[v], ...) for k, v in p["output"].items()}),
            ensures=p.get("ensures", []),
            hosts=p.get("hosts", []),
            files_read=files.get("read", []), files_write=files.get("write", []),
            secrets=p.get("secrets", []),
            budget={"tokens": 50_000, "wall": 120, "turns": 8, **p.get("budget", {})},
            state_path=p.get("state"),
            jit_after=p.get("jit_after", 3),
            jit=p.get("jit", "runtime"),
            steps=[Step(i + 1, t, "[judgment]" in t, sha(header, *raw[: i + 1])) for i, t in enumerate(raw)],
            cases=parse_cases(cases_md.read_text()) if cases_md.exists() else [],
        )

    def input_schema(self) -> dict:
        """JSON schema of `input`, shown to a model when another skill calls this one."""
        return {"type": "object", "properties": {k: {"type": JSON_TYPES[v]} for k, v in self.input.items()},
                "required": list(self.input)}

    def matches(self, event: str, payload: dict) -> bool:
        # The key is `event`, not `on`: YAML 1.1 reads `on` as the boolean true.
        if self.trigger.get("event") != event:
            return False
        flt = self.trigger.get("filter")
        return not flt or bool(payload.get(flt))


def steps_text(body: str) -> str:
    """The `## Steps` section if there is one, else everything before the first `##`."""
    parts = re.split(r"^## +(.+?)\s*$", body, flags=re.M)
    for i in range(1, len(parts) - 1, 2):
        if parts[i].strip().lower() == "steps":
            return parts[i + 1]
    return parts[0]


def parse_steps(text: str) -> list[str]:
    raw: list[str] = []
    for line in text.strip().splitlines():
        if re.match(r"^\d+\.\s", line):
            raw.append(re.sub(r"^\d+\.\s+", "", line))
        elif raw and line.strip() and not line.startswith("#"):
            raw[-1] += " " + line.strip()
    return raw


def named_tools(text: str) -> set[str]:
    """Dotted names in `backticks` are tools, except references into `state.`."""
    return {t for t in re.findall(r"`([a-zA-Z_]\w*\.[\w.-]+)`", text) if not t.startswith("state.")}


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
    return [e for e in exprs if not _eval(ast.parse(e, mode="eval"), env)]


def contract_names(expr: str) -> set[str]:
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
    from .primitives import PolicyError, check_http, check_path   # avoid an import cycle

    problems = []
    if not spec.steps:
        problems.append("no numbered steps in SKILL.md")
    for w in spec.writes:
        if w not in spec.tools:
            problems.append(f"`{w}` is in `writes` but not in `allowed-tools`")
    for st in spec.steps:
        for t in sorted(named_tools(st.text) - set(spec.tools)):
            problems.append(f"step {st.index} uses `{t}`, which is not in `allowed-tools`")
        for s in sorted(set(SECRET_REF.findall(st.text)) - set(spec.secrets)):
            problems.append(f"step {st.index} uses ${{{s}}}, which is not in `secrets`")
        for ref in sorted(set(re.findall(r"`(references/[^`\s]+)`", st.text))):
            if not (spec.dir / ref).exists():
                problems.append(f"step {st.index} reads `{ref}`, which is not in the skill folder")
    if spec.hosts and "http.request" not in spec.tools:
        problems.append("`hosts` is set but `http.request` is not in `allowed-tools`")

    reachable = set(spec.tools)                 # tools this skill or any skill it calls may use
    pending, seen = [spec], {spec.name}
    while pending:
        for t in pending.pop().tools:
            if not t.startswith("skills."):
                continue
            try:
                c = Spec.load(spec.dir.parent / t.removeprefix("skills."))
            except ValueError as err:
                problems.append(f"`{t}`: {err}")
                continue
            if not c.input:
                problems.append(f"`{t}` declares no `input` in its process.yaml, so it can't be called")
            reachable |= set(c.tools)
            if c.name not in seen:
                seen.add(c.name)
                pending.append(c)

    known = set(spec.input) | set(spec.output) | {k for c in spec.cases for k in c.input}
    for e in spec.ensures:
        try:
            names = contract_names(e)
        except (SyntaxError, ValueError) as err:
            problems.append(f"contract `{e}`: {err}")
            continue
        if spec.cases and (missing := names - known):
            problems.append(f"contract `{e}` uses {sorted(missing)}, which no output field or case input provides")

    if not spec.cases:
        problems.append("no cases in cases.md — nothing proves this process works")
    from .scripts import problems as script_problems
    problems += script_problems(spec)
    host_reads = {t for t in spec.tools if not t.startswith("skills.")} - PRIMITIVES - set(spec.writes)
    for c in spec.cases:
        where = f"case '{c.title}'"
        for t in c.tools:
            if t not in host_reads:
                problems.append(f"{where}: fixture for `{t}`, which is not a read tool in `allowed-tools`")
        for path in c.files:
            if not path.startswith("/"):
                problems.append(f"{where}: file fixture `{path}` must be a repo path starting with `/`; "
                                f"skill-relative files are read from the skill folder itself")
                continue
            try:
                check_path(spec, path, write=False)
            except PolicyError as err:
                problems.append(f"{where}: {err}")
        for key in c.http:
            method, _, url = key.partition(" ")
            try:
                check_http(spec, {"method": method, "url": url})
            except PolicyError as err:
                problems.append(f"{where}: fixture `{key}`: {err}")
        for k in c.expect.output:
            if k not in spec.output:
                problems.append(f"{where}: expects `{k}`, which is not an output field")
        for w in c.expect.writes or []:
            for t in w:
                if t not in reachable:
                    problems.append(f"{where}: expects a write to `{t}`, which neither this skill nor any "
                                    f"skill it calls may use")
        for v in c.expect.violations or []:
            if v not in spec.ensures:
                problems.append(f"{where}: expects violation `{v}`, which is not in `ensures`")
    return problems
