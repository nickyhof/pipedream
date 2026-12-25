"""Run a skill's cases and prove two things about every case:

  1. Interpreted: the model, following the markdown, produces what the case expects.
  2. Compiled:    with compiled steps (committed scripts where they exist, otherwise
                  code compiled from pass 1's traces), it still does.

Nothing real is touched. Repo files (`/…`) and GET requests come from the
case's fixtures; the skill's own files (references/…) are read for real, since
they're part of the skill. Writes are captured, and only committed writes count.
The same policy checks as production apply: hosts, paths, secrets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm import LLM
from .primitives import approval_tool, check_http, check_path, docs, http_is_write
from .process import PRIMITIVES, Case, Spec
from .runtime import RunResult, Runtime, Tool, norm


def canon(x: Any) -> Any:
    """Compare YAML expectations with runtime values: scalars as strings."""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if x is None or isinstance(x, bool):
        return x
    return str(x)


def matches(want: Any, got: Any) -> bool:
    """Listed fields must match; extra fields in `got` are fine. Lists match item by item."""
    if isinstance(want, dict):
        return isinstance(got, dict) and all(k in got and matches(v, got[k]) for k, v in want.items())
    if isinstance(want, list):
        return isinstance(got, list) and len(want) == len(got) and all(map(matches, want, got))
    return canon(want) == canon(got)


def expectations(case: Case, r: RunResult, writes: list[dict]) -> list[str]:
    e, fails = case.expect, []
    if e.violations is not None:
        if sorted(r.violations) != sorted(e.violations):
            fails.append(f"expected violations {e.violations}, got {r.violations or r.error or 'none'}")
    elif not r.ok:
        fails.append(f"run failed: {r.violations or r.error}")
    if r.ok:
        for k, want in e.output.items():
            got = norm(r.output.get(k))
            if canon(got) != canon(want):
                fails.append(f"`{k}`: expected {want!r}, got {got!r}")
    if e.pending is not None and bool(r.pending) != e.pending:
        fails.append("expected the run to wait for approval" if e.pending else
                     f"expected no approval request, got {r.approvals}")
    if e.writes is not None and not matches(e.writes, writes):
        fails.append(f"writes: expected {e.writes}, got {writes}")
    return fails


@dataclass
class CaseResult:
    title: str
    interpreted: RunResult
    compiled: RunResult | None
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass
class Report:
    spec: Spec
    cases: list[CaseResult]
    compiled_steps: list[int]
    callees: dict[str, list[int]] = field(default_factory=dict)   # called skill → its compiled steps
    scripts: dict[str, list[int]] = field(default_factory=dict)   # skill → steps run from committed scripts
    new_code: dict[str, dict[int, tuple[str, list]]] = field(default_factory=dict)   # compiled in this run
    failures: list[str] = field(default_factory=list)              # not tied to one case

    @property
    def ok(self) -> bool:
        return bool(self.cases) and all(c.ok for c in self.cases) and not self.failures

    def render(self) -> str:
        s = self.spec
        judgment = [st.index for st in s.steps if st.judgment]
        not_compiled = [st.index for st in s.steps if not st.judgment and st.index not in self.compiled_steps]
        mine = self.scripts.get(s.name, [])
        head = [f"{len(self.cases)} case(s)",
                f"compiled steps {fmt(self.compiled_steps)}" + (f" (scripts: {fmt(mine)})" if mine else ""),
                f"judgment {fmt(judgment)}"]
        if not_compiled:
            head.append(f"not compiled {fmt(not_compiled)}")
        lines = [f"{s.name} — " + " · ".join(head)]
        for name, steps in self.callees.items():
            theirs = self.scripts.get(name, [])
            lines.append(f"  calls {name} — compiled steps {fmt(steps)}"
                         + (f" (scripts: {fmt(theirs)})" if theirs else ""))
        width = max((len(c.title) for c in self.cases), default=0)
        iw = max((len(c.interpreted.steps) for c in self.cases), default=0) + 2
        for c in self.cases:
            comp = f"compiled [{c.compiled.steps}]" if c.compiled else "compiled —"
            lines.append(f"  {'✓' if c.ok else '✗'} {c.title:<{width}}   "
                         f"interpreted {'[' + c.interpreted.steps + ']':<{iw}}   {comp}")
            lines += [f"      {f}" for f in c.failures]
        t1 = sum(c.interpreted.tokens for c in self.cases)
        t2 = sum(c.compiled.tokens for c in self.cases if c.compiled)
        if (self.compiled_steps or any(self.callees.values())) and t1:
            lines.append(f"  tokens: interpreted {t1:,} · compiled {t2:,} ({(t2 - t1) / t1:+.0%})")
        lines += [f"  ✗ {f}" for f in self.failures]
        return "\n".join(lines)


def fmt(xs: list[int]) -> str:
    return ", ".join(map(str, xs)) or "none"


def run_cases(spec: Spec, llm: LLM) -> Report:
    current: dict[str, Case | None] = {"case": None}
    writes: list[dict] = []
    case = lambda: current["case"]
    capture = lambda name: (lambda **args: writes.append({name: norm(args)}))

    def http_request(**args) -> Any:
        if http_is_write(args):
            return capture("http.request")(**args)
        key = f"{str(args.get('method', 'GET')).upper()} {args.get('url')}"
        if key not in case().http:
            raise LookupError(f"this case has no http fixture for `{key}`")
        return case().http[key]

    def host_read(name: str):
        def fn(**_args):
            if name not in case().tools:
                raise LookupError(f"this case has no fixture for `{name}`")
            return case().tools[name]
        return fn

    def primitives(s: Spec) -> list[Tool]:
        """Fixture-backed primitives bound to skill `s`'s own policy. Called skills
        share the current case's fixtures and the captured writes."""
        def files_read(path: str) -> dict:
            if path.startswith("/"):
                if path not in case().files:
                    raise LookupError(f"this case has no file fixture for `{path}`")
                return {"path": path, "text": case().files[path]}
            return {"path": path, "text": check_path(s, path, write=False).read_text()}

        d = docs(s)
        return [
            Tool("files.read", files_read, d["files.read"][1], d["files.read"][0],
                 check=lambda a: check_path(s, a.get("path", ""), write=False) if not
                 str(a.get("path", "")).startswith("/") else _check_repo_read(s, a)),
            Tool("files.write", capture("files.write"), d["files.write"][1], d["files.write"][0], effect=True,
                 check=lambda a: check_path(s, a.get("path", ""), write=True)),
            Tool("http.request", http_request, d["http.request"][1], d["http.request"][0], effect=http_is_write,
                 check=lambda a: check_http(s, a)),
            approval_tool(s),
        ]

    extra = [Tool(t, capture(t) if t in spec.writes else host_read(t),
                  description=spec.tool_docs.get(t, ""), effect=t in spec.writes)
             for t in spec.tools if t not in PRIMITIVES and not t.startswith("skills.")]
    runtime = Runtime(llm, extra, auto_compile=False, primitives_for=primitives)
    runtime.register(spec, allow_draft=True)
    store = runtime.stores[spec.name]

    def run_pass() -> list[tuple[RunResult, list[dict]]]:
        out = []
        for c in spec.cases:
            current["case"] = c
            writes.clear()
            store.reset_state(c.state)
            r = runtime.run(spec, c.input)
            out.append((r, list(r.held) if r.pending else list(writes)))   # parked: the writes it would make
        return out

    runtime.use_compiled = False                 # pass 1: the model interprets everything
    first = run_pass()
    runtime.use_compiled = True

    # Compile what has no committed script; committed scripts are what gets proven.
    scripts = {s.name: sorted(runtime.scripts.get(s.name, {})) for s in runtime.specs}
    new_code: dict[str, dict[int, tuple[str, list]]] = {}
    for s in runtime.specs:
        st = runtime.stores[s.name]
        for step in s.steps:
            if step.index not in scripts[s.name] and runtime.compile_step(s, step):
                row = st.row(step.hash)
                new_code.setdefault(s.name, {})[step.index] = (row["code"], row["shapes"])
    has_code = {s.name: [st.index for st in s.steps if runtime.stores[s.name].row(st.hash)["code"]]
                for s in runtime.specs}
    compiled, callees = has_code[spec.name], {n: v for n, v in has_code.items() if n != spec.name}
    second = run_pass() if any(has_code.values()) else [None] * len(spec.cases)

    failures = []
    for s in runtime.specs:
        for index in scripts[s.name]:
            if not runtime.stores[s.name].row(s.steps[index - 1].hash)["code"]:
                failures.append(f"{s.name}: committed scripts/step_{index}.py was evicted in the compiled pass "
                                f"(it crashed or broke a contract) — fix or delete it, then `pipedream compile`")
        for index in list(new_code.get(s.name, {})):
            if not runtime.stores[s.name].row(s.steps[index - 1].hash)["code"]:
                del new_code[s.name][index]      # compiled, then evicted: never worth writing

    results = []
    for c, (r1, w1), run2 in zip(spec.cases, first, second):
        fails = [f"interpreted: {m}" for m in expectations(c, r1, w1)]
        r2 = None
        if run2:
            r2, w2 = run2
            fails += [f"compiled: {m}" for m in expectations(c, r2, w2)]
        results.append(CaseResult(c.title, r1, r2, fails))
    return Report(spec, results, compiled, callees, {n: v for n, v in scripts.items() if v}, new_code, failures)


def _check_repo_read(spec: Spec, args: dict) -> None:
    """Repo reads in cases come from fixtures; apply the same rule as production."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as root:            # resolve against an empty stand-in repo
        check_path(spec, str(args.get("path", "")), write=False, root=Path(root))
