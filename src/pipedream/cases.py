"""Run a process's `## Cases` and prove two things about every case:

  1. Interpreted: the model, following the markdown, produces what the case expects.
  2. Compiled:    after every stable step is compiled from pass 1's traces, the
                  compiled run still produces what the case expects.

Nothing real is touched. Repo files (`/…`) and GET requests come from the
case's fixtures; the skill's own files (references/…) are read for real, since
they're part of the skill. Writes are captured, and only committed writes count.
The same policy checks as production apply: hosts, paths, secrets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm import LLM
from .primitives import check_http, check_path, docs, http_is_write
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

    @property
    def ok(self) -> bool:
        return bool(self.cases) and all(c.ok for c in self.cases)

    def render(self) -> str:
        s = self.spec
        judgment = [st.index for st in s.steps if st.judgment]
        not_compiled = [st.index for st in s.steps if not st.judgment and st.index not in self.compiled_steps]
        head = [f"{len(self.cases)} case(s)",
                f"compiled steps {fmt(self.compiled_steps)}",
                f"judgment {fmt(judgment)}"]
        if not_compiled:
            head.append(f"not compiled {fmt(not_compiled)}")
        lines = [f"{s.name} — " + " · ".join(head)]
        width = max((len(c.title) for c in self.cases), default=0)
        iw = max((len(c.interpreted.steps) for c in self.cases), default=0) + 2
        for c in self.cases:
            comp = f"compiled [{c.compiled.steps}]" if c.compiled else "compiled —"
            lines.append(f"  {'✓' if c.ok else '✗'} {c.title:<{width}}   "
                         f"interpreted {'[' + c.interpreted.steps + ']':<{iw}}   {comp}")
            lines += [f"      {f}" for f in c.failures]
        t1 = sum(c.interpreted.tokens for c in self.cases)
        t2 = sum(c.compiled.tokens for c in self.cases if c.compiled)
        if self.compiled_steps and t1:
            lines.append(f"  tokens: interpreted {t1:,} · compiled {t2:,} ({(t2 - t1) / t1:+.0%})")
        return "\n".join(lines)


def fmt(xs: list[int]) -> str:
    return ", ".join(map(str, xs)) or "none"


def run_cases(spec: Spec, llm: LLM) -> Report:
    current: dict[str, Case | None] = {"case": None}
    writes: list[dict] = []
    case = lambda: current["case"]
    capture = lambda name: (lambda **args: writes.append({name: norm(args)}))

    def files_read(path: str) -> dict:
        if path.startswith("/"):
            if path not in case().files:
                raise LookupError(f"this case has no file fixture for `{path}`")
            return {"path": path, "text": case().files[path]}
        return {"path": path, "text": check_path(spec, path, write=False).read_text()}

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

    d = docs(spec)
    primitives = [
        Tool("files.read", files_read, d["files.read"][1], d["files.read"][0],
             check=lambda a: check_path(spec, a.get("path", ""), write=False) if not
             str(a.get("path", "")).startswith("/") else _check_repo_read(spec, a)),
        Tool("files.write", capture("files.write"), d["files.write"][1], d["files.write"][0], effect=True,
             check=lambda a: check_path(spec, a.get("path", ""), write=True)),
        Tool("http.request", http_request, d["http.request"][1], d["http.request"][0], effect=http_is_write,
             check=lambda a: check_http(spec, a)),
    ]
    extra = [Tool(t, capture(t) if t in spec.writes else host_read(t),
                  description=spec.tool_docs.get(t, ""), effect=t in spec.writes)
             for t in spec.tools if t not in PRIMITIVES]
    runtime = Runtime(llm, extra, auto_compile=False)
    runtime.register(spec, allow_draft=True, primitives=primitives)
    store = runtime.stores[spec.name]

    def run_pass() -> list[tuple[RunResult, list[dict]]]:
        out = []
        for case in spec.cases:
            current["case"] = case
            writes.clear()
            store.reset_state(case.state)
            out.append((runtime.run(spec, case.input), list(writes)))
        return out

    first = run_pass()
    compiled = runtime.compile_steps(spec)
    second = run_pass() if compiled else [None] * len(spec.cases)

    results = []
    for case, (r1, w1), run2 in zip(spec.cases, first, second):
        fails = [f"interpreted: {m}" for m in expectations(case, r1, w1)]
        r2 = None
        if run2:
            r2, w2 = run2
            fails += [f"compiled: {m}" for m in expectations(case, r2, w2)]
        results.append(CaseResult(case.title, r1, r2, fails))
    return Report(spec, results, compiled)


def _check_repo_read(spec: Spec, args: dict) -> None:
    """Repo reads in cases come from fixtures; apply the same rule as production."""
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as root:            # resolve against an empty stand-in repo
        check_path(spec, str(args.get("path", "")), write=False, root=Path(root))
