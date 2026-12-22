"""Compiled steps as committed, reviewed files.

    .claude/skills/invoice-triage/scripts/step_1.py

Each file is one compiled step, with a header that ties it to the exact step
text it was compiled from:

    # pipedream: compiled step 1 of invoice-triage — edit SKILL.md, not this file
    # step-hash: 3f2a…
    # shapes: [...]
    # step: Read the invoice at …
    def step(ctx, tool): …

`pipedream compile` writes these only after every case passed with them. The
runtime installs a script only if its step-hash matches the step as it is now;
a stale script is ignored and `pipedream check` reports it. Git becomes the JIT
cache: every step that moves from prose to code goes through review.
"""
from __future__ import annotations

import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

from .process import Spec, Step

HEADER = re.compile(r"^# step-hash: (?P<hash>\w+)\n# shapes: (?P<shapes>.*)$", re.M)


@dataclass
class Script:
    path: Path
    step_hash: str
    shapes: list[str]
    code: str


def script_path(spec: Spec, step: Step) -> Path:
    return spec.dir / "scripts" / f"step_{step.index}.py"


def render(spec: Spec, step: Step, code: str, shapes: list[str]) -> str:
    text = textwrap.wrap(step.text, 84)
    return "\n".join([
        f"# pipedream: compiled step {step.index} of {spec.name} — edit SKILL.md, not this file",
        f"# step-hash: {step.hash}",
        f"# shapes: {json.dumps(shapes)}",
        *(f"# {'step: ' if i == 0 else '      '}{line}" for i, line in enumerate(text)),
        "# Verified: reproduces every recorded run of this step, and every case passed with it.",
        "",
        code.strip(),
        "",
    ])


def parse(path: Path) -> Script:
    text = path.read_text()
    m = HEADER.search(text)
    if not m:
        raise ValueError(f"{path.name}: missing the `# step-hash:` / `# shapes:` header")
    code = "\n".join(l for l in text.splitlines() if not l.startswith("#")).strip()
    return Script(path, m.group("hash"), json.loads(m.group("shapes")), code)


def fresh_scripts(spec: Spec) -> dict[int, Script]:
    """Scripts whose step-hash matches the step as written now."""
    out = {}
    for step in spec.steps:
        p = script_path(spec, step)
        if step.judgment or not p.exists():
            continue
        try:
            s = parse(p)
        except (ValueError, json.JSONDecodeError):
            continue
        if s.step_hash == step.hash:
            out[step.index] = s
    return out


def problems(spec: Spec) -> list[str]:
    """For `pipedream check`: stale, orphaned, malformed or unsafe scripts."""
    from .runtime import validate_compiled
    out = []
    folder = spec.dir / "scripts"
    if not folder.exists():
        return out
    by_index = {s.index: s for s in spec.steps}
    for p in sorted(folder.glob("*.py")):
        m = re.fullmatch(r"step_(\d+)\.py", p.name)
        step = by_index.get(int(m.group(1))) if m else None
        if step is None:
            out.append(f"scripts/{p.name} matches no step — delete it")
            continue
        if step.judgment:
            out.append(f"scripts/{p.name}: step {step.index} is [judgment] and is never compiled — delete it")
            continue
        try:
            s = parse(p)
            validate_compiled(s.code)
        except (ValueError, SyntaxError, json.JSONDecodeError) as e:
            out.append(f"scripts/{p.name}: {e}")
            continue
        if s.step_hash != step.hash:
            out.append(f"scripts/{p.name} is stale: step {step.index} changed since it was compiled — "
                       f"run `pipedream compile`")
    return out
