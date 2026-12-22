# Markdown runtime

Processes written as markdown, executed by an LLM, compiled step by step as
they prove stable.

PipeDream (the rest of this repo) is **compiler-first**: the model turns plain
English into a typed IR once, and ordinary code runs it. This folder explores
the other end: **interpreter-first**. The model *runs* each step of a markdown
file — calling tools, making judgment calls — and a per-step JIT replaces the
steps that behave the same every time with generated code. The markdown stays
the only source; compiled code is a cache.

```
 session.jsonl ──promote──▶ process.md (draft) ──review──▶ process.md (active)
 (exploring with                                               │
  Claude / Codex)                                              ▼
                                         event ──▶ step 1  C  compiled
                                                   step 2  J  judgment: always the LLM
                                                   step 3  C  compiled
                                                       │
                                     contracts pass? ──┴──▶ commit state + flush writes
```

The same file covers the whole lifecycle: what you explored interactively,
what runs in production, and (next) what production learned.

## Contents

| File | What it is |
| --- | --- |
| `md_runtime.py` | The runtime: spec loader, step interpreter, per-step JIT, contracts, tool gate, state store. |
| `promote.py` | Turns a Claude Code session transcript into a draft process plus seed traces. |
| `DESIGN.md` | Why it works this way: invariants, blame and replay, what is and isn't guaranteed. |
| `tests/` | Unit tests, system-property tests, and opt-in live tests against Claude. |

## Quickstart

```bash
pip install -e ".[dev]"                    # from the repo root

python markdown_runtime/md_runtime.py      # runtime demo, offline (scripted LLM)
python markdown_runtime/promote.py --demo  # session → process → production, offline
pytest markdown_runtime/tests              # 48 tests, 2 live tests skipped
```

Both demos use a scripted fake LLM so they run without an API key. Real use
swaps in `AnthropicLLM`:

```python
import md_runtime as rt

runtime = rt.Runtime(rt.AnthropicLLM("claude-sonnet-5-5"), tools=[...])
runtime.register("processes/invoice-triage.md")
results = runtime.dispatch("email.received", {"has_attachment": True, "attachment": "inv.pdf",
                                              "received": date.today()})
print(results[0])   # [C J C]  tok=150  status=booked amount=120.50
```

## Writing a process

```markdown
---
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

## Notes

Anything under a `##` heading is not a step.
```

### Frontmatter

| Field | Meaning |
| --- | --- |
| `name` | Process name; also names its state store. |
| `status` | `active` (default) or `draft`. Drafts are refused by `register()` unless `allow_draft=True`. |
| `trigger.event` | Event name `dispatch()` matches. Use `event`, not `on`: YAML 1.1 reads `on` as `true`. |
| `trigger.filter` | Optional payload key that must be truthy. |
| `tools` | Allowlist. The runtime refuses any other tool, from the LLM or from compiled code. |
| `output` | Output fields and types (`str int float bool Decimal date datetime`), validated with Pydantic. |
| `ensures` | Contracts over trigger input + output. Comparisons, `and/or/not`, arithmetic, list literals, `in`. No calls, attributes or subscripts. |
| `state` | Path to the SQLite store (state, JIT cache, traces). In-memory if omitted. |
| `jit_after` | Successful interpreted runs before a step is compiled. Default 3. |
| `shadow_rate` | Fraction of compiled runs re-checked by interpretation afterwards. Default 0. |
| `budget` | `{tokens, wall, turns}` limits per run / per step. |

### Steps

- A numbered list. Continuation lines join the step above.
- Name tools in `backticks`. Name the context variables a step sets, and use
  the output field names, so later steps and the output can find them.
- Tag a step `[judgment]` when it needs discretion every time (fuzzy matching,
  classification, wording). Judgment steps are never compiled.
- Steps end at the first `##` heading, so notes and review checklists can live
  in the same file without changing step hashes.

### Tools

```python
rt.Tool("pdf.read", read_pdf, schema)                     # runs immediately
rt.Tool("sheets.append", append_row, schema, effect=True)  # journaled, flushed only at commit
```

Mark anything with side effects as `effect=True`. Effectful calls return
`{"status": "staged"}` during the run and execute only after the output passes
the schema and every contract.

## How a run reads

`RunResult` prints the mode of each step, the tokens spent, and what happened:

```
[I J I]          tok=950   interpreted; steps not yet compiled
[C J C]          tok=150   steps 1 and 3 compiled; only judgment costs tokens
[I* J C]         evicted steps [1]                  compiled step 1 crashed; LLM took over mid-run
[C J C → I R I]  evicted steps [3]                  contract failed; reference run blamed step 3
[C J I → I R R]  violations=['amount > 0']          fails without compiled code too: bad input
```

`C` compiled · `I` interpreted · `J` judgment · `I*` compiled step failed, interpreted
instead · `R` replayed from the attempt during a reference run.

## Promoting a session

```bash
python markdown_runtime/promote.py ~/.claude/projects/<project>/<session>.jsonl \
    -o processes/ [--tool-map map.json] [--jit-after 3]
```

1. **Parse** the session: tool calls paired with results, user prompts, agent text.
2. **Prune** deterministically: errored calls, calls you rejected or interrupted,
   bookkeeping (`TodoWrite`, subagents), and exact retries.
3. **Distill** with Claude into steps, output schema and proposed contracts.
   Each step must cite the session calls it's based on.
4. **Write** `name.md` as `status: draft` with a `## Review` checklist, and
   `name.seeds.json` with one recorded run per backed step.
5. **Review**: resolve the checklist, edit the prose, set `status: active`.

Tool names: `mcp__server__tool` maps to `server.tool` automatically. Built-ins
(`Bash`, `Read`, …) have no production equivalent until you map them:

```json
{ "Bash": "shell.run", "Read": "files.read" }
```

The allowlist is taken from the tools the step **prose** names, not from the
calls cited as evidence: a step can be based on a call it no longer makes
(the demo's step 2 cites a `sheets.read` but uses `state.vendors`), and that
mismatch becomes a review question instead of a silent permission.

Seeds apply when the process is registered, only for steps whose text is
unchanged since promotion, and only once per store. Each counts as one
successful run toward `jit_after` and becomes a compile example.

## Tests

```bash
pytest markdown_runtime/tests                                  # offline
MD_RUNTIME_LIVE=1 pytest markdown_runtime/tests/test_live.py   # against Claude, needs ANTHROPIC_API_KEY
```

| File | Covers |
| --- | --- |
| `test_md_runtime.py` | Contracts, spec parsing and hashing, drafts, tool gate, compile validation, every JIT path: compile, halt, inline eviction, blame with and without replay, bad input, replaying staged writes, shadow runs. |
| `test_promote.py` | Transcript parsing and noise tolerance, pruning, tool mapping, draft and review output, seeds (applied, dropped on edit, not re-applied), session to production. |
| `test_properties.py` | The claims: compiling removes all but judgment tokens; compiled runs match interpreted runs on 60 random invoices; across 5 seeds × 80 randomized runs with sabotaged compiles, every sheet row belongs to a committed booked run; evicted steps recompile within `jit_after` runs; edits re-interpret exactly the edited and later steps; and what contracts don't catch. |
| `test_live.py` | Claude interprets the process end to end (variant vendor, `$1,200.50`, unknown vendor halts). Opt-in. |

## Status

A working sketch, not production code. Known limits, with detail in `DESIGN.md`:

- Compiled code runs with `exec()` and stripped builtins in-process. A real
  deployment needs a subprocess or WASM sandbox.
- Contracts check properties, not correctness. Wrong-but-plausible compiled
  output passes them; shadow runs catch it, after one bad write.
- Blame evicts one compiled step per failing run.
- `promote.py` has been tested on synthetic transcripts in Claude Code's JSONL
  shape, not yet on a real one. The live tests have not been run in CI.
- Compile calls aren't included in `tokens`; they're one-off per step version.
