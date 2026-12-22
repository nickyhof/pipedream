# PipeDream

Write a process in markdown. A model runs it. The harness proves it works.

A process is one markdown file: numbered steps in plain English, contracts the
result must satisfy, and cases that say what the right answer is. There is no
code to write. PipeDream interprets each step with Claude, compiles the steps
that behave the same every time into Python, and runs every case twice to prove
both the model and the compiled code get it right.

```
  processes/invoice-triage.md
  ┌─────────────────────────────┐
  │ frontmatter: tools, output, │      pipedream test
  │   contracts                 │  ─────────────────────▶  pass 1: model interprets every step
  │ 1. Read the PDF …           │                          compile the stable steps
  │ 2. Match the vendor … [judg]│                          pass 2: compiled steps + model for judgment
  │ 3. Append a row …           │                          every case must pass both
  │ ## Cases                    │
  │   known vendor → booked     │      CI replays a recording of the model's
  │   unknown → review, no write│      responses: no API key, no network,
  │   negative → rejected       │      and it fails if anything changed
  └─────────────────────────────┘
```

## Quickstart

```bash
pip install -e ".[dev]"

pipedream check processes/          # static: tools, contracts, cases all consistent
pipedream test processes/           # replay recorded runs (offline)

export ANTHROPIC_API_KEY=sk-ant-...
pipedream test --live processes/    # run against Claude and record; commit processes/recordings/
```

Output (this run used the scripted model from the tests; a live run looks the same):

```
invoice-triage — 4 case(s) · compiled steps 1, 3 · judgment 2
  ✓ Known vendor is booked                             interpreted [I J I]   compiled [C J C]
  ✓ Name variant matches the canonical vendor          interpreted [I J I]   compiled [C J C]
  ✓ Unknown vendor goes to review and writes nothing   interpreted [I J]     compiled [C J]
  ✓ Negative total is rejected with no side effects    interpreted [I J I]   compiled [C J C → I R I]
  tokens: interpreted 3,450 · compiled 1,400 (-59%)
```

In the compiled pass only the judgment step calls the model, except for the
rejected case: when compiled steps run into a broken contract, the harness
re-runs them on the model (`→ I R I`) to tell bad code from bad input.

`I` interpreted · `J` judgment (always the model) · `C` compiled ·
`I*` compiled step failed, model took over · `R` replayed while checking blame.

## Writing a process

See [`processes/invoice-triage.md`](processes/invoice-triage.md) for a complete one.

```markdown
---
name: invoice-triage
trigger: { event: email.received, filter: has_attachment }
tools:
  pdf.read: "Read an attached PDF invoice. Args: ref."
  sheets.append: "Append one row to the AP sheet. Args: row (list of strings)."
writes: [sheets.append]
output: { vendor: str, amount: Decimal, due: date, status: str }
ensures:
  - amount > 0
  - status in ['booked', 'review']
---
1. Read the attached PDF with `pdf.read`. Set `vendor`, `amount` and `due`.
2. Match `vendor` against `state.vendors`. If none matches, set `status`
   to "review" and stop. [judgment]
3. Append `[vendor, amount, due]` with `sheets.append`. Set `status` to "booked".

## Cases

### Unknown vendor goes to review and writes nothing
```yaml
input: { has_attachment: true, attachment: c.pdf, received: 2026-12-19 }
state: { vendors: [Acme Corp, Globex] }
tools:
  pdf.read: { vendor: Initech, total: "300.00", due: "2027-02-01" }
expect:
  output: { status: review }
  writes: []
```
```

| Frontmatter | Meaning |
| --- | --- |
| `name` | Process name. Recordings are saved as `recordings/<name>.json` next to the file. |
| `tools` | The only tools the process may call. A list, or a map of name → description the model sees. |
| `writes` | Tools with side effects. Their calls are held back and run only if the whole run passes. |
| `output` | Result fields and types: `str int float bool Decimal date datetime`. |
| `ensures` | Contracts over the trigger input and the output: comparisons, `and/or/not`, arithmetic, `in`, list literals. |
| `trigger` | `event` (and optional `filter` key) for `Runtime.dispatch`. Write `event`, not `on`: YAML reads `on` as `true`. |
| `jit_after` | Successful runs before a step is compiled in production. Default 3. |
| `status` | `draft` processes can be tested but not run in production. |

**Steps.** A numbered list. Name tools in `backticks`, and name the variables
each step sets using the output field names. Tag a step `[judgment]` when it
needs discretion every time (fuzzy matching, classification, wording): it is
never compiled. Steps end at the first `##` heading, so cases and notes never
affect them.

**Cases.** Under `## Cases`, each `### title` is followed by a YAML block:

| Key | Meaning |
| --- | --- |
| `input` | The trigger payload. |
| `state` | Persistent state at the start of the run. |
| `tools` | Canned response for each read tool. |
| `expect.output` | Output fields that must match. Quote money and dates: `"1200.50"`. |
| `expect.writes` | The exact writes that must be committed, in order. `[]` proves nothing was written. |
| `expect.violations` | Contracts that must fail, for cases that should be rejected. |

## How the proof works

1. **`pipedream check`** reads the file without running anything: tools named
   in steps are declared, contracts parse and use known names, case fixtures
   and expectations refer to real tools, outputs and contracts, and there is at
   least one case.
2. **`pipedream test`, pass 1.** The model interprets every step of every case.
   Each must produce the expected output and writes, or the expected violations.
3. **Compile.** Each non-judgment step is compiled from pass 1's successful runs.
   The code is installed only if it reproduces every one of those runs, given the
   same tool results.
4. **Pass 2.** Every case runs again with the compiled steps. It must still pass.
   A compiled step that crashes is evicted mid-run; one that breaks a contract is
   found by re-running only the compiled steps on the model and evicted.
5. **Recordings.** `--live` saves every model response. Without `--live`, the
   test replays them, with no network. If a step, a case or the runtime changes,
   a prompt changes, and replay fails as stale instead of quietly passing.

So the markdown says what to do and what "right" means, and the harness shows
the model does it and the compiled code agrees, on every case, on every commit.

## Running in production

Production tools are yours; the process only names them.

```python
from pipedream import AnthropicLLM, Runtime, Tool

runtime = Runtime(AnthropicLLM(), [
    Tool("pdf.read", read_pdf),
    Tool("sheets.append", append_row),        # held until the run passes: it's in `writes`
])
runtime.register("processes/invoice-triage.md")
for result in runtime.dispatch("email.received", payload):
    print(result)   # [C J C]  tok=150  {"vendor": "Acme Corp", ...}
```

Set `state: path/to/store.sqlite` in the frontmatter to keep state and
compiled steps across restarts. Each step compiles after `jit_after`
successful runs; editing a step recompiles that step and the ones after it.

## Promoting a Claude Code session

```bash
pipedream promote ~/.claude/projects/<project>/<session>.jsonl -o processes/
```

Turns an interactive session into a draft process: errored, rejected and
retried calls are pruned; Claude writes the steps and contracts, citing the
session calls behind each one; and the session itself becomes the first case.
The draft has a `## Review` checklist and can't run in production until you set
`status: active`. `mcp__server__tool` names map to `server.tool`; built-ins like
`Bash` need `--tool-map map.json`.

## Layout

```
processes/            markdown processes, with recordings/ beside them
src/pipedream/
  process.py          file format, contracts, static check
  runtime.py          interpreter, per-step JIT, blame, journaled writes, state
  cases.py            two-pass case runner
  llm.py              Anthropic backend; record/replay
  promote.py          session → draft process
  cli.py              pipedream check | test | promote
tests/                harness tests (with a scripted model) and property tests
DESIGN.md             why it works this way, and what is and isn't guaranteed
```

## Status

Experimental. Read [DESIGN.md](DESIGN.md) for the guarantees and limits.
The example process has no recording yet; run `pipedream test --live
processes/` once with an API key and commit `processes/recordings/`.

The earlier version of PipeDream, which compiled plain English into a typed IR
and ran it on DuckDB, is in the git history before this change.
