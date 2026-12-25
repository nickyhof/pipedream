# PipeDream

Write a process as a skill. A model runs it. The harness proves it works.

A process is an [Agent Skills](https://agentskills.io/specification) folder in
the repo: numbered steps in plain English, the contracts a result must satisfy,
and cases that say what the right answer is. There is no code to write and no
server to run. PipeDream interprets each step with Claude, compiles the steps
that behave the same every time, and runs every case twice to prove both the
model and the compiled code get it right.

Because it's a standard skill in `.claude/skills/`, the same folder is what
Claude Code loads while you explore interactively and what PipeDream runs in
production.

```
.claude/skills/invoice-triage/
  SKILL.md         standard skill: name, description, allowed-tools, steps
  process.yaml     input, output, contracts, hosts, files, secrets
  cases.md         what "right" means, one YAML block per case
  references/      context the steps read (here: the vendor list)
  scripts/         compiled steps, written by `pipedream compile`, reviewed in PRs
  recordings/      recorded model responses; CI replays them
.claude/skills/ledger-append/
  …                a skill invoice-triage calls to write the ledger
```

## Quickstart

```bash
pip install -e ".[dev]"

pipedream check                 # static: tools, permissions, contracts, cases all consistent
pipedream test                  # replay recorded runs (offline, no API key)

export ANTHROPIC_API_KEY=sk-ant-...
pipedream test --live           # run against Claude, record, then commit recordings/
pipedream compile               # write compiled steps to scripts/ once every case passes
```

Both commands default to `.claude/skills`. Output (here from the scripted model
the tests use; a live run looks the same):

```
invoice-triage — 5 case(s) · compiled steps 1, 3, 4 · judgment 2
  calls ledger-append — compiled steps 1
  ✓ Known vendor is booked                             interpreted [I J I I]   compiled [C J C C]
  ✓ Name variant matches the listed vendor             interpreted [I J I I]   compiled [C J C C]
  ✓ Unknown vendor goes to review and writes nothing   interpreted [I J]       compiled [C J]
  ✓ Negative total is rejected with no side effects    interpreted [I J I I]   compiled [C J C C → I R I I]
  ✓ Large invoice waits for approval                   interpreted [I J I I]   compiled [C J C C]
  tokens: interpreted 6,700 · compiled 2,200 (-67%)
```

`I` interpreted · `J` judgment (always the model) · `C` compiled · `I*` compiled
step failed, model took over · `R` replayed while checking blame. In the
compiled pass only judgment calls the model, except where compiled steps hit a
broken contract and are re-run on the model to tell bad code from bad input.

## Writing a skill

See [`.claude/skills/invoice-triage`](.claude/skills/invoice-triage) for a complete one.

**`SKILL.md`** is a normal skill. The numbered list under `## Steps` is the
process. Name tools in `backticks`; name the variables each step sets with the
output field names; tag a step `[judgment]` when it needs discretion every time
(fuzzy matching, classification, wording). Judgment steps are never compiled.

```markdown
---
name: invoice-triage
description: Book an incoming invoice to the accounts-payable ledger if it's from a known vendor, otherwise send it to review.
allowed-tools: files.read approval.request skills.ledger-append
---
## Steps

1. Read the invoice at `attachment` with `files.read`. Set `vendor`, `amount` and `due`.
2. Read `references/vendors.md` with `files.read` and match `vendor` against it.
   If none matches, set `status` to "review" and stop. [judgment]
3. If `amount` is more than 10000, ask for approval with `approval.request`.
4. Record the invoice with `skills.ledger-append`, passing `ledger` "ap" and
   `fields` [vendor, amount, due]. Set `status` to "booked".
```

**`process.yaml`** is what makes the skill runnable:

| Key | Meaning |
| --- | --- |
| `input` | Typed input fields. Required for skills that other skills call; it becomes their tool schema. |
| `output` | Result fields and types: `str int float bool Decimal date datetime list dict`. |
| `ensures` | Contracts over the input and output: comparisons, `and/or/not`, arithmetic, `in`, list literals. |
| `hosts` | The only hosts `http.request` may reach (HTTPS only). |
| `files.read` / `files.write` | Repo folders (from `/`) the primitives may read or write. The skill's own folder is always readable. |
| `secrets` | Environment variables steps may use as `${NAME}`. |
| `trigger` | What starts a run under `pipedream serve`: `files: "/inbox/*.txt"`, `every: 1h`, or `event: name` (webhook / `Runtime.dispatch`), with an optional `input` template. Write `event`, not `on`: YAML reads `on` as `true`. |
| `jit` | `runtime` (default): production compiles steps itself after `jit_after` successful runs. `reviewed`: only committed `scripts/` ever run. |
| `jit_after` | Successful runs before a step compiles in production, in `runtime` mode. Default 3. |
| `status` | `draft` skills can be tested but not run in production. |

**`cases.md`** holds `### title` headings, each followed by a YAML block:

| Key | Meaning |
| --- | --- |
| `input` | The trigger payload. |
| `files` | Repo files (`/path` → text) that `files.read` sees. The skill's own files are read for real. |
| `http` | Responses for reads, keyed `"GET https://…"`. |
| `expect.output` | Output fields that must match. Quote money and dates: `"1200.50"`. |
| `expect.writes` | The committed writes, in order. Listed fields must match; `[]` proves nothing was written. |
| `expect.violations` | Contracts that must fail, for cases that should be rejected. |
| `expect.pending` | `true` if the run must wait for approval (its `writes` are then the ones it would make). |

## Tools: four primitives

Skills touch the world only through tools built into the runtime:

| Tool | Reads | Writes |
| --- | --- | --- |
| `files.read` | The skill folder (`references/…`), and repo paths under `files.read`. | — |
| `files.write` | — | Repo paths under `files.write`, never inside `.claude/`. `append: true` adds to the end. |
| `http.request` | `GET`/`HEAD` to `hosts`. | Any other method to `hosts`. |
| `approval.request` | — | Asks a person to approve the run (see below). |

- **Writes are held.** `files.write` and non-GET requests are queued during the
  run and only made if the whole run passes its schema and contracts. A
  rejected run changes nothing.
- **Secrets never reach the model.** Steps write `${API_TOKEN}`. The model,
  prompts, stored traces and recordings only ever contain the placeholder; the
  value is substituted when the request is actually sent, and scrubbed from
  anything that comes back.
- **Paths are resolved before they're checked**, so `/inbox/../secrets` is
  refused, not matched as `/inbox/`.

Extra tools can still be passed to `Runtime(tools=[...])` if a skill needs one,
but the aim is that everything is expressible with these, the skill's
references, and other skills.

## Approvals

A step can call `approval.request` with a one-line summary. The run carries on
and must still pass its contracts, but then it **parks** instead of committing:
every write it (and any skill it called) made stays held, with the policy of the
skill that staged it, until someone decides.

```bash
pipedream pending                 # what's waiting, and what each would write
pipedream approve 3f9c2a1b        # send the writes
pipedream reject 3f9c2a1b         # discard them; nothing was ever written
```

The step can't depend on the decision; it decides *whether* the run's effects
happen. Cases mark it with `expect: { pending: true }`.

## Skills calling skills

A step can call another runnable skill as the tool `skills.<name>`, found next
to it in `.claude/skills/<name>/`. Invoice-triage lists `skills.ledger-append`
in its `allowed-tools` instead of `files.write`, so it can't write any file
itself; only ledger-append can, and only under `/ledger/`.

- The called skill runs with **its own** permissions, steps, contracts and
  compiled code. Its declared `input` is the tool's schema and is validated.
- Its writes **join the caller's held writes**: nothing is written unless the
  outermost run passes. Its state and compile progress are settled then too.
- If it fails its contracts, the caller gets a tool error. A compiled caller
  step can't ignore that: the call raises.
- Its tokens count toward the caller's run. Cycles are refused at registration.
- `pipedream test` on the caller compiles the called skill's steps too, and the
  caller's cases check the writes it makes.

## Recording in CI

The **record** workflow (Actions tab → record → Run workflow) runs every case
against Claude, compiles the stable steps from that recording, and opens a pull
request with `recordings/` and `scripts/` for you to review. It needs:

- the repository secret `ANTHROPIC_API_KEY` (Settings → Secrets and variables → Actions), and
- "Allow GitHub Actions to create and approve pull requests" (Settings → Actions → General).

GitHub doesn't start other workflows for pull requests opened by a workflow, so
close and reopen the PR (or push a commit to it) to run CI on it.

## Compiled steps in git

`pipedream compile` runs a skill's cases exactly like `pipedream test`, and if
every case passes, writes each newly compiled step to `scripts/step_<n>.py`:

```python
# pipedream: compiled step 3 of invoice-triage — edit SKILL.md, not this file
# step-hash: 9c41e0…
# shapes: [...]
# step: Record the invoice with `skills.ledger-append`, passing `ledger` "ap" and …
# Verified: reproduces every recorded run of this step, and every case passed with it.
def step(ctx, tool):
    tool("skills.ledger-append", {"ledger": "ap", "fields": [ctx["vendor"], ctx["amount"], ctx["due"]]})
    return {"set": {"status": "booked"}, "state": {}, "halt": False}
```

Commit the scripts and they go through review like any code. Then:

- The runtime installs a script only while its `step-hash` matches the step as
  written. Edit the step and its script is ignored (the step is interpreted)
  until you run `pipedream compile` again; `pipedream check` lists stale scripts.
- `pipedream test` proves the **committed** scripts: pass 2 runs them instead of
  compiling fresh code, and a committed script that crashes or breaks a contract
  fails the test.
- With `jit: reviewed`, production never compiles anything itself. The only code
  that ever runs is code someone reviewed and merged.

## How the proof works

1. **`pipedream check`** reads the skill without running it: Agent Skills rules
   (name matches the folder, description present), tools named in steps are in
   `allowed-tools`, secrets are declared, referenced files exist, contracts parse,
   and case fixtures and expectations fit the declared permissions and outputs.
2. **`pipedream test`, pass 1.** The model interprets every step of every case.
3. **Compile.** Committed scripts that are still fresh are used as they are.
   Every other non-judgment step is compiled from pass 1's successful runs, and
   installed only if, given the same tool reads, it reproduces every recorded
   run: the same result *and* the same writes.
4. **Pass 2.** Every case runs again with compiled steps and must still pass.
5. **Recordings.** `--live` saves every model response, keyed by the exact
   prompt. Without `--live` they're replayed offline. If a step, case, reference
   or the runtime changes, a prompt changes and replay fails as stale.

## Running in production

```bash
export ANTHROPIC_API_KEY=...
pipedream serve                         # watch triggers; state in .pipedream/
pipedream serve --port 8787             # also webhooks and approvals over HTTP
pipedream serve --once                  # check triggers once and exit (for cron)
pipedream run .claude/skills/invoice-triage --input '{"attachment": "/inbox/a.txt", "received": "2026-12-24"}'
```

`serve` loads every active skill, runs each on its `trigger`, and keeps its
state in `.pipedream/` (don't commit it): a SQLite store per skill, `runs.jsonl`
with one line per run, and which files and schedules have run. Each file is
processed once. Input is checked against the skill's declared `input` types.

Over HTTP: `POST /events/<name>` runs event-triggered skills, `GET /pending`
lists approvals, `POST /pending/<id>/approve` or `/reject` decides. Set
`PIPEDREAM_TOKEN` to require `Authorization: Bearer <token>`; without it, the
server only binds to localhost.

**Failures come back as cases.** When a production run fails its contracts or
errors, its input and every read it made are written to the skill's
`drafts.md` as a case, deduplicated. Decide the right outcome, fix the skill if
needed, and move it into `cases.md`. `pipedream test` reminds you of open drafts.

In Python, the same runtime is available directly:

```python
from pipedream import AnthropicLLM, Runtime

runtime = Runtime(AnthropicLLM(), root=".")          # env vars supply ${SECRETS}
spec = runtime.register(".claude/skills/invoice-triage")
print(runtime.run(spec, {"attachment": "/inbox/a.txt", "received": "2026-12-24"}))
```

## Promoting a Claude Code session

```bash
pipedream promote ~/.claude/projects/<project>/<session>.jsonl
```

Turns an interactive session into a draft skill in `.claude/skills/`. Errored,
rejected and retried calls are pruned; Claude writes the steps and contracts,
citing the session calls behind each; files the steps rely on are copied into
`references/`; hosts, paths and secrets are derived from the steps; and the
session becomes the first case. Claude Code's `Read`, `Write` and `WebFetch` map
to the primitives; anything else (MCP tools, `Bash`) becomes a review item.
`REVIEW.md` lists what to confirm before setting `status: active`.

## Layout

```
.claude/skills/        skills; the ones with a process.yaml are runnable
src/pipedream/
  process.py           skill format, contracts, static check
  primitives.py        files.read, files.write, http.request; secrets; policy
  runtime.py           interpreter, per-step JIT, blame, held writes, skill calls, state
  cases.py             two-pass case runner
  server.py            pipedream serve: triggers, run log, approvals over HTTP, draft cases
  scripts.py           compiled steps as committed files: render, parse, freshness
  llm.py               Anthropic backend; record and replay
  promote.py           session → draft skill
  cli.py               check | test | compile | serve | run | pending | approve | reject | promote
tests/                 harness tests with a scripted model, policy and property tests
DESIGN.md              why it works this way, what is and isn't guaranteed
```

## Status

Experimental; see [DESIGN.md](DESIGN.md). The example skills have no
recordings yet: run `pipedream test --live` once with an API key and commit
each skill's `recordings/` folder.
