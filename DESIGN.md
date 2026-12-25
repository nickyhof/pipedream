# Design

## The idea

Agent skills are markdown a model reads when it needs them. PipeDream applies
that to processes that run on their own: a skill folder is the program, the
model is the interpreter, and anything that proves mechanical gets compiled.

Most real processes mix two kinds of steps:

- **Mechanical** steps (parse a file, append a row) behave the same every run.
  Paying a model to run them forever costs money and adds variance.
- **Judgment** steps (is "ACME Inc." our vendor "Acme Corp"?) need discretion
  every time. Compiling them would freeze one guess into code.

Starting everything on the model and compiling only what proves stable gives
the flexibility of prose and the cost profile of code, without deciding up
front which steps are which.

The other half is proof. A skill carries its own cases, so the same folder that
says *what to do* says *what right looks like*, and the harness checks both the
model and the compiled code against it.

## Skills as the format

A process is an Agent Skills folder. `SKILL.md` stays a valid skill (name,
description, `allowed-tools`, instructions), so interactive agents load the
same folder that production runs. Everything PipeDream adds lives beside it:

- `process.yaml` — output schema, contracts, permissions. The spec's `metadata`
  field is string-to-string only, so structured config can't go in `SKILL.md`
  without breaking validity.
- `cases.md` — kept out of `SKILL.md` so interactive agents don't load test
  fixtures into context.
- `references/` — context the steps read with `files.read`, in git with the skill.
- `recordings/` — model responses, for offline replay.

A skill without `process.yaml` is just a skill. `allowed-tools` doubles as the
runtime allowlist.

## Primitives instead of integrations

Skills reach the world through built-in tools — `files.read`,
`files.write`, `http.request`, plus `approval.request` — rather than a server per integration. An
integration is then steps plus references (the API's docs in `references/`),
reviewed and tested like any other skill, and compiled once it's stable.

The rules live in the primitives, not the prompt:

- **Hosts.** `http.request` reaches only `hosts`, over HTTPS.
- **Paths.** Relative paths read the skill's own folder; `/` paths read the
  repo under `files.read` and write under `files.write`. Paths are resolved
  before they're compared, so `..` can't climb out of an allowed folder, and
  nothing may write inside `.claude/`.
- **Secrets.** Steps use `${NAME}`, declared in `secrets`. The substitution
  happens in the primitive at send time, and returned text is scrubbed, so the
  model, prompts, stored traces and recordings only ever contain placeholders.
  A missing secret is an error when the call is made, not later.
- **Reads vs writes per call.** `GET`/`HEAD` are reads; other methods and
  `files.write` are writes, held until commit.

Policy errors go back to the model as tool errors, so it can correct itself; a
compiled step that hits one is evicted.

## Skills calling skills

A step can call another runnable skill as the tool `skills.<name>`, resolved to
the sibling folder `../<name>/`. This is how integrations compose without
widening anyone's permissions: invoice-triage can't write files at all; it
calls ledger-append, which can write only under `/ledger/`.

- **Isolation.** The callee runs with its own policy, steps, contracts, JIT and
  store. Its `input` (required for callable skills) is the tool's schema and is
  validated before it runs.
- **One commit.** A call runs the callee — blame included — but doesn't commit
  it. Its held writes join the caller's journal, each carrying the tool that
  will send it, so it's sent with the callee's policy. Its state and wins are
  settled when the outermost run commits. If any level fails, nothing is written.
- **Failure.** A callee that fails its schema or contracts raises a tool error.
  The interpreter shows it to the model; in compiled code the call raises, so
  the code can't carry on as if it had succeeded.
- **Compiling callers.** A call is recorded like a read, together with the
  writes the callee staged. Compiled caller code must make the same call with
  the same arguments, and the callee's writes count as its writes when compared.
- **Replay.** A replayed step brings back its callee's writes and settlement
  without running the callee again.
- **Accounting and safety.** Callee tokens count toward the caller's run.
  Cycles are refused at registration.

## Approvals

`approval.request` is journaled like a write, so the decision covers every
write the run made. A run that requested approval must still pass its schema
and contracts; then, instead of committing, it parks: its held writes (each
tagged with the skill whose policy will send it), its state updates and the
requests are stored. Approving sends the writes and commits the state;
rejecting discards them. The step that asked can't branch on the answer — the
question is only whether the run's effects happen. Compiled code must request
approval exactly when the interpreter did, since requests are compared like
writes. Parked runs don't count toward compilation, and called skills' state is
not settled for parked runs.

## Serving and the loop back

`pipedream serve` runs skills on `files`, `every` and `event` triggers, with
state in one folder: a store per skill, a run log, and which files and
schedules have run. HTTP endpoints cover webhooks and approvals; with no
`PIPEDREAM_TOKEN` it binds only to localhost.

When a production run fails, its input and the reads it made (repo files, HTTP
GETs, host tools) become a draft case in the skill's `drafts.md`, with the
observed violations as the expectation. That closes the loop: production
failures turn into cases that `pipedream test` can run, once a person decides
what the right outcome is. Reads made inside called skills aren't captured yet,
so a draft for a caller may need those fixtures added by hand.

## A run

```
for each step:
    compiled?  run the code
               crash, policy error or unseen output shape → evict, model takes over (I*)
    else       model interprets the step with the allowed tools (I, or J for judgment)
    context.update(step result); stop if the step halts
validate the output schema, check every contract
pass → commit state, send the held writes, count wins, compile stable steps
fail → if compiled steps ran: blame (below)
```

**Context.** Each step sees the trigger input, persistent `state`, and what
earlier steps set. It returns `{set, state, halt}`. The context passes through
JSON after every step, so compiled code and the model see identical values.

**Held writes.** Writes are journaled during the run and sent only after the
output passes the schema and every contract. A compiled step that crashes has
its journal entries rolled back. A failed run changes nothing outside the
runtime. Sending is not transactional: if a held write fails when finally sent,
later ones aren't sent and the failure is reported in `write_errors`.

## The JIT

**Cache keys.** A step's key hashes the skill's name, allowed tools, tool
descriptions and output, plus the text of every step up to and including it.
Editing step *k* recompiles steps *k..n*. Text outside `## Steps` doesn't
affect keys.

**Earning compilation.** Every successful interpreted run of a step records
the entry context, the result, the tool reads it made, and the writes it
queued. After `jit_after` such runs (in production) or after pass 1 (in
`pipedream test`):

1. The model gets the step text and the recorded runs and writes
   `def step(ctx, tool) -> {set, state, halt}`.
2. The code is checked statically: no imports, no `eval`/`exec`/`open`/
   `getattr` and similar, no `_`-prefixed attributes, exactly one `step(ctx, tool)`.
3. The code must reproduce every recorded run: given the reads the interpreter
   saw *then*, it must return the same result **and queue the same writes**.
   A read the interpreter never made rejects it. (Comparing writes is what
   stops code that returns the right answer but sends a different request.)

At run time, compiled output must also have a shape seen while interpreting.

**Committed scripts.** Compiled code can live in git instead of only in the
store. `pipedream compile` writes `scripts/step_<n>.py` for each step it
compiled, only if every case passed with it, stamped with the step's hash and
the output shapes seen while interpreting. At registration the runtime installs
each script whose hash matches the step as written now; a stale script is
ignored, so the step is interpreted, never run with code compiled from older
prose. `pipedream test` proves these committed scripts in pass 2, and a script
that gets evicted fails the test. With `jit: reviewed`, production never
compiles anything itself: code reaches production only through a reviewed merge.
Hand edits are allowed (it's code in a PR), and the cases still have to pass.

## Blame

When a run that used compiled steps fails its contracts, the runtime does a
**reference run**: compiled steps are re-run on the model, and every other step
is **replayed** with its recorded result and held writes, as long as its entry
context is unchanged.

- Reference passes → the code was wrong. Evict the first compiled step whose
  result differs, and commit the reference run.
- Reference fails too → the input is wrong. Keep the code.

Without replay, judgment steps (which word things differently each time) could
differ first and hide the broken compiled step. With it, blame is exact and the
reference run only pays for the compiled steps.

## Proof: cases and recordings

`pipedream test` runs every case twice: fully interpreted, then with steps
compiled from the first pass. Both must meet the case's expectations. Repo
files and GETs come from the case's fixtures, the skill's own files are read
for real (they're part of the skill), and writes are captured; only committed
writes are compared, so `writes: []` on a rejected case proves the held-writes
rule end to end. The same policy checks as production apply.

`--live` records every model response keyed by a hash of the exact prompt;
prompts are serialized with sorted keys so they're byte-stable. Replay serves
them back offline, and fails as stale if anything that shapes a prompt changed.

## What is and isn't guaranteed

Guaranteed, and tested:

- A failed run sends no writes. Every write belongs to a run that passed the
  schema and every contract — including writes made by skills it called.
- A skill can only use its own `allowed-tools`; calling another skill doesn't
  give the caller that skill's permissions.
- Secret values never appear in prompts, stored traces or recordings.
- Requests reach only declared hosts; files are read and written only under
  declared paths, after resolving.
- Compiled code reproduced every recorded run of its step — result and writes —
  before it was installed.
- Compiled runs agree with fully interpreted runs (property-tested).
- Editing a step recompiles exactly that step and the ones after it, and makes
  exactly their committed scripts stale.
- In `jit: reviewed` mode, the only compiled code that runs is committed scripts
  whose step hash matches, and `pipedream test` has proven them against every case.
- With replay, the compiled step that broke a run is the one evicted.

Not guaranteed:

- **Correctness beyond the cases and contracts.** Contracts check properties,
  not exact answers, and compiled code is only as constrained as the runs it
  must reproduce. Varied cases are the defense.
- **Judgment quality.** As good as the model and the prose; bounded by cases
  and contracts.
- **Isolation of compiled code.** It runs with `exec()` and stripped builtins,
  which is not a sandbox. Run it in a subprocess or WASM for real deployments.
- **Approvals across skill edits.** A parked run stores its writes, not its
  code: if the skill changes before someone approves, the old run's writes are
  still what get sent (re-checked against the current permissions).
- **Atomic external writes.** Held writes are sent in order after the run
  passes; a failure partway is reported, not rolled back.
- **Integrations with heavy auth.** OAuth refresh flows, streaming and binary
  formats don't fit the primitives well yet.

## Promotion

`pipedream promote` turns a Claude Code session into a draft skill:
deterministic where possible, the model where necessary, a person before
anything runs in production. Pruning is code; distilling is the model, citing
the session calls behind each step; `Read`/`Write`/`WebFetch` map to the
primitives; files the steps rely on become `references/`; permissions are
derived from the steps; the session becomes the first case; and `REVIEW.md`
lists what a person must confirm. Drafts can be tested but not registered.

## Next

- **A tool skill over HTTP**, like ledger-append but built only from
  `http.request` and a reference (the API's docs), with HTTP fixtures in its
  cases. Services that use OAuth need a way to mint short-lived tokens first,
  likely a small `oauth.token` primitive.
- **Sandboxed execution** for compiled steps.
