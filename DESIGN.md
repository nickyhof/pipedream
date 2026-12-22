# Design

## The idea

Agent skills are markdown a model reads when it needs them. PipeDream applies
that to processes that run on their own: the markdown file is the program, the
model is the interpreter, and anything that proves mechanical gets compiled.

Most real processes mix two kinds of steps:

- **Mechanical** steps (parse a PDF, append a row) behave the same every run.
  Paying a model to run them forever costs money and adds variance.
- **Judgment** steps (is "ACME Inc." our vendor "Acme Corp"?) need discretion
  every time. Compiling them would freeze one guess into code.

Starting everything on the model and compiling only what proves stable gives
the flexibility of prose and the cost profile of code, without deciding up
front which steps are which.

The other half is proof. A process file carries its own cases, so the same
file that says *what to do* also says *what right looks like*, and the harness
checks both the model and the compiled code against it.

## A run

```
for each step:
    compiled?  run the code
               crash, or output shape never seen before → evict, model takes over (I*)
    else       model interprets the step with the allowed tools (I, or J for judgment)
    context.update(step result); stop if the step halts
validate the output schema, check every contract
pass → commit state, run the held writes, count wins, compile stable steps
fail → if compiled steps ran: blame (below)
```

**Context.** Each step sees the trigger input, persistent `state`, and what
earlier steps set. It returns `{set, state, halt}`. The context is passed
through JSON after every step, so compiled code and the model see the same
values and results can be compared exactly.

**Writes are held.** Tools listed in `writes` are journaled during the run and
run only after the output passes the schema and every contract. A compiled
step that crashes has its journal entries rolled back. A failed run, for any
reason, changes nothing outside the runtime.

**Tools are allowlisted.** The model is only offered the process's tools, and
compiled code calling anything else is refused.

## The JIT

**Cache keys.** A step's key hashes the process header (name, tools, output)
and the text of every step up to and including it. Editing step *k*
recompiles steps *k..n*, because later steps can depend on what earlier ones
set. Text under `##` headings isn't a step and doesn't affect keys.

**Earning compilation.** Every successful interpreted run of a step records
the entry context, the result, and the tool reads the step made. In
production, after `jit_after` such runs, and in `pipedream test`, after pass 1:

1. The model gets the step text and the recorded runs and writes
   `def step(ctx, tool) -> {set, state, halt}`.
2. The code is checked statically: no imports, no `eval`/`exec`/`open`/
   `getattr` and similar, no `_`-prefixed attributes, exactly one `step(ctx, tool)`.
3. The code must reproduce every recorded run. Reads return what the
   interpreter saw *then*, not what the tool returns now (data changes), and
   a read the interpreter never made rejects the code.

At run time, compiled output must also have a shape (keys and value types)
seen while interpreting. A new shape means the code has gone somewhere the
model never did, so it's treated as a crash.

## Blame

When a run that used compiled steps fails its contracts, either the code or
the input is wrong. The runtime does a **reference run**: the compiled steps
are re-run on the model, and every other step is **replayed**, reusing its
recorded result and held writes, as long as its entry context is unchanged.

- Reference passes → the code was wrong. Evict the first compiled step whose
  result differs, and commit the reference run.
- Reference fails too → the input is wrong. Keep the code.

Replay matters. Judgment steps answer in different words each time; if they
were re-asked, one could differ first and hide the broken compiled step. With
replay, non-compiled steps are identical until a compiled step diverges, so the
blame is exact, and the reference run only pays for the compiled steps.

## Proof: cases and recordings

`pipedream test` runs every case in two passes:

1. **Interpreted.** The model runs every step. Each case must produce its
   expected output and writes, or its expected contract violations.
2. **Compiled.** Steps are compiled from pass 1, then every case runs again.
   Each must still pass.

Read tools return the case's fixtures. Write tools are captured, and only
committed writes are compared, so `writes: []` on a rejected case proves the
held-writes rule end to end.

`--live` records every model response, keyed by a hash of the exact prompt.
Replay serves them back with no network. Prompts are serialized with sorted
keys so they are byte-stable. If a step, a case, or the runtime's prompts
change, a key changes, and replay fails as stale. A recording can go out of
date, but it can't silently pass.

## What is and isn't guaranteed

Guaranteed, and tested:

- A failed run has no side effects. Every write belongs to a run that passed
  the schema and every contract. (`test_every_write_belongs_to_a_committed_booked_run`)
- Compiled runs agree with fully interpreted runs. (`test_compiled_runs_match_interpreted_runs`)
- Only allowlisted tools can be called.
- Compiled code reproduced every recorded run of its step before it was
  installed, and only produces output shapes seen while interpreting.
- Editing a step recompiles exactly that step and the ones after it.
- With replay, the compiled step that broke a run is the one evicted.

Not guaranteed:

- **Correctness beyond the cases and contracts.** Contracts check properties
  (`amount > 0`), not that the amount is right. Compiled code is constrained by
  the runs it must reproduce: if every recorded run had the same vendor, code
  that hard-codes that vendor would pass. Varied cases are the defense.
- **Judgment quality.** Judgment steps are as good as the model and the prose.
  Cases and contracts bound them.
- **Isolation.** Compiled code runs with `exec()` and a stripped set of
  builtins. That is not a sandbox; a real deployment should run it in a
  subprocess or WASM.
- **More than one bad step at a time.** Blame evicts the first diverging
  compiled step per run; a second is caught on a later run.

## Promotion

`pipedream promote` turns an interactive session into a draft:
deterministic where possible, the model where necessary, a person before
anything runs in production.

- Pruning is code: errors, rejections, interruptions, bookkeeping and exact
  retries are dropped before the model sees the session.
- Distilling is the model, which must cite the session calls behind each step.
  Uncited steps, unmapped tools, and cited-but-unused tools become review items.
- The tool allowlist comes from the steps' prose, not from what the session
  happened to call.
- The session becomes the first case: its inputs, its read results as
  fixtures, its writes, its output.
- Drafts are refused by `Runtime.register`, and `pipedream test` runs them.

## Next

- **Write-back:** production appends evictions and contract failures, with the
  inputs that caused them, under a `## Notes` section, so the next editing
  session starts from what production learned.
- **Typed compile targets** for data-shaped steps (filter, join, aggregate),
  checked by a schema analysis, as the earlier IR-based PipeDream did.
- **Sandboxed execution** for compiled steps.
