# Design

## The idea

Agent skills are markdown that a model reads on demand. This applies the same
idea to *runtime* processes: the markdown file is the program, the model is
the interpreter, and anything that turns out to be mechanical gets compiled.

The bet is that most real processes mix two kinds of steps:

- **Mechanical** steps (parse this PDF, append this row) that behave the same
  way every run. Paying an LLM to run them forever is waste, and it adds
  variance.
- **Judgment** steps (is "ACME Inc." our vendor "Acme Corp"?) that need
  discretion every time. Compiling them would freeze a guess into code.

An interpreter that starts everything on the LLM and compiles only what
proves stable gets the flexibility of prose and the cost profile of code,
without anyone deciding up front which steps are which.

## Execution model

```
event ─▶ match trigger
      ─▶ for each step:
            replay?   (reference runs only) reuse the attempt's result + staged writes
            compiled? run code; on exception or unseen output shape → evict, interpret
            else      LLM interprets the step with the allowed tools
            ctx.update(step.set); halt? → stop
      ─▶ validate output schema ─▶ check `ensures`
      ─▶ pass: commit state, flush staged writes, count wins, compile stable steps
      ─▶ fail, and compiled steps ran: reference run → blame or exonerate
```

### Context

Each step reads a context made of the trigger input, persistent `state`, and
variables set by earlier steps. A step returns `{set, state, halt}`. The
context is round-tripped through JSON after every step, so compiled code and
the LLM see the same values and step results can be compared exactly.

### Commit point

Nothing escapes a run until it passes:

1. Read tools run immediately. Effectful tools are journaled.
2. A compiled step that raises has its journal entries rolled back to the
   checkpoint taken before it.
3. After the output validates and every contract holds, state updates are
   committed and the journal is flushed, in that order.

So a failed run, for any reason, has no side effects. `test_properties.py`
checks this across 400 randomized runs with sabotaged compiled code.

## The JIT

### Cache keys

A step's key hashes the process header (name, tools, output schema) plus the
text of every step up to and including it. Editing step *k* changes the keys
of steps *k..n* and leaves earlier steps compiled. A later step's behavior can
depend on what earlier steps set, so it's invalidated too. Notes under `##`
headings aren't steps and don't affect keys.

### Earning compilation

Each successful interpreted run of a step records a **win**, the step's
**output shape** (keys and value types), and a **trace** (entry context →
result; the last 5 are kept). At `jit_after` wins the step is compiled:

1. The LLM gets the step text and the traces and writes
   `def step(ctx, tool) -> {set, state, halt}`.
2. The code is statically checked: no imports, `global`, banned names
   (`eval`, `exec`, `open`, `getattr`, …), or `_`-prefixed attributes, and
   exactly one `step(ctx, tool)`.
3. The code must reproduce every recorded trace, run against a gate whose
   writes are never flushed.

Only then is it installed. A compile that fails any check is discarded, and
the step tries again after its next win.

At run time, compiled output must also match a shape seen during
interpretation. A new shape means the code has wandered outside what was
observed, so it's treated as a failure.

### Eviction

| What happened | Response |
| --- | --- |
| Compiled step raises, or returns an unseen shape | Evict inline; roll back its staged writes; interpret that step in the same run (`I*`). |
| Run fails contracts and no compiled step ran | Report the failure. |
| Run fails contracts after compiled steps ran | Reference run (below). |

Eviction clears the code and resets wins, so the step has to earn
compilation again. `test_properties.py` checks that it does so within
`jit_after` runs.

## Blame

When a run that used compiled code fails its contracts, either the code or the
input is at fault. The runtime runs a **reference run** that re-interprets the
compiled steps and compares results step by step.

- **Reference passes**: the compiled code was wrong. Evict the first step
  whose result diverged, and commit the reference run, because it is a
  correct run of the process.
- **Reference fails**: the input is bad (a negative invoice total). Keep the
  compiled code and report the violation.

### Replay

A naive reference run re-interprets *every* step, which breaks blame in two
ways:

- Judgment steps give differently-worded answers each time. If one diverges
  before the broken compiled step, the comparison stops there, and an LLM step
  can't be blamed. The bad code survives. (`test_without_replay_llm_noise_masks_a_bad_compile`)
- It pays for every step twice.

So the reference run **replays** every step the attempt did not run compiled:
it reuses the recorded result and re-stages the recorded writes, as long as
the step's entry context is unchanged. Only compiled steps get a second
opinion. Non-compiled steps are identical by construction until a compiled
step diverges, so the first divergence is always a compiled step and blame is
exact. Once an entry context differs (downstream of the divergence), steps are
interpreted fresh, because the recorded answer was for different input.

The attempt's journal is discarded; the reference run's journal, replayed
writes included, is what gets flushed. A replayed write is applied exactly
once. (`test_replayed_step_reapplies_its_staged_writes_exactly_once`)

### Shadow runs

With `shadow_rate > 0`, a sample of *successful* compiled runs gets a
reference run after commit, with writes never flushed. If a compiled step
diverges, it's evicted. This is the only defense against compiled code that is
wrong but satisfies the contracts, and it acts after the fact: the bad write
from that run has already happened. (`test_shadow_runs_catch_it_after_one_bad_write`)

## What is and isn't guaranteed

Guaranteed (tested):

- A failed run has no side effects. Every write belongs to a committed run
  that passed the schema and the contracts.
- Tools outside the allowlist can't be called, by the LLM or by compiled code.
- Compiled code reproduced its recorded traces when installed, and only
  produces output shapes seen during interpretation.
- Editing the markdown invalidates exactly the edited step and the steps after it.
- With replay on, a failing compiled step is the one blamed.

Not guaranteed:

- **Correctness beyond the contracts.** Contracts check properties
  (`amount > 0`), not that the amount is the right one. Compiled code that
  books every invoice to the wrong vendor passes them.
  (`test_contracts_miss_wrong_but_plausible_output`) Stronger contracts and
  shadow runs narrow the gap. Formal verification, as in Anthropic's Rattle,
  is the far end of the same spectrum: contracts are the part of the program
  that stays formal while the logic is prose.
- **Isolation.** `exec()` with stripped builtins is not a sandbox.
- **Judgment quality.** Judgment steps are as good as the model and the prose.
  Contracts bound them, and nothing else does.
- **Multiple faults.** Blame evicts the first diverging compiled step; a
  second bad step is caught on a later run.

## Promotion

`promote.py` turns an interactive session into a process. The rule
throughout: deterministic where possible, LLM where necessary, and a person
before anything runs.

- **Pruning is code.** Errors, rejections, interruptions, bookkeeping and
  retries are dropped before the model sees the session.
- **Distilling is the model.** It must cite evidence for every step and
  list what it dropped and why. Uncited steps, citations to pruned calls,
  unmapped tools, and cited-but-unused tools all become review items.
- **The allowlist comes from the prose.** Evidence says what happened in the
  session. The prose says what production will do. Permissions follow the
  prose.
- **Drafts don't run.** The runtime refuses `status: draft`.
- **Seeds bridge the two.** The session's values become the first recorded
  run of each backed step, so promoted processes compile sooner, and the
  first compile has a real example. Edited steps lose their seed: they were
  edited for a reason.

## Relationship to PipeDream

| | PipeDream | Markdown runtime |
| --- | --- | --- |
| Model's role | Compiler, once | Interpreter, until a step compiles |
| Compile target | Typed IR → DuckDB SQL | Python per step |
| Nondeterminism | Confined to the frontend | Confined to judgment steps, once stable |
| Validation | Schema analysis + repair loop | Contracts + trace replay + blame |
| Side effects | None (data pipelines) | Journaled, flushed at commit |

They're complementary. The obvious merge is to make PipeDream's IR the
compile target for data-shaped steps (filter, join, aggregate), checked by its
schema analysis, with generated Python only for the rest. PipeDream's repair
loop also maps onto compile retries.

## Next

- **Write-back.** Production appends evictions, contract failures and the
  inputs that caused them under a dated `## Notes` section per process, so the
  next interactive session starts with that history.
- **PipeDream IR as a compile target** for data-shaped steps.
- **Sandboxed execution** for compiled steps.
- **Blame more than one step** per failing run, by continuing the comparison
  with the reference run's context.
