"""
System-level tests: does the design deliver what it claims?

  1. Cost       Compiling steps removes their LLM tokens; only judgment remains.
  2. Fidelity   Compiled runs produce the same outputs as interpreting every step.
  3. Safety     A failed run never leaves side effects; every write belongs to a
                committed run — under a randomized mix of good input, bad input
                and bad compiled code.
  4. Recovery   An evicted step returns to compiled within a bounded number of runs.
  5. Source     Editing the markdown re-interprets exactly the edited step and the
                steps after it, even with compiled code persisted on disk.
  6. Limits     What contracts do NOT catch, and what shadow runs add.
"""
import random
from datetime import date, timedelta

import pytest

import md_runtime as rt

RECEIVED = date(2026, 12, 19)
VENDORS = ["Acme Corp", "Globex"]
SPELLINGS = {"Acme Corp": ["Acme Corp", "ACME Inc.", "acme corporation"],
             "Globex": ["Globex", "GLOBEX LLC"]}


class Env:
    """One runtime over the demo invoice process, with an inspectable sheet."""

    def __init__(self, tmp_path, name="p.md", spec_text=rt.DEMO_SPEC, jit_after=2,
                 state_path=None, shadow_rate=0.0):
        self.sheet: list = []
        self.pdfs: dict = {}
        text = spec_text.replace("jit_after: 2", f"jit_after: {jit_after}")
        if state_path:
            text = text.replace("jit_after:", f"state: {state_path}\njit_after:")
        if shadow_rate:
            text = text.replace("jit_after:", f"shadow_rate: {shadow_rate}\njit_after:")
        self.path = tmp_path / name
        self.path.write_text(text)
        tools = [
            rt.Tool("pdf.read", lambda ref: dict(self.pdfs[ref]),
                    {"type": "object", "properties": {"ref": {"type": "string"}}}),
            rt.Tool("sheets.append", lambda row: self.sheet.append(row),
                    {"type": "object", "properties": {"row": {"type": "array"}}}, effect=True),
        ]
        self.runtime = rt.Runtime(rt.FakeLLM(), tools)
        self.spec = self.runtime.register(self.path)
        self.store = self.runtime.stores[self.spec.name]
        if not self.store.snapshot():
            self.store.commit_state({"vendors": VENDORS})

    def fire(self, pdf: dict) -> rt.RunResult:
        ref = f"inv{len(self.pdfs)}.pdf"
        self.pdfs[ref] = pdf
        return self.runtime.dispatch("email.received", {
            "has_attachment": True, "attachment": ref, "received": RECEIVED})[0]

    def compiled(self, step: int) -> bool:
        return bool(self.store.row(self.spec.steps[step - 1].hash)["code"])

    def plant(self, step: int, code: str) -> None:
        self.store.db.execute("UPDATE steps SET code=? WHERE hash=?", (code, self.spec.steps[step - 1].hash))
        self.store.db.commit()


def invoice(vendor="Acme Corp", amount="120.50", due_days=27):
    return {"vendor": vendor, "total": amount, "due": str(RECEIVED + timedelta(days=due_days))}


def random_invoice(rng: random.Random) -> dict:
    roll = rng.random()
    if roll < 0.15:
        vendor = rng.choice(["Initech", "Umbrella", "Hooli"])            # unknown → review
    else:
        vendor = rng.choice(SPELLINGS[rng.choice(VENDORS)])
    amount = f"{rng.uniform(1, 5000):.2f}"
    if rng.random() < 0.2:
        amount = f"${float(amount):,.2f}"                                  # breaks naive step 1
    if rng.random() < 0.1:
        amount = f"-{amount.lstrip('$')}"                                  # violates amount > 0
    due = rng.choice([27, 5, 60, -3])                                      # -3 violates due >= received
    return invoice(vendor, amount, due)


BAD_STEP3 = ('def step(ctx, tool):\n'
             '    tool("sheets.append", {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]})\n'
             '    return {"set": {"status": "paid"}, "state": {"last_vendor": ctx["vendor"]}, "halt": False}')


# ─────────────────────────── 1. cost ────────────────────────────

def test_compiling_removes_all_but_judgment_tokens(tmp_path):
    env = Env(tmp_path)
    cold = env.fire(invoice())
    env.fire(invoice())
    warm = env.fire(invoice())
    assert cold.steps == "I J I" and warm.steps == "C J C"
    judgment_only = 150                      # FakeLLM's cost for step 2 alone
    assert warm.tokens == judgment_only
    assert cold.tokens > 5 * warm.tokens


def test_blame_runs_are_paid_for_and_reported(tmp_path):
    env = Env(tmp_path)
    env.fire(invoice()), env.fire(invoice())
    env.plant(3, BAD_STEP3)
    r = env.fire(invoice())
    # attempt (judgment only) + reference (re-interpret steps 1 and 3; step 2 replayed for free)
    assert r.tokens == 150 + 450 + 350


# ─────────────────────────── 2. fidelity ────────────────────────

def test_compiled_runs_match_interpreted_runs(tmp_path):
    rng = random.Random(7)
    jit = Env(tmp_path, "jit.md", jit_after=2)
    ref = Env(tmp_path, "ref.md", jit_after=10**9)       # never compiles
    for _ in range(60):
        pdf = random_invoice(rng)
        a, b = jit.fire(dict(pdf)), ref.fire(dict(pdf))
        assert a.output == b.output, (pdf, a, b)
        assert a.violations == b.violations, (pdf, a, b)
    assert jit.compiled(1) and jit.compiled(3) and not ref.compiled(1)
    assert jit.sheet == ref.sheet


# ─────────────────────────── 3. safety ──────────────────────────

@pytest.mark.parametrize("seed", range(5))
def test_writes_only_from_committed_booked_runs(tmp_path, seed):
    rng = random.Random(seed)
    env = Env(tmp_path)
    booked_rows = []
    seen = {"evicted": 0, "violations": 0, "review": 0}
    for i in range(80):
        if i > 5 and rng.random() < 0.1:
            env.plant(3, BAD_STEP3)                       # sabotage the JIT now and then
        r = env.fire(random_invoice(rng))
        if r.output and r.output["status"] == "booked":
            o = r.output
            booked_rows.append([o["vendor"], str(o["amount"]), str(o["due"])])
        seen["evicted"] += bool(r.evicted)
        # (inline "I*" evictions aren't required: when a "$" invoice is recorded
        # before step 1 compiles, the naive compile fails trace replay and is never
        # installed — test_md_runtime covers inline eviction deterministically)
        seen["violations"] += bool(r.violations)
        seen["review"] += bool(r.output and r.output["status"] == "review")
        assert len(env.sheet) == len(booked_rows), (i, r)   # failed/review runs wrote nothing
    assert env.sheet == booked_rows
    assert all(seen.values()), seen                       # every failure mode actually occurred
    assert all(row[0] in VENDORS for row in env.sheet)    # only canonical vendor names reach the sheet


# ─────────────────────────── 4. recovery ────────────────────────

def test_evicted_step_recompiles_within_bound(tmp_path):
    env = Env(tmp_path, jit_after=3)
    for _ in range(3):
        env.fire(invoice())
    assert env.compiled(3)
    env.plant(3, BAD_STEP3)
    r = env.fire(invoice())
    assert r.evicted == [3] and not env.compiled(3)
    runs = 0
    while not env.compiled(3):
        env.fire(invoice())
        runs += 1
        assert runs <= env.spec.jit_after
    assert env.fire(invoice()).steps == "C J C"


def test_compile_that_fails_trace_replay_is_rejected(tmp_path):
    env = Env(tmp_path)

    class BrokenCompiler(rt.FakeLLM):
        def complete(self, system, prompt):
            return 'def step(ctx, tool):\n    return {"set": {"status": "nope"}, "state": {}, "halt": False}'

    env.runtime.llm = BrokenCompiler()
    for _ in range(4):
        env.fire(invoice())
    assert not env.compiled(3)                 # never trusted: doesn't reproduce recorded runs
    assert env.fire(invoice()).steps == "I J I"


# ─────────────────────────── 5. source of truth ─────────────────

def test_edit_reinterprets_edited_and_later_steps_only(tmp_path):
    db = tmp_path / "state.sqlite"
    env = Env(tmp_path, state_path=db)
    env.fire(invoice()), env.fire(invoice())
    assert env.fire(invoice()).steps == "C J C"

    edited = env.path.read_text().replace("Set\n   `status` to \"booked\"", "Then set\n   `status` to \"booked\"")
    assert edited != env.path.read_text()
    env2 = Env(tmp_path, "edited.md", spec_text=edited, state_path=db)
    assert env2.fire(invoice()).steps == "C J I"           # step 1 still compiled from disk

    env3 = Env(tmp_path, "same.md", state_path=db)           # unedited file, same store
    assert env3.fire(invoice()).steps == "C J C"


# ─────────────────────────── 6. limits ──────────────────────────

WRONG_VENDOR_STEP1 = (
    'def step(ctx, tool):\n'
    '    doc = tool("pdf.read", {"ref": ctx["attachment"]})\n'
    '    return {"set": {"vendor": "Globex", "amount": str(Decimal(doc["total"].replace("$", "").replace(",", ""))),\n'
    '                    "due": doc["due"]}, "state": {}, "halt": False}')


def test_contracts_miss_wrong_but_plausible_output(tmp_path):
    """Contracts check properties, not correctness. Compiled code that books
    every invoice to the wrong vendor satisfies them — and nothing notices."""
    env = Env(tmp_path)
    env.fire(invoice()), env.fire(invoice())
    env.plant(1, WRONG_VENDOR_STEP1)
    for _ in range(3):
        r = env.fire(invoice("Acme Corp"))
        assert r.steps == "C J C" and r.output["vendor"] == "Globex"
    assert env.compiled(1)


def test_shadow_runs_catch_it_after_one_bad_write(tmp_path):
    env = Env(tmp_path, shadow_rate=1.0)
    env.fire(invoice()), env.fire(invoice())
    env.plant(1, WRONG_VENDOR_STEP1)
    r = env.fire(invoice("Acme Corp"))
    assert r.output["vendor"] == "Globex"                   # the bad write already happened…
    assert env.sheet[-1][0] == "Globex"
    assert "step 1 drifted, evicted" in r.note              # …but the code is gone for next time
    assert not env.compiled(1)
    assert env.fire(invoice("Acme Corp")).output["vendor"] == "Acme Corp"
