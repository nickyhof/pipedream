from datetime import date

import pytest

from fakes import BAD_STEP3, NAIVE_STEP1, SKILL, InvoiceLLM
from pipedream.process import Spec
from pipedream.runtime import DraftSpec, PermissionDenied, Runtime, Tool, ToolGate, validate_compiled

class Env:
    """The invoice skill in production mode, against a temporary repo."""

    def __init__(self, tmp_path, llm=None, jit_after=2):
        self.root, self.n = tmp_path, 0
        (tmp_path / "inbox").mkdir(parents=True, exist_ok=True)
        self.llm = llm or InvoiceLLM()
        self.runtime = Runtime(self.llm, root=tmp_path)
        spec = Spec.load(SKILL)
        self.spec = self.runtime.register(spec)
        for s in self.runtime.specs:                 # invoice-triage and the ledger skill it calls
            s.jit_after = jit_after
        self.store = self.runtime.stores[spec.name]

    def fire(self, vendor="Globex", total="480.00", due="2027-01-10"):
        self.n += 1
        (self.root / "inbox" / f"{self.n}.txt").write_text(f"Vendor: {vendor}\nTotal: {total}\nDue: {due}\n")
        return self.runtime.dispatch("invoice.received", {"attachment": f"/inbox/{self.n}.txt",
                                                          "received": date(2026, 12, 19)})[0]

    @property
    def sheet(self):
        ledger = self.root / "ledger" / "ap.csv"
        return [line.split(",") for line in ledger.read_text().splitlines()] if ledger.exists() else []

    def compiled(self, n):
        return bool(self.store.row(self.spec.steps[n - 1].hash)["code"])

    def plant(self, n, code):
        self.store.set_code(self.spec.steps[n - 1].hash, code)


def test_interpret_then_compile_cuts_tokens_to_judgment(tmp_path):
    env = Env(tmp_path)
    cold = env.fire()
    env.fire()
    warm = env.fire("ACME Inc.", "75.00")
    assert cold.steps == "I J I" and warm.steps == "C J C"
    assert warm.output["vendor"] == "Acme Corp"
    assert warm.tokens == 250 and cold.tokens == 1320      # warm: judgment only; cold includes the called skill
    assert not env.compiled(2)
    assert len(env.sheet) == 3


def test_halt_writes_nothing(tmp_path):
    env = Env(tmp_path)
    r = env.fire("Initech")
    assert r.steps == "I J" and r.output["status"] == "review" and env.sheet == []


def test_crashing_compiled_step_is_evicted_mid_run(tmp_path):
    env = Env(tmp_path, InvoiceLLM(step1_code=NAIVE_STEP1))
    env.fire(), env.fire()
    assert env.compiled(1)
    r = env.fire(total="$1,200.50")
    assert r.steps == "I* J C" and r.evicted == [1]
    assert str(r.output["amount"]) == "1200.50"


def test_blame_lands_on_the_bad_compiled_step_despite_judgment_noise(tmp_path):
    env = Env(tmp_path)
    env.fire(), env.fire()
    env.plant(3, BAD_STEP3)
    r = env.fire()
    assert r.steps == "C J C → I R I"
    assert r.evicted == [3] and env.compiled(1) and not env.compiled(3)
    assert r.output["status"] == "booked" and len(env.sheet) == 3


def test_bad_input_keeps_compiled_code_and_writes_nothing(tmp_path):
    env = Env(tmp_path)
    env.fire(), env.fire()
    r = env.fire(total="-5.00")
    assert r.output is None and r.violations == ["amount > 0"]
    assert "input, not the JIT" in r.note
    assert env.compiled(1) and env.compiled(3) and len(env.sheet) == 2


def test_compile_must_reproduce_recorded_runs(tmp_path):
    env = Env(tmp_path, InvoiceLLM(step1_code=NAIVE_STEP1))
    env.fire(total="$9.99"), env.fire()
    assert not env.compiled(1) and env.compiled(3)


def test_gate_allowlist_and_journal():
    log = []
    gate = ToolGate({"w": Tool("w", lambda x: log.append(x)), "r": Tool("r", lambda: 1)},
                    allowed={"w"}, writes={"w"})
    with pytest.raises(PermissionDenied):
        gate.call("r", {})
    mark = gate.checkpoint()
    gate.call("w", {"x": 1})
    gate.rollback(mark)
    gate.call("w", {"x": 2})
    assert log == [] and gate.flush() == [] and log == [2]


@pytest.mark.parametrize("code", [
    "import os\ndef step(ctx, tool): return {}",
    "def step(ctx, tool): return eval('1')",
    "def step(ctx, tool): return ctx.__class__",
    "def step(ctx): return {}",
])
def test_unsafe_or_misshapen_code_is_rejected(code):
    with pytest.raises(ValueError):
        validate_compiled(code)


def test_drafts_are_refused(tmp_path):
    spec = Spec.load(SKILL)
    spec.status = "draft"
    with pytest.raises(DraftSpec):
        Runtime(InvoiceLLM(), root=tmp_path).register(spec)
