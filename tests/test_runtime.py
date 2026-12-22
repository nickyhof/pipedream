from datetime import date

import pytest

from fakes import BAD_STEP3, INVOICE, NAIVE_STEP1, InvoiceLLM
from pipedream.process import Spec
from pipedream.runtime import DraftSpec, PermissionDenied, Runtime, Tool, ToolGate, validate_compiled

VENDORS = {"vendors": ["Acme Corp", "Globex"]}


class Env:
    def __init__(self, llm=None, jit_after=2):
        self.sheet, self.pdfs = [], {}
        self.llm = llm or InvoiceLLM()
        self.runtime = Runtime(self.llm, [
            Tool("pdf.read", lambda ref: dict(self.pdfs[ref])),
            Tool("sheets.append", lambda row: self.sheet.append(row)),   # effect via spec `writes`
        ])
        spec = Spec.load(INVOICE)
        spec.jit_after = jit_after
        self.spec = self.runtime.register(spec)
        self.store = self.runtime.stores[spec.name]
        self.store.commit_state(VENDORS)

    def fire(self, vendor="Globex", total="480.00", due="2027-01-10"):
        ref = f"{len(self.pdfs)}.pdf"
        self.pdfs[ref] = {"vendor": vendor, "total": total, "due": due}
        return self.runtime.dispatch("email.received", {
            "has_attachment": True, "attachment": ref, "received": date(2026, 12, 19)})[0]

    def compiled(self, n):
        return bool(self.store.row(self.spec.steps[n - 1].hash)["code"])

    def plant(self, n, code):
        self.store.set_code(self.spec.steps[n - 1].hash, code)


def test_interpret_then_compile_cuts_tokens_to_judgment():
    env = Env()
    cold = env.fire()
    env.fire()
    warm = env.fire("ACME Inc.", "75.00")
    assert cold.steps == "I J I" and warm.steps == "C J C"
    assert warm.output["vendor"] == "Acme Corp"
    assert warm.tokens == 150 and cold.tokens == 950        # only the judgment step costs tokens
    assert not env.compiled(2)                              # judgment is never compiled
    assert len(env.sheet) == 3


def test_halt_writes_nothing():
    env = Env()
    r = env.fire("Initech")
    assert r.steps == "I J" and r.output["status"] == "review" and env.sheet == []


def test_crashing_compiled_step_is_evicted_mid_run():
    env = Env(InvoiceLLM(step1_code=NAIVE_STEP1))
    env.fire(), env.fire()
    assert env.compiled(1)
    r = env.fire(total="$1,200.50")                         # naive code can't parse "$"
    assert r.steps == "I* J C" and r.evicted == [1]
    assert str(r.output["amount"]) == "1200.50"


def test_blame_lands_on_the_bad_compiled_step_despite_judgment_noise():
    env = Env()
    env.fire(), env.fire()
    env.plant(3, BAD_STEP3)
    r = env.fire()
    assert r.steps == "C J C → I R I"                       # step 2 replayed, not re-asked
    assert r.evicted == [3] and env.compiled(1) and not env.compiled(3)
    assert r.output["status"] == "booked" and len(env.sheet) == 3


def test_bad_input_keeps_compiled_code_and_writes_nothing():
    env = Env()
    env.fire(), env.fire()
    r = env.fire(total="-5.00")
    assert r.output is None and r.violations == ["amount > 0"]
    assert "input, not the JIT" in r.note
    assert env.compiled(1) and env.compiled(3) and len(env.sheet) == 2


def test_compile_must_reproduce_recorded_runs():
    env = Env(InvoiceLLM(step1_code=NAIVE_STEP1))
    env.fire(total="$9.99"), env.fire()                     # a "$" run is on record
    assert not env.compiled(1)                              # naive code fails replay → not installed
    assert env.compiled(3)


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
    assert log == []
    gate.flush()
    assert log == [2]


@pytest.mark.parametrize("code", [
    "import os\ndef step(ctx, tool): return {}",
    "def step(ctx, tool): return eval('1')",
    "def step(ctx, tool): return ctx.__class__",
    "def step(ctx): return {}",
])
def test_unsafe_or_misshapen_code_is_rejected(code):
    with pytest.raises(ValueError):
        validate_compiled(code)


def test_drafts_and_missing_tools_are_refused(tmp_path):
    p = tmp_path / "d.md"
    p.write_text(INVOICE.read_text().replace("name: invoice-triage", "name: x\nstatus: draft"))
    rt = Runtime(InvoiceLLM(), [Tool("pdf.read", lambda ref: {}), Tool("sheets.append", lambda row: 0)])
    with pytest.raises(DraftSpec):
        rt.register(p)
    with pytest.raises(ValueError, match="sheets.append"):
        Runtime(InvoiceLLM(), [Tool("pdf.read", lambda ref: {})]).register(INVOICE)
