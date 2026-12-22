import json
import re
from datetime import date
from pathlib import Path

import pytest

import md_runtime as rt

RECEIVED = date(2026, 12, 19)


# ─────────────────────────── helpers ────────────────────────────

@pytest.fixture
def invoice_env(tmp_path):
    sheet: list = []
    pdfs = {
        "a.pdf": {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"},
        "b.pdf": {"vendor": "ACME Inc.", "total": "75.00", "due": "2027-01-20"},
        "c.pdf": {"vendor": "Initech", "total": "300.00", "due": "2027-02-01"},
        "d.pdf": {"vendor": "Globex", "total": "$1,200.50", "due": "2027-01-31"},
        "e.pdf": {"vendor": "Globex", "total": "-5.00", "due": "2027-01-31"},
    }
    tools = [
        rt.Tool("pdf.read", lambda ref: dict(pdfs[ref]),
                {"type": "object", "properties": {"ref": {"type": "string"}}}),
        rt.Tool("sheets.append", lambda row: sheet.append(row),
                {"type": "object", "properties": {"row": {"type": "array"}}}, effect=True),
    ]
    path = tmp_path / "invoice-triage.md"
    path.write_text(rt.DEMO_SPEC)
    runtime = rt.Runtime(rt.FakeLLM(), tools)
    spec = runtime.register(path)
    store = runtime.stores[spec.name]
    store.commit_state({"vendors": ["Acme Corp", "Globex"]})

    def fire(pdf):
        return runtime.dispatch("email.received", {"has_attachment": True, "attachment": pdf,
                                                   "received": RECEIVED})[0]

    return runtime, spec, store, sheet, fire


def write_spec(tmp_path, text, name="p.md"):
    p = tmp_path / name
    p.write_text(text)
    return p


# ─────────────────────────── contracts ──────────────────────────

def test_contracts_pass_and_fail():
    env = {"amount": 5, "status": "booked"}
    assert rt.check_contracts(["amount > 0", "status in ['booked', 'review']"], env) == []
    assert rt.check_contracts(["amount > 10"], env) == ["amount > 10"]


@pytest.mark.parametrize("expr", ["__import__('os')", "amount.real > 0", "x[0] > 1", "len(x) > 0"])
def test_contracts_reject_calls_attributes_subscripts(expr):
    with pytest.raises(ValueError):
        rt.check_contracts([expr], {"amount": 1, "x": [1]})


def test_contract_unknown_name_is_an_error():
    with pytest.raises(NameError):
        rt.check_contracts(["missing > 0"], {})


# ─────────────────────────── spec ───────────────────────────────

def test_editing_a_step_invalidates_it_and_later_steps_only(tmp_path):
    a = rt.Spec.load(write_spec(tmp_path, rt.DEMO_SPEC, "a.md"))
    b = rt.Spec.load(write_spec(tmp_path, rt.DEMO_SPEC.replace(
        "allowing for name variants", "allowing for abbreviations and name variants"), "b.md"))
    assert [x.hash == y.hash for x, y in zip(a.steps, b.steps)] == [True, False, False]


def test_steps_end_at_first_section_heading(tmp_path):
    spec = rt.Spec.load(write_spec(tmp_path, rt.DEMO_SPEC + "\n## Notes\n\n- 2026-12-20: evicted step 1\n"))
    assert len(spec.steps) == 3
    assert "evicted" not in spec.steps[-1].text


def test_judgment_tag_and_trigger(tmp_path):
    spec = rt.Spec.load(write_spec(tmp_path, rt.DEMO_SPEC))
    assert [s.judgment for s in spec.steps] == [False, True, False]
    assert spec.matches("email.received", {"has_attachment": True})
    assert not spec.matches("email.received", {"has_attachment": False})
    assert not spec.matches("other.event", {"has_attachment": True})


def test_draft_specs_are_refused(tmp_path):
    p = write_spec(tmp_path, rt.DEMO_SPEC.replace("name: invoice-triage", "name: invoice-triage\nstatus: draft"))
    runtime = rt.Runtime(rt.FakeLLM(), [rt.Tool("pdf.read", lambda ref: {}, {}),
                                        rt.Tool("sheets.append", lambda row: None, {}, effect=True)])
    with pytest.raises(rt.DraftSpec):
        runtime.register(p)
    assert runtime.register(p, allow_draft=True).status == "draft"


def test_unknown_tools_rejected_at_register(tmp_path):
    runtime = rt.Runtime(rt.FakeLLM(), [rt.Tool("pdf.read", lambda ref: {}, {})])
    with pytest.raises(ValueError, match="sheets.append"):
        runtime.register(write_spec(tmp_path, rt.DEMO_SPEC))


# ───────────────────────── tool gate ────────────────────────────

def test_gate_enforces_allowlist_and_defers_effects():
    log = []
    gate = rt.ToolGate({"w": rt.Tool("w", lambda x: log.append(x), {}, effect=True),
                        "r": rt.Tool("r", lambda: {"ok": 1}, {})}, allowed={"w"})
    with pytest.raises(rt.PermissionDenied):
        gate.call("r", {})
    mark = gate.checkpoint()
    assert gate.call("w", {"x": 1}) == {"status": "staged"}
    gate.rollback(mark)
    gate.call("w", {"x": 2})
    assert log == []
    gate.flush()
    assert log == [2]


# ─────────────────────── compile validation ─────────────────────

@pytest.mark.parametrize("code", [
    "import os\ndef step(ctx, tool): return {}",
    "def step(ctx, tool): return eval('1')",
    "def step(ctx, tool): return ctx.__class__",
    "def run(ctx, tool): return {}",
    "def step(ctx): return {}",
])
def test_validate_compiled_rejects_unsafe_or_misshapen(code):
    with pytest.raises(ValueError):
        rt.validate_compiled(code)


# ─────────────────────── the JIT lifecycle ──────────────────────

def test_interpret_then_compile(invoice_env):
    runtime, spec, store, sheet, fire = invoice_env
    assert fire("a.pdf").steps == "I J I"
    assert fire("a.pdf").steps == "I J I"          # jit_after: 2 → steps 1 and 3 compile now
    r = fire("b.pdf")
    assert r.steps == "C J C"
    assert r.output["vendor"] == "Acme Corp"       # judgment step canonicalized "ACME Inc."
    assert store.row(spec.steps[1].hash)["code"] is None   # judgment never compiled
    assert len(sheet) == 3


def test_halt_skips_later_steps_and_writes_nothing(invoice_env):
    *_, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")
    r = fire("c.pdf")
    assert r.steps == "C J" and r.output["status"] == "review"
    assert len(sheet) == 2


def test_failing_compiled_step_is_evicted_inline_and_recompiled(invoice_env):
    runtime, spec, store, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")                   # naive step 1 compiled
    r = fire("d.pdf")                              # "$1,200.50" crashes it
    assert r.steps == "I* J C" and r.evicted == [1]
    assert r.output["status"] == "booked"
    assert fire("a.pdf").steps == "I J C"          # step 1 re-earns its second win
    r = fire("d.pdf")
    assert r.steps == "C J C"                      # second compile is robust
    assert str(r.output["amount"]) == "1200.50"


def plant_bad_step3(store, spec):
    store.db.execute("UPDATE steps SET code=? WHERE hash=?", (
        'def step(ctx, tool):\n'
        '    tool("sheets.append", {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]})\n'
        '    return {"set": {"status": "paid"}, "state": {"last_vendor": ctx["vendor"]}, "halt": False}',
        spec.steps[2].hash))


def test_without_replay_llm_noise_masks_a_bad_compile(invoice_env):
    runtime, spec, store, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")
    plant_bad_step3(store, spec)
    runtime.replay = False
    before = len(sheet)
    r = fire("a.pdf")
    assert r.steps == "C J C → I J I"
    assert r.evicted == []                          # blame lost to judgment-step noise
    assert store.row(spec.steps[2].hash)["code"]    # bad code survives
    assert len(sheet) == before + 1                 # only the reference run's write


def test_with_replay_blame_lands_on_the_compiled_step(invoice_env):
    runtime, spec, store, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")
    plant_bad_step3(store, spec)
    before = len(sheet)
    r = fire("a.pdf")
    assert r.steps == "C J C → I R I"
    assert r.evicted == [3]
    assert store.row(spec.steps[2].hash)["code"] is None
    assert store.row(spec.steps[0].hash)["code"]    # innocent step 1 keeps its code
    assert r.output["status"] == "booked"
    assert len(sheet) == before + 1


def test_bad_input_keeps_compiled_code(invoice_env):
    runtime, spec, store, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")
    before = len(sheet)
    r = fire("e.pdf")
    assert r.output is None and r.violations == ["amount > 0"]
    assert "not the JIT's fault" in r.note
    assert store.row(spec.steps[0].hash)["code"] and store.row(spec.steps[2].hash)["code"]
    assert len(sheet) == before


# ─────────── replaying a non-compiled step that queued writes ───────────

AUDIT_SPEC = """---
name: audit-demo
trigger: { event: tick }
tools: [audit.log]
output: { x: int, y: int }
ensures: [y == x + 1]
jit_after: 1
---
1. Write an audit line with `audit.log`, then set `x` to 1. [judgment]
2. Set `y` to x plus one.
"""


class AuditLLM:
    def __init__(self):
        self.step1_calls = 0

    def agent_turn(self, system, messages, tools):
        first = messages[0]["content"]
        n = int(re.search(r"CURRENT STEP (\d+)", first).group(1))
        ctx = json.loads(first.split("# Context\n", 1)[1])
        if n == 1:
            if len(messages) == 1:
                self.step1_calls += 1
                return {"tool": "audit.log", "args": {"msg": "seen"}, "id": "a", "tokens": 10}
            return {"tool": "done", "args": {"set": {"x": 1}}, "id": "d", "tokens": 10}
        return {"tool": "done", "args": {"set": {"y": ctx["x"] + 1}}, "id": "d", "tokens": 10}

    def complete(self, system, prompt):
        return 'def step(ctx, tool):\n    return {"set": {"y": ctx["x"] + 1}, "state": {}, "halt": False}'


def test_replayed_step_reapplies_its_staged_writes_exactly_once(tmp_path):
    audit: list = []
    llm = AuditLLM()
    runtime = rt.Runtime(llm, [rt.Tool("audit.log", lambda msg: audit.append(msg),
                                       {"type": "object"}, effect=True)])
    spec = runtime.register(write_spec(tmp_path, AUDIT_SPEC))
    store = runtime.stores[spec.name]

    assert runtime.dispatch("tick", {})[0].steps == "J I"      # step 2 compiles (jit_after: 1)
    assert audit == ["seen"]

    store.db.execute("UPDATE steps SET code=? WHERE hash=?", (
        'def step(ctx, tool):\n    return {"set": {"y": 99}, "state": {}, "halt": False}',
        spec.steps[1].hash))
    r = runtime.dispatch("tick", {})[0]
    assert r.steps == "J C → R I"
    assert r.evicted == [2]
    assert r.output == {"x": 1, "y": 2}
    assert audit == ["seen", "seen"]   # replayed write flushed once; attempt's copy discarded
    assert llm.step1_calls == 2        # replay did not call the LLM again


def test_shadow_run_agrees_when_code_is_good(invoice_env, tmp_path):
    runtime, spec, store, sheet, fire = invoice_env
    fire("a.pdf"), fire("a.pdf")
    spec.shadow_rate = 1.0
    before = len(sheet)
    r = fire("a.pdf")
    assert r.steps == "C J C" and r.note == "shadow run: agrees"
    assert len(sheet) == before + 1                 # shadow run's writes never flushed
