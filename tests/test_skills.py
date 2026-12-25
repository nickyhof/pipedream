"""Skills calling skills: invoice-triage hands the ledger write to ledger-append."""
import shutil
from datetime import date

import pytest

from fakes import BAD_RECORD_STEP, SKILL, WRONG_LEDGER_RECORD_STEP, InvoiceLLM
from pipedream.process import Spec, check
from pipedream.runtime import PermissionDenied, Runtime, SkillFailed
from test_runtime import Env


def test_the_called_skill_writes_with_its_own_permission(tmp_path):
    env = Env(tmp_path)
    r = env.fire()
    assert r.ok and env.sheet == [["Globex", "480.00", "2027-01-10"]]
    assert env.spec.files_write == []                       # invoice-triage itself may not write
    gate_tools = env.runtime.toolsets["invoice-triage"]
    assert "files.write" not in env.spec.tools and gate_tools["skills.ledger-append"].skill.name == "ledger-append"


def test_caller_cannot_use_the_callees_tools_directly(tmp_path):
    env = Env(tmp_path)
    from pipedream.runtime import ToolGate
    gate = ToolGate(env.runtime.toolsets["invoice-triage"], set(env.spec.tools), set())
    with pytest.raises(PermissionDenied):
        gate.call("files.write", {"path": "/ledger/ap.csv", "text": "x"})


def test_called_skills_writes_wait_for_the_caller(tmp_path):
    """The ledger skill's write is held until invoice-triage passes its own
    contracts. A negative total fails them after step 3 ran: nothing is written."""
    env = Env(tmp_path)
    r = env.fire(total="-5.00")
    assert r.steps == "I J I I" and r.violations == ["amount > 0"]
    assert env.sheet == []


def test_called_skill_failing_its_contract_is_a_tool_error(tmp_path):
    env = Env(tmp_path)
    ledger = next(s for s in env.runtime.specs if s.name == "ledger-append")
    ledger.ensures = ["ledger in ['ar']"]                    # now rejects "ap"
    r = env.fire()
    assert not r.ok and env.sheet == []
    assert any("skills.ledger-append` failed" in p for p in env.llm.prompts)


def test_called_skill_input_is_validated(tmp_path):
    env = Env(tmp_path)
    ledger = next(s for s in env.runtime.specs if s.name == "ledger-append")
    with pytest.raises(SkillFailed, match="input"):
        env.runtime._call_skill(ledger, {"ledger": "ap"})       # `fields` missing


def test_both_skills_compile_and_the_caller_counts_the_callees_tokens(tmp_path):
    env = Env(tmp_path)
    env.fire(), env.fire()
    callee = next(s for s in env.runtime.specs if s.name == "ledger-append")
    assert env.compiled(1) and env.compiled(4)
    assert env.runtime.stores["ledger-append"].row(callee.steps[0].hash)["code"]
    assert env.fire().tokens == 250                         # only the judgment step calls the model


def test_compiled_caller_must_call_skills_like_the_interpreter(tmp_path):
    env = Env(tmp_path, InvoiceLLM(record_code=WRONG_LEDGER_RECORD_STEP))
    env.fire(), env.fire()
    assert env.compiled(1) and not env.compiled(4)          # it calls ledger-append with "ar": rejected


def test_blame_inside_a_caller_that_calls_a_skill(tmp_path):
    env = Env(tmp_path)
    env.fire(), env.fire()
    env.plant(4, BAD_RECORD_STEP)
    r = env.fire()
    assert r.steps == "C J C C → I R I I" and r.evicted == [4]
    assert len(env.sheet) == 3                              # one write, from the reference run


def test_cycles_are_refused(tmp_path):
    skills = tmp_path / "skills"
    for a, b in [("ping", "pong"), ("pong", "ping")]:
        d = skills / a
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(f"---\nname: {a}\ndescription: x\nallowed-tools: skills.{b}\n---\n"
                                    f"1. Call `skills.{b}` with `x`. Set `y`.\n")
        (d / "process.yaml").write_text("input: { x: str }\noutput: { y: str }\n")
    with pytest.raises(ValueError, match="cycle: ping → pong → ping"):
        Runtime(InvoiceLLM(), root=tmp_path).register(skills / "ping")


def test_check_requires_called_skills_to_exist_and_declare_input(tmp_path):
    skills = tmp_path / "skills"
    shutil.copytree(SKILL.parent, skills, ignore=shutil.ignore_patterns("recordings"))
    (skills / "ledger-append" / "process.yaml").write_text("output: { written: str }\nfiles: { write: [/ledger/] }\n")
    assert any("declares no `input`" in p for p in check(Spec.load(skills / "invoice-triage")))
    shutil.rmtree(skills / "ledger-append")
    assert any("`skills.ledger-append`: " in p and "no SKILL.md" in p
               for p in check(Spec.load(skills / "invoice-triage")))
