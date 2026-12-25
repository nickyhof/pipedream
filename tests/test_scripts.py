"""Compiled steps as committed scripts: written after cases pass, installed only
while fresh, proven by `pipedream test`, and the only code in `jit: reviewed`."""
import shutil
from datetime import date

import pytest

from fakes import SKILL, InvoiceLLM
from pipedream import cli
from pipedream.cases import run_cases
from pipedream.llm import Recording
from pipedream.process import Spec, check
from pipedream.runtime import Runtime
from pipedream.scripts import parse


@pytest.fixture
def skills(tmp_path):
    d = tmp_path / "skills"
    shutil.copytree(SKILL.parent, d, ignore=shutil.ignore_patterns("recordings", "scripts"))
    return d


def record(skill_dir, llm=None):
    spec = Spec.load(skill_dir)
    live = Recording(spec.recording, llm or InvoiceLLM())
    report = run_cases(spec, live)
    live.save("fake")
    return report


def compile_all(skills):
    for name in ("ledger-append", "invoice-triage"):
        record(skills / name)
    return cli.main(["compile", str(skills)])


def test_compile_writes_scripts_after_cases_pass(skills, capsys):
    assert compile_all(skills) == 0
    out = capsys.readouterr().out
    assert "wrote scripts/step_1.py" in out and "wrote scripts/step_4.py" in out
    invoice = Spec.load(skills / "invoice-triage")
    assert sorted(p.name for p in (skills / "invoice-triage" / "scripts").iterdir()) == ["step_1.py", "step_3.py", "step_4.py"]
    assert (skills / "ledger-append" / "scripts" / "step_1.py").exists()
    script = parse(skills / "invoice-triage" / "scripts" / "step_4.py")
    assert script.step_hash == invoice.steps[3].hash and "skills.ledger-append" in script.code
    assert check(invoice) == []


def test_test_proves_the_committed_scripts_without_compiling(skills):
    compile_all(skills)
    llm = InvoiceLLM()
    report = run_cases(Spec.load(skills / "invoice-triage"), llm)
    assert report.ok, report.render()
    assert report.scripts == {"invoice-triage": [1, 3, 4], "ledger-append": [1]}
    assert llm.compile_calls == 0                       # nothing was compiled: the scripts were proven
    assert "compiled steps 1, 3, 4 (scripts: 1, 3, 4)" in report.render()


def test_editing_a_step_makes_only_its_script_stale(skills, capsys):
    compile_all(skills)
    skill = skills / "invoice-triage" / "SKILL.md"
    skill.write_text(skill.read_text().replace('Set `status` to "booked".', 'Then set `status` to "booked".'))
    spec = Spec.load(skills / "invoice-triage")
    problems = check(spec)
    assert any("scripts/step_4.py is stale" in p for p in problems)
    assert not any("step_1.py" in p or "step_3.py" in p for p in problems)

    rt = Runtime(InvoiceLLM(), root=skills.parent)
    rt.register(spec)
    assert sorted(rt.scripts["invoice-triage"]) == [1, 3]        # the stale script is not installed

    record(skills / "invoice-triage")                            # prompts changed: re-record
    capsys.readouterr()
    assert cli.main(["compile", str(skills / "invoice-triage")]) == 0
    assert "updated scripts/step_4.py" in capsys.readouterr().out
    assert check(Spec.load(skills / "invoice-triage")) == []


def test_a_wrong_hand_edit_fails_the_test(skills):
    compile_all(skills)
    p = skills / "invoice-triage" / "scripts" / "step_1.py"
    p.write_text(p.read_text().replace('"vendor": f["vendor"]', '"vendor": "Globex"'))
    report = run_cases(Spec.load(skills / "invoice-triage"), InvoiceLLM())
    assert not report.ok
    assert any("compiled: `vendor`: expected 'Acme Corp'" in f for c in report.cases for f in c.failures)


def test_a_crashing_committed_script_fails_the_test(skills):
    compile_all(skills)
    p = skills / "invoice-triage" / "scripts" / "step_1.py"
    header = "\n".join(l for l in p.read_text().splitlines() if l.startswith("#"))
    p.write_text(header + "\ndef step(ctx, tool):\n    raise ValueError('boom')\n")
    report = run_cases(Spec.load(skills / "invoice-triage"), InvoiceLLM())
    assert not report.ok and any("step_1.py was evicted" in f for f in report.failures)


def test_compile_writes_nothing_when_cases_fail(skills, capsys):
    cases = skills / "invoice-triage" / "cases.md"
    cases.write_text(cases.read_text().replace('amount: "1200.50", status: booked', 'amount: "1.00", status: booked'))
    record(skills / "ledger-append")
    record(skills / "invoice-triage")
    assert cli.main(["compile", str(skills / "invoice-triage")]) == 1
    assert "nothing written" in capsys.readouterr().out
    assert not (skills / "invoice-triage" / "scripts").exists()


def test_reviewed_mode_runs_only_committed_scripts(skills):
    (skills.parent / "inbox").mkdir()
    (skills.parent / "inbox" / "a.txt").write_text("Vendor: Globex\nTotal: 480.00\nDue: 2027-01-10\n")
    fire = lambda rt: rt.run(rt.specs[-1], {"attachment": "/inbox/a.txt", "received": date(2026, 12, 19)})

    for s in ("invoice-triage", "ledger-append"):
        proc = skills / s / "process.yaml"
        proc.write_text(proc.read_text().replace("jit_after: 3", "jit_after: 1\njit: reviewed"))
    llm = InvoiceLLM()
    rt = Runtime(llm, root=skills.parent)
    rt.register(skills / "invoice-triage")
    assert [fire(rt).steps for _ in range(3)] == ["I J I I"] * 3
    assert llm.compile_calls == 0                                # never compiles on its own

    compile_all(skills)
    rt = Runtime(InvoiceLLM(), root=skills.parent)
    rt.register(skills / "invoice-triage")
    assert fire(rt).steps == "C J C C"                           # reviewed code, from the first run


def test_check_flags_orphaned_judgment_and_malformed_scripts(skills):
    d = skills / "invoice-triage" / "scripts"
    d.mkdir()
    (d / "step_9.py").write_text("# step-hash: x\n# shapes: []\ndef step(ctx, tool): return {}\n")
    (d / "step_2.py").write_text("# step-hash: x\n# shapes: []\ndef step(ctx, tool): return {}\n")
    (d / "step_1.py").write_text("def step(ctx, tool): return {}\n")
    problems = "\n".join(check(Spec.load(skills / "invoice-triage")))
    assert "step_9.py matches no step" in problems
    assert "step_2.py: step 2 is [judgment]" in problems
    assert "step_1.py: missing the `# step-hash:`" in problems


def test_record_workflow_chain(skills, monkeypatch, capsys):
    """What .github/workflows/record.yml runs: `test --live`, then `compile` offline
    from the new recording. The scripted model stands in for Claude here."""
    monkeypatch.setattr(cli, "AnthropicLLM", lambda model: InvoiceLLM())
    assert cli.main(["test", "--live", str(skills)]) == 0
    assert (skills / "invoice-triage" / "recordings" / "cases.json").exists()
    assert (skills / "ledger-append" / "recordings" / "cases.json").exists()

    monkeypatch.setattr(cli, "AnthropicLLM", None)                # compile must not need the model
    assert cli.main(["compile", str(skills)]) == 0
    assert (skills / "invoice-triage" / "scripts" / "step_4.py").exists()
    assert (skills / "ledger-append" / "scripts" / "step_1.py").exists()

    capsys.readouterr()
    assert cli.main(["check", str(skills)]) == 0
    assert cli.main(["test", "--strict", str(skills)]) == 0       # what CI runs after the PR merges
    assert "✓ Name variant matches the listed vendor" in capsys.readouterr().out
