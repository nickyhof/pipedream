"""The markdown-only loop: a skill's own cases, run interpreted then compiled."""
import shutil

import pytest

from fakes import NAIVE_STEP1, OVERWRITE_LEDGER_STEP, SKILL, WRONG_VENDOR_STEP1, InvoiceLLM
from pipedream import cli
from pipedream.cases import matches, run_cases
from pipedream.llm import Recording, StaleRecording
from pipedream.process import Spec


def copy_skill(tmp_path, old=None, new=None, file="cases.md"):
    d = tmp_path / "skills" / "invoice-triage"
    shutil.copytree(SKILL.parent, d.parent, ignore=shutil.ignore_patterns("recordings"))
    if old:
        assert old in (d / file).read_text()
        (d / file).write_text((d / file).read_text().replace(old, new))
    return d


def test_example_cases_pass_interpreted_and_compiled():
    report = run_cases(Spec.load(SKILL), InvoiceLLM())
    assert report.ok, report.render()
    assert report.compiled_steps == [1, 3, 4] and report.callees == {"ledger-append": [1]}
    modes = {c.title: (c.interpreted.steps, c.compiled.steps) for c in report.cases}
    assert modes["Known vendor is booked"] == ("I J I I", "C J C C")
    assert modes["Unknown vendor goes to review and writes nothing"] == ("I J", "C J")
    assert modes["Negative total is rejected with no side effects"][1] == "C J C C → I R I I"
    assert "compiled steps 1, 3, 4 · judgment 2" in report.render()
    assert "calls ledger-append — compiled steps 1" in report.render()


def test_a_wrong_expectation_fails_the_case(tmp_path):
    d = copy_skill(tmp_path, 'amount: "1200.50", status: booked', 'amount: "1200.00", status: booked')
    report = run_cases(Spec.load(d), InvoiceLLM())
    (bad,) = [c for c in report.cases if not c.ok]
    assert bad.failures[0] == "interpreted: `amount`: expected '1200.00', got '1200.50'"


def test_a_wrong_write_fails_the_case(tmp_path):
    d = copy_skill(tmp_path, 'text: "Globex,480.00', 'text: "Initech,480.00')
    report = run_cases(Spec.load(d), InvoiceLLM())
    assert not report.ok and "writes: expected" in report.cases[0].failures[0]


def test_writes_match_on_listed_fields():
    got = [{"http.request": {"method": "POST", "url": "u", "headers": {"A": "1"}, "json": {"v": [[1]]}}}]
    assert matches([{"http.request": {"method": "POST", "json": {"v": [[1]]}}}], got)
    assert not matches([{"http.request": {"method": "PUT"}}], got)
    assert not matches([], got) and matches([], [])


def test_compiled_code_with_a_different_write_is_rejected():
    """Overwriting the ledger instead of appending returns the same result. It is
    still rejected: compiled code must reproduce the recorded writes too."""
    report = run_cases(Spec.load(SKILL), InvoiceLLM(ledger_code=OVERWRITE_LEDGER_STEP))
    assert report.ok and report.callees == {"ledger-append": []}


def test_wrong_compiled_code_is_rejected_before_it_runs():
    report = run_cases(Spec.load(SKILL), InvoiceLLM(step1_code=WRONG_VENDOR_STEP1))
    assert report.compiled_steps == [3, 4] and report.ok


def test_steps_that_fail_to_compile_are_reported_not_hidden():
    report = run_cases(Spec.load(SKILL), InvoiceLLM(step1_code=NAIVE_STEP1))
    assert report.ok and report.compiled_steps == [3, 4] and "not compiled 1" in report.render()


def test_reference_files_are_part_of_the_skill(tmp_path):
    d = copy_skill(tmp_path)
    (d / "references" / "vendors.md").write_text("- Acme Corp\n")       # Globex removed
    report = run_cases(Spec.load(d), InvoiceLLM())
    assert not report.cases[0].ok                                        # Globex now goes to review


def test_recording_replays_offline_and_detects_staleness(tmp_path):
    rec = tmp_path / "rec.json"
    live = Recording(rec, InvoiceLLM())
    assert run_cases(Spec.load(SKILL), live).ok
    live.save("fake")
    assert run_cases(Spec.load(SKILL), Recording(rec)).ok             # no model at all

    d = copy_skill(tmp_path, "Set `status` to \"booked\".", "Then set `status` to \"booked\".", "SKILL.md")
    with pytest.raises(StaleRecording):
        run_cases(Spec.load(d), Recording(rec))


def test_cli_check_and_test(tmp_path, capsys):
    d = copy_skill(tmp_path)
    skills = str(d.parent)
    assert cli.main(["check", skills]) == 0
    assert cli.main(["test", skills]) == 0 and "no recording" in capsys.readouterr().out
    assert cli.main(["test", "--strict", skills]) == 1

    live = Recording(Spec.load(d).recording, InvoiceLLM())
    run_cases(Spec.load(d), live)
    live.save("fake")
    assert cli.main(["test", skills]) == 0
    assert "✓ Name variant matches the listed vendor" in capsys.readouterr().out

    (d / "cases.md").write_text((d / "cases.md").read_text().replace(
        'due: "2027-01-10", status: booked }', 'due: "2027-01-10", status: review }'))
    assert cli.main(["test", skills]) == 1


def test_repo_skills_pass_check():
    assert cli.main(["check", str(SKILL.parent)]) == 0


def test_ledger_skill_passes_its_own_cases():
    from fakes import LEDGER_SKILL
    report = run_cases(Spec.load(LEDGER_SKILL), InvoiceLLM())
    assert report.ok, report.render()
    assert [c.compiled.steps for c in report.cases] == ["C", "C", "C → I"]
