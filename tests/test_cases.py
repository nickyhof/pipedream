"""The markdown-only loop: a process file's own cases, run interpreted then compiled."""
import json

import pytest

from fakes import INVOICE, NAIVE_STEP1, WRONG_VENDOR_STEP1, InvoiceLLM
from pipedream import cli
from pipedream.cases import run_cases
from pipedream.llm import Recording, StaleRecording
from pipedream.process import Spec


def test_example_cases_pass_interpreted_and_compiled():
    report = run_cases(Spec.load(INVOICE), InvoiceLLM())
    assert report.ok, report.render()
    assert report.compiled_steps == [1, 3]
    modes = {c.title: (c.interpreted.steps, c.compiled.steps) for c in report.cases}
    assert modes["Known vendor is booked"] == ("I J I", "C J C")
    assert modes["Unknown vendor goes to review and writes nothing"] == ("I J", "C J")
    assert modes["Negative total is rejected with no side effects"][1] == "C J C → I R I"
    text = report.render()
    assert "compiled steps 1, 3 · judgment 2" in text and "tokens: interpreted" in text


def test_a_wrong_expectation_fails_the_case(tmp_path):
    p = tmp_path / "p.md"
    p.write_text(INVOICE.read_text().replace('amount: "1200.50", status: booked',
                                             'amount: "1200.00", status: booked'))
    report = run_cases(Spec.load(p), InvoiceLLM())
    assert not report.ok
    (bad,) = [c for c in report.cases if not c.ok]
    assert bad.failures[0] == "interpreted: `amount`: expected '1200.00', got '1200.50'"


def test_wrong_compiled_code_is_rejected_before_it_runs():
    """Code that books every invoice to Globex would pass every contract. It never
    runs: it can't reproduce the recorded runs of the non-Globex cases, so it isn't
    installed. The more varied the cases, the less room wrong code has."""
    report = run_cases(Spec.load(INVOICE), InvoiceLLM(step1_code=WRONG_VENDOR_STEP1))
    assert report.compiled_steps == [3] and report.ok


def test_steps_that_fail_to_compile_are_reported_not_hidden():
    report = run_cases(Spec.load(INVOICE), InvoiceLLM(step1_code=NAIVE_STEP1))
    assert report.ok and report.compiled_steps == [3]
    assert "not compiled 1" in report.render()


def test_recording_replays_offline_and_detects_staleness(tmp_path):
    rec = tmp_path / "rec.json"
    live = Recording(rec, InvoiceLLM())
    assert run_cases(Spec.load(INVOICE), live).ok
    live.save("fake")

    replayed = run_cases(Spec.load(INVOICE), Recording(rec))          # no live model at all
    assert replayed.ok
    assert [c.compiled.steps for c in replayed.cases] == [c.compiled.steps for c in
                                                          run_cases(Spec.load(INVOICE), Recording(rec)).cases]

    edited = tmp_path / "edited.md"
    edited.write_text(INVOICE.read_text().replace("as the\n   `row` argument", "as `row`"))
    with pytest.raises(StaleRecording):
        run_cases(Spec.load(edited), Recording(rec))


def test_cli_check_and_test(tmp_path, capsys):
    proc = tmp_path / "invoice-triage.md"
    proc.write_text(INVOICE.read_text())
    assert cli.main(["check", str(tmp_path)]) == 0

    assert cli.main(["test", str(tmp_path)]) == 0                       # no recording → skipped
    assert "no recording" in capsys.readouterr().out
    assert cli.main(["test", "--strict", str(tmp_path)]) == 1

    live = Recording(tmp_path / "recordings" / "invoice-triage.json", InvoiceLLM())
    run_cases(Spec.load(proc), live)
    live.save("fake")
    assert cli.main(["test", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "✓ Name variant matches the canonical vendor" in out

    proc.write_text(proc.read_text().replace("status: booked }\n  writes:\n    - sheets.append: { row: [Globex",
                                             "status: review }\n  writes:\n    - sheets.append: { row: [Globex"))
    assert cli.main(["test", str(tmp_path)]) == 1                       # expectation now wrong


def test_example_processes_pass_check():
    assert cli.main(["check", str(INVOICE.parent)]) == 0
