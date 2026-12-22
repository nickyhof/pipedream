import json

from fakes import FakeDistiller, InvoiceLLM, write_session
from pipedream.cases import run_cases
from pipedream.process import Spec, check
from pipedream.promote import map_tool, parse_transcript, promote, prune


def test_prune_keeps_what_worked(tmp_path):
    write_session(tmp_path / "s.jsonl")
    kept, dropped = prune(parse_transcript(tmp_path / "s.jsonl"))
    assert [c.id for c in kept] == ["c1", "c3", "c6", "c7"]
    assert {c.id: why for c, why in dropped} == {
        "c2": "errored", "c4": "bookkeeping", "c5": "rejected/interrupted by user"}


def test_parser_tolerates_noise(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join([
        "not json",
        json.dumps({"type": "summary"}),
        json.dumps({"type": "assistant", "isSidechain": True, "message": {"content": [
            {"type": "tool_use", "id": "side", "name": "Bash", "input": {}}]}}),
        json.dumps({"type": "user", "message": {"content": "<command-name>/clear</command-name>"}}),
        json.dumps({"type": "user", "message": {"content": "hello"}}),
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__x__y", "input": {}}]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "{\"ok\": 1}"}]}]}}),
        json.dumps({"type": "user", "message": {"content": "[Request interrupted by user]"}}),
    ]))
    s = parse_transcript(p)
    assert [e.text for e in s.events if e.kind == "user"] == ["hello"]
    assert len(s.calls) == 1 and s.calls[0].result == {"ok": 1} and s.calls[0].rejected


def test_tool_mapping():
    assert map_tool("mcp__gmail__search", {}) == "gmail.search"
    assert map_tool("Bash", {}) is None
    assert map_tool("Bash", {"Bash": "shell.run"}) == "shell.run"


def test_promoted_draft_is_a_checked_process_with_the_session_as_a_case(tmp_path):
    write_session(tmp_path / "s.jsonl")
    p = promote(tmp_path / "s.jsonl", tmp_path / "out", FakeDistiller())
    spec = Spec.load(p.path)
    assert spec.status == "draft"
    assert spec.tools == ["pdf.read", "sheets.append"]          # from the prose, not the evidence
    assert spec.writes == ["sheets.append"]
    assert check(spec) == []
    (case,) = spec.cases
    assert case.tools == {"pdf.read": {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"}}
    assert case.expect.writes == [{"sheets.append": {"row": ["Acme Corp", "120.50", "2027-01-15"]}}]
    assert case.expect.output["status"] == "booked"
    review = "\n".join(p.review)
    assert "Step 2 is based on a `sheets.read` call but doesn't make one" in review
    assert "Add cases for paths it didn't take" in review


def test_promoted_draft_passes_its_own_case(tmp_path):
    write_session(tmp_path / "s.jsonl")
    p = promote(tmp_path / "s.jsonl", tmp_path / "out", FakeDistiller())
    report = run_cases(Spec.load(p.path), InvoiceLLM())
    assert report.ok, report.render()
