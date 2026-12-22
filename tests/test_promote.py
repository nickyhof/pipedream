import json

from fakes import FakeDistiller, InvoiceLLM, write_session
from pipedream.cases import run_cases
from pipedream.process import Spec, check
from pipedream.promote import map_tool, parse_transcript, promote, prune


def session(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    write_session(tmp_path / "s.jsonl", repo)
    return tmp_path / "s.jsonl", repo


def test_prune_keeps_what_worked(tmp_path):
    s, _ = session(tmp_path)
    kept, dropped = prune(parse_transcript(s))
    assert [c.id for c in kept] == ["c2", "c5", "c6"]
    assert {c.id: why for c, why in dropped} == {
        "c1": "errored", "c3": "bookkeeping", "c4": "rejected/interrupted by user"}


def test_parser_tolerates_noise(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join([
        "not json",
        json.dumps({"type": "summary", "cwd": "/r"}),
        json.dumps({"type": "assistant", "isSidechain": True, "message": {"content": [
            {"type": "tool_use", "id": "side", "name": "Bash", "input": {}}]}}),
        json.dumps({"type": "user", "message": {"content": "<command-name>/clear</command-name>"}}),
        json.dumps({"type": "user", "message": {"content": "hello"}}),
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "{\"ok\": 1}"}]}]}}),
        json.dumps({"type": "user", "message": {"content": "[Request interrupted by user]"}}),
    ]))
    s = parse_transcript(p)
    assert s.cwd == "/r" and [e.text for e in s.events if e.kind == "user"] == ["hello"]
    assert s.calls[0].result == {"ok": 1} and s.calls[0].rejected


def test_builtin_tools_map_to_primitives():
    assert map_tool("Read", {}) == "files.read" and map_tool("WebFetch", {}) == "http.request"
    assert map_tool("mcp__sheets__append", {}) is None
    assert map_tool("mcp__sheets__append", {"mcp__sheets__append": "sheets.append"}) == "sheets.append"


def test_promoted_draft_is_a_checked_skill(tmp_path):
    s, _ = session(tmp_path)
    p = promote(s, tmp_path / "skills", FakeDistiller())
    spec = Spec.load(p.dir)
    assert spec.status == "draft" and check(spec) == []
    assert spec.tools == ["files.read", "http.request"]
    assert spec.hosts == ["sheets.googleapis.com"] and spec.secrets == ["SHEETS_TOKEN", "SHEET_ID"]
    assert spec.files_read == ["/inbox/"]
    assert (p.dir / "references" / "vendors.md").read_text() == "- Acme Corp\n- Globex\n"   # line numbers stripped
    (case,) = spec.cases
    assert case.files == {"/inbox/a.txt": "Vendor: Acme Corp\nTotal: 120.50\nDue: 2027-01-15\n"}
    assert case.expect.writes is None                       # the session wrote via MCP: a person adds them
    review = (p.dir / "REVIEW.md").read_text()
    assert "used `mcp__sheets__append`, which has no equivalent" in review
    assert "hosts ['sheets.googleapis.com']" in review


def test_promoted_draft_passes_its_own_case(tmp_path):
    s, _ = session(tmp_path)
    p = promote(s, tmp_path / "skills", FakeDistiller())
    report = run_cases(Spec.load(p.dir), InvoiceLLM())
    assert report.ok, report.render()
