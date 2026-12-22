import json
from datetime import date

import pytest

import md_runtime as rt
import promote as P


@pytest.fixture
def session(tmp_path):
    path = tmp_path / "session.jsonl"
    P._demo_session(path)
    return path


@pytest.fixture
def promoted(session, tmp_path):
    return P.promote(session, tmp_path / "processes", P.FakeDistiller(), jit_after=2)


def make_runtime():
    sheet: list = []
    pdfs = {"a.pdf": {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"},
            "b.pdf": {"vendor": "ACME Inc.", "total": "75.00", "due": "2027-01-20"}}
    tools = [
        rt.Tool("pdf.read", lambda ref: dict(pdfs[ref]),
                {"type": "object", "properties": {"ref": {"type": "string"}}}),
        rt.Tool("sheets.append", lambda row: sheet.append(row),
                {"type": "object", "properties": {"row": {"type": "array"}}}, effect=True),
    ]
    return rt.Runtime(rt.FakeLLM(), tools), sheet


def activate(path, edit=None):
    text = path.read_text().replace("status: draft", "status: active")
    if edit:
        text = text.replace(*edit)
    path.write_text(text)


# ─────────────────────────── parse / prune ──────────────────────

def test_prune_keeps_what_worked(session):
    s = P.parse_transcript(session)
    p = P.prune(s)
    assert [c.id for c in p.kept] == ["c1", "c3", "c6", "c7"]
    assert {c.id: why for c, why in p.dropped} == {
        "c2": "errored", "c4": "bookkeeping", "c5": "rejected/interrupted by user"}


def test_parser_tolerates_noise(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join([
        "not json",
        json.dumps({"type": "summary", "summary": "x"}),
        json.dumps({"type": "assistant", "isSidechain": True, "message": {"content": [
            {"type": "tool_use", "id": "side", "name": "Bash", "input": {}}]}}),
        json.dumps({"type": "user", "message": {"content": "<command-name>/clear</command-name>"}}),
        json.dumps({"type": "user", "message": {"content": "hello"}}),
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "mcp__x__y", "input": {"a": 1}}]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "{\"ok\": true}"}]}]}}),
        json.dumps({"type": "user", "message": {"content": "[Request interrupted by user]"}}),
    ]))
    s = P.parse_transcript(path)
    assert [e.text for e in s.events if e.kind == "user"] == ["hello"]
    (call,) = s.calls
    assert call.id == "t1" and call.result == {"ok": True} and call.rejected


def test_exact_retries_keep_only_the_last():
    s = P.Session("x")
    for i, err in enumerate([False, False]):
        c = P.Call(f"c{i}", "mcp__a__b", {"q": 1}, i, result="r")
        s.events.append(P.Event(i, "call", call=c))
    p = P.prune(s)
    assert [c.id for c in p.kept] == ["c1"] and p.dropped[0][1] == "retried later"


def test_tool_mapping():
    assert P.map_tool("mcp__gmail__search", {}) == "gmail.search"
    assert P.map_tool("mcp__google_drive__list_files", {}) == "google_drive.list_files"
    assert P.map_tool("Bash", {}) is None
    assert P.map_tool("Bash", {"Bash": "shell.run"}) == "shell.run"


# ─────────────────────────── promote ────────────────────────────

def test_promote_writes_a_draft_with_review_items(promoted):
    spec = rt.Spec.load(promoted.md_path)
    assert spec.status == "draft"
    assert len(spec.steps) == 3 and spec.steps[1].judgment
    assert spec.tools == ["pdf.read", "sheets.append"]     # from the prose, not the evidence
    review = "\n".join(promoted.review)
    assert "Step 2 is based on a `sheets.read` call but doesn't make one" in review
    assert "Dropped: gmail.search" in review
    assert "Open question" in review
    assert "## Review" in promoted.md_path.read_text()


def test_unmapped_builtin_tool_is_flagged(session, tmp_path):
    class BashDistiller(P.FakeDistiller):
        def complete(self, system, prompt):
            d = json.loads(super().complete(system, prompt))
            d["steps"][0]["evidence"] = ["c2"]          # pruned call: not in the kept set
            d["steps"][2]["evidence"] = ["c7", "c1"]
            return json.dumps(d)
    promo = P.promote(session, tmp_path / "out", BashDistiller())
    review = "\n".join(promo.review)
    assert "Step 1 cites calls not in the pruned session: ['c2']" in review
    assert "Step 3 is based on a `gmail.search` call but doesn't make one" in review


def test_seeds_apply_after_review(promoted):
    activate(promoted.md_path)
    runtime, _ = make_runtime()
    spec = runtime.register(promoted.md_path)
    store = runtime.stores[spec.name]
    assert [store.row(s.hash)["wins"] for s in spec.steps] == [1, 0, 1]
    assert store.snapshot() == {"vendors": ["Acme Corp", "Globex"]}


def test_edited_step_loses_its_seed(promoted):
    activate(promoted.md_path, edit=("(ISO date).", "(ISO date, YYYY-MM-DD)."))
    runtime, _ = make_runtime()
    spec = runtime.register(promoted.md_path)
    store = runtime.stores[spec.name]
    assert [store.row(s.hash)["wins"] for s in spec.steps] == [0, 0, 1]


def test_seeds_are_not_reapplied_on_reregister(promoted, tmp_path):
    activate(promoted.md_path)
    text = promoted.md_path.read_text().replace("jit_after: 2", f"state: {tmp_path / 'st.sqlite'}\njit_after: 2")
    promoted.md_path.write_text(text)
    for _ in range(2):
        runtime, _ = make_runtime()
        spec = runtime.register(promoted.md_path)
    assert runtime.stores[spec.name].row(spec.steps[0].hash)["wins"] == 1


def test_session_to_production(promoted):
    activate(promoted.md_path)
    runtime, sheet = make_runtime()
    runtime.register(promoted.md_path)
    fire = lambda pdf: runtime.dispatch("email.received", {
        "has_attachment": True, "attachment": pdf, "received": date(2026, 12, 19)})[0]
    assert fire("a.pdf").steps == "I J I"
    r = fire("b.pdf")
    assert r.steps == "C J C"               # compiled after one production run, thanks to seeds
    assert r.output["vendor"] == "Acme Corp"
    assert len(sheet) == 2
