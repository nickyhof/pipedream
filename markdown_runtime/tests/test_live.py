"""
Live tests against the real Messages API. Skipped unless MD_RUNTIME_LIVE=1 and
ANTHROPIC_API_KEY are set. They cost a few cents per run.

    MD_RUNTIME_LIVE=1 pytest markdown_runtime/tests/test_live.py -v
"""
import os
from datetime import date

import pytest

import md_runtime as rt

pytestmark = pytest.mark.skipif(
    not (os.environ.get("MD_RUNTIME_LIVE") == "1" and os.environ.get("ANTHROPIC_API_KEY")),
    reason="set MD_RUNTIME_LIVE=1 and ANTHROPIC_API_KEY to run live tests")

MODEL = os.environ.get("MD_RUNTIME_MODEL", "claude-sonnet-5-5")


@pytest.fixture
def env(tmp_path):
    sheet: list = []
    pdfs = {"a.pdf": {"vendor": "ACME Inc.", "total": "$1,200.50", "due": "2027-01-15"},
            "b.pdf": {"vendor": "Initech", "total": "300.00", "due": "2027-02-01"}}
    tools = [
        rt.Tool("pdf.read", lambda ref: dict(pdfs[ref]),
                {"type": "object", "properties": {"ref": {"type": "string"}}, "required": ["ref"]}),
        rt.Tool("sheets.append", lambda row: sheet.append(row),
                {"type": "object", "properties": {"row": {"type": "array", "items": {"type": "string"}}},
                 "required": ["row"]}, effect=True),
    ]
    path = tmp_path / "invoice-triage.md"
    path.write_text(rt.DEMO_SPEC.replace("jit_after: 2", "jit_after: 99"))
    runtime = rt.Runtime(rt.AnthropicLLM(MODEL), tools)
    spec = runtime.register(path)
    runtime.stores[spec.name].commit_state({"vendors": ["Acme Corp", "Globex"]})
    fire = lambda pdf: runtime.dispatch("email.received", {
        "has_attachment": True, "attachment": pdf, "received": date(2026, 12, 19)})[0]
    return fire, sheet


def test_claude_interprets_the_process(env):
    fire, sheet = env
    r = fire("a.pdf")
    assert r.output, r
    assert r.output["vendor"] == "Acme Corp"          # judgment: variant → canonical
    assert str(r.output["amount"]) == "1200.50"       # "$1,200.50" normalized
    assert r.output["status"] == "booked"
    assert len(sheet) == 1


def test_claude_halts_on_unknown_vendor(env):
    fire, sheet = env
    r = fire("b.pdf")
    assert r.output and r.output["status"] == "review", r
    assert sheet == []
