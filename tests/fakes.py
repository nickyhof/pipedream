"""Deterministic stand-ins for the model, used to test the harness itself.

`InvoiceLLM` follows processes/invoice-triage.md the way a model would: it calls
tools, reads the results and answers `done`. Its judgment step varies its wording
on every call, like a real model, so blame and replay are exercised for real.
These never stand in for the proof itself: that comes from a live recording.
"""
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVOICE = ROOT / "processes" / "invoice-triage.md"

ROBUST_STEP1 = '''def step(ctx, tool):
    doc = tool("pdf.read", {"ref": ctx["attachment"]})
    total = doc["total"].replace("$", "").replace(",", "")
    return {"set": {"vendor": doc["vendor"], "amount": str(Decimal(total)), "due": doc["due"]},
            "state": {}, "halt": False}'''

NAIVE_STEP1 = '''def step(ctx, tool):
    doc = tool("pdf.read", {"ref": ctx["attachment"]})
    return {"set": {"vendor": doc["vendor"], "amount": str(Decimal(doc["total"])), "due": doc["due"]},
            "state": {}, "halt": False}'''

STEP3 = '''def step(ctx, tool):
    tool("sheets.append", {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]})
    return {"set": {"status": "booked"}, "state": {"last_vendor": ctx["vendor"]}, "halt": False}'''

BAD_STEP3 = STEP3.replace('"booked"', '"paid"')           # right shape, breaks a contract
WRONG_VENDOR_STEP1 = ROBUST_STEP1.replace('"vendor": doc["vendor"]', '"vendor": "Globex"')


class InvoiceLLM:
    def __init__(self, step1_code: str = ROBUST_STEP1, step3_code: str = STEP3):
        self.codes = {1: step1_code, 3: step3_code}
        self.calls = 0
        self.compiles = 0

    def agent_turn(self, system, messages, tools):
        first = messages[0]["content"]
        n = int(re.search(r"CURRENT STEP (\d+)", first).group(1))
        ctx = json.loads(first.split("# Context\n", 1)[1])
        results = [json.loads(m["content"][0]["content"]) for m in messages[1:]
                   if m["role"] == "user" and isinstance(m["content"], list)]
        done = lambda **a: {"tool": "done", "args": a, "id": "d", "tokens": 150}

        if n == 1:
            if not results:
                return {"tool": "pdf.read", "args": {"ref": ctx["attachment"]}, "id": "r", "tokens": 300}
            doc = results[0]
            total = doc["total"].replace("$", "").replace(",", "")
            return done(set={"vendor": doc["vendor"], "amount": str(Decimal(total)), "due": doc["due"]})
        if n == 2:
            key = lambda s: s.lower().split()[0].strip(".,")
            match = next((v for v in ctx["state"]["vendors"] if key(v) == key(ctx["vendor"])), None)
            if not match:
                return done(set={"status": "review"}, halt=True)
            self.calls += 1
            reason = ["same company", "suffix variant", "known vendor"][self.calls % 3]
            return done(set={"vendor": match, "match_reason": reason})
        if n == 3:
            if not results:
                return {"tool": "sheets.append", "args": {"row": [ctx["vendor"], ctx["amount"], ctx["due"]]},
                        "id": "a", "tokens": 200}
            return done(set={"status": "booked"}, state={"last_vendor": ctx["vendor"]})
        raise AssertionError(f"unexpected step {n}")

    def complete(self, system, prompt):
        self.compiles += 1
        n = int(re.search(r"STEP (\d+):", prompt).group(1))
        return self.codes.get(n, "raise ValueError('not compilable')")


def write_session(path: Path) -> None:
    """An exploratory session in Claude Code's JSONL shape: a search, a failed
    pdftotext call, a rejected write, a user correction, the retry that worked."""
    lines: list[dict] = []
    u = lambda c: lines.append({"type": "user", "message": {"role": "user", "content": c}})
    a = lambda c: lines.append({"type": "assistant", "message": {"role": "assistant", "content": c}})
    use = lambda i, n, inp: {"type": "tool_use", "id": i, "name": n, "input": inp}
    res = lambda i, c, err=False: {"type": "tool_result", "tool_use_id": i, "content": c, "is_error": err}
    pdf = {"vendor": "Acme Corp", "total": "120.50", "due": "2027-01-15"}

    u("Find my latest invoice email and log it in the AP sheet.")
    a([use("c1", "mcp__gmail__search", {"q": "invoice has:attachment", "max": 1})])
    u([res("c1", json.dumps([{"id": "m_31", "attachment": "a.pdf"}]))])
    a([use("c2", "Bash", {"command": "pdftotext a.pdf -"})])
    u([res("c2", "bash: pdftotext: command not found", err=True)])
    a([use("c3", "mcp__pdf__read", {"ref": "a.pdf"})])
    u([res("c3", json.dumps(pdf))])
    a([use("c4", "TodoWrite", {"todos": []})])
    u([res("c4", "ok")])
    a([use("c5", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c5", "The user doesn't want to proceed with this tool use. The tool use was rejected.")])
    u("Check the vendor against our vendor list first. ACME Inc. is the same as Acme Corp. "
      "Anything not on the list goes to review, not the sheet.")
    a([use("c6", "mcp__sheets__read", {"range": "Vendors!A:A"})])
    u([res("c6", json.dumps(["Acme Corp", "Globex"]))])
    a([use("c7", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c7", json.dumps({"status": "appended"}))])
    u("Perfect. That's what should happen for every invoice email.")
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


class FakeDistiller:
    """What a good distillation of `write_session` looks like."""

    def complete(self, system, prompt):
        self.prompt = prompt
        return json.dumps({
            "name": "invoice-triage",
            "trigger": {"event": "email.received", "filter": "has_attachment"},
            "inputs": {"has_attachment": True, "attachment": "a.pdf", "received": "2026-12-19"},
            "initial_state": {"vendors": ["Acme Corp", "Globex"]},
            "writes": ["sheets.append"],
            "output": {"vendor": "str", "amount": "Decimal", "due": "date", "status": "str"},
            "ensures": ["amount > 0", "status in ['booked', 'review']"],
            "steps": [
                {"text": "Read the attached PDF with `pdf.read`. Set `vendor`, `amount` and `due`.",
                 "evidence": ["c3"], "set": {"vendor": "Acme Corp", "amount": "120.50", "due": "2027-01-15"}},
                {"text": "Match `vendor` against `state.vendors`, allowing name variants. If none matches, "
                         "set `status` to \"review\" and stop.", "judgment": True, "evidence": ["c6"],
                 "set": {"vendor": "Acme Corp"}},
                {"text": "Append [vendor, amount, due] with `sheets.append`. Set `status` to \"booked\".",
                 "evidence": ["c7"], "set": {"status": "booked"}},
            ],
            "dropped": [{"what": "gmail.search", "why": "the trigger supplies the attachment"}],
            "open_questions": ["Re-read the vendor sheet each run, or keep `state.vendors`?"],
        })
