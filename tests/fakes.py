"""Deterministic stand-ins for the model, used to test the harness itself.

`InvoiceLLM` follows .claude/skills/invoice-triage the way a model would: it
calls the primitives, reads the results and answers `done`. Its judgment step
words its reason differently on every call, like a real model, so blame and
replay are exercised for real. The proof of the skill itself comes from a live
recording, never from this.
"""
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / ".claude" / "skills" / "invoice-triage"
SHEETS_URL = ("https://sheets.googleapis.com/v4/spreadsheets/${SHEET_ID}/values/AP!A:C:append"
              "?valueInputOption=RAW")
AUTH = {"Authorization": "Bearer ${SHEETS_TOKEN}"}


def fields(text):
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


ROBUST_STEP1 = '''def step(ctx, tool):
    f = {}
    for line in tool("files.read", {"path": ctx["attachment"]})["text"].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            f[k.strip().lower()] = v.strip()
    total = f["total"].replace("$", "").replace(",", "")
    return {"set": {"vendor": f["vendor"], "amount": str(Decimal(total)), "due": f["due"]},
            "state": {}, "halt": False}'''

NAIVE_STEP1 = ROBUST_STEP1.replace('f["total"].replace("$", "").replace(",", "")', 'f["total"]')

STEP3 = f'''def step(ctx, tool):
    tool("http.request", {{"method": "POST", "url": {SHEETS_URL!r}, "headers": {AUTH!r},
                          "json": {{"values": [[ctx["vendor"], ctx["amount"], ctx["due"]]]}}}})
    return {{"set": {{"status": "booked"}}, "state": {{}}, "halt": False}}'''

BAD_STEP3 = STEP3.replace('"booked"', '"paid"')            # right shape, breaks a contract
WRONG_VENDOR_STEP1 = ROBUST_STEP1.replace('"vendor": f["vendor"]', '"vendor": "Globex"')
LEAKY_STEP3 = STEP3.replace("${SHEETS_TOKEN}", "tok-SECRET")   # tries to use a raw value


class InvoiceLLM:
    def __init__(self, step1_code=ROBUST_STEP1, step3_code=STEP3):
        self.codes = {1: step1_code, 3: step3_code}
        self.calls = 0
        self.prompts = []          # everything the "model" was ever shown

    def agent_turn(self, system, messages, tools):
        self.prompts.append(json.dumps([system, messages, tools]))
        first = messages[0]["content"]
        n = int(re.search(r"CURRENT STEP (\d+)", first).group(1))
        ctx = json.loads(first.split("# Context\n", 1)[1])
        results = [json.loads(m["content"][0]["content"]) for m in messages[1:]
                   if m["role"] == "user" and isinstance(m["content"], list)]
        done = lambda **a: {"tool": "done", "args": a, "id": "d", "tokens": 150}
        call = lambda name, args, tokens: {"tool": name, "args": args, "id": name, "tokens": tokens}

        if n == 1:
            if not results:
                return call("files.read", {"path": ctx["attachment"]}, 300)
            f = fields(results[0]["text"])
            total = f["total"].replace("$", "").replace(",", "")
            return done(set={"vendor": f["vendor"], "amount": str(Decimal(total)), "due": f["due"]})
        if n == 2:
            if not results:
                return call("files.read", {"path": "references/vendors.md"}, 100)
            vendors = [l[2:].strip() for l in results[0]["text"].splitlines() if l.startswith("- ")]
            key = lambda s: s.lower().split()[0].strip(".,")
            match = next((v for v in vendors if key(v) == key(ctx["vendor"])), None)
            if not match:
                return done(set={"status": "review"}, halt=True)
            self.calls += 1
            return done(set={"vendor": match, "match_reason": ["same company", "suffix variant",
                                                              "known vendor"][self.calls % 3]})
        if n == 3:
            if not results:
                return call("http.request", {"method": "POST", "url": SHEETS_URL, "headers": AUTH,
                                             "json": {"values": [[ctx["vendor"], ctx["amount"], ctx["due"]]]}}, 200)
            return done(set={"status": "booked"})
        raise AssertionError(f"unexpected step {n}")

    def complete(self, system, prompt):
        self.prompts.append(json.dumps([system, prompt]))
        n = int(re.search(r"STEP (\d+):", prompt).group(1))
        return self.codes.get(n, "raise ValueError('not compilable')")


class FakeTransport:
    """Stands in for the network: records requests as actually sent."""

    def __init__(self, status=200):
        self.sent, self.status = [], status

    def __call__(self, method, url, headers, body):
        self.sent.append({"method": method, "url": url, "headers": headers,
                          "json": json.loads(body) if body else None})
        return self.status, "application/json", json.dumps({"updates": {"updatedRows": 1}})

    @property
    def rows(self):
        return [r["json"]["values"][0] for r in self.sent if r["method"] == "POST"]


def write_session(path: Path, repo: Path) -> None:
    """An exploratory Claude Code session: a failed pdftotext, reading the invoice
    and a vendor list, a rejected write, a user correction, an MCP write."""
    lines: list[dict] = []
    base = {"cwd": str(repo)}
    u = lambda c: lines.append({**base, "type": "user", "message": {"role": "user", "content": c}})
    a = lambda c: lines.append({**base, "type": "assistant", "message": {"role": "assistant", "content": c}})
    use = lambda i, n, inp: {"type": "tool_use", "id": i, "name": n, "input": inp}
    res = lambda i, c, err=False: {"type": "tool_result", "tool_use_id": i, "content": c, "is_error": err}
    invoice = "     1\tVendor: Acme Corp\n     2\tTotal: 120.50\n     3\tDue: 2027-01-15"
    vendors = "     1\t- Acme Corp\n     2\t- Globex"

    u("Log the invoice in inbox/a.txt to the AP sheet.")
    a([use("c1", "Bash", {"command": "pdftotext inbox/a.pdf -"})])
    u([res("c1", "bash: pdftotext: command not found", err=True)])
    a([use("c2", "Read", {"file_path": f"{repo}/inbox/a.txt"})])
    u([res("c2", invoice)])
    a([use("c3", "TodoWrite", {"todos": []})])
    u([res("c3", "ok")])
    a([use("c4", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c4", "The user doesn't want to proceed with this tool use. The tool use was rejected.")])
    u("Check the vendor against docs/vendors.md first. ACME Inc. is the same as Acme Corp.")
    a([use("c5", "Read", {"file_path": f"{repo}/docs/vendors.md"})])
    u([res("c5", vendors)])
    a([use("c6", "mcp__sheets__append", {"row": ["Acme Corp", "120.50", "2027-01-15"]})])
    u([res("c6", json.dumps({"status": "appended"}))])
    u("Perfect. Do that for every invoice.")
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


class FakeDistiller:
    """What a good distillation of `write_session` looks like."""

    def complete(self, system, prompt):
        self.prompt = prompt
        return json.dumps({
            "name": "invoice-triage",
            "description": "Book an inbox invoice to the AP sheet if the vendor is known.",
            "trigger": {"event": "invoice.received"},
            "inputs": {"attachment": "/inbox/a.txt", "received": "2026-12-19"},
            "references": {"vendors.md": "/docs/vendors.md"},
            "output": {"vendor": "str", "amount": "Decimal", "due": "date", "status": "str"},
            "ensures": ["amount > 0", "status in ['booked', 'review']"],
            "steps": [
                {"text": "Read the invoice at `attachment` with `files.read`. Set `vendor`, `amount` and `due`.",
                 "evidence": ["c2"], "set": {"vendor": "Acme Corp", "amount": "120.50", "due": "2027-01-15"}},
                {"text": "Read `references/vendors.md` with `files.read` and match `vendor` against it. If none "
                         "matches, set `status` to \"review\" and stop.", "judgment": True, "evidence": ["c5"],
                 "set": {"vendor": "Acme Corp"}},
                {"text": "Append [vendor, amount, due] with `http.request`: POST to "
                         f"`{SHEETS_URL}` with header `Authorization: Bearer ${{SHEETS_TOKEN}}`. "
                         "Set `status` to \"booked\".", "evidence": ["c6"], "set": {"status": "booked"}},
            ],
            "dropped": [{"what": "pdftotext", "why": "errored; the invoice is text"}],
            "open_questions": ["Which sheet ID should production use?"],
        })
