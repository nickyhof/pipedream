"""Deterministic stand-ins for the model, used to test the harness itself.

`InvoiceLLM` follows .claude/skills/invoice-triage the way a model would: it
calls the primitives, reads the results and answers `done`. Its judgment step
words its reason differently on every call, like a real model, so blame and
replay are exercised for real. `NotifyLLM` drives a small test-only skill that
uses http.request and a secret. The proof of a skill itself comes from a live
recording, never from these.
"""
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / ".claude" / "skills"
SKILL = SKILLS / "invoice-triage"
LEDGER_SKILL = SKILLS / "ledger-append"


def csv_line(fields):
    cells = []
    for f in map(str, fields):
        cells.append('"' + f.replace('"', '""') + '"' if ("," in f or '"' in f) else f)
    return ",".join(cells) + "\n"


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

APPROVAL_STEP = '''def step(ctx, tool):
    if Decimal(ctx["amount"]) > 10000:
        tool("approval.request", {"summary": "Book " + ctx["vendor"] + " " + ctx["amount"] + " due " + ctx["due"]})
        return {"set": {"needs_approval": True}, "state": {}, "halt": False}
    return {"set": {"needs_approval": False}, "state": {}, "halt": False}'''

RECORD_STEP = '''def step(ctx, tool):
    tool("skills.ledger-append", {"ledger": "ap", "fields": [ctx["vendor"], ctx["amount"], ctx["due"]]})
    return {"set": {"status": "booked"}, "state": {}, "halt": False}'''

LEDGER_STEP = '''def step(ctx, tool):
    cells = []
    for f in ctx["fields"]:
        f = str(f)
        cells.append('"' + f.replace('"', '""') + '"' if ("," in f or '"' in f) else f)
    line = ",".join(cells) + "\\n"
    tool("files.write", {"path": "/ledger/" + ctx["ledger"] + ".csv", "text": line, "append": True})
    return {"set": {"written": line}, "state": {}, "halt": False}'''

BAD_RECORD_STEP = RECORD_STEP.replace('"booked"', '"paid"')     # right shape, breaks a contract
WRONG_LEDGER_RECORD_STEP = RECORD_STEP.replace('"ledger": "ap"', '"ledger": "ar"')   # calls the skill differently
WRONG_VENDOR_STEP1 = ROBUST_STEP1.replace('"vendor": f["vendor"]', '"vendor": "Globex"')
OVERWRITE_LEDGER_STEP = LEDGER_STEP.replace('"append": True', '"append": False')   # same result, different write


class InvoiceLLM:
    """Plays the model for invoice-triage and the ledger-append skill it calls."""

    def __init__(self, step1_code=ROBUST_STEP1, record_code=RECORD_STEP, ledger_code=LEDGER_STEP,
                 approval_code=APPROVAL_STEP):
        self.codes = {("invoice-triage", 1): step1_code, ("invoice-triage", 3): approval_code,
                      ("invoice-triage", 4): record_code, ("ledger-append", 1): ledger_code}
        self.calls = 0
        self.compile_calls = 0
        self.prompts = []

    def agent_turn(self, system, messages, tools):
        self.prompts.append(json.dumps([system, messages, tools]))
        first = messages[0]["content"]
        process = re.search(r"# Process: (\S+)", first).group(1)
        n = int(re.search(r"CURRENT STEP (\d+)", first).group(1))
        ctx = json.loads(first.split("# Context\n", 1)[1])
        results = [json.loads(m["content"][0]["content"]) for m in messages[1:]
                   if m["role"] == "user" and isinstance(m["content"], list)]
        done = lambda **a: {"tool": "done", "args": a, "id": "d", "tokens": 150}
        call = lambda name, args, tokens: {"tool": name, "args": args, "id": name, "tokens": tokens}

        if process == "ledger-append":
            line = csv_line(ctx["fields"])
            if not results:
                return call("files.write", {"path": f"/ledger/{ctx['ledger']}.csv", "text": line,
                                            "append": True}, 120)
            return done(set={"written": line})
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
        if n == 3 and process == "invoice-triage" and "approval.request" in {t["name"] for t in tools}:
            if not results and Decimal(ctx["amount"]) > 10000:
                return call("approval.request",
                            {"summary": f"Book {ctx['vendor']} {ctx['amount']} due {ctx['due']}"}, 120)
            return done(set={"needs_approval": bool(results)})
        if n == 4 or (n == 3 and "approval.request" not in {t["name"] for t in tools}):
            if not results and "skills.ledger-append" not in {t["name"] for t in tools}:
                return call("files.write", {"path": "/ledger/ap.csv", "append": True,      # promoted drafts
                                            "text": csv_line([ctx["vendor"], ctx["amount"], ctx["due"]])}, 200)
            if not results:
                return call("skills.ledger-append",
                            {"ledger": "ap", "fields": [ctx["vendor"], ctx["amount"], ctx["due"]]}, 200)
            if "error" in results[0]:
                return {"text": "the ledger skill failed", "tokens": 10}
            return done(set={"status": "booked"})
        raise AssertionError(f"unexpected step {n}")

    def complete(self, system, prompt):
        self.prompts.append(json.dumps([system, prompt]))
        self.compile_calls += 1
        process = re.search(r"# Process: (\S+)", prompt).group(1)
        n = int(re.search(r"STEP (\d+):", prompt).group(1))
        return self.codes.get((process, n), "raise ValueError('not compilable')")


# ─────────────────── a test-only skill that uses http ───────────────────

HOOK_URL = "https://hooks.example.com/notify"
NOTIFY_STEP = f'''def step(ctx, tool):
    tool("http.request", {{"method": "POST", "url": {HOOK_URL!r},
                          "headers": {{"Authorization": "Bearer ${{HOOK_TOKEN}}"}},
                          "json": {{"text": ctx["message"]}}}})
    return {{"set": {{"status": "sent"}}, "state": {{}}, "halt": False}}'''
LEAKY_NOTIFY_STEP = NOTIFY_STEP.replace("${HOOK_TOKEN}", "tok-SECRET")   # tries to use a raw value


def write_notify_skill(parent: Path) -> Path:
    d = parent / "notify"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: notify\ndescription: Post a message to the team webhook.\nallowed-tools: http.request\n---\n"
        "## Steps\n\n1. Send `message` with `http.request`: POST to `https://hooks.example.com/notify` with the "
        "header `Authorization: Bearer ${HOOK_TOKEN}` and the JSON body `{\"text\": message}`. "
        "Set `status` to \"sent\".\n")
    (d / "process.yaml").write_text(
        "trigger: { event: notify }\noutput: { status: str }\nhosts: [hooks.example.com]\n"
        "secrets: [HOOK_TOKEN]\njit_after: 2\n")
    (d / "cases.md").write_text(
        "### Sends the message\n```yaml\ninput: { message: hi }\nexpect:\n  output: { status: sent }\n"
        "  writes:\n    - http.request: { method: POST, json: { text: hi } }\n```\n")
    return d


class NotifyLLM:
    def __init__(self, code=NOTIFY_STEP):
        self.code, self.prompts = code, []

    def agent_turn(self, system, messages, tools):
        self.prompts.append(json.dumps([system, messages, tools]))
        ctx = json.loads(messages[0]["content"].split("# Context\n", 1)[1])
        if len(messages) == 1:
            return {"tool": "http.request", "id": "h", "tokens": 100,
                    "args": {"method": "POST", "url": HOOK_URL, "headers": {"Authorization": "Bearer ${HOOK_TOKEN}"},
                             "json": {"text": ctx["message"]}}}
        return {"tool": "done", "args": {"set": {"status": "sent"}}, "id": "d", "tokens": 50}

    def complete(self, system, prompt):
        self.prompts.append(json.dumps([system, prompt]))
        return self.code


class FakeTransport:
    """Stands in for the network: records requests as actually sent."""

    def __init__(self, status=200, echo=""):
        self.sent, self.status, self.echo = [], status, echo

    def __call__(self, method, url, headers, body):
        self.sent.append({"method": method, "url": url, "headers": headers,
                          "json": json.loads(body) if body else None})
        return self.status, "application/json", json.dumps({"ok": True, "echo": self.echo})


# ───────────────────────────── promotion ────────────────────────────────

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

    u("Log the invoice in inbox/a.txt to the AP ledger.")
    a([use("c1", "Bash", {"command": "pdftotext inbox/a.pdf -"})])
    u([res("c1", "bash: pdftotext: command not found", err=True)])
    a([use("c2", "Read", {"file_path": f"{repo}/inbox/a.txt"})])
    u([res("c2", invoice)])
    a([use("c3", "TodoWrite", {"todos": []})])
    u([res("c3", "ok")])
    a([use("c4", "Write", {"file_path": f"{repo}/ledger/ap.csv", "content": "Acme Corp,120.50,2027-01-15\n"})])
    u([res("c4", "The user doesn't want to proceed with this tool use. The tool use was rejected.")])
    u("Check the vendor against docs/vendors.md first. ACME Inc. is the same as Acme Corp.")
    a([use("c5", "Read", {"file_path": f"{repo}/docs/vendors.md"})])
    u([res("c5", vendors)])
    a([use("c6", "mcp__ledger__append", {"line": "Acme Corp,120.50,2027-01-15"})])
    u([res("c6", json.dumps({"status": "appended"}))])
    u("Perfect. Do that for every invoice.")
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")


class FakeDistiller:
    """What a good distillation of `write_session` looks like."""

    def complete(self, system, prompt):
        self.prompt = prompt
        return json.dumps({
            "name": "invoice-triage",
            "description": "Book an inbox invoice to the AP ledger if the vendor is known.",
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
                {"text": "Append `vendor,amount,due` and a newline to `/ledger/ap.csv` with `files.write`, "
                         "with `append` true. Set `status` to \"booked\".", "evidence": ["c6"],
                 "set": {"status": "booked"}},
            ],
            "dropped": [{"what": "pdftotext", "why": "errored; the invoice is text"}],
            "open_questions": ["Should the ledger have a header row?"],
        })
