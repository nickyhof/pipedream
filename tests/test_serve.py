"""`pipedream serve`: triggers, the run log, approvals, and failures as draft cases."""
import json
import shutil
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pytest

from fakes import SKILL, FakeTransport, InvoiceLLM, NotifyLLM, write_notify_skill
from pipedream import cli
from pipedream.cases import run_cases
from pipedream.process import Spec, parse_cases
from pipedream.server import Server


@pytest.fixture
def repo(tmp_path):
    shutil.copytree(SKILL.parent, tmp_path / ".claude" / "skills", ignore=shutil.ignore_patterns("recordings"))
    (tmp_path / "inbox").mkdir()
    return tmp_path


def skills(repo):
    return [repo / ".claude" / "skills" / "invoice-triage", repo / ".claude" / "skills" / "ledger-append"]


def server(repo, llm=None):
    return Server(skills(repo), llm or InvoiceLLM(), root=repo, state=repo / ".pipedream")


def invoice(repo, name, vendor="Globex", total="480.00", due="2027-01-10"):
    (repo / "inbox" / name).write_text(f"Vendor: {vendor}\nTotal: {total}\nDue: {due}\n")


def ledger(repo):
    p = repo / "ledger" / "ap.csv"
    return p.read_text().splitlines() if p.exists() else []


def test_file_trigger_runs_each_file_once(repo):
    srv = server(repo)
    invoice(repo, "a.txt"), invoice(repo, "b.txt", "ACME Inc.", "75.00")
    results = srv.tick()
    assert [r.ok for r in results] == [True, True]
    assert ledger(repo) == ["Globex,480.00,2027-01-10", "Acme Corp,75.00,2027-01-10"]
    assert srv.tick() == []                                      # already seen
    invoice(repo, "c.txt", total="10.00")
    assert len(srv.tick()) == 1
    log = [json.loads(l) for l in (repo / ".pipedream" / "runs.jsonl").read_text().splitlines()]
    assert [e["trigger"] for e in log] == ["files:/inbox/a.txt", "files:/inbox/b.txt", "files:/inbox/c.txt"]
    assert log[0]["input"]["received"] and log[0]["steps"] == "I J I I"


def test_seen_files_survive_a_restart(repo):
    invoice(repo, "a.txt")
    server(repo).tick()
    assert server(repo).tick() == []
    assert len(ledger(repo)) == 1


def test_large_invoice_waits_for_approval_then_is_written(repo):
    srv = server(repo)
    invoice(repo, "big.txt", total="12,500.00")
    (r,) = srv.tick()
    assert r.ok and r.pending and ledger(repo) == []             # contracts passed, nothing written yet
    (p,) = srv.pending()
    assert p["requests"] == [{"summary": "Book Globex 12500.00 due 2027-01-10"}]
    assert p["writes"][0][:2] == ["ledger-append", "files.write"]
    assert srv.approve(p["id"]) == []
    assert ledger(repo) == ["Globex,12500.00,2027-01-10"] and srv.pending() == []
    assert '"decision": "approved"' in (repo / ".pipedream" / "runs.jsonl").read_text()


def test_rejected_runs_write_nothing(repo):
    srv = server(repo)
    invoice(repo, "big.txt", total="12,500.00")
    (r,) = srv.tick()
    srv.reject(r.pending)
    assert ledger(repo) == [] and srv.pending() == []
    with pytest.raises(KeyError):
        srv.approve(r.pending)


def test_approvals_survive_a_restart_and_work_from_the_cli(repo, capsys):
    invoice(repo, "big.txt", total="12,500.00")
    (r,) = server(repo).tick()
    args = ["--root", str(repo), "--state", str(repo / ".pipedream"), *map(str, skills(repo))]
    assert cli.main(["pending", *args]) == 0
    out = capsys.readouterr().out
    assert r.pending in out and "Book Globex 12500.00" in out and "would files.write" in out
    assert cli.main(["approve", r.pending, *args]) == 0
    assert ledger(repo) == ["Globex,12500.00,2027-01-10"]


def test_failures_become_runnable_draft_cases(repo, capsys):
    srv = server(repo)
    invoice(repo, "neg.txt", total="-5.00")
    (r,) = srv.tick()
    assert r.violations == ["amount > 0"] and ledger(repo) == []
    drafts = repo / ".claude" / "skills" / "invoice-triage" / "drafts.md"
    (case,) = parse_cases(drafts.read_text())
    assert case.input["attachment"] == "/inbox/neg.txt"
    assert case.files == {"/inbox/neg.txt": "Vendor: Globex\nTotal: -5.00\nDue: 2027-01-10\n"}
    assert case.expect.violations == ["amount > 0"] and case.expect.writes == []

    srv.handle_event("nothing", {})                              # no event triggers: no runs, no drafts
    srv.run(srv.specs["invoice-triage"], case.input | {"received": case.input["received"]}, "retry")
    assert drafts.read_text().count("### ") == 1                 # the same failure is drafted once

    # Moving the draft into cases.md makes it a regular, passing case.
    cases = drafts.parent / "cases.md"
    cases.write_text(cases.read_text() + drafts.read_text().split("\n", 3)[3])
    assert run_cases(Spec.load(drafts.parent), InvoiceLLM()).ok

    assert cli.main(["test", str(drafts.parent)]) == 0
    assert "draft case(s) from production in drafts.md" in capsys.readouterr().out


def test_input_is_checked_against_declared_types(repo):
    srv = server(repo)
    r = srv.run(srv.specs["invoice-triage"], {"attachment": "/inbox/x.txt", "received": "not a date"}, "test")
    assert not r.ok and r.error.startswith("input:")


def test_schedule_trigger(tmp_path):
    d = write_notify_skill(tmp_path / ".claude" / "skills")
    (d / "process.yaml").write_text((d / "process.yaml").read_text().replace(
        "trigger: { event: notify }", 'trigger: { every: 1h, input: { message: "tick {today}" } }'))
    net = FakeTransport()
    srv = Server([d], NotifyLLM(), root=tmp_path, state=tmp_path / ".pipedream",
                 env={"HOOK_TOKEN": "t"}, transport=net)
    t0 = datetime(2026, 12, 24, 9, tzinfo=timezone.utc)
    assert len(srv.tick(t0)) == 1
    assert srv.tick(t0 + timedelta(minutes=30)) == []
    assert len(srv.tick(t0 + timedelta(minutes=61))) == 1
    assert [s["json"] for s in net.sent] == [{"text": "tick 2026-12-24"}] * 2


def test_bad_schedule_fails_fast(tmp_path):
    d = write_notify_skill(tmp_path / ".claude" / "skills")
    (d / "process.yaml").write_text((d / "process.yaml").read_text().replace(
        "trigger: { event: notify }", "trigger: { every: hourly }"))
    with pytest.raises(ValueError, match="every: hourly"):
        Server([d], NotifyLLM(), root=tmp_path, state=tmp_path / ".pipedream")


def test_http_api_requires_the_token(tmp_path):
    d = write_notify_skill(tmp_path / ".claude" / "skills")
    srv = Server([d], NotifyLLM(), root=tmp_path, state=tmp_path / ".pipedream",
                 env={"HOOK_TOKEN": "t"}, transport=FakeTransport())
    with pytest.raises(ValueError, match="PIPEDREAM_TOKEN"):
        srv.http_server("0.0.0.0", 0, token=None)
    httpd = srv.http_server("127.0.0.1", 0, token="s3cret")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(path, body, token=None):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {token}"} if token else {})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())

    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/events/notify", {"message": "hi"})
        assert e.value.code == 401
        (result,) = post("/events/notify", {"message": "hi"}, token="s3cret")
        assert result["ok"] and result["output"] == {"status": "sent"}
        assert json.loads(urllib.request.urlopen(base + "/health", timeout=5).read())["skills"] == ["notify"]
    finally:
        httpd.shutdown()
