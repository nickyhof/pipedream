"""The only way a skill touches the world, and the rules around it."""
import json

import pytest

from fakes import LEAKY_NOTIFY_STEP, LEDGER_SKILL, SKILL, FakeTransport, NotifyLLM, write_notify_skill
from pipedream.cases import run_cases
from pipedream.primitives import PolicyError, check_http, check_path, make_primitives, scrub, substitute
from pipedream.process import Spec, check
from pipedream.runtime import Runtime

ENV = {"HOOK_TOKEN": "tok-SECRET", "UNRELATED": "nope"}


@pytest.fixture
def invoice():
    return Spec.load(SKILL)


@pytest.fixture
def ledger():
    return Spec.load(LEDGER_SKILL)


@pytest.fixture
def notify(tmp_path):
    return Spec.load(write_notify_skill(tmp_path / "skills"))


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("Vendor: Globex\nTotal: 480.00\nDue: 2027-01-10\n")
    (tmp_path / "private.txt").write_text("no")
    return tmp_path


def tools(spec, repo, transport=None, env=ENV):
    return {t.name: t for t in make_primitives(spec, repo, env, transport or FakeTransport())}


# ─────────────────────────── files ──────────────────────────────

def test_files_read_skill_folder_and_allowed_repo_paths(invoice, repo):
    t = tools(invoice, repo)["files.read"]
    assert "Acme Corp" in t.fn(path="references/vendors.md")["text"]
    assert "Globex" in t.fn(path="/inbox/a.txt")["text"]


@pytest.mark.parametrize("path, error", [
    ("/private.txt", "not under `files.read`"),
    ("/inbox/../private.txt", "not under `files.read`"),      # resolved, not string-matched
    ("/inbox/../../outside.txt", "escapes the repository"),
    ("../../SKILL.md", "escapes the skill folder"),
])
def test_files_read_policy(invoice, repo, path, error):
    with pytest.raises(PolicyError, match=error):
        check_path(invoice, path, write=False, root=repo)


def test_files_write_policy(ledger, repo):
    assert check_path(ledger, "/ledger/ap.csv", write=True, root=repo) == (repo / "ledger" / "ap.csv").resolve()
    ledger.files_write = ["/ledger/", "/.claude/"]
    with pytest.raises(PolicyError, match="inside .claude"):
        check_path(ledger, "/.claude/skills/x.md", write=True, root=repo)
    with pytest.raises(PolicyError, match="read-only"):
        check_path(ledger, "SKILL.md", write=True, root=repo)
    with pytest.raises(PolicyError, match="not under"):
        check_path(ledger, "/inbox/a.txt", write=True, root=repo)


def test_skill_without_write_permission_cannot_write(invoice, repo):
    with pytest.raises(PolicyError, match="not under `files.write`"):
        check_path(invoice, "/ledger/ap.csv", write=True, root=repo)


def test_files_write_appends_or_replaces(ledger, repo):
    write = tools(ledger, repo)["files.write"]
    write.fn(path="/ledger/ap.csv", text="a\n", append=True)
    write.fn(path="/ledger/ap.csv", text="b\n", append=True)
    assert (repo / "ledger" / "ap.csv").read_text() == "a\nb\n"
    write.fn(path="/ledger/ap.csv", text="c\n")
    assert (repo / "ledger" / "ap.csv").read_text() == "c\n"


# ─────────────────────────── http ───────────────────────────────

@pytest.mark.parametrize("args, error", [
    ({"method": "GET", "url": "https://evil.example.com/x"}, "not in `hosts`"),
    ({"method": "GET", "url": "http://hooks.example.com/x"}, "only https"),
    ({"method": "GET", "url": "https://hooks.example.com/x", "headers": {"A": "${UNRELATED}"}},
     "not in `secrets`"),
])
def test_http_policy(notify, args, error):
    with pytest.raises(PolicyError, match=error):
        check_http(notify, args)


def test_skill_without_hosts_cannot_make_requests(invoice):
    with pytest.raises(PolicyError, match="not in `hosts`"):
        check_http(invoice, {"method": "GET", "url": "https://example.com"})


def test_secrets_are_substituted_only_on_the_wire_and_scrubbed_on_return(notify, repo):
    transport = FakeTransport(echo="your token is tok-SECRET")
    http = tools(notify, repo, transport)["http.request"]
    back = http.fn(method="POST", url="https://hooks.example.com/notify",
                   headers={"Authorization": "Bearer ${HOOK_TOKEN}"}, json={"text": "hi"})
    assert transport.sent[0]["headers"]["Authorization"] == "Bearer tok-SECRET"
    assert back["json"]["echo"] == "your token is ${HOOK_TOKEN}"
    assert substitute("x ${HOOK_TOKEN}", {"HOOK_TOKEN": "v"}) == "x v"
    assert scrub(["tok-SECRET"], ENV) == ["${HOOK_TOKEN}"]


def test_missing_secret_is_caught_at_call_time(notify, repo):
    http = tools(notify, repo, env={})["http.request"]
    with pytest.raises(PolicyError, match="HOOK_TOKEN"):
        http.check({"method": "POST", "url": "https://hooks.example.com/notify",
                    "headers": {"Authorization": "Bearer ${HOOK_TOKEN}"}})


def test_get_is_a_read_and_post_is_a_write(notify, repo):
    http = tools(notify, repo)["http.request"]
    assert not http.is_write({"method": "GET"}) and not http.is_write({"method": "head"})
    assert http.is_write({"method": "POST"}) and http.is_write({"method": "DELETE"})


# ─────────────────────── end to end in the runtime ──────────────

def run(spec, repo, llm=None, transport=None, n=1):
    transport, llm = transport or FakeTransport(), llm or NotifyLLM()
    rt = Runtime(llm, root=repo, env=ENV, transport=transport)
    rt.register(spec)
    return [rt.dispatch("notify", {"message": "hi"})[0] for _ in range(n)], llm, transport, rt


def test_notify_skill_passes_check_and_cases(notify):
    assert check(notify) == []
    assert run_cases(notify, NotifyLLM()).ok


def test_secret_values_never_reach_the_model_or_the_store(notify, repo):
    results, llm, transport, rt = run(notify, repo, n=3)
    assert [r.steps for r in results] == ["I", "I", "C"]
    assert all(r["headers"]["Authorization"] == "Bearer tok-SECRET" for r in transport.sent)
    assert "tok-SECRET" not in "\n".join(llm.prompts)
    store = rt.stores[notify.name]
    dumped = json.dumps([list(r) for t in ("traces", "steps") for r in store.db.execute(f"SELECT * FROM {t}")])
    assert "tok-SECRET" not in dumped and "${HOOK_TOKEN}" in dumped


def test_policy_errors_go_back_to_the_model(notify, repo):
    notify.hosts = ["other.example.com"]
    results, llm, transport, _ = run(notify, repo)
    assert transport.sent == [] and any("not in `hosts`" in p for p in llm.prompts)


def test_compiled_code_with_a_raw_secret_is_never_installed(notify, repo):
    results, *_ = run(notify, repo, llm=NotifyLLM(code=LEAKY_NOTIFY_STEP), n=3)
    assert [r.steps for r in results] == ["I", "I", "I"]       # its write differs from the recorded ones


def test_failed_write_is_reported(notify, repo):
    results, *_ = run(notify, repo, transport=FakeTransport(status=500))
    assert results[0].ok and results[0].write_errors == ["http.request returned HTTP 500"]
