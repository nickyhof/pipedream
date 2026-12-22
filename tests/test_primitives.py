"""The only way a skill touches the world, and the rules around it."""
import json
from datetime import date

import pytest

from fakes import AUTH, LEAKY_STEP3, SHEETS_URL, SKILL, FakeTransport, InvoiceLLM
from pipedream.primitives import PolicyError, check_http, check_path, make_primitives, scrub, substitute
from pipedream.process import Spec
from pipedream.runtime import Runtime

ENV = {"SHEETS_TOKEN": "tok-SECRET", "SHEET_ID": "sheet-123", "UNRELATED": "nope"}


@pytest.fixture
def spec():
    return Spec.load(SKILL)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "a.txt").write_text("Vendor: Globex\nTotal: 480.00\nDue: 2027-01-10\n")
    (tmp_path / "private.txt").write_text("no")
    return tmp_path


def tools(spec, repo, transport=None, env=ENV):
    return {t.name: t for t in make_primitives(spec, repo, env, transport or FakeTransport())}


# ─────────────────────────── files ──────────────────────────────

def test_files_read_skill_folder_and_allowed_repo_paths(spec, repo):
    t = tools(spec, repo)["files.read"]
    assert "Acme Corp" in t.fn(path="references/vendors.md")["text"]
    assert "Globex" in t.fn(path="/inbox/a.txt")["text"]


@pytest.mark.parametrize("path, error", [
    ("/private.txt", "not under `files.read`"),
    ("/inbox/../private.txt", "not under `files.read`"),      # resolved, not string-matched
    ("/inbox/../../outside.txt", "escapes the repository"),
    ("../../SKILL.md", "escapes the skill folder"),
])
def test_files_read_policy(spec, repo, path, error):
    with pytest.raises(PolicyError, match=error):
        check_path(spec, path, write=False, root=repo)


def test_files_write_policy(spec, repo):
    spec.files_write = ["/out/", "/.claude/"]
    assert check_path(spec, "/out/x.txt", write=True, root=repo) == (repo / "out" / "x.txt").resolve()
    with pytest.raises(PolicyError, match="inside .claude"):
        check_path(spec, "/.claude/skills/x.md", write=True, root=repo)
    with pytest.raises(PolicyError, match="read-only"):
        check_path(spec, "references/vendors.md", write=True, root=repo)
    with pytest.raises(PolicyError, match="not under"):
        check_path(spec, "/inbox/a.txt", write=True, root=repo)


# ─────────────────────────── http ───────────────────────────────

@pytest.mark.parametrize("args, error", [
    ({"method": "GET", "url": "https://evil.example.com/x"}, "not in `hosts`"),
    ({"method": "GET", "url": "http://sheets.googleapis.com/x"}, "only https"),
    ({"method": "GET", "url": "https://sheets.googleapis.com/x", "headers": {"A": "${UNRELATED}"}},
     "not in `secrets`"),
])
def test_http_policy(spec, args, error):
    with pytest.raises(PolicyError, match=error):
        check_http(spec, args)


def test_secrets_are_substituted_only_on_the_wire_and_scrubbed_on_return(spec, repo):
    transport = FakeTransport()
    http = tools(spec, repo, transport)["http.request"]
    http.fn(method="POST", url=SHEETS_URL, headers=AUTH, json={"values": [["a"]]})
    sent = transport.sent[0]
    assert sent["headers"]["Authorization"] == "Bearer tok-SECRET"
    assert "sheet-123" in sent["url"]
    assert substitute("x ${SHEETS_TOKEN}", {"SHEETS_TOKEN": "v"}) == "x v"
    assert scrub({"echo": "token was tok-SECRET"}, ENV) == {"echo": "token was ${SHEETS_TOKEN}"}


def test_missing_secret_is_caught_at_call_time(spec, repo):
    http = tools(spec, repo, env={"SHEET_ID": "s"})["http.request"]
    with pytest.raises(PolicyError, match="SHEETS_TOKEN"):
        http.check({"method": "POST", "url": SHEETS_URL, "headers": AUTH})


def test_get_is_a_read_and_post_is_a_write(spec, repo):
    http = tools(spec, repo)["http.request"]
    assert not http.is_write({"method": "GET"}) and not http.is_write({"method": "head"})
    assert http.is_write({"method": "POST"}) and http.is_write({"method": "DELETE"})


# ─────────────────────── end to end in the runtime ──────────────

def run(spec, repo, llm=None, transport=None, n=1):
    transport = transport or FakeTransport()
    llm = llm or InvoiceLLM()
    rt = Runtime(llm, root=repo, env=ENV, transport=transport)
    spec.jit_after = 2
    rt.register(spec)
    results = [rt.dispatch("invoice.received", {"attachment": "/inbox/a.txt", "received": date(2026, 12, 19)})[0]
               for _ in range(n)]
    return results, llm, transport, rt


def test_secret_values_never_reach_the_model_or_the_store(spec, repo):
    results, llm, transport, rt = run(spec, repo, n=3)
    assert [r.steps for r in results] == ["I J I", "I J I", "C J C"]
    assert transport.rows == [["Globex", "480.00", "2027-01-10"]] * 3
    seen = "\n".join(llm.prompts)
    assert "tok-SECRET" not in seen and "sheet-123" not in seen
    store = rt.stores[spec.name]
    dumped = json.dumps([list(r) for r in store.db.execute("SELECT * FROM traces")] +
                        [list(r) for r in store.db.execute("SELECT * FROM steps")])
    assert "tok-SECRET" not in dumped and "${SHEETS_TOKEN}" in dumped


def test_policy_errors_go_back_to_the_model(spec, repo):
    spec.hosts = ["other.example.com"]                     # sheets host no longer allowed
    results, llm, transport, _ = run(spec, repo)
    assert transport.sent == []                            # nothing left the building
    assert any("not in `hosts`" in p for p in llm.prompts)


def test_compiled_code_using_a_raw_secret_cannot_send_it(spec, repo):
    results, llm, transport, rt = run(spec, repo, llm=InvoiceLLM(step3_code=LEAKY_STEP3), n=3)
    # the leaky compile reproduces no recorded run (its write differs), so it is never installed
    assert results[-1].steps == "C J I"
    assert all(r["headers"]["Authorization"] == "Bearer tok-SECRET" for r in transport.sent)


def test_failed_write_is_reported(spec, repo):
    results, *_ = run(spec, repo, transport=FakeTransport(status=500))
    assert results[0].ok and results[0].write_errors == ["http.request returned HTTP 500"]
