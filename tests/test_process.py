import pytest

from fakes import INVOICE
from pipedream.process import Spec, check, check_contracts, contract_names


def load(tmp_path, text, name="p.md"):
    p = tmp_path / name
    p.write_text(text)
    return Spec.load(p)


def test_example_process_parses():
    spec = Spec.load(INVOICE)
    assert [s.judgment for s in spec.steps] == [False, True, False]
    assert spec.tools == ["pdf.read", "sheets.append"] and spec.writes == ["sheets.append"]
    assert "ref" in spec.tool_docs["pdf.read"]
    assert [c.title for c in spec.cases][2] == "Unknown vendor goes to review and writes nothing"
    assert spec.cases[3].expect.violations == ["amount > 0"]
    assert check(spec) == []


def test_cases_and_notes_do_not_change_step_hashes(tmp_path):
    text = INVOICE.read_text()
    base = load(tmp_path, text, "a.md")
    more = load(tmp_path, text + "\n## Notes\n\n- 2026-12-22: evicted step 1\n", "b.md")
    assert [s.hash for s in base.steps] == [s.hash for s in more.steps]


def test_editing_a_step_invalidates_it_and_later_steps(tmp_path):
    text = INVOICE.read_text()
    a = load(tmp_path, text, "a.md")
    b = load(tmp_path, text.replace("treating spelling", "treating case, spelling"), "b.md")
    assert [x.hash == y.hash for x, y in zip(a.steps, b.steps)] == [True, False, False]


def test_contracts():
    env = {"amount": 5, "status": "booked"}
    assert check_contracts(["amount > 0", "status in ['booked', 'review']"], env) == []
    assert check_contracts(["amount > 10"], env) == ["amount > 10"]
    assert contract_names("due >= received and amount > 0") == {"due", "received", "amount"}


@pytest.mark.parametrize("expr", ["__import__('os')", "amount.real > 0", "x[0] > 1", "len(x) > 0"])
def test_contracts_reject_calls_attributes_subscripts(expr):
    with pytest.raises(ValueError):
        check_contracts([expr], {"amount": 1, "x": [1]})
    with pytest.raises(ValueError):
        contract_names(expr)


def test_check_finds_problems(tmp_path):
    spec = load(tmp_path, """---
name: broken
tools: [a.read]
writes: [b.write]
output: { x: int }
ensures: [y > 0, len(x) > 1]
---
1. Use `c.call` to get x.

## Cases

### one
```yaml
tools: { b.write: 1 }
expect: { output: { z: 1 }, writes: [{ d.write: {} }], violations: [nope] }
```
""")
    problems = "\n".join(check(spec))
    for fragment in ["`b.write` is in `writes` but not in `tools`",
                     "step 1 uses `c.call`",
                     "contract `y > 0` uses ['y']",
                     "contract `len(x) > 1`: ",
                     "fixture for `b.write`, which is not a read tool",
                     "expects `z`, which is not an output field",
                     "expects a write to `d.write`",
                     "expects violation `nope`"]:
        assert fragment in problems, fragment


def test_process_without_cases_fails_check(tmp_path):
    spec = load(tmp_path, "---\nname: x\noutput: { y: int }\n---\n1. Set `y` to 1.\n")
    assert any("no cases" in p for p in check(spec))


def test_bad_frontmatter(tmp_path):
    with pytest.raises(ValueError, match="output"):
        load(tmp_path, "---\nname: x\n---\n1. step\n")
    with pytest.raises(ValueError, match="unknown output types"):
        load(tmp_path, "---\nname: x\noutput: { y: money }\n---\n1. step\n")
