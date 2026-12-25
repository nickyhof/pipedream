import shutil

import pytest

from fakes import SKILL
from pipedream.process import Spec, check, check_contracts, contract_names


def copy_skill(tmp_path, edit=None, name="invoice-triage"):
    d = tmp_path / name
    shutil.copytree(SKILL.parent, tmp_path, ignore=shutil.ignore_patterns("recordings"), dirs_exist_ok=True)
    for file, old, new in edit or []:
        p = d / file
        assert old in p.read_text(), (file, old)
        p.write_text(p.read_text().replace(old, new))
    return d


def test_example_skill_loads():
    spec = Spec.load(SKILL)
    assert spec.name == "invoice-triage" and spec.description.startswith("Book an incoming invoice")
    assert spec.tools == ["files.read", "approval.request", "skills.ledger-append"]
    assert [s.judgment for s in spec.steps] == [False, True, False, False]
    assert spec.hosts == [] and spec.secrets == []
    assert spec.files_read == ["/inbox/"] and spec.files_write == []        # it can't write files itself
    assert len(spec.cases) == 5 and spec.cases[3].expect.violations == ["amount > 0"]
    assert spec.cases[4].expect.pending is True
    assert spec.trigger["files"] == "/inbox/*.txt"
    assert check(spec) == []


def test_only_the_steps_section_is_hashed(tmp_path):
    base = Spec.load(copy_skill(tmp_path / "a"))
    more = Spec.load(copy_skill(tmp_path / "b", [
        ("SKILL.md", "# Invoice triage\n", "# Invoice triage\n\nSome new intro prose.\n"),
        ("cases.md", "# Cases", "# Cases\n\nMore notes.")]))
    assert [s.hash for s in base.steps] == [s.hash for s in more.steps]


def test_editing_a_step_invalidates_it_and_later_steps(tmp_path):
    a = Spec.load(copy_skill(tmp_path / "a"))
    b = Spec.load(copy_skill(tmp_path / "b", [("SKILL.md", "treating spelling", "treating case, spelling")]))
    assert [x.hash == y.hash for x, y in zip(a.steps, b.steps)] == [True, False, False, False]


@pytest.mark.parametrize("edit, error", [
    (("SKILL.md", "name: invoice-triage", "name: Invoice_Triage"), "lowercase"),
    (("SKILL.md", "name: invoice-triage", "name: other-name"), "must match the folder"),
    (("SKILL.md", "description: Book", "summary: Book"), "description"),
    (("process.yaml", "output:", "outputs:"), "needs `output`"),
])
def test_skill_rules(tmp_path, edit, error):
    with pytest.raises(ValueError, match=error):
        Spec.load(copy_skill(tmp_path, [edit]))


def test_plain_skill_without_process_yaml_is_not_runnable(tmp_path):
    d = copy_skill(tmp_path)
    (d / "process.yaml").unlink()
    with pytest.raises(ValueError, match="plain skill"):
        Spec.load(d)


def test_contracts():
    env = {"amount": 5, "status": "booked"}
    assert check_contracts(["amount > 0", "status in ['booked', 'review']"], env) == []
    assert check_contracts(["amount > 10"], env) == ["amount > 10"]
    assert contract_names("due >= received and amount > 0") == {"due", "received", "amount"}
    for bad in ["__import__('os')", "amount.real > 0", "x[0] > 1", "len(x) > 0"]:
        with pytest.raises(ValueError):
            contract_names(bad)


def test_check_finds_problems(tmp_path):
    d = copy_skill(tmp_path, [
        ("SKILL.md", "allowed-tools: files.read approval.request skills.ledger-append", "allowed-tools: files.read approval.request"),
        ("SKILL.md", "`references/vendors.md`", "`references/suppliers.md`"),
        ("SKILL.md", "Set `status` to \"booked\".", "Tag it ${OTHER_TOKEN}. Set `status` to \"booked\"."),
        ("process.yaml", "files:\n  read:", "hosts: [example.com]\nfiles:\n  read:"),
        ("process.yaml", "- amount > 0", "- amount > 0\n  - len(amount) > 1"),
        ("cases.md", "/inbox/a.txt: ", "/secrets/a.txt: "),
    ])
    problems = "\n".join(check(Spec.load(d)))
    for fragment in ["step 4 uses `skills.ledger-append`, which is not in `allowed-tools`",
                     "step 2 reads `references/suppliers.md`, which is not in the skill folder",
                     "step 4 uses ${OTHER_TOKEN}, which is not in `secrets`",
                     "`hosts` is set but `http.request` is not in `allowed-tools`",
                     "contract `len(amount) > 1`",
                     "`/secrets/a.txt` is not under `files.read`"]:
        assert fragment in problems, fragment


def test_skill_without_cases_fails_check(tmp_path):
    d = copy_skill(tmp_path)
    (d / "cases.md").unlink()
    assert any("no cases" in p for p in check(Spec.load(d)))
