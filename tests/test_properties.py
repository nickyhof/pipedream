"""Properties the design claims, checked over randomized inputs."""
import random

import pytest

from fakes import BAD_RECORD_STEP
from test_runtime import Env

VENDORS = {"Acme Corp": ["Acme Corp", "ACME Inc.", "acme corporation"], "Globex": ["Globex", "GLOBEX LLC"]}


def random_invoice(rng):
    vendor = (rng.choice(["Initech", "Hooli"]) if rng.random() < 0.15
              else rng.choice(VENDORS[rng.choice(list(VENDORS))]))
    total = f"{rng.uniform(1, 5000):.2f}"
    if rng.random() < 0.2:
        total = f"${float(total):,.2f}"
    if rng.random() < 0.1:
        total = f"-{total.lstrip('$')}"
    due = rng.choice(["2027-01-10", "2027-02-01", "2026-12-01"])     # the last violates due >= received
    return vendor, total, due


def test_compiled_runs_match_interpreted_runs(tmp_path):
    rng = random.Random(7)
    jit, ref = Env(tmp_path / "jit", jit_after=2), Env(tmp_path / "ref", jit_after=10**9)
    for _ in range(50):
        inv = random_invoice(rng)
        a, b = jit.fire(*inv), ref.fire(*inv)
        assert (a.output, a.violations) == (b.output, b.violations), (inv, a, b)
    assert jit.compiled(1) and jit.compiled(4) and not ref.compiled(1)
    assert jit.sheet == ref.sheet


@pytest.mark.parametrize("seed", range(4))
def test_every_write_belongs_to_a_committed_booked_run(tmp_path, seed):
    rng = random.Random(seed)
    env, booked = Env(tmp_path), []
    for i in range(60):
        if i > 5 and rng.random() < 0.1:
            env.plant(4, BAD_RECORD_STEP)                                     # sabotage the JIT
        r = env.fire(*random_invoice(rng))
        if r.ok and r.output["status"] == "booked":
            booked.append([r.output["vendor"], str(r.output["amount"]), str(r.output["due"])])
        assert env.sheet == booked, (i, r)
    assert all(row[0] in VENDORS for row in env.sheet)
