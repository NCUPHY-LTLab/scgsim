"""An Eigenmode run's values by mode, through ``epr_result()``: frequency, Q and participations (Issue #329).

The run is a declared-free six-pass Eigenmode run of the stand-in Palace (``palace_stop_support``): one mode,
5.0 GHz at pass 1 and 5.2001 GHz from pass 3 on, Q 5e5 at every pass.  It is returned by the real run
script and read through ``resolve_palace_result``, as a person reads a run.
"""

from __future__ import annotations

import json
import math

import pytest
from palace_stop_support import prepared_run, run_script

from scgsim.palace import PalaceEprResult, resolve_palace_result

FINAL_GHZ = 5.2001
FIRST_GHZ = 5.0
STAND_IN_Q = 5e5


@pytest.fixture(scope="module")
def returned(tmp_path_factory):
    """The returned six-pass run: passes 1 to 5 in ``iteration<N>``, pass 6 the final result."""
    root = tmp_path_factory.mktemp("eigenmode")
    run = prepared_run(root, problem="Eigenmode", declare=False)
    assert run_script(run) == 0
    return resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)


def test_each_mode_carries_its_frequency_and_q(returned):
    """Row 1 is mode 1: Re f in hertz and Palace's Q, from the final pass."""
    (row,) = returned.epr_result().rows

    assert row["mode"] == 1
    assert row["frequency_hz"] == pytest.approx(FINAL_GHZ * 1e9, rel=1e-12)
    assert row["q"] == pytest.approx(STAND_IN_Q, rel=1e-12)


def test_a_chosen_pass_reads_that_pass_and_says_so(returned):
    """``palace_iteration=1`` reads the sealed ``iteration1`` folder and records it."""
    epr = returned.epr_result(palace_iteration=1)
    (row,) = epr.rows

    assert row["frequency_hz"] == pytest.approx(FIRST_GHZ * 1e9, rel=1e-12)
    assert epr.provenance["source"] == "verified_iteration_palace_tables"
    assert epr.provenance["palace_native_iteration"] == 1
    assert returned.epr_result().provenance["source"] == "verified_final_palace_tables"


def test_a_pass_the_receipt_does_not_seal_is_refused(returned):
    """Pass 9 is not among the passes the receipt seals."""
    with pytest.raises(ValueError, match="requested native iteration 9 lacks"):
        returned.epr_result(palace_iteration=9)


def test_a_mode_that_loses_nothing_keeps_an_infinite_q(tmp_path):
    """A lossless mode's Q is +inf in Palace's table; it is kept, and saved and read back as +inf."""
    run = prepared_run(tmp_path, problem="Eigenmode", declare=False)
    final = tmp_path / "solve" / "pass6" / "eig.csv"
    header, values = final.read_text(encoding="utf-8").splitlines()
    cells = values.split(",")
    cells[3] = "+inf"
    final.write_text(f"{header}\n{','.join(cells)}\n", encoding="utf-8")
    assert run_script(run) == 0
    epr = resolve_palace_result(
        run.root, expected_handoff_id=run.handoff_id
    ).epr_result()

    again = PalaceEprResult.from_payload(json.loads(json.dumps(epr.to_payload())))

    assert math.isinf(epr.rows[0]["q"])
    assert again.rows == epr.rows


@pytest.mark.parametrize("q", [0.0, -1.0, math.nan, None, True])
def test_a_q_that_is_not_positive_is_refused(returned, q):
    """A saved row whose Q is zero, negative, NaN, missing or not a number is refused, not read."""
    payload = returned.epr_result().to_payload()
    payload["rows"][0]["q"] = q

    with pytest.raises(ValueError, match="mode q: must be positive, or \\+inf"):
        PalaceEprResult.from_payload(payload)


def test_a_saved_result_of_the_old_band_rule_is_refused(returned):
    """A v5 result measured the SA bands beside a port from the metal edges alone (#361), a v4 result those beside a
    junction too (#359): each is refused."""
    for old in ("v5", "v4"):
        payload = {
            **returned.epr_result().to_payload(),
            "schema_version": f"scgsim.palace.epr-result.{old}",
        }

        with pytest.raises(
            ValueError,
            match=f"epr-result.{old}.*only 'scgsim.palace.epr-result.v6' is read",
        ):
            PalaceEprResult.from_payload(payload)


def test_a_saved_result_without_q_is_refused(returned):
    """A v3 result has no Q per mode, so it is refused and saved again from its run."""
    payload = {
        **returned.epr_result().to_payload(),
        "schema_version": "scgsim.palace.epr-result.v3",
    }

    with pytest.raises(ValueError, match="epr-result.v3"):
        PalaceEprResult.from_payload(payload)


def test_an_eig_table_without_q_is_refused(tmp_path):
    """A returned ``eig.csv`` without its Q column is refused when the run is read, never read as lossless."""
    run = prepared_run(tmp_path, problem="Eigenmode", declare=False)
    final = tmp_path / "solve" / "pass6" / "eig.csv"
    rows = [line.split(",") for line in final.read_text(encoding="utf-8").splitlines()]
    final.write_text(
        "".join(",".join(cells[:3] + cells[4:]) + "\n" for cells in rows),
        encoding="utf-8",
    )
    assert run_script(run) == 0

    with pytest.raises(ValueError, match="eig header: does not match"):
        resolve_palace_result(run.root, expected_handoff_id=run.handoff_id)
