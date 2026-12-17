"""The Surface-EPR edge correction record: its checks, its JSON payload and the file a producer writes.

The factors here are synthetic numbers chosen for the checks; no physical F exists in SCGSim yet.
"""

from __future__ import annotations

import json
import math

import pytest

from scgsim.semantics import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
    read_surface_epr_correction,
)
from scgsim.semantics.surface_correction import (
    SURFACE_EPR_CORRECTION_SCHEMA,
    WANG_2015_EDGE_FACTOR,
)

_FILMS = {
    "MA": SectionFilm(2e-9, 10.0),
    "MS": SectionFilm(2e-9, 11.4),
    "SA": SectionFilm(2e-9, 6.635),
}


def _record(**changes) -> SurfaceEprCorrection:
    """A record with synthetic factors for the three types."""
    values = {
        "factors": (
            EdgeFactor("SA", 0.5, 1.0, 3.0),
            EdgeFactor("MA", 0.5, 1.0, 2.5),
            EdgeFactor("MS", 0.5, 1.0, 2.0),
        ),
        "films": _FILMS,
        "conductor": SectionConductor(1e-7),
        "cross_sections": (
            {"name": "pad edge", "conductor_width_um": 200.0, "gap_um": 20.0},
        ),
        "producer": {"name": "synthetic test", "version": "0"},
        **changes,
    }
    return SurfaceEprCorrection(**values)


def test_the_payload_is_the_documented_schema_and_reads_back_equal(tmp_path):
    """``to_payload`` is JSON of the schema; a file of it reads back equal, with the same hash."""
    record = _record()
    payload = json.loads(json.dumps(record.to_payload()))
    assert payload["schema_version"] == SURFACE_EPR_CORRECTION_SCHEMA
    assert payload["definition"] == WANG_2015_EDGE_FACTOR
    assert [item["interface_type"] for item in payload["factors"]] == ["MA", "MS", "SA"]
    assert payload["factors"][0] == {
        "interface_type": "MA",
        "inner_margin_um": 0.5,
        "outer_margin_um": 1.0,
        "factor": 2.5,
        "scope": "global",
    }
    assert payload["films"]["MS"] == {
        "thickness_m": 2e-9,
        "relative_permittivity": 11.4,
    }
    assert payload["conductor"] == {"thickness_m": 1e-7}
    path = tmp_path / "f.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    copy = read_surface_epr_correction(path)
    assert copy == record
    assert copy.sha256 == record.sha256
    assert len(record.sha256) == 64
    assert copy.factor("MS") == EdgeFactor("MS", 0.5, 1.0, 2.0)
    assert copy.factor("XX") is None


def test_the_provenance_is_frozen():
    """Cross-sections and producer are kept as read-only JSON values."""
    record = _record()
    with pytest.raises(TypeError):
        record.producer["name"] = "other"  # type: ignore[index]
    with pytest.raises(TypeError):
        record.films["MA"] = _FILMS["MS"]  # type: ignore[index]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("XY", 0.5, 1.0, 2.0), "MA, MS or SA"),
        (("MA", 0.5, 1.5, 2.0), "half of outer_margin_um"),
        (("MA", 0.0, 0.0, 2.0), "positive number"),
        (("MA", 0.5, 1.0, 0.9), "at least 1"),
        (("MA", 0.5, 1.0, math.nan), "finite number"),
        (("MA", 0.5, 1.0, True), "finite number"),
    ],
)
def test_an_edge_factor_outside_the_definition_is_refused(arguments, message):
    """An unknown type, a strip that is not [x₀/2, x₀), F below 1 or not a number."""
    with pytest.raises(ValueError, match=message):
        EdgeFactor(*arguments)


def test_a_scope_other_than_global_is_refused():
    """Version 1 has the global scope only."""
    with pytest.raises(ValueError, match="scope 'per_region' is not supported"):
        EdgeFactor("MA", 0.5, 1.0, 2.0, scope="per_region")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"definition": "other.v1"}, "definition must be"),
        ({"factors": ()}, "at least one EdgeFactor"),
        (
            {
                "factors": (
                    EdgeFactor("MA", 0.5, 1.0, 2.0),
                    EdgeFactor("MA", 0.5, 1.0, 3.0),
                )
            },
            "one per interface type",
        ),
        ({"films": {"MA": _FILMS["MA"]}}, "one SectionFilm for each interface type"),
        ({"cross_sections": ()}, "at least one section"),
        ({"cross_sections": ({"w": math.inf},)}, "finite number"),
        ({"producer": {"version": "1"}}, "naming who computed"),
        ({"conductor": 1e-7}, "a SectionConductor"),
    ],
)
def test_a_record_that_is_not_complete_is_refused(changes, message):
    """A definition it does not know, no or repeated factors, films not one per factor, no provenance."""
    with pytest.raises(ValueError, match=message):
        _record(**changes)


def test_a_film_or_conductor_that_is_not_a_positive_number_is_refused():
    """A film or conductor thickness of 0, or one that is not finite."""
    with pytest.raises(ValueError, match="positive number"):
        SectionFilm(0.0, 10.0)
    with pytest.raises(ValueError, match="finite number"):
        SectionConductor(math.inf)


def test_a_payload_of_another_schema_or_with_other_keys_is_refused(tmp_path):
    """The schema version, the keys of the record and of each part are checked; a file that is not JSON too."""
    payload = _record().to_payload()
    with pytest.raises(ValueError, match="schema_version must be"):
        SurfaceEprCorrection.from_payload({**payload, "schema_version": "v0"})
    with pytest.raises(ValueError, match="found"):
        SurfaceEprCorrection.from_payload({**payload, "spread": 0.1})
    factor = {**payload["factors"][0], "spread": 0.1}
    with pytest.raises(ValueError, match="factor"):
        SurfaceEprCorrection.from_payload(
            {**payload, "factors": [factor, *payload["factors"][1:]]}
        )
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="is not JSON"):
        read_surface_epr_correction(path)
