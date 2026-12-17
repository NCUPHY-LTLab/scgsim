"""A saved Electrostatic result with a Surface-EPR correction, read back: the units rebuilt, the payload refused
when it disagrees.

The result is the synthetic one of ``palace_surface_correction_support``: every Cp and factor is synthetic.
"""

import json
import re

import pytest
from palace_surface_correction_support import (
    DIFFERENTIAL,
    FACTS,
    UNIT,
    close,
    named,
    record,
    result,
)

from scgsim.palace import (
    PalaceElectrostaticResult,
)


def test_the_result_payload_carries_the_applied_correction():
    """Version 7 holds the record, its hash and origin, the run's facts and the units; it reads back equal; a changed
    record is refused.

    A version 6 payload is refused: its SA bands beside a port, or an element without an inductance, were measured
    from the metal edges alone (#361).  A version 5 payload measured them so beside a junction too (#359).  A
    version 4 payload says neither where its record came from nor each unit's conductors.
    """
    es = result(record())
    payload = json.loads(json.dumps(es.to_payload()))
    assert payload["schema_version"] == "scgsim.palace.electrostatic-result.v7"
    part = payload["surface_correction"]
    assert part["record_sha256"] == record().sha256
    copy = PalaceElectrostaticResult.from_payload(payload)
    assert copy == es
    assert copy.energies(DIFFERENTIAL) == es.energies(DIFFERENTIAL)
    changed = {**part, "record": {**part["record"], "conductor": {"thickness_m": 2e-7}}}
    with pytest.raises(ValueError, match="record_sha256 is not the hash of its record"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": changed}
        )
    unknown = {**part, "units": [{**part["units"][0], "index": 99}]}
    with pytest.raises(ValueError, match="surface Index 99"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": unknown}
        )
    for old in ("v6", "v5", "v4"):
        with pytest.raises(
            ValueError, match="only 'scgsim.palace.electrostatic-result.v7' is read"
        ):
            PalaceElectrostaticResult.from_payload(
                {
                    **payload,
                    "schema_version": f"scgsim.palace.electrostatic-result.{old}",
                }
            )


def _with_unit(payload, name, **changes):
    """``payload`` with the unit whose region is named ``name`` changed by ``changes``."""
    index = next(item["index"] for item in payload["regions"] if item["name"] == name)
    part = payload["surface_correction"]
    units = [
        {**unit, **changes} if unit["index"] == index else unit
        for unit in part["units"]
    ]
    return {**payload, "surface_correction": {**part, "units": units}}


def test_a_payload_whose_unit_factor_is_not_the_records_is_refused():
    """Record F_MA = 2.5 and the MA pad top's unit F = 5: the hash still holds, so the factor is checked itself.

    Taking the unit's 5 would give a corrected value the type row, which reads the record's 2.5, contradicts.
    """
    payload = json.loads(json.dumps(result(record()).to_payload()))
    changed = _with_unit(payload, "MA::chip/PAD__top", factor=5.0)
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: factor found 5\.0, expected 2\.5, the record's MA factor",
    ):
        PalaceElectrostaticResult.from_payload(changed)
    kept = _with_unit(payload, "MA::chip/GROUND__top", factor=2.5)
    with pytest.raises(ValueError, match="a unit kept raw a reason alone"):
        PalaceElectrostaticResult.from_payload(kept)


def test_a_payload_whose_margin_row_is_another_units_is_refused():
    """The MA pad top's inner row (Index 8) swapped for the MS pad bottom's (Index 10): refused, not combined."""
    payload = json.loads(json.dumps(result(record()).to_payload()))
    swapped = _with_unit(payload, "MA::chip/PAD__top", inner_index=10)
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: margin row 'MS::chip/PAD__bottom__inset_0' is not its own row at 0\.5 µm",
    ):
        PalaceElectrostaticResult.from_payload(swapped)
    crossed = _with_unit(payload, "MA::chip/PAD__top", inner_index=9, outer_index=8)
    with pytest.raises(ValueError, match="is not its own row at 0.5 µm"):
        PalaceElectrostaticResult.from_payload(crossed)


def test_a_payload_that_leaves_out_or_repeats_a_unit_is_refused():
    """Codex's case: the MS unit repeated would double MS before and after; a unit left out would drop its share.

    The units are rebuilt from the record and the run's facts, and the written view must be exactly that.
    """
    es = result(record())
    payload = json.loads(json.dumps(es.to_payload()))
    part = payload["surface_correction"]
    ms = next(unit for unit in part["units"] if unit["index"] == 5)
    repeated = {**part, "units": [*part["units"], ms]}
    with pytest.raises(ValueError, match=r"units repeated \['MS::chip/PAD__bottom'\]"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": repeated}
        )
    left_out = {**part, "units": [unit for unit in part["units"] if unit["index"] != 5]}
    with pytest.raises(ValueError, match=r"units left out \['MS::chip/PAD__bottom'\]"):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": left_out}
        )
    # The type totals of the result read back are the true ones.
    copy = PalaceElectrostaticResult.from_payload(payload)
    ms_total = copy.energies(DIFFERENTIAL).surface_correction.by_type["MS"]
    close(ms_total.before, 20 * UNIT)
    close(ms_total.after, 17 * UNIT)


def test_facts_must_name_each_surface_once():
    """A fact left out, repeated or of an unknown surface is refused; so is a conductor without its thickness.

    That holds for a conductor only an SA unit's bands are measured from too: unchecked, it would leave the unit
    corrected whatever its thickness.  Facts in the version 3 form, with the side-wall faces on no gap edge, are
    refused by their keys.
    """
    payload = json.loads(json.dumps(result(record()).to_payload()))
    part = payload["surface_correction"]
    facts = part["facts"]

    def read(**changes):
        changed = {**part, "facts": {**facts, **changes}}
        return PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": changed}
        )

    with pytest.raises(ValueError, match=r"repeated \[5\], missing \[\], unknown \[\]"):
        read(units=[*facts["units"], facts["units"][4]])
    with pytest.raises(ValueError, match=r"repeated \[\], missing \[5\], unknown \[\]"):
        read(units=[item for item in facts["units"] if item["index"] != 5])
    with pytest.raises(ValueError, match=r"missing \[\], unknown \[8\]"):
        read(units=[*facts["units"], {**facts["units"][0], "index": 8}])
    with pytest.raises(
        ValueError,
        match=r"found \['conductors', 'sealed', 'sidewalls', 'units'\], expected \['conductors', 'sealed', 'units'\]",
    ):
        read(sidewalls=[{"index": 1, "non_gap_faces": [], "non_gap_length_um": 0.0}])
    with pytest.raises(ValueError, match=r"missing \['chip/PAD'\]"):
        read(
            conductors=[
                item for item in facts["conductors"] if item["entity"] != "chip/PAD"
            ]
        )
    gap = next(item for item in facts["units"] if item["index"] == 6)
    with pytest.raises(ValueError, match=r"missing \['chip/OTHER'\]"):
        read(
            units=[
                {**gap, "conductors": [*gap["conductors"], "chip/OTHER"]}
                if item is gap
                else item
                for item in facts["units"]
            ]
        )


def test_a_payload_whose_facts_change_the_units_is_refused_unless_its_view_follows():
    """A conductor of another thickness in the facts rebuilds the pad's units raw; the old view no longer matches."""
    payload = json.loads(json.dumps(result(record()).to_payload()))
    part = payload["surface_correction"]
    conductors = [
        {**item, "thickness_um": [0.2]} if item["entity"] == "chip/PAD" else item
        for item in part["facts"]["conductors"]
    ]
    changed = {**part, "facts": {**part["facts"], "conductors": conductors}}
    with pytest.raises(
        ValueError,
        match=r"MA::chip/PAD__top: status found 'corrected', expected 'kept_raw'",
    ):
        PalaceElectrostaticResult.from_payload(
            {**payload, "surface_correction": changed}
        )


@pytest.mark.parametrize("written", [(), ("chip/GROUND",)])
def test_an_ma_unit_whose_facts_misname_its_conductors_is_refused(written):
    """The pad's MA top with no conductor, or the ground, in its facts, and the pad 0.2 µm against a 0.1 µm section.

    The thickness rule reads a unit's conductors, so such facts correct the pad's top, and a view written from them
    agrees.  Reading it back refuses the facts: an MA or MS unit's conductors are those its region lies on.
    """
    misnamed = {**FACTS, 2: FACTS[2]._replace(conductors=written)}
    es = result(
        record(),
        facts=misnamed,
        thicknesses={"chip/PAD": (0.2,), "chip/GROUND": (0.1,)},
    )
    assert (
        es.surface_correction.unit(named(es, "MA::chip/PAD__top")).status == "corrected"
    )
    payload = json.loads(json.dumps(es.to_payload()))
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"MA::chip/PAD__top: conductors found {list(written)}, expected ['chip/PAD']"
        ),
    ):
        PalaceElectrostaticResult.from_payload(payload)
