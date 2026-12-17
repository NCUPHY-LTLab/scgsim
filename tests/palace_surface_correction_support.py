"""A synthetic Electrostatic result for the Surface-EPR correction tests: surface regions laid out as SGB and the
index map lay them out, and a synthetic Cp for each.

Every Cp here is a made-up matrix in farads, chosen so the values can be worked by hand, and none is Palace output
or says anything about physics.  The factors of ``record`` are synthetic too; no physical F exists in SCGSim yet.
``result`` applies a record through ``apply_surface_correction``, the rule a run is read with.
"""

import math

import numpy as np

from scgsim.palace import (
    CapacitanceMatrix,
    EnergyRegion,
    GroundReference,
    PalaceElectrostaticResult,
    RegionCapacitance,
    SurfaceSelection,
    Terminal,
    TerminalBasis,
)
from scgsim.palace.results.surface_correction import apply_surface_correction
from scgsim.palace.results.surface_correction_records import SurfaceFacts, UnitFacts
from scgsim.semantics import (
    EdgeFactor,
    SectionConductor,
    SectionFilm,
    SurfaceEprCorrection,
)

TERMINALS = TerminalBasis((Terminal(1, "pad", "P"), Terminal(2, "ground", "G")))
MAXWELL_F = ((100e-15, -40e-15), (-40e-15, 120e-15))
# With v = (1, -1), vᵀ P v = 3 and vᵀ C v = 300e-15: a region whose Cp is k × 1e-18 × P has participation k × 1e-5.
SHAPE = np.array([[1.0, -0.5], [-0.5, 1.0]])
DIFFERENTIAL = {"pad": 1.0, "ground": -1.0}
FILM = {"MA": (2e-9, 10.0), "MS": (2e-9, 11.4), "SA": (2e-9, 6.635)}
UNIT = 1e-5


def surface(  # noqa: PLR0913 -- one region record, each field independent
    index,
    name,
    interface_type,
    *,
    kinds,
    entities,
    baseline=None,
    margin=None,
    sidewall_edge=None,
):
    """A surface region as the index map records it: whole when ``margin`` is None."""
    return EnergyRegion(
        kind="surface",
        index=index,
        name=name,
        selection=SurfaceSelection(
            interface_type=interface_type,
            rows=(name,),
            face_kinds=kinds,
            sidewall_edge=sidewall_edge,
            sides=(),
            entities=entities,
            nets=(),
            attributes=(index,),
            baseline_index=index if baseline is None else baseline,
            margin_um=margin,
            margin_index=None if margin is None else (0 if margin == 0.5 else 1),
            bands=() if margin is None else ((1, 2) if margin == 0.5 else (2,)),
        ),
    )


# The pad's MA top is banded and its side wall lies on a gap edge; the ground's MA top has no gap edge, so neither
# it nor its side wall is banded, and SGB did not sort the ground's side walls by edge.  MS under the pad and the SA gap are banded; the SA underside is not.  Each entry: the region and
# its synthetic k, its participation in units of 1e-5 for v = (1, -1).
PAD, GND, SUB = ("chip/PAD",), ("chip/GROUND",), ("D0_SUBSTRATE", "VACUUM_REGION")
REGIONS = (
    (
        surface(
            1,
            "MA::chip/PAD__sidewall",
            "MA",
            kinds=("sidewall",),
            entities=PAD,
            sidewall_edge="gap",
        ),
        3.0,
    ),
    (surface(2, "MA::chip/PAD__top", "MA", kinds=("top",), entities=PAD), 10.0),
    (
        surface(
            3, "MA::chip/GROUND__sidewall", "MA", kinds=("sidewall",), entities=GND
        ),
        1.0,
    ),
    (surface(4, "MA::chip/GROUND__top", "MA", kinds=("top",), entities=GND), 5.0),
    (surface(5, "MS::chip/PAD__bottom", "MS", kinds=("bottom",), entities=PAD), 20.0),
    (surface(6, "SA::gap", "SA", kinds=("interface",), entities=SUB), 30.0),
    (surface(7, "SA::gap__unbanded", "SA", kinds=("interface",), entities=SUB), 2.0),
    (
        surface(
            8,
            "MA::chip/PAD__top__inset_0",
            "MA",
            kinds=("top",),
            entities=PAD,
            baseline=2,
            margin=0.5,
        ),
        6.0,
    ),
    (
        surface(
            9,
            "MA::chip/PAD__top__inset_1",
            "MA",
            kinds=("top",),
            entities=PAD,
            baseline=2,
            margin=1.0,
        ),
        4.0,
    ),
    (
        surface(
            10,
            "MS::chip/PAD__bottom__inset_0",
            "MS",
            kinds=("bottom",),
            entities=PAD,
            baseline=5,
            margin=0.5,
        ),
        14.0,
    ),
    (
        surface(
            11,
            "MS::chip/PAD__bottom__inset_1",
            "MS",
            kinds=("bottom",),
            entities=PAD,
            baseline=5,
            margin=1.0,
        ),
        11.0,
    ),
    (
        surface(
            12,
            "SA::gap__inset_0",
            "SA",
            kinds=("interface",),
            entities=SUB,
            baseline=6,
            margin=0.5,
        ),
        18.0,
    ),
    (
        surface(
            13,
            "SA::gap__inset_1",
            "SA",
            kinds=("interface",),
            entities=SUB,
            baseline=6,
            margin=1.0,
        ),
        12.0,
    ),
)
BANDED = {2, 5, 6}
# Each unit's conductors, as ``unit_conductors`` gives them: those an MA or MS unit lies on, and for the SA gap the
# pad and the ground, whose gap edges its bands are measured from; the unbanded SA underside has none.
CONDUCTORS = {1: PAD, 2: PAD, 3: GND, 4: GND, 5: PAD, 6: (*GND, *PAD), 7: ()}
FACTS = {
    region.index: UnitFacts(
        banded=region.index in BANDED,
        margins_um=(0.5, 1.0),
        film_thickness_m=FILM[region.selection.interface_type][0],
        relative_permittivity=FILM[region.selection.interface_type][1],
        conductors=CONDUCTORS[region.index],
    )
    for region, _ in REGIONS
    if region.selection.margin_um is None
}


def record(factors=None, **changes) -> SurfaceEprCorrection:
    """A synthetic record for the films of ``FILM``: F_MA 2.5, F_MS 2.0, F_SA 3.0 unless ``factors`` say otherwise."""
    factors = factors or {"MA": 2.5, "MS": 2.0, "SA": 3.0}
    values = {
        "factors": tuple(EdgeFactor(t, 0.5, 1.0, f) for t, f in factors.items()),
        "films": {t: SectionFilm(*FILM[t]) for t in factors},
        "conductor": SectionConductor(1e-7),
        "cross_sections": ({"name": "synthetic"},),
        "producer": {"name": "synthetic test"},
        **changes,
    }
    return SurfaceEprCorrection(**values)


def result(
    record=None, matrices=None, regions=REGIONS, facts=FACTS, thicknesses=None
) -> PalaceElectrostaticResult:
    """A result over the synthetic regions, each with its synthetic Cp, with ``record`` applied.

    ``thicknesses`` are the conductors' thicknesses in µm, by Entity, as a run's sidecar gives them; by default
    every conductor has the record's.
    """
    regions_only = tuple(region for region, _ in regions)
    matrices = matrices or {region: k * 1e-18 * SHAPE for region, k in regions}
    applied = None
    if record is not None:
        run_facts = SurfaceFacts(
            units=facts,
            conductors_um=thicknesses or {"chip/PAD": (0.1,), "chip/GROUND": (0.1,)},
        )
        applied = apply_surface_correction(regions_only, run_facts, record)
    return PalaceElectrostaticResult(
        terminals=TERMINALS,
        reference=GroundReference((), (), (), True),
        capacitance=CapacitanceMatrix(TERMINALS, MAXWELL_F),
        regions=regions_only,
        cp_status="available",
        region_capacitances=tuple(
            RegionCapacitance(TERMINALS, tuple(map(tuple, matrices[region])), region)
            for region in regions_only
        ),
        provenance={"handoff_id": "synthetic"},
        surface_correction=applied,
    )


def named(es, name) -> EnergyRegion:
    """The region of result ``es`` named ``name``."""
    return next(region for region in es.regions if region.name == name)


def close(found, expected):
    """``found`` equals ``expected`` to rounding."""
    assert math.isclose(found, expected, rel_tol=1e-12, abs_tol=1e-24), (
        found,
        expected,
    )


def random_matrices(seed: int) -> dict[EnergyRegion, np.ndarray]:
    """Synthetic symmetric positive-definite Cp per region, so different voltages weigh regions differently.

    Margin rows are made a part of their whole surface: each region's Cp is the sum of its own band matrices.
    """
    rng = np.random.default_rng(seed)

    def spd() -> np.ndarray:
        a = rng.normal(size=(2, 2))
        return (a @ a.T + 0.1 * np.eye(2)) * 1e-18

    matrices: dict[EnergyRegion, np.ndarray] = {}
    wholes = [r for r, _ in REGIONS if r.selection.margin_um is None]
    for whole in wholes:
        bands = [spd(), spd(), spd()]
        matrices[whole] = sum(bands)
        for region, _ in REGIONS:
            if (
                region.selection.baseline_index == whole.index
                and region.selection.margin_um is not None
            ):
                matrices[region] = (
                    sum(bands[1:]) if region.selection.margin_um == 0.5 else bands[2]
                )
    return matrices
