"""Index map v6 and mesh manifest v2: producer round trip through the readers, and rejection of older schemas.

Everything here is file-only: the sidecars are SGB's, the group dict, manifest, config and index map are the
producers' own, and the readers see them as JSON files.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from palace_sealed_inputs_support import sealed_input_records
from palace_sgb_support import (
    MATERIALS,
    effective_input,
    sidecar_of,
    surface_epr_specs,
)

from scgsim.contracts.palace_convergence import ConvergenceCheck
from scgsim.contracts.palace_run_folder import (
    BUILD_INPUT_SCHEMA,
    HANDOFF_METADATA,
    INDEX_MAP,
    MESH_MANIFEST,
    read_json,
)
from scgsim.geometry.source.surface_epr_specs import normalize_surface_epr_specs
from scgsim.geometry.surface_epr.insets import inset_requests
from scgsim.palace import EigenmodeSim, ElectrostaticSim, resolve_palace_result
from scgsim.palace.config.config import (
    build_eigenmode_config,
    build_electrostatic_config,
)
from scgsim.palace.config.config_records import (
    ConfigInput,
    EigenmodeSettings,
    ElectrostaticSettings,
    TerminalBinding,
)
from scgsim.palace.config.numerical import NumericalControls
from scgsim.palace.mesh.manifest import MANIFEST_SCHEMA_VERSION, build_mesh_manifest
from scgsim.palace.mesh.physical_groups import groups_from_sidecar
from scgsim.palace.reports.reports import inspect_run_trustworthiness
from scgsim.palace.reports.surface_figures import (
    surface_margin_participation_figure,
    surface_ranking_figure,
)
from scgsim.palace.results.convergence import SolverEnd
from scgsim.palace.results.epr import epr_result, reanalyze_epr
from scgsim.palace.results.epr_records import PalaceEprResult
from scgsim.palace.results.index_contract import (
    INDEX_MAP_SCHEMA_VERSION,
    RouteConsistency,
    require_index_map_schema,
    require_manifest_schema,
    validate_config_index_correspondence,
)
from scgsim.palace.results.resolved_records import ParsedTable, ResolvedRunData
from scgsim.palace.results.surface_readers import (
    SurfaceEprReader,
    SurfaceMarginEprReader,
    read_surface_bindings,
    read_surface_margin_bindings,
)
from scgsim.palace.results.tables import count_index_entries
from scgsim.palace.simulation.core import index_map
from scgsim.palace.source.ports import LayoutPortBinding
from scgsim.palace.source.surface_epr import SurfaceEprSpecs

NETS = {"A": ("left", "right"), "B": ("P", "G")}
PORTS = {
    "A": LayoutPortBinding(
        1, "chip/o_junction_lumped", "metal", "port", (1.0, 0.0, 0.0), {"L": 1e-9}
    ),
    "B": LayoutPortBinding(1, "P1", "metal", "9/0", (1.0, 0.0, 0.0), {"L": 1e-9}),
}
THIN_FILM = {
    "schema_version": 1,
    "variant": "substrate_face",
    "display_label": "A_PRIME",
}
MESHING = {"recipe": {"name": "feature", "version": "1"}, "statistics": {}}


class Run:
    """The artifacts of one file-only run: group dict, manifest, config and index map as read from disk."""

    def __init__(self, route: str, problem: str, directory: Path) -> None:
        directory.mkdir(exist_ok=True)
        specs = surface_epr_specs(MA=[0.5, 1.0], MS=[0.5, 1.0], SA=None)
        effective = effective_input(route, directory)
        unbanded = sidecar_of(effective, route, directory)
        self.sidecar = sidecar_of(
            effective, route, directory / "banded", inset_requests(specs, unbanded)
        )
        self.groups = groups_from_sidecar(self.sidecar)
        self.route, self.problem = route, problem
        thin_film = THIN_FILM if route == "A" else None
        self.thin_film = thin_film
        built = (
            self._eigenmode(specs)
            if problem == "Eigenmode"
            else self._electrostatic(specs)
        )
        config, entries, extra = built
        manifest = build_mesh_manifest(
            groups=self.groups,
            sidecar=self.sidecar,
            sidecar_file={"path": "geometry/sidecar.json", "sha256": "0" * 64},
            mesh_name="palace.msh",
            route=route,
            route_a_thin_film=thin_film,
            # Stands for the identity of a build; these readers do not compare it.
            build_input={
                "schema": BUILD_INPUT_SCHEMA,
                "route": route,
                "stack_sha256": "0" * 64,
                "surface_epr_specs_sha256": None,
            },
            meshing=MESHING,
        )
        files = {
            "metadata/mesh_manifest.json": manifest,
            "metadata/palace_index_map.json": index_map(entries, **extra),
            "config.json": config,
        }
        for name, payload in files.items():
            path = directory / "run" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        root = directory / "run"
        self.root = root
        self.manifest = read_json(root / "metadata/mesh_manifest.json")
        self.index = read_json(root / "metadata/palace_index_map.json")
        self.config = read_json(root / "config.json")

    def _electrostatic(self, specs):
        first, second = NETS[self.route]
        result = build_electrostatic_config(
            self._common("Electrostatic", specs, ElectrostaticSim().numerical),
            terminals=[TerminalBinding("t", first)],
            ground_net_ids=[second],
            electrostatic=ElectrostaticSettings(unassigned_conductor_policy="error"),
        )
        return (
            result.config,
            result.index_entries,
            {"ground_boundary": result.ground_boundary_resolution},
        )

    def _eigenmode(self, specs):
        result = build_eigenmode_config(
            self._common(
                "Eigenmode",
                specs,
                NumericalControls(amr_max_passes=0).with_defaults(
                    EigenmodeSim.numerical_defaults
                ),
            ),
            ports=[PORTS[self.route]],
            eigenmode=EigenmodeSettings(num_modes=3),
        )
        return result.config, result.index_entries, {}

    def _common(self, problem, specs, numerical):
        return ConfigInput(
            problem=problem,
            groups=self.groups,
            mesh_path=Path("palace.msh"),
            materials=MATERIALS,
            surface_epr_specs=None
            if specs is None
            else SurfaceEprSpecs.of_normalized(
                normalize_surface_epr_specs(specs, materials=MATERIALS)
            ),
            numerical=numerical,
        )

    def consistency(self, **overrides) -> RouteConsistency:
        """The route consistency check over this run's metadata."""
        metadata = {
            "route": self.route,
            "problem": self.problem,
            "route_a_thin_film": self.thin_film,
        }
        fields = {
            "route": self.route,
            "run_metadata": metadata,
            "handoff_metadata": metadata,
            "mesh_manifest": self.manifest,
            "index_map": self.index,
            "index_counts": count_index_entries(self.index),
            "problem": self.problem,
            "config": self.config,
        }
        return RouteConsistency(**{**fields, **overrides})


@pytest.fixture(
    params=[
        ("A", "Electrostatic"),
        ("B", "Electrostatic"),
        ("A", "Eigenmode"),
        ("B", "Eigenmode"),
    ],
    ids=str,
)
def run(request, tmp_path):
    """A producer-made run of each route and problem, read back from files."""
    route, problem = request.param
    return Run(route, problem, tmp_path)


def _surface_q(run: Run, path: Path, rows: int = 1) -> None:
    """A surface-Q table with one column pair for every Dielectric row, as Palace writes it."""
    count = count_index_entries(run.index)["surface"]
    name = "m" if run.problem == "Eigenmode" else "i"
    header = ",".join(
        [name, *(f"p_surf[{k}],Q_surf[{k}]" for k in range(1, count + 1))]
    )
    cells = ",".join(f"{0.01 * k:g},+inf" for k in range(1, count + 1))
    lines = "".join(f"{row},{cells}\n" for row in range(1, rows + 1))
    path.write_text(f"{header}\n{lines}", encoding="utf-8")


def test_a_producer_made_index_map_round_trips_through_the_readers(run, tmp_path):
    """Index map v6 and manifest v2 as the producers write them pass every reader contract."""
    assert run.index["schema_version"] == INDEX_MAP_SCHEMA_VERSION == 6
    assert run.manifest["schema_version"] == 2
    run.consistency().validate()
    validate_config_index_correspondence(
        run.config, run.index, count_index_entries(run.index), run.problem
    )
    wholes = read_surface_bindings(run.index)
    margins = read_surface_margin_bindings(run.index)
    assert wholes and margins
    assert {b.interface_type for b in wholes} == {"MA", "MS", "SA"}
    assert all(b.baseline_index in {w.index for w in wholes} for b in margins)
    assert {m.margin_um for m in margins} == {0.5, 1.0}
    assert all(m.bands for m in margins)

    table = tmp_path / "surface-Q.csv"
    _surface_q(run, table)
    kwargs = {
        "problem": run.problem,
        "pass_index": 0,
        "source": "final",
        "expected_rows": 1,
        "surface_count": len(wholes) + len(margins),
    }
    (series,) = SurfaceEprReader(
        table, frequencies_ghz=None, bindings=wholes, **kwargs
    ).read()
    (margin_series,) = SurfaceMarginEprReader(table, bindings=margins, **kwargs).read()
    assert [r.index for r in series.records] == [b.index for b in wholes]
    assert [r.index for r in margin_series.records] == [b.index for b in margins]
    assert all(r.entities and r.rows and r.attributes for r in series.records)
    assert all(r.participation == 0.01 * r.index for r in series.records)


def test_surface_readers_keep_the_requested_modes_of_a_longer_table(run, tmp_path):
    """Three rows are read as one series only when the requested mode count says so."""
    wholes = read_surface_bindings(run.index)
    margins = read_surface_margin_bindings(run.index)
    table = tmp_path / "surface-Q.csv"
    _surface_q(run, table, rows=3)
    kwargs = {
        "problem": run.problem,
        "pass_index": 0,
        "source": "final",
        "expected_rows": 1,
        "surface_count": len(wholes) + len(margins),
    }

    def read(mode_count: int | None):
        return (
            SurfaceEprReader(
                table,
                frequencies_ghz=None,
                bindings=wholes,
                mode_count=mode_count,
                **kwargs,
            ).read(),
            SurfaceMarginEprReader(
                table, bindings=margins, mode_count=mode_count, **kwargs
            ).read(),
        )

    assert read(None) == (None, None)
    series, margin_series = read(1)
    if run.problem != "Eigenmode":
        # An excitation table has no extra modes: the count changes nothing.
        assert (series, margin_series) == (None, None)
        return
    assert [item.series_index for item in series] == [1]
    assert [item.series_index for item in margin_series] == [1]
    assert [r.index for r in series[0].records] == [b.index for b in wholes]


def test_the_electrostatic_index_map_keeps_the_ground_evidence(tmp_path):
    """Physical and exterior Ground evidence is part of index map v6, and is checked against the config."""
    run = Run("B", "Electrostatic", tmp_path)
    ground = run.index["ground_boundary"]
    assert ground["physical_net_ids"] == ["G"] and ground["conductor_component_ids"]
    assert (
        ground["union_attributes"] == run.config["Boundaries"]["Ground"]["Attributes"]
    )
    run.config["Boundaries"]["Ground"]["Attributes"] = [999]
    with pytest.raises(ValueError, match="Ground"):
        validate_config_index_correspondence(
            run.config, run.index, count_index_entries(run.index), run.problem
        )


@pytest.mark.parametrize("recorded", [1, 2, 3, 4, 5, None, "6"])
def test_old_index_maps_are_rejected_naming_the_recorded_schema(tmp_path, recorded):
    """Index maps of schema 1 to 5 (and anything else) are not read, and the message says which.

    Schema 5 measured the SA bands beside a port, or an element without an inductance, from the metal edges alone;
    read as 6, its band rows would be taken for bands measured from the port sheet's edges too (#361).
    Schema 4 measured the SA bands beside a junction from the metal edges alone; read as 5, its band rows would be
    taken for bands measured from the junction sheet's edges too (#359).  Schema 3 kept each conductor's metal-air
    side walls in one row; read as 4, that row would be taken for the side walls on a gap edge alone (#336).
    """
    run = Run("B", "Electrostatic", tmp_path)
    old = {**run.index, "schema_version": recorded}
    with pytest.raises(
        ValueError, match=rf"schema_version {recorded!r}: is not readable"
    ):
        require_index_map_schema(old)
    with pytest.raises(ValueError, match=rf"schema_version {recorded!r}"):
        run.consistency(index_map=old).validate()


@pytest.mark.parametrize("recorded", [1, 3, None])
def test_old_manifests_are_rejected_naming_the_recorded_schema(tmp_path, recorded):
    """A mesh manifest of schema 1 (or any other than 2) is not read, and the message says which."""
    run = Run("B", "Eigenmode", tmp_path)
    old = {**run.manifest, "schema_version": recorded}
    with pytest.raises(
        ValueError, match=rf"schema_version {recorded!r}: is not readable"
    ):
        require_manifest_schema(old)
    with pytest.raises(ValueError, match=rf"schema_version {recorded!r}"):
        run.consistency(mesh_manifest=old).validate()


@pytest.mark.parametrize(
    ("path", "record", "version", "message"),
    [
        (INDEX_MAP, "index", 5, "palace index map schema_version 5"),
        (MESH_MANIFEST, "manifest", 1, "mesh manifest schema_version 1"),
    ],
)
def test_a_run_folder_of_older_schemas_is_not_inspected(
    tmp_path, path, record, version, message
):
    """The trust report reads the folder's own files and refuses a manifest or index map of an old schema."""
    run = Run("B", "Eigenmode", tmp_path)
    old = {**getattr(run, record), "schema_version": version}
    (run.root / path).write_text(json.dumps(old))
    handoff = {
        "problem": "Eigenmode",
        "route": "B",
        "profile": "direct-local",
        "hashes": sealed_input_records(run.root),
    }
    (run.root / HANDOFF_METADATA).write_text(json.dumps(handoff))
    with pytest.raises(ValueError, match=message):
        inspect_run_trustworthiness(run.root)


@pytest.mark.parametrize(
    ("file", "old", "message"),
    [
        (
            "metadata/mesh_manifest.json",
            {"schema_version": 1},
            "mesh manifest schema_version 1",
        ),
        (
            "metadata/palace_index_map.json",
            {"schema_version": 5},
            "palace index map schema_version 5",
        ),
    ],
)
def test_resolve_reports_an_old_schema_before_missing_solver_output(
    tmp_path, file, old, message
):
    """A run folder of an older schema that also lacks solver output is rejected for its schema, not a missing file."""
    run = Run("B", "Eigenmode", tmp_path)
    good = {
        "metadata/mesh_manifest.json": run.manifest,
        "metadata/palace_index_map.json": run.index,
    }
    (run.root / "metadata").mkdir(parents=True, exist_ok=True)
    for name, payload in good.items():
        (run.root / name).write_text(json.dumps(payload))
    (run.root / file).write_text(json.dumps(old))
    assert not (run.root / "results/palace/palace.json").exists()
    with pytest.raises(ValueError, match=message):
        resolve_palace_result(run.root, expected_handoff_id="any")


def test_an_old_detached_epr_result_is_rejected_naming_its_schema():
    """The detached EPR record has one schema too."""
    with pytest.raises(ValueError, match=r"epr-result\.v1"):
        PalaceEprResult.from_payload(
            {
                "schema_version": "scgsim.palace.epr-result.v1",
                "rows": [],
                "provenance": {},
            }
        )


def test_index_attributes_must_be_the_manifest_attributes(run):
    """The index entries name attributes and groups that the mesh manifest records for the same mesh."""
    entry = next(e for e in run.index["entries"] if e["section"].endswith("Dielectric"))
    broken = deepcopy(run.index)
    target = next(
        e
        for e in broken["entries"]
        if e["index"] == entry["index"] and e["section"] == entry["section"]
    )
    target["metadata"]["rows"][0]["group"] = "somewhere else"
    target["physical_names"] = sorted(
        {row["group"] for row in target["metadata"]["rows"]}
    )
    with pytest.raises(ValueError, match="manifest"):
        run.consistency(index_map=broken).validate()
    manifest = deepcopy(run.manifest)
    manifest["groups"] = [g for g in manifest["groups"] if g["dimension"] != 3]
    with pytest.raises(ValueError, match="manifest"):
        run.consistency(mesh_manifest=manifest).validate()


def test_a_margin_must_bind_its_whole_surface_and_bands(run):
    """A margin entry that loses its inset, its bands or its place in the margin sequence is rejected."""
    margin_position = next(
        i
        for i, e in enumerate(run.index["entries"])
        if e["section"].endswith("Dielectric") and "inset" in e
    )
    for change, message in (
        (lambda e: e["inset"].__setitem__("bands", [99]), "band rows"),
        (lambda e: e["inset"].__setitem__("margin_um", 9.0), "margin"),
        (lambda e: e.__setitem__("baseline_index", e["index"]), "whole-surface entry"),
    ):
        broken = deepcopy(run.index)
        change(broken["entries"][margin_position])
        with pytest.raises(ValueError, match=message):
            validate_config_index_correspondence(
                run.config, broken, count_index_entries(broken), run.problem
            )


@pytest.mark.parametrize("route", ["A", "B"])
def test_the_cracking_key_of_an_earlier_scgsim_is_read_where_it_wrote_it(
    tmp_path, route
):
    """SCGSim 5 wrote it, as true, with the rows of a Route A sheet, for Palace 0.18.1; now no config has it."""
    run = Run(route, "Electrostatic", tmp_path)
    key = "CrackInternalBoundaryElements"
    assert key not in run.config["Model"]

    def check():
        validate_config_index_correspondence(
            run.config, run.index, count_index_entries(run.index), run.problem
        )

    check()
    for value in (True, False):
        run.config["Model"][key] = value
        if value and route == "A":
            check()
        else:
            with pytest.raises(ValueError, match=key):
                check()


@pytest.fixture(params=["A", "B"])
def eigenmode_run(request, tmp_path):
    """A producer-made Eigenmode run of each route."""
    return Run(request.param, "Eigenmode", tmp_path)


def _resolved_eigenmode(run: Run) -> ResolvedRunData:
    """A resolved Eigenmode run whose native tables carry one mode, with a value for every index entry."""
    sections = {}
    for entry in run.index["entries"]:
        sections.setdefault(entry["section"], []).append(entry["index"])
    surfaces = sections["Boundaries.Postprocessing.Dielectric"]
    domains = sections["Domains.Postprocessing.Energy"]

    def table(name: str, row: dict) -> ParsedTable:
        return ParsedTable(name, Path(f"{name}.csv"), tuple(row), (row,))

    tables = {
        "eig": table("eig", {"m": 1, "Re{f} (GHz)": 5.0, "Q": 1e6}),
        "domain-E": table(
            "domain-E",
            {
                "m": 1,
                "E_elec (J)": 2.0,
                "E_cap (J)": 2.0,
                **{f"p_elec[{k}]": 0.1 * k for k in domains},
            },
        ),
        "port-EPR": table("port-EPR", {"m": 1, "p[1]": -0.5}),
        "surface-Q": table(
            "surface-Q", {"m": 1, **{f"p_surf[{k}]": 0.01 * k for k in surfaces}}
        ),
    }
    receipt = SimpleNamespace(
        handoff_id="h" * 8,
        schema="receipt",
        timestamp_utc="2026-01-01T00:00:00Z",
        solver_identity={},
        output_files=(),
        input_hashes=(),
    )
    provenance = SimpleNamespace(
        index_map=run.index, config=run.config, palace_json={"Problem": {}}
    )
    return ResolvedRunData(
        run_dir=run.root,
        problem="Eigenmode",
        route=run.route,
        has_returned_outputs=True,
        status="completed",
        performance=None,
        cost=None,
        tables=tables,
        returned_receipt=receipt,
        provenance=provenance,
        convergence=ConvergenceCheck.not_declared(),
        solver_end=SolverEnd("solver_ended", None, None),
    )


def test_eigenmode_epr_reads_every_row_of_the_index_map(eigenmode_run):
    """Whole-surface and margin rows come out of the one surface-Q table, bound to rows, Entities and Nets."""
    result = epr_result(_resolved_eigenmode(eigenmode_run))
    (row,) = result.rows
    kinds = [item["evaluation_kind"] for item in row["surface"]]
    assert kinds.count("requested_margin") == len(
        read_surface_margin_bindings(eigenmode_run.index)
    )
    assert kinds.count("unmasked_baseline") == len(
        read_surface_bindings(eigenmode_run.index)
    )
    margin = next(
        i for i in row["surface"] if i["evaluation_kind"] == "requested_margin"
    )
    assert margin["margin_um"] in (0.5, 1.0) and margin["bands"]
    assert margin["group_id"] == f"palace_surface_{margin['baseline_index']}"
    assert all(item["entities"] and item["rows"] for item in row["surface"])
    (port,) = row["junction"]
    assert len(port["host_entity_ids"]) == 2
    again = PalaceEprResult.from_payload(json.loads(json.dumps(result.to_payload())))
    assert again.rows == result.rows
    assert reanalyze_epr(result, surface_defaults={"MA": {"loss_tangent": 0.01}}).rows


@pytest.mark.parametrize(
    ("file", "key", "message"),
    [
        ("metadata/mesh_manifest.json", "manifest", "mesh manifest schema_version 1"),
        (
            "metadata/palace_index_map.json",
            "index",
            "palace index map schema_version 5",
        ),
    ],
)
def test_the_geometry_preview_does_not_read_older_schemas(tmp_path, file, key, message):
    """The semantic preview binds the manifest and index map, so it refuses the old ones too."""
    pytest.importorskip("meshio")
    pytest.importorskip("pyvista")
    from scgsim.visualization.loaders.palace import (  # noqa: PLC0415 -- optional visualization dependency.
        inspect_palace_geometry,
    )

    run = Run("B", "Eigenmode", tmp_path)
    (run.root / "palace.msh").write_text("", encoding="utf-8")
    payload = run.manifest if key == "manifest" else run.index
    old = {**payload, "schema_version": 1 if key == "manifest" else 5}
    (run.root / file).write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        inspect_palace_geometry(run.root)


def test_margin_rows_are_plotted_against_their_whole_surface(eigenmode_run, tmp_path):
    """The margin figure puts each margin row of a whole surface on one line, with the whole surface at zero."""
    pytest.importorskip("plotly")
    run = eigenmode_run
    table = tmp_path / "surface-Q.csv"
    _surface_q(run, table)
    wholes = read_surface_bindings(run.index)
    margins = read_surface_margin_bindings(run.index)
    kwargs = {
        "problem": "Eigenmode",
        "pass_index": 0,
        "source": "final",
        "expected_rows": 1,
        "surface_count": len(wholes) + len(margins),
    }
    (series,) = SurfaceEprReader(
        table, frequencies_ghz=None, bindings=wholes, **kwargs
    ).read()
    (margin_series,) = SurfaceMarginEprReader(table, bindings=margins, **kwargs).read()
    figure = surface_margin_participation_figure(margin_series, series, "MA", "light")
    assert figure is not None
    lines = [t for t in figure.data if t.mode == "lines+markers"]
    assert lines and all(list(t.x) == sorted(t.x) for t in lines)
    assert any(t.mode == "markers" and list(t.x) == [0.0] for t in figure.data)
    assert surface_ranking_figure(series, None, "light") is not None


def test_the_preview_loader_pins_the_same_schema_numbers():
    """The loader cannot import Palace, so it repeats the schema numbers; they must not drift."""
    from scgsim.visualization.loaders import palace as loader  # noqa: PLC0415 -- optional visualization dependency, imported where it is pinned.

    assert loader.MANIFEST_SCHEMA_VERSION == MANIFEST_SCHEMA_VERSION
    assert loader.INDEX_MAP_SCHEMA_VERSION == INDEX_MAP_SCHEMA_VERSION
