"""Compose components into a detached source: place each occurrence with its transform and take the Net membership the caller sets last.

A component's local facts stay as the component declares them.  The plan also holds the facts of the model that
do not depend on the solver: its vacuum region, its flux-trap holes, its Surface-EPR specs, its Surface-EPR correction
record and its lumped elements, which every backend reads from the snapshot ``prepare()`` returns (``plan_snapshot``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any, cast

from scgsim.diagnostics import diagnostic_stage, progress
from scgsim.geometry.grid.grid_cache import with_grid_work_cache
from scgsim.geometry.grid.scope import GridScope
from scgsim.geometry.models.grid import GeometryGridContext
from scgsim.geometry.models.input import (
    GeometryBuildInput,
    SemanticEntitySpec,
    VacuumRegionSpec,
)
from scgsim.geometry.source.adapter import (
    LayoutOrigin,
    layout_grid,
    lower_layout,
    stack_records,
)
from scgsim.geometry.source.adapter_records import LoadedLibrary
from scgsim.geometry.source.curves import (
    boundary_binding,
    occurrence_drawn_walks,
    placed_boundary_curves,
    refuse_reconstructions_without_circle,
    transform_boundary,
    with_drawn_rings,
)
from scgsim.geometry.source.ground import FLUX_TRAP_HOLES, cuts_flux_trap_holes
from scgsim.geometry.source.lumped_elements import (
    Declaration,
    checked_lumped_elements,
    resolved_lumped_elements,
)
from scgsim.geometry.source.normalization import (
    finite_number,
    normalize_material_records,
)
from scgsim.geometry.source.occurrence import (
    occurrence_ground_polygons_for_entity,
    occurrence_include_polygon,
    occurrence_polygons_for_entity,
    occurrence_port_polygon,
    read_polygons_by_layer,
    with_occurrence_extraction_cache,
)
from scgsim.geometry.source.occurrence_validation import (
    validate_ground_contribution_ownership,
)
from scgsim.geometry.source.plan_assembly import (
    GeometryPlanStackAssembler,
    component_semantics,
    composed_transform,
    occurrence_transform,
    polygons_with_owners,
    source_path,
    transform_source_point,
)
from scgsim.geometry.source.plan_bindings import (
    authored_surface_epr_specs,
    check_bindings_still_hold,
    checked_surface_epr_specs,
    plan_call,
    validated_nets,
    validated_priorities,
)
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.geometry.source.recipes import (
    SourceGridAudit,
    failed_source_recipe,
    merged_audits,
    run_source_recipe,
    source_recipe_job,
    source_recipe_map,
)
from scgsim.geometry.source.stack_layers import entity_from_layer_record
from scgsim.geometry.source.surface_correction_seal import sealed_surface_correction
from scgsim.geometry.source.vacuum import apply_vacuum_region_to_stack
from scgsim.refusal import Declared, internal
from scgsim.semantics.surface_correction import SurfaceEprCorrection

_HOLES_ON = plan_call("set_flux_trap_holes", "set_flux_trap_holes(True)")


@dataclass(frozen=True)
class _WrittenLayout:
    """The GDS prepare() wrote once, read once, and every phase after it works from."""

    gds_bytes: bytes
    gds_sha256: str
    library: LoadedLibrary
    grid: GeometryGridContext
    source_cells: Mapping[str, Any]
    child_reference_indexes: Mapping[str, tuple[int, ...]]

    def occurrence_polygons(self, cell: Any, path: str) -> Mapping[Any, Any]:
        """The polygons an occurrence draws itself, by layer: its cell without its registered children."""
        return read_polygons_by_layer(
            self.source_cells[cell.name],
            excluded_reference_indexes=self.child_reference_indexes[path],
        )


class GeometryPlan:
    """Bind named source occurrences and final Nets before backend preparation."""

    # Immutable defaults, so a plan assembled without ``__init__`` (tests build them that way) has no priorities,
    # no flux-trap holes cut, no Surface EPR, no correction record and no lumped elements.
    _entity_priorities: Mapping[str, int] = MappingProxyType({})
    _flux_trap_holes: bool = False
    _surface_epr_specs: Mapping[str, Mapping[str, Any]] | None = None
    _surface_epr_correction: SurfaceEprCorrection | None = None
    _lumped_elements: tuple[Declaration, ...] = ()

    def __init__(  # noqa: PLR0913 - each argument is a public setting of the plan
        self,
        component: Any,
        *,
        root_id: str,
        layer_stack: Any,
        material_records: Mapping[str, Mapping[str, Any]],
        coupon_padding_um: float,
    ) -> None:
        if not callable(getattr(component, "write_gds", None)):
            raise TypeError(
                plan_call("__init__", "GeometryPlan").expected(
                    "component", "an assembled GDSFactory Component", component
                )
            )
        self.root_id = source_path(root_id, plan_call("__init__", "root_id"), "root_id")
        if "/" in self.root_id:
            raise ValueError(
                plan_call("__init__", "GeometryPlan").expected(
                    "root_id", "one path segment", self.root_id
                )
            )
        component_semantics(component, self.root_id)
        self._component = component
        self._layer_stack = layer_stack
        self._material_records = material_records
        self._coupon_padding_um = finite_number(
            coupon_padding_um,
            plan_call("__init__", "coupon_padding_um"),
            "coupon_padding_um",
        )
        if self._coupon_padding_um < 0:
            raise ValueError(
                plan_call("__init__", "GeometryPlan").expected(
                    "coupon_padding_um", "nonnegative", self._coupon_padding_um
                )
            )
        self._instances: dict[str, tuple[Any, Any, tuple[float, ...]]] = {
            self.root_id: (component, None, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        }
        self._nets: dict[str, tuple[str, ...]] = {}
        self._entity_priorities = MappingProxyType({})
        self._vacuum_region: VacuumRegionSpec | None = None
        self._flux_trap_holes = False
        self._surface_epr_specs = None
        self._surface_epr_correction = None
        self._boundary_curves = ()
        self._boundary_reconstruction = ()
        self._lumped_elements = ()

    def set_lumped_elements(self, elements: Sequence[Declaration]) -> None:
        """Declare the device's lumped elements for the next snapshot, replacing the earlier list; ``()`` clears it.

        Each entry is a ``LumpedElement`` (R, L, C in parallel) or a ``LumpedPort`` (an excitation port) on the
        authored port sheet it names; every simulation reads them from the snapshot and realizes what it can.
        ``prepare()`` resolves each on the layout and numbers the ports first, in the order given
        (``scgsim.geometry.source.lumped_elements``).  A refused call leaves the earlier list.

        Raises:
            TypeError: ``elements`` is not a sequence of ``LumpedElement`` and ``LumpedPort``.
            ValueError: two entries name one sheet.
        """
        self._lumped_elements = checked_lumped_elements(elements)

    def set_boundary_curves(self, boundaries) -> None:
        """Bind explicitly authored curves in assembled source coordinates."""
        prepared = tuple(boundary_binding(value) for value in boundaries)
        self._boundary_curves = prepared

    def set_boundary_reconstruction(self, boundaries) -> None:
        """Select GDS boundary reconstruction explicitly; omitted inputs stay polygonal."""
        prepared = tuple(
            boundary_binding(value, reconstruction=True) for value in boundaries
        )
        self._boundary_reconstruction = prepared

    def set_vacuum_region(
        self, padding: float | Sequence[float] | Mapping[str, Any] = 0.0
    ) -> None:
        """Set one explicit six-face outer envelope for the next snapshot."""
        prepared = VacuumRegionSpec.from_padding(padding)
        self._vacuum_region = prepared

    def set_flux_trap_holes(self, enabled: bool) -> None:
        """Cut the Grounds' flux-trap holes in the next snapshot (``True``), or keep them metal (``False``, the default).

        A die-face Ground whose PDK level names a ``flux_trap_hole_layer`` loses the polygons on that layer with its
        mask; off, it is the Ground without them.  The snapshot's stack records the value as ``flux_trap_holes``, and
        ``prepare()`` refuses the holes on when no Ground names a hole layer.

        Raises:
            TypeError: ``enabled`` is not ``True`` or ``False``.
        """
        if not isinstance(enabled, bool):
            raise TypeError(
                plan_call("set_flux_trap_holes", "enabled").expected(
                    "enabled", "True or False", enabled
                )
            )
        self._flux_trap_holes = enabled

    def set_surface_epr(self, specs: Mapping[str, Mapping[str, Any]] | None) -> None:
        """Request Surface EPR with ``specs`` by interface type for the next snapshot, or turn it off with ``None``.

        Surface EPR is part of the geometry: Palace ``EigenmodeSim`` and ``ElectrostaticSim`` and AEDT
        ``EigenmodeSim`` cut the inset margins of the specs into their model as bands and read each spec's
        film; HFSS Driven Terminal and Q3D do not read them.  Without a call, the snapshot carries none.

        Each spec (``"MA"`` metal-air, ``"MS"`` metal-substrate, ``"SA"`` substrate-air) gives its film (one
        of ``thickness`` or ``film_thickness_m``, one of ``permittivity`` or a dielectric ``material_id`` of
        the plan's materials, an optional ``loss_tangent``) and may carry ``inset_margins_um``, ``face_kinds``
        and ``inset_margins_by_entity_um``, as the Palace Eigenmode contract lists them.  The specs are
        checked here against the plan's material records and again by ``prepare()``; a refused call leaves
        the earlier specs.

        Raises:
            TypeError: ``specs`` or a spec is not a mapping, or a field has the wrong type.
            ValueError: ``specs`` is an empty mapping, names an interface type other than ``MA``, ``MS``
                and ``SA``, or a spec is invalid (margins not strictly increasing positive reals included).
        """
        if specs is not None:
            specs = authored_surface_epr_specs(
                specs, normalize_material_records(self._material_records)
            )
        self._surface_epr_specs = specs

    def set_surface_epr_correction(self, record: SurfaceEprCorrection | None) -> None:
        """Seal a Surface-EPR edge correction record with the next snapshot, or remove it with ``None``.

        The record (``scgsim.semantics.SurfaceEprCorrection``, as ``read_surface_epr_correction`` reads it) is a
        fact of the model, like its Surface-EPR specs.  ``prepare()`` seals it with each conductor's narrowest width
        and gap and the junctions on it; a Palace ``ElectrostaticSim`` checks it against the run's films and
        margins and writes it into its run folder, and ``electrostatic_result()`` of that run applies it.
        Without a call, the snapshot carries none.

        Raises:
            TypeError: ``record`` is neither a ``SurfaceEprCorrection`` nor None.
        """
        if record is not None and not isinstance(record, SurfaceEprCorrection):
            raise TypeError(
                plan_call("set_surface_epr_correction", "record").expected(
                    "record", "a SurfaceEprCorrection or None", record
                )
            )
        self._surface_epr_correction = record

    def register_instance(self, path: str, reference: Any) -> None:
        """Register one authored child occurrence and its composed transform."""
        path = source_path(path, plan_call("register_instance", "path"), "path")
        parent_path, _, _ = path.rpartition("/")
        if (
            not parent_path
            or parent_path not in self._instances
            or path in self._instances
        ):
            raise ValueError(
                plan_call("register_instance", f"instance path {path!r}").refusal(
                    "it needs a registered parent and must be unique"
                )
            )
        parent_component, _, parent_transform = self._instances[parent_path]
        if getattr(reference, "parent_cell", None) != parent_component:
            raise ValueError(
                plan_call("register_instance", f"reference for {path!r}").refusal(
                    "reference is not an occurrence in its declared parent"
                )
            )
        matches = [
            item
            for item in parent_component.insts
            if item.instance == reference.instance
        ]
        if len(matches) != 1:
            raise ValueError(
                plan_call("register_instance", f"reference for {path!r}").refusal(
                    "reference must resolve to exactly one parent occurrence"
                )
            )
        if any(
            other_parent == parent_path
            and other_ref is not None
            and other_ref.instance == reference.instance
            for key, (_, other_ref, _) in self._instances.items()
            if (other_parent := key.rpartition("/")[0])
        ):
            raise ValueError(
                plan_call("register_instance", f"reference for {path!r}").refusal(
                    "the same source occurrence is already registered"
                )
            )
        child = reference.cell
        component_semantics(child, path)
        transform = composed_transform(
            parent_transform, occurrence_transform(reference)
        )
        self._instances[path] = (child, reference, transform)

    @property
    def entities(self) -> tuple[SemanticEntitySpec, ...]:
        """Return current source Entities with their final Net ownership."""
        stack = self._stack()
        return tuple(
            entity_from_layer_record(record, materials=stack["materials"])
            for record in stack["layers"]
        )

    def set_nets(self, nets: Mapping[str, Sequence[str]]) -> None:
        """Replace final Net membership after validating all Entity references."""
        if not isinstance(nets, Mapping):
            raise TypeError(
                plan_call("set_nets", "GeometryPlan.set_nets").expected(
                    "nets", "a mapping of final Net IDs to qualified Entity IDs", nets
                )
            )
        self._nets = validated_nets(
            nets, {entity.semantic_id for entity in self.entities}
        )

    def set_entity_priorities(self, priorities: Mapping[str, int]) -> None:
        """Replace the assembly-level overlap priority of Entities after validating every reference.

        Where two Entities of one Net overlap, the one with the **higher** priority owns the
        overlap region (equal or missing priorities make the overlap an error that names both
        Entities).  This is the third source of priority, for overlaps between *occurrences*
        (for example two components placed over each other); the other two are the layer stack's
        ``mesh_order`` between layers (there a lower ``mesh_order`` wins, the gdsfactory
        convention) and the component annotation ``priority`` within one component and layer.
        A priority given here overrides what the source declared and is carried into the
        snapshot Entities' ``priority``.  The mapping is replaced as a whole and unchanged
        when any entry is invalid.
        """
        if not isinstance(priorities, Mapping):
            raise TypeError(
                plan_call(
                    "set_entity_priorities", "GeometryPlan.set_entity_priorities"
                ).expected(
                    "priorities",
                    "a mapping of qualified Entity IDs to integers",
                    priorities,
                )
            )
        self._entity_priorities = MappingProxyType(
            validated_priorities(
                priorities, {entity.semantic_id for entity in self.entities}
            )
        )

    def _validate_registered_sources(self) -> None:
        """Reject authored descendants that would disappear during GDS flattening."""

        for path, (cell, reference, transform) in self._instances.items():
            if reference is None:
                continue
            parent_path = path.rpartition("/")[0]
            parent, _, parent_transform = self._instances[parent_path]
            if (
                reference.parent_cell != parent
                or reference.cell != cell
                or sum(item.instance == reference.instance for item in parent.insts)
                != 1
                or composed_transform(parent_transform, occurrence_transform(reference))
                != transform
            ):
                raise ValueError(
                    Declared(
                        f"registered occurrence {path!r}",
                        "the component, or register the occurrence again with GeometryPlan.register_instance",
                    ).refusal("it changed before prepare")
                )

        def visit(cell: Any, path: str) -> None:
            registered = (
                (reference.instance, child_path)
                for child_path, (_, reference, _) in self._instances.items()
                if reference is not None and child_path.rpartition("/")[0] == path
            )
            expected = tuple(registered)
            for reference in cell.insts:
                child = reference.cell
                child_path = next(
                    (
                        name
                        for instance, name in expected
                        if instance == reference.instance
                    ),
                    None,
                )
                if child_path is None and "component_semantics" in child.info:
                    raise ValueError(
                        Declared(
                            f"authored source occurrence {child.name!r} in {path!r}",
                            "the plan: register it with GeometryPlan.register_instance",
                        ).refusal("it is not registered")
                    )
                visit(child, child_path or f"{path}/<unregistered>")

        visit(self._component, self.root_id)

    def _stack(self) -> dict[str, Any]:
        stack = GeometryPlanStackAssembler(
            component=self._component,
            root_id=self.root_id,
            instances=self._instances,
            nets=self._nets,
            layer_stack=self._layer_stack,
            material_records=self._material_records,
            coupon_padding_um=self._coupon_padding_um,
        ).assemble()
        for record in stack["layers"]:
            if record["semantic_id"] in self._entity_priorities:
                record["priority"] = self._entity_priorities[record["semantic_id"]]
        stack["metadata"][FLUX_TRAP_HOLES] = self._flux_trap_holes
        return stack

    @with_grid_work_cache
    @diagnostic_stage("geometry.plan.prepare")
    @with_occurrence_extraction_cache
    def prepare(self) -> GeometryPlanSnapshot:
        """Prepare a detached source snapshot in its required phase order."""
        self._validate_registered_sources()
        stack = self._validated_stack()
        surface_epr_specs = (
            None
            if self._surface_epr_specs is None
            else checked_surface_epr_specs(self._surface_epr_specs, stack["materials"])
        )
        occurrences = self._occurrence_records()
        source = self._write_layout(stack, occurrences)
        scope = GridScope(source.grid)
        with diagnostic_stage("geometry.source.extract_occurrences"):
            occurrence_audits = self._extract_occurrence_polygons(scope, stack, source)
        with diagnostic_stage("geometry.source.extract_includes"):
            include_audits = self._extract_source_includes(scope, stack, source)
        with diagnostic_stage("geometry.source.extract_ports"):
            port_audits = self._extract_source_ports(scope, stack, source)
        validate_ground_contribution_ownership(scope, stack["layers"])
        build_input = self._lower_stack(
            stack,
            source,
            merged_audits(occurrence_audits, include_audits, port_audits),
        )
        return self._assemble_snapshot(
            build_input, stack, source, occurrences, surface_epr_specs
        )

    def _validated_stack(self) -> dict[str, Any]:
        stack = self._stack()
        check_bindings_still_hold(
            self._nets,
            self._entity_priorities,
            {record["semantic_id"] for record in stack["layers"]},
        )
        cuts_flux_trap_holes(stack["metadata"], stack["layers"], _HOLES_ON)
        if self._vacuum_region is not None:
            stack = dict(apply_vacuum_region_to_stack(stack, self._vacuum_region))
        return stack

    def _occurrence_records(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(
            {
                "path": path,
                "parent_path": path.rpartition("/")[0] or None,
                "cell_name": cell.name,
                "transform": list(transform),
                "reference_index": (
                    None
                    if reference is None
                    else next(
                        index
                        for index, item in enumerate(
                            self._instances[path.rpartition("/")[0]][0].insts
                        )
                        if item.instance == reference.instance
                    )
                ),
            }
            for path, (cell, reference, transform) in sorted(self._instances.items())
        )

    def _write_layout(
        self,
        stack: dict[str, Any],
        occurrences: tuple[Mapping[str, Any], ...],
    ) -> _WrittenLayout:
        import gdstk  # noqa: PLC0415 - GDS parsing is needed only during preparation

        with TemporaryDirectory(prefix="scgsim-geometry-plan-") as temporary:
            gds_file = Path(temporary) / "source.gds"
            with diagnostic_stage("geometry.source.write_gds"):
                self._component.write_gds(gds_file)
            gds_bytes = gds_file.read_bytes()
            with diagnostic_stage("geometry.source.read_gds"):
                # read_gds parses Cell objects only; no RawCell is inserted here.
                library = cast("LoadedLibrary", gdstk.read_gds(str(gds_file)))
        gds_sha256 = hashlib.sha256(gds_bytes).hexdigest()
        stack["metadata"]["gds_sha256"] = gds_sha256
        stack["metadata"]["source_occurrences"] = occurrences
        source_cells = {cell.name: cell for cell in library.cells}
        child_reference_indexes = {
            path: tuple(
                row["reference_index"]
                for row in occurrences
                if row["parent_path"] == path
            )
            for path in self._instances
        }
        return _WrittenLayout(
            gds_bytes,
            gds_sha256,
            library,
            layout_grid(library),
            source_cells,
            child_reference_indexes,
        )

    def _extract_occurrence_polygons(
        self, scope: GridScope, stack: dict[str, Any], source: _WrittenLayout
    ) -> tuple[SourceGridAudit, ...]:
        occurrence_targets: list[dict[str, Any]] = []
        cut_holes = cuts_flux_trap_holes(stack["metadata"], stack["layers"], _HOLES_ON)

        def occurrence_jobs():
            for diagnostic_index, record in enumerate(stack["layers"]):
                progress(diagnostic_index, len(stack["layers"]))
                try:
                    geometry_source = record["geometry"].get(
                        "geometry_source", "gds_polygon"
                    )
                    path = record["metadata"]["source_occurrence_path"]
                    local_ground = (
                        geometry_source == "die_face_minus_ground_mask"
                        and path != self.root_id
                    )
                    if geometry_source != "gds_polygon" and not local_ground:
                        continue
                    cell, _, transform = self._instances[path]
                    if cell.name not in source.source_cells:
                        raise ValueError(
                            internal(
                                f"source occurrence {path!r} is absent from the GDS the plan wrote"
                            )
                        )
                    selector = (
                        occurrence_ground_polygons_for_entity
                        if local_ground
                        else occurrence_polygons_for_entity
                    )
                    job = source_recipe_job(
                        selector,
                        scope,
                        entity_from_layer_record(record, materials=stack["materials"]),
                        source_polygons=source.occurrence_polygons(cell, path),
                        transform=transform,
                        **(
                            {
                                "plane_layer": stack["solution_regions"][
                                    record["geometry"]["plane_bounds_ref"]
                                ]["metadata"]["source_layer_datatype"],
                                "cut_flux_trap_holes": cut_holes,
                            }
                            if local_ground
                            else {}
                        ),
                    )
                except Exception as error:  # noqa: BLE001 - retain ordered recipe failure results
                    yield failed_source_recipe(error)
                    return
                occurrence_targets.append(record)
                yield job

        extracted = source_recipe_map(run_source_recipe, occurrence_jobs())
        for record, value in zip(occurrence_targets, extracted.value, strict=True):
            record["geometry"]["source_occurrence_polygons_um"] = value
        return extracted.audits

    def _extract_source_includes(
        self, scope: GridScope, stack: dict[str, Any], source: _WrittenLayout
    ) -> tuple[SourceGridAudit, ...]:
        include_targets: list[dict[str, Any]] = []

        def include_jobs():
            for record in stack["layers"]:
                for contribution in record["geometry"].get(
                    "source_occurrence_includes", ()
                ):
                    try:
                        path = contribution["source_occurrence_path"]
                        cell, _, transform = self._instances[path]
                        if cell.name not in source.source_cells:
                            raise ValueError(
                                internal(
                                    f"ground contribution source {path!r} is absent from the GDS the plan wrote"
                                )
                            )
                        job = source_recipe_job(
                            occurrence_include_polygon,
                            scope,
                            contribution,
                            source_polygons=source.occurrence_polygons(cell, path),
                            transform=transform,
                        )
                    except Exception as error:  # noqa: BLE001 - retain ordered recipe failure results
                        yield failed_source_recipe(error)
                        return
                    include_targets.append(contribution)
                    yield job

        extracted = source_recipe_map(run_source_recipe, include_jobs())
        for contribution, value in zip(include_targets, extracted.value, strict=True):
            contribution["polygon"] = value
        return extracted.audits

    def _extract_source_ports(
        self, scope: GridScope, stack: dict[str, Any], source: _WrittenLayout
    ) -> tuple[SourceGridAudit, ...]:
        port_targets: list[dict[str, Any]] = []

        def port_jobs():
            for record in stack["metadata"]["port_sheet_source_layers"]:
                try:
                    path = record["source_occurrence_path"]
                    cell, _, transform = self._instances[path]
                    if cell.name not in source.source_cells:
                        raise ValueError(
                            internal(
                                f"source port occurrence {path!r} is absent from the GDS the plan wrote"
                            )
                        )
                    job = source_recipe_job(
                        occurrence_port_polygon,
                        scope,
                        record,
                        source_polygons=source.occurrence_polygons(cell, path),
                        transform=transform,
                    )
                except Exception as error:  # noqa: BLE001 - retain ordered recipe failure results
                    yield failed_source_recipe(error)
                    return
                port_targets.append(record)
                yield job

        extracted = source_recipe_map(run_source_recipe, port_jobs())
        for record, value in zip(port_targets, extracted.value, strict=True):
            record["source_occurrence_polygon_um"] = value
        return extracted.audits

    def _lower_stack(
        self,
        stack: dict[str, Any],
        source: _WrittenLayout,
        source_audits: tuple[SourceGridAudit, ...],
    ) -> GeometryBuildInput:
        # The stack is lowered in its JSON form, the form a saved snapshot pair is
        # read back in, so prepare() and build_gds_stack_geometry_input on that
        # pair give the same input.
        saved = json.loads(json.dumps(stack, sort_keys=True))
        with diagnostic_stage("geometry.source.lower_stack"):
            return lower_layout(
                stack_records(saved, None),
                source.library,
                self._component.name,
                LayoutOrigin(source_audits=source_audits),
            )

    def _assemble_snapshot(
        self,
        build_input: GeometryBuildInput,
        stack: dict[str, Any],
        source: _WrittenLayout,
        occurrences: tuple[Mapping[str, Any], ...],
        surface_epr_specs: Mapping[str, Mapping[str, Any]] | None,
    ) -> GeometryPlanSnapshot:
        # The source remains self-contained after its temporary files disappear.
        metadata = dict(build_input.metadata)
        metadata["gds_sha256"] = source.gds_sha256
        metadata["geometry_plan_root_id"] = self.root_id
        polygons = polygons_with_owners(build_input)
        boundary_curves, reconstruction = self._placed_boundaries(build_input)
        build_input = replace(
            build_input,
            polygons=polygons,
            metadata=metadata,
            boundary_curves=boundary_curves,
            boundary_reconstruction=reconstruction,
        )
        # Reconstruction indices name rings as drawn in the GDS; the source stage has
        # since fused, rounded and noded them, so each polygon keeps its drawn rings.
        drawn_walks = occurrence_drawn_walks(
            self._instances,
            source.source_cells,
            source.child_reference_indexes,
            build_input,
        )
        build_input = with_drawn_rings(build_input, drawn_walks)
        refuse_reconstructions_without_circle(build_input, drawn_walks)
        lumped_elements = resolved_lumped_elements(build_input, self._lumped_elements)
        correction = (
            None
            if self._surface_epr_correction is None
            else sealed_surface_correction(
                self._surface_epr_correction, build_input, lumped_elements
            )
        )
        stack = {
            **stack,
            "metadata": {
                **stack["metadata"],
                "geometry_grid": build_input.metadata["geometry_grid"],
                "source_dbu_um": build_input.metadata["source_dbu_um"],
                "unquantized_source_sha256": build_input.metadata[
                    "unquantized_source_sha256"
                ],
            },
        }
        return GeometryPlanSnapshot(
            build_input,
            json.dumps(stack, sort_keys=True),
            source.gds_bytes,
            source.gds_sha256,
            occurrences,
            surface_epr_specs,
            lumped_elements,
            correction,
        )

    def _placed_boundaries(
        self, build_input: GeometryBuildInput
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """The authored boundary curves and reconstructions, the plan's own then each occurrence's, in layout coordinates."""
        boundary_curves = list(self._boundary_curves)
        reconstruction = list(self._boundary_reconstruction)
        for path, (cell, _, transform) in self._instances.items():
            semantics = component_semantics(cell, path)
            boundary_curves.extend(
                placed_boundary_curves(
                    semantics.get("boundary_curves", ()), path, transform, build_input
                )
            )
            reconstruction.extend(
                transform_boundary(
                    value,
                    path=path,
                    transform=transform,
                    point=transform_source_point,
                    reconstruction=True,
                )
                for value in semantics.get("boundary_reconstruction", ())
            )
        return tuple(boundary_curves), tuple(reconstruction)


# The plan a simulation is given, as a check that takes it shows its caller how to build one.
_PLAN_TO_BUILD = (
    "plan = GeometryPlan(component=..., root_id=..., layer_stack=..., material_records=..., "
    "coupon_padding_um=...); plan.set_nets({...})"
)


def simulation_plan(value: object, call: str) -> GeometryPlan:
    """``value`` when it is the ``GeometryPlan`` ``call`` takes; otherwise the refusal that shows how to build one.

    A backend's ``simulation_drc`` takes the plan its simulation is given, unprepared; a prepared snapshot,
    a Component or anything else is refused here, before anything is read.
    """
    if not isinstance(value, GeometryPlan):
        raise TypeError(
            Declared(f"the first argument of {call}", f"the call to {call}").refusal(
                f"must be the GeometryPlan the simulation is given, not {type(value).__name__}; "
                f"build it as {_PLAN_TO_BUILD}"
            )
        )
    return value
