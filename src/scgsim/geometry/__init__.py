"""The geometry API: build a prepared input from a layout and a stack, and interpret it physically for a build.

The folders in the order the work flows for a layout. ``models``, ``exact`` and ``grid`` come first
because the stages use them; the stages follow in their order:

- ``models`` (shared records): the typed records that cross stages; imports no other geometry code.
- ``exact`` (shared exact kernel): exact arithmetic on the model grid and the binding of boundary records;
  reads ``models`` only.  The junction partition, ``surface_epr``, Palace's Surface-EPR config and every SGB
  stage read it.
- ``grid`` (shared grid operations): noding on the model grid, polygon Booleans, overlays and loops; each
  operation takes the ``GridScope`` it runs in.
- ``source`` (stage 1): from a layout and a stack to a prepared snapshot on the layout's grid.
- ``junctions`` (the junction step of ``interpretation``): the rectangular partition around a lumped port;
  AEDT's planar preparation also calls its partition.
- ``interpretation`` (stage 2): from a prepared input to its physical representation and vacuum enclosure;
  its last steps derive the rectangular junctions and bind the sheet interfaces.
- ``surface_epr`` (Palace only): from Surface-EPR specs to the inset requests of the SGB build.
- ``sgb`` (stage 3): the geometry builder, from the effective input; Palace meshes its model and AEDT imports it.
"""

from scgsim.geometry.interpretation.physical import interpret_physical_geometry
from scgsim.geometry.models.common import (
    Coordinate,
    CurveKindLiteral,
    CurveOrientationLiteral,
    PathInput,
    PolygonRing,
    RouteLiteral,
    Vector3D,
)
from scgsim.geometry.models.input import (
    BoundaryCurveChainSpec,
    GdsBoundaryReconstructionSpec,
    GeometryBuildInput,
    LayoutPolygonSpec,
    SemanticEntitySpec,
    SourceCurveSpec,
    VacuumRegionSpec,
)
from scgsim.geometry.models.junctions import (
    JunctionTerminalBinding,
    RectangularJunctionSpec,
)
from scgsim.geometry.models.physical import (
    ApproximationProfile,
    PhysicalLayerDeclaration,
    PhysicalRepresentationPlan,
    interpret_physical_layers,
)
from scgsim.geometry.models.regions import PortSheetOverlapRecord, PortSheetRegionRecord
from scgsim.geometry.source.adapter import build_gds_stack_geometry_input
from scgsim.geometry.source.junctions import with_rectangular_junctions
from scgsim.geometry.source.lumped_elements import (
    LumpedElement,
    LumpedElementRecord,
    LumpedPort,
)
from scgsim.geometry.source.plan import GeometryPlan
from scgsim.geometry.source.plan_snapshot import GeometryPlanSnapshot
from scgsim.geometry.source.summary import InputSummary, summarize_geometry_input
from scgsim.geometry.source.vacuum import apply_vacuum_region_to_stack

__all__ = [
    "JunctionTerminalBinding",
    "RectangularJunctionSpec",
    "with_rectangular_junctions",
    "interpret_physical_geometry",
    "interpret_physical_layers",
    "ApproximationProfile",
    "PhysicalLayerDeclaration",
    "PhysicalRepresentationPlan",
    "BoundaryCurveChainSpec",
    "Coordinate",
    "CurveKindLiteral",
    "CurveOrientationLiteral",
    "GdsBoundaryReconstructionSpec",
    "GeometryBuildInput",
    "GeometryPlan",
    "GeometryPlanSnapshot",
    "InputSummary",
    "LumpedElement",
    "LumpedElementRecord",
    "LumpedPort",
    "LayoutPolygonSpec",
    "PathInput",
    "PolygonRing",
    "PortSheetOverlapRecord",
    "PortSheetRegionRecord",
    "RouteLiteral",
    "SemanticEntitySpec",
    "SourceCurveSpec",
    "VacuumRegionSpec",
    "Vector3D",
    "apply_vacuum_region_to_stack",
    "build_gds_stack_geometry_input",
    "summarize_geometry_input",
]
