"""The regions whose electric energy an Electrostatic run integrates: solution volumes and Surface-EPR rows.

An ``EnergyRegion`` is one postprocessing row of the run's config, named and selected as the index map records
it: a ``domain`` is a ``Domains.Postprocessing.Energy`` row (one solution volume, with its material), a
``surface`` a ``Boundaries.Postprocessing.Dielectric`` row (a thin film on an interface, whole or from one
inset margin inward).  ``index`` is the row's Palace ``Index``: the ``k`` of ``E_elec[k]`` and ``Cp_elec[k]``
for a domain, of ``p_surf[k]`` and ``Cp_surf[k]`` for a surface.  Regions are distinct evaluations: two
margins of one surface overlap, and no set of them is a partition to add up.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from scgsim.contracts.palace_index_map import DIELECTRIC_SECTION, ENERGY_SECTION
from scgsim.palace.results.surface_contract import entry_rows
from scgsim.refusal import Declared, found_text

_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"

RegionKind = Literal["domain", "surface"]


@dataclass(frozen=True)
class DomainSelection:
    """What a domain region covers: one solution volume, its material and the Entities it holds."""

    material_id: str
    material_kind: str
    entities: tuple[str, ...]
    attributes: tuple[int, ...]


@dataclass(frozen=True)
class SurfaceSelection:
    """What a surface region covers: the sidecar rows of one interface type, and from which margin inward.

    ``interface_type`` is ``MA`` (metal-air), ``MS`` (metal-substrate) or ``SA`` (substrate-air).  ``rows`` are
    the sidecar rows the Dielectric row integrates, with their face kinds, sides, Entities and Nets.
    ``sidewall_edge`` is ``gap`` or ``no_gap`` for the metal-air side walls of a conductor with a banded face, on a
    gap edge or on none, and None for every other region, the side walls of a conductor with no banded face
    included.  ``baseline_index`` is the Index of the whole surface; a whole surface is its own baseline and has
    no margin.  A margin row has the margin it was cut from (``margin_um``, ``margin_index``) and the bands it
    unions.
    """

    interface_type: str
    rows: tuple[str, ...]
    face_kinds: tuple[str, ...]
    sidewall_edge: str | None
    sides: tuple[str, ...]
    entities: tuple[str, ...]
    nets: tuple[str, ...]
    attributes: tuple[int, ...]
    baseline_index: int
    margin_um: float | None
    margin_index: int | None
    bands: tuple[int, ...]


@dataclass(frozen=True)
class EnergyRegion:
    """One region whose electric energy the run integrates: its kind, Palace ``Index``, name and selection."""

    kind: RegionKind
    index: int
    name: str
    selection: DomainSelection | SurfaceSelection

    @property
    def table(self) -> str:
        """The native table of this kind's participation-weighted capacitance matrices."""
        return "domain-Cp" if self.kind == "domain" else "surface-Cp"

    @property
    def column(self) -> str:
        """The header of this region's column for terminal ``{j}`` in its table, as Palace writes it."""
        name = "Cp_elec" if self.kind == "domain" else "Cp_surf"
        return f"{name}[{self.index}][i][{{j}}] (F)"


def energy_regions(index_map: Mapping[str, Any]) -> tuple[EnergyRegion, ...]:
    """The index map's domain regions, then its surface regions, each by ascending Palace ``Index``."""
    domains = sorted(
        (entry for entry in index_map["entries"] if entry["section"] == ENERGY_SECTION),
        key=lambda entry: entry["index"],
    )
    surfaces = sorted(
        (
            entry
            for entry in index_map["entries"]
            if entry["section"] == DIELECTRIC_SECTION
        ),
        key=lambda entry: entry["index"],
    )
    return (
        *(_domain_region(entry) for entry in domains),
        *(_surface_region(entry) for entry in surfaces),
    )


def _domain_region(entry: Mapping[str, Any]) -> EnergyRegion:
    """A domain region from its ``Energy`` index entry."""
    metadata = entry["metadata"]
    return EnergyRegion(
        kind="domain",
        index=entry["index"],
        name=entry["entry_name"],
        selection=DomainSelection(
            material_id=metadata["material"]["material_id"],
            material_kind=metadata["material"]["kind"],
            entities=tuple(metadata["entities"]),
            attributes=tuple(entry["attributes"]),
        ),
    )


def _surface_region(entry: Mapping[str, Any]) -> EnergyRegion:
    """A surface region from its ``Dielectric`` index entry, whole or cut at one margin."""
    rows = entry_rows(entry)
    inset = entry.get("inset")
    return EnergyRegion(
        kind="surface",
        index=entry["index"],
        name=entry["entry_name"],
        selection=SurfaceSelection(
            interface_type=rows[0]["interface_type"],
            rows=tuple(row["row"] for row in rows),
            face_kinds=tuple(sorted({row["face_kind"] for row in rows})),
            # The rows of one entry share it (surface_contract).
            sidewall_edge=rows[0]["sidewall_edge"],
            sides=tuple(
                sorted({row["side"] for row in rows if row.get("side") is not None})
            ),
            entities=tuple(sorted({e for row in rows for e in row["entities"]})),
            nets=tuple(sorted({row["net"] for row in rows if row["net"] is not None})),
            attributes=tuple(entry["attributes"]),
            baseline_index=entry["baseline_index"],
            margin_um=None if inset is None else float(inset["margin_um"]),
            margin_index=None if inset is None else inset["margin_index"],
            bands=() if inset is None else tuple(inset["bands"]),
        ),
    )


def region_payload(region: EnergyRegion) -> dict[str, Any]:
    """A region as the JSON values of a detached result."""
    selection = region.selection
    return {
        "kind": region.kind,
        "index": region.index,
        "name": region.name,
        "selection": {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in vars(selection).items()
        },
    }


def region_from_payload(payload: Any) -> EnergyRegion:
    """A region from the JSON values ``region_payload`` wrote, each field checked.

    Raises:
        ValueError: the kind is not ``domain`` or ``surface``, or a field is missing or of another type.
    """
    item = _mapping(payload, "region")
    kind = item.get("kind")
    selection = _mapping(item.get("selection"), "region selection")
    if kind == "domain":
        chosen: DomainSelection | SurfaceSelection = DomainSelection(
            material_id=_text(selection, "material_id"),
            material_kind=_text(selection, "material_kind"),
            entities=_texts(selection, "entities"),
            attributes=_integers(selection, "attributes"),
        )
    elif kind == "surface":
        chosen = SurfaceSelection(
            interface_type=_text(selection, "interface_type"),
            rows=_texts(selection, "rows"),
            face_kinds=_texts(selection, "face_kinds"),
            sidewall_edge=_sidewall_edge(selection),
            sides=_texts(selection, "sides"),
            entities=_texts(selection, "entities"),
            nets=_texts(selection, "nets"),
            attributes=_integers(selection, "attributes"),
            baseline_index=_integer(selection, "baseline_index"),
            margin_um=_margin(selection),
            margin_index=None
            if selection.get("margin_index") is None
            else _integer(selection, "margin_index"),
            bands=_integers(selection, "bands"),
        )
    else:
        raise ValueError(
            Declared("payload region kind", _WHERE_PAYLOAD).refusal(
                found_text(kind, "'domain' or 'surface'")
            )
        )
    return EnergyRegion(
        kind=kind,
        index=_integer(item, "index"),
        name=_text(item, "name"),
        selection=chosen,
    )


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Payload part ``name``, when it is a mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(
            Declared(f"payload {name}", _WHERE_PAYLOAD).refusal(
                f"must be a mapping; {found_text(value)}"
            )
        )
    return value


def _text(item: Mapping[str, Any], key: str) -> str:
    """Non-empty text ``key`` of a payload region."""
    value = item.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            Declared(f"payload region {key}", _WHERE_PAYLOAD).refusal(
                found_text(value, "non-empty text")
            )
        )
    return value


def _integer(item: Mapping[str, Any], key: str) -> int:
    """Integer ``key`` of a payload region."""
    value = item.get(key)
    if type(value) is not int:
        raise ValueError(
            Declared(f"payload region {key}", _WHERE_PAYLOAD).refusal(
                found_text(value, "an integer")
            )
        )
    return value


def _texts(item: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """The list of non-empty text ``key`` of a payload region."""
    values = item.get(key)
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(value, str) or not value for value in values
    ):
        raise ValueError(
            Declared(f"payload region {key}", _WHERE_PAYLOAD).refusal(
                found_text(values, "a list of non-empty text")
            )
        )
    return tuple(values)


def _integers(item: Mapping[str, Any], key: str) -> tuple[int, ...]:
    """The list of integers ``key`` of a payload region."""
    values = item.get(key)
    if not isinstance(values, (list, tuple)) or any(
        type(value) is not int for value in values
    ):
        raise ValueError(
            Declared(f"payload region {key}", _WHERE_PAYLOAD).refusal(
                found_text(values, "a list of integers")
            )
        )
    return tuple(values)


def _sidewall_edge(item: Mapping[str, Any]) -> str | None:
    """The side-wall edge of a payload surface region: ``gap``, ``no_gap`` or None."""
    if "sidewall_edge" not in item or item["sidewall_edge"] not in (
        "gap",
        "no_gap",
        None,
    ):
        raise ValueError(
            Declared("payload region sidewall_edge", _WHERE_PAYLOAD).refusal(
                found_text(item.get("sidewall_edge"), "gap, no_gap or null")
            )
        )
    return item["sidewall_edge"]


def _margin(item: Mapping[str, Any]) -> float | None:
    """The margin of a payload surface region in µm: a finite number, or None for a whole surface."""
    value = item.get("margin_um")
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            Declared("payload region margin_um", _WHERE_PAYLOAD).refusal(
                found_text(value, "a finite number or null")
            )
        )
    return float(value)
