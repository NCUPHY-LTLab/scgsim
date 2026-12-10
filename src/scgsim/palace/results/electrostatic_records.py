"""The detached result of a Palace Electrostatic run: the Maxwell capacitance matrix over named terminals.

``PalaceElectrostaticResult`` holds the run's terminals as the simulation named them, in Palace's order (their
native ``Index``), the reference their voltages are measured from, and the Maxwell capacitance matrix in farads
over them.  It holds Python and numpy values only and no handle on the run folder: ``to_payload()`` gives JSON
values and ``from_payload()`` reads them back, checked.

The Maxwell matrix is Palace's ``terminal-C``: with terminal j at 1 V and every other terminal and the reference
at 0 V, C[i][j] is the charge on terminal i per volt.  A diagonal entry is a terminal's capacitance to everything
else; an off-diagonal entry is minus the capacitance between two terminals, so it is negative or zero.  The
electric energy of terminal voltages v is ½ vᵀ C v.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from scgsim.palace.results.detached import frozen, plain
from scgsim.refusal import Declared, found_text

ELECTROSTATIC_RESULT_SCHEMA = "scgsim.palace.electrostatic-result.v1"

_WHERE_PAYLOAD = "the payload passed to PalaceElectrostaticResult.from_payload"
_WHERE_NAMES = "the terminal names passed to the result: use its terminals.names"


@dataclass(frozen=True)
class Terminal:
    """One terminal: Palace's native ``Index`` for it, the name ``add_terminal`` gave it, and its Net."""

    index: int
    name: str
    net_id: str


@dataclass(frozen=True)
class TerminalBasis:
    """A run's terminals in Palace's order, by ascending native ``Index``: the rows and columns of its matrices.

    ``basis["pad"]`` is the terminal named ``pad``; ``basis.names`` lists the names in order.

    Raises on build:
        ValueError: there is no terminal, or a name or an index is repeated, or the indices are not ascending
            positive integers.
    """

    terminals: tuple[Terminal, ...]

    def __post_init__(self) -> None:
        terminals = tuple(self.terminals)
        indices = [terminal.index for terminal in terminals]
        names = [terminal.name for terminal in terminals]
        texts = names + [terminal.net_id for terminal in terminals]
        if (
            not terminals
            or any(type(index) is not int or index <= 0 for index in indices)
            or indices != sorted(set(indices))
            or any(not isinstance(text, str) or not text for text in texts)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                Declared("terminal basis", _WHERE_PAYLOAD).refusal(
                    "needs at least one terminal, each with a distinct name, a Net and a distinct positive "
                    f"Index, in ascending Index; {found_text(list(zip(indices, names, strict=True)))}"
                )
            )
        object.__setattr__(self, "terminals", terminals)

    @property
    def names(self) -> tuple[str, ...]:
        """The terminals' names, in the basis order."""
        return tuple(terminal.name for terminal in self.terminals)

    def __len__(self) -> int:
        return len(self.terminals)

    def __iter__(self) -> Iterator[Terminal]:
        return iter(self.terminals)

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def __getitem__(self, name: str) -> Terminal:
        """The terminal named ``name``.

        Raises:
            KeyError: no terminal has that name.
        """
        return self.terminals[self.position(name)]

    def position(self, name: str) -> int:
        """The row and column of terminal ``name`` in the matrices over this basis, from 0.

        Raises:
            KeyError: no terminal has that name.
        """
        if name not in self.names:
            raise KeyError(
                Declared(f"terminal {name!r}", _WHERE_NAMES).refusal(
                    f"is not a terminal of this run; its terminals are {list(self.names)}"
                )
            )
        return self.names.index(name)

    def positions(self, order: Sequence[str]) -> tuple[int, ...]:
        """The position of each name of ``order`` in this basis; ``order`` names every terminal exactly once.

        A terminal left out is refused rather than dropped: a matrix without its row and column is the matrix
        of another problem, with that terminal held at 0 V.

        Raises:
            ValueError: ``order`` repeats a name, names no terminal of the run, or leaves one out.
        """
        if isinstance(order, str) or not isinstance(order, Sequence):
            raise ValueError(
                Declared("terminal order", _WHERE_NAMES).refusal(
                    f"must be a sequence of terminal names; {found_text(order)}"
                )
            )
        names = tuple(order)
        repeated = sorted({name for name in names if names.count(name) > 1})
        unknown = [name for name in names if name not in self.names]
        missing = [name for name in self.names if name not in names]
        if repeated or unknown or missing:
            raise ValueError(
                Declared("terminal order", _WHERE_NAMES).refusal(
                    f"must name each terminal of the run once, {list(self.names)}; "
                    f"repeated {repeated}, unknown {unknown}, missing {missing}"
                )
            )
        return tuple(self.names.index(name) for name in names)


@dataclass(frozen=True)
class GroundReference:
    """What the terminal voltages are measured from: everything the run holds at 0 V, which is in no terminal.

    ``net_ids`` are the Nets whose conductors are held at 0 V: those ``add_ground`` named (``requested_net_ids``)
    and, under ``unassigned_conductor_policy="ground"``, the Nets of conductors in no terminal;
    ``conductor_component_ids`` are those conductors.  ``exterior_boundary`` is whether the outer faces of the
    model are held at 0 V too (``exterior_boundary_policy="ground"``).  When nothing is held at 0 V, each column
    of the matrix is still the charge with one terminal at 1 V and the others at 0 V, and its entries sum to
    zero, as no charge has anywhere else to go.
    """

    net_ids: tuple[str, ...]
    requested_net_ids: tuple[str, ...]
    conductor_component_ids: tuple[str, ...]
    exterior_boundary: bool

    def __post_init__(self) -> None:
        for field in ("net_ids", "requested_net_ids", "conductor_component_ids"):
            values = tuple(getattr(self, field))
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(
                    Declared(f"ground reference {field}", _WHERE_PAYLOAD).refusal(
                        f"must hold non-empty names; {found_text(values)}"
                    )
                )
            object.__setattr__(self, field, values)
        if not isinstance(self.exterior_boundary, bool):
            raise ValueError(
                Declared("ground reference exterior_boundary", _WHERE_PAYLOAD).refusal(
                    f"must be true or false; {found_text(self.exterior_boundary)}"
                )
            )


@dataclass(frozen=True)
class CapacitanceMatrix:
    """The Maxwell capacitance matrix of a run, in farads, over its terminal basis.

    ``values_f[i][j]`` is C[i][j] for the terminals at positions i and j of ``terminals``;
    ``matrix["island", "reservoir"]`` reads one entry by name, and ``matrix_f(order=...)`` the whole matrix as a
    numpy array with its rows and columns in the order asked for.

    Raises on build:
        ValueError: the values are not a square matrix over the basis of finite numbers.
    """

    terminals: TerminalBasis
    values_f: tuple[tuple[float, ...], ...]

    convention: ClassVar[str] = "maxwell"
    unit: ClassVar[str] = "F"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "values_f", _square_matrix(self.values_f, len(self.terminals))
        )

    def __getitem__(self, pair: tuple[str, str]) -> float:
        """C[row][column] in farads, the terminals given by name.

        Raises:
            KeyError: a name is not a terminal of the run.
        """
        row, column = pair
        return self.values_f[self.terminals.position(row)][
            self.terminals.position(column)
        ]

    def matrix_f(self, order: Sequence[str] | None = None) -> np.ndarray:
        """The matrix in farads as a new numpy array, its rows and columns in ``order`` (the basis order by default).

        Raises:
            ValueError: ``order`` does not name every terminal exactly once.
        """
        positions = (
            tuple(range(len(self.terminals)))
            if order is None
            else self.terminals.positions(order)
        )
        values = np.array(self.values_f, dtype=float)
        return values[np.ix_(positions, positions)]


@dataclass(frozen=True)
class PalaceElectrostaticResult:
    """The named Maxwell capacitance matrix of one Palace Electrostatic run, with where it came from.

    ``terminals`` are the run's terminals in Palace's order; ``reference`` is what their voltages are measured
    from; ``capacitance`` is the Maxwell matrix in farads over ``terminals``.  ``provenance`` names the run (its
    handoff, route and Palace), the folder the values were read from (the run's result or one adaptive pass) and
    the receipt's record of every file read.

    Raises on build:
        ValueError: ``capacitance`` is over another basis than ``terminals``, or ``provenance`` names no handoff.
    """

    terminals: TerminalBasis
    reference: GroundReference
    capacitance: CapacitanceMatrix
    provenance: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.capacitance.terminals != self.terminals:
            raise ValueError(
                Declared("capacitance matrix", _WHERE_PAYLOAD).refusal(
                    f"is over terminals {list(self.capacitance.terminals.names)}, not the result's "
                    f"{list(self.terminals.names)}"
                )
            )
        if not isinstance(self.provenance, Mapping) or not isinstance(
            self.provenance.get("handoff_id"), str
        ):
            raise ValueError(
                Declared("result provenance", _WHERE_PAYLOAD).refusal(
                    f"must name the run's handoff_id; {found_text(self.provenance)}"
                )
            )
        object.__setattr__(self, "provenance", frozen(self.provenance))

    def to_payload(self) -> dict[str, Any]:
        """The result as JSON values, under ``ELECTROSTATIC_RESULT_SCHEMA``."""
        return {
            "schema_version": ELECTROSTATIC_RESULT_SCHEMA,
            "terminals": [
                {"index": item.index, "name": item.name, "net_id": item.net_id}
                for item in self.terminals
            ],
            "reference": {
                "net_ids": list(self.reference.net_ids),
                "requested_net_ids": list(self.reference.requested_net_ids),
                "conductor_component_ids": list(self.reference.conductor_component_ids),
                "exterior_boundary": self.reference.exterior_boundary,
            },
            "capacitance": {
                "convention": CapacitanceMatrix.convention,
                "unit": CapacitanceMatrix.unit,
                "values": [list(row) for row in self.capacitance.values_f],
            },
            "provenance": plain(self.provenance),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> PalaceElectrostaticResult:
        """Read a result ``to_payload`` wrote, checking its schema, its convention and every value.

        Raises:
            ValueError: the payload is of another schema or convention, or a part of it is missing or malformed.
        """
        payload = _checked_payload(payload)
        terminals = TerminalBasis(
            tuple(
                Terminal(
                    index=_field(item, "index", int, "terminal"),
                    name=_field(item, "name", str, "terminal"),
                    net_id=_field(item, "net_id", str, "terminal"),
                )
                for item in _list(payload["terminals"], "terminals")
            )
        )
        reference = _mapping(payload["reference"], "reference")
        capacitance = _mapping(payload["capacitance"], "capacitance")
        if (capacitance.get("convention"), capacitance.get("unit")) != (
            CapacitanceMatrix.convention,
            CapacitanceMatrix.unit,
        ):
            raise ValueError(
                Declared("capacitance convention and unit", _WHERE_PAYLOAD).refusal(
                    found_text(
                        (capacitance.get("convention"), capacitance.get("unit")),
                        (CapacitanceMatrix.convention, CapacitanceMatrix.unit),
                    )
                )
            )
        return cls(
            terminals=terminals,
            reference=GroundReference(
                net_ids=tuple(_list(reference.get("net_ids"), "reference net_ids")),
                requested_net_ids=tuple(
                    _list(reference.get("requested_net_ids"), "reference requested")
                ),
                conductor_component_ids=tuple(
                    _list(
                        reference.get("conductor_component_ids"),
                        "reference conductors",
                    )
                ),
                exterior_boundary=_field(
                    reference, "exterior_boundary", bool, "reference"
                ),
            ),
            capacitance=CapacitanceMatrix(
                terminals, _square_matrix(capacitance.get("values"), len(terminals))
            ),
            provenance=payload["provenance"],
        )


def _checked_payload(payload: Any) -> Mapping[str, Any]:
    """The payload, when it is of this schema with exactly its five keys."""
    keys = {"schema_version", "terminals", "reference", "capacitance", "provenance"}
    if not isinstance(payload, Mapping):
        raise ValueError(
            Declared("Palace Electrostatic payload", _WHERE_PAYLOAD).refusal(
                f"must be a mapping; {found_text(type(payload).__name__)}"
            )
        )
    if payload.get("schema_version") != ELECTROSTATIC_RESULT_SCHEMA:
        raise ValueError(
            Declared(
                f"Palace Electrostatic payload schema {payload.get('schema_version')!r}",
                _WHERE_PAYLOAD,
            ).refusal(f"is not readable: only {ELECTROSTATIC_RESULT_SCHEMA!r} is read")
        )
    if set(payload) != keys:
        raise ValueError(
            Declared("Palace Electrostatic payload", _WHERE_PAYLOAD).refusal(
                found_text(sorted(payload), sorted(keys))
            )
        )
    return payload


def _square_matrix(values: Any, size: int) -> tuple[tuple[float, ...], ...]:
    """``values`` as a size × size tuple of finite floats."""
    rows = tuple(tuple(row) for row in values) if isinstance(values, Sequence) else ()
    if len(rows) != size or any(
        len(row) != size
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in row
        )
        for row in rows
    ):
        raise ValueError(
            Declared("terminal matrix", _WHERE_PAYLOAD).refusal(
                f"must be {size} rows of {size} finite numbers, one per terminal; {found_text(values)}"
            )
        )
    return tuple(tuple(float(value) for value in row) for row in rows)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Payload part ``name``, when it is a mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(
            Declared(f"payload {name}", _WHERE_PAYLOAD).refusal(
                f"must be a mapping; {found_text(value)}"
            )
        )
    return value


def _list(value: Any, name: str) -> list[Any]:
    """Payload part ``name``, when it is a list."""
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            Declared(f"payload {name}", _WHERE_PAYLOAD).refusal(
                f"must be a list; {found_text(value)}"
            )
        )
    return list(value)


def _field(item: Any, key: str, kind: type, owner: str) -> Any:
    """The value of ``key`` in payload part ``owner``, when it is of type ``kind`` exactly."""
    value = _mapping(item, owner).get(key)
    if type(value) is not kind:
        raise ValueError(
            Declared(f"payload {owner} {key}", _WHERE_PAYLOAD).refusal(
                found_text(value, kind.__name__)
            )
        )
    return value
