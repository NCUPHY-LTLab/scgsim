"""Every key SCGSim writes into ``config.json``, and where it writes it.

Palace reads more keys than these: some name a file, and some add work a person who looks at the config's size and
passes would not see.  An input package may have only the keys below, so whoever runs it knows what each one does.
``write_config()`` holds its own config against the same table (``require_known_keys``), so a new key a builder
writes fails there until it has its place here.

The table looks like the config: an object lists its keys, a list holds the one form its items have, and
``VALUE`` stands for a number, a word or a switch.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

from scgsim.contracts.palace_run_folder import DRIVEN, EIGENMODE, ELECTROSTATIC
from scgsim.refusal import found_text, internal

VALUE = "value"

Form = str | Mapping[str, "Form"] | list["Form"]
"""What may stand at one place: ``VALUE``, an object with these keys, or a list of items of one form."""

_ATTRIBUTES: Form = [VALUE]
_LUMPED_PORT_BOUNDARIES: dict[str, Form] = {
    "PEC": {"Attributes": _ATTRIBUTES},
    "LumpedPort": [
        {
            "Index": VALUE,
            "Direction": [VALUE],
            "Excitation": VALUE,
            "Attributes": _ATTRIBUTES,
            "R": VALUE,
            "L": VALUE,
            "C": VALUE,
        }
    ],
}
_BOUNDARIES: dict[str, dict[str, Form]] = {
    ELECTROSTATIC.name: {
        "Terminal": [{"Index": VALUE, "Attributes": _ATTRIBUTES}],
        "Ground": {"Attributes": _ATTRIBUTES},
    },
    EIGENMODE.name: _LUMPED_PORT_BOUNDARIES,
    DRIVEN.name: _LUMPED_PORT_BOUNDARIES,
}
_SOLVER: dict[str, Form] = {
    ELECTROSTATIC.name: {"Save": VALUE},
    EIGENMODE.name: {"N": VALUE, "Tol": VALUE, "Save": VALUE, "Target": VALUE},
    DRIVEN.name: {
        "Samples": [
            {
                "Type": VALUE,
                "MinFreq": VALUE,
                "MaxFreq": VALUE,
                "NSample": VALUE,
                "Freq": [VALUE],
                "AddToPROM": VALUE,
            }
        ],
        "AdaptiveTol": VALUE,
        "AdaptiveMaxSamples": VALUE,
    },
}


def config_form(problem: str) -> Form:
    """The keys of the config of ``problem``, each in its place."""
    return {
        "Problem": {
            "Type": VALUE,
            "Verbose": VALUE,
            "Output": VALUE,
            "OutputFormats": {"Paraview": VALUE, "GridFunction": VALUE},
        },
        "Model": {
            "Mesh": VALUE,
            "L0": VALUE,
            "Refinement": {
                "UniformLevels": VALUE,
                "MaxIts": VALUE,
                "Nonconformal": VALUE,
                "MaxNCLevels": VALUE,
                "MaxSize": VALUE,
                "Tol": VALUE,
                "SaveAdaptIterations": VALUE,
                "SaveAdaptMesh": VALUE,
                "UpdateFraction": VALUE,
            },
            "CrackInternalBoundaryElements": VALUE,
        },
        "Solver": {
            "Linear": {
                "Type": VALUE,
                "KSPType": VALUE,
                "Tol": VALUE,
                "MaxIts": VALUE,
                "MGMaxLevels": VALUE,
                "PCMatReal": VALUE,
                "ComplexCoarseSolve": VALUE,
                "EstimatorMG": VALUE,
                "ColumnOrdering": VALUE,
            },
            "Order": VALUE,
            "Device": VALUE,
            problem: _SOLVER[problem],
        },
        "Boundaries": {
            **_BOUNDARIES[problem],
            "Postprocessing": {
                "Dielectric": [
                    {
                        "Index": VALUE,
                        "Attributes": _ATTRIBUTES,
                        "Type": VALUE,
                        "Thickness": VALUE,
                        "Permittivity": VALUE,
                        "LossTan": VALUE,
                    }
                ]
            },
        },
        "Domains": {
            "Materials": [
                {"Attributes": _ATTRIBUTES, "Permittivity": VALUE, "LossTan": VALUE}
            ],
            "Postprocessing": {
                "Energy": [{"Index": VALUE, "Attributes": _ATTRIBUTES}],
                "Probe": [],
            },
        },
    }


class ConfigValue(NamedTuple):
    """One value of a config with its position; ``refusal`` says why SCGSim would not have written it there."""

    position: tuple[str | int, ...]
    value: Any
    refusal: str | None


def config_values(config: Mapping[str, Any], problem: str) -> Iterator[ConfigValue]:
    """Every value of the config of ``problem``, objects and lists included.

    What is inside a refused value is not visited: naming the value is enough to find it.
    """
    return _values(ConfigValue((), config, None), config_form(problem))


def _values(found: ConfigValue, form: Form) -> Iterator[ConfigValue]:
    """``found``, which must have ``form``, and then the values inside it."""
    position, value, _ = found
    if isinstance(form, Mapping):
        if not isinstance(value, Mapping):
            yield found._replace(refusal=f"must be an object; {found_text(value)}")
            return
        yield found
        for key, inner in value.items():
            item = ConfigValue((*position, key), inner, None)
            if key in form:
                yield from _values(item, form[key])
            else:
                yield item._replace(refusal="is not a key SCGSim writes there")
    elif isinstance(form, list):
        if not isinstance(value, (list, tuple)) or (value and not form):
            what = "a list" if form else "an empty list"
            yield found._replace(refusal=f"must be {what}; {found_text(value)}")
            return
        yield found
        for index, inner in enumerate(value):
            yield from _values(ConfigValue((*position, index), inner, None), form[0])
    elif isinstance(value, (str, int, float)):
        yield found
    else:
        yield found._replace(
            refusal=f"must be a number, a word or a switch; {found_text(value)}"
        )


def require_known_keys(config: Mapping[str, Any], problem: str) -> None:
    """Refuse a config ``write_config()`` built with something this table does not have.

    Raises:
        ValueError: a builder writes a key without a place in ``config_form``.
    """
    for position, _, refusal in config_values(config, problem):
        if refusal is not None:
            raise ValueError(
                internal(
                    f"config.json {'.'.join(map(str, position))} {refusal}: a key a config builder writes "
                    "needs its place in scgsim.palace.config.config_keys"
                )
            )


__all__ = [
    "VALUE",
    "ConfigValue",
    "Form",
    "config_form",
    "config_values",
    "require_known_keys",
]
