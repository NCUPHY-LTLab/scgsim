"""The JSON values a detached result holds: frozen while it is held, plain when it is written.

A detached result (an EPR or an Electrostatic result) keeps its rows and provenance as JSON values.  ``frozen``
makes them immutable, mappings as read-only views and lists as tuples; ``plain`` turns them back into the dicts
and lists ``json`` writes.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from scgsim.refusal import internal


def plain(value: Any) -> Any:
    """Convert immutable detached mappings and sequences into JSON-compatible containers."""
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(internal(f"unsupported detached value {type(value).__name__}"))


def frozen(value: Any, *, verified: Any = None) -> Any:
    """Detach immutable containers, reusing already verified nested values.

    ``verified`` is the frozen form of the same value in a result already checked: a part that is the very
    object found at its place there is reused rather than copied.
    """
    if verified is not None and value is verified:
        return verified
    if isinstance(value, Mapping):
        prior = verified if isinstance(verified, Mapping) else {}
        return MappingProxyType(
            {
                str(key): frozen(item, verified=prior.get(str(key)))
                for key, item in value.items()
            }
        )
    if isinstance(value, (tuple, list)):
        prior = verified if isinstance(verified, (tuple, list)) else ()
        return tuple(
            frozen(item, verified=prior[index] if index < len(prior) else None)
            for index, item in enumerate(value)
        )
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(internal(f"unsupported detached value {type(value).__name__}"))
