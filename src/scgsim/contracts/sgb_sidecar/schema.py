"""The JSON Schema of the sidecar, derived from :mod:`.records` by ``scgsim.contracts.record_schema``.

The file ``scgsim/geometry/sgb/output/sidecar/sidecar.schema.json`` is ``schema_text`` of this schema, written by
``scripts/generate_sidecar_schema.py``.
"""

from typing import Any

from scgsim.contracts.record_schema import record_schema

from .records import Sidecar
from .version import SIDECAR_SCHEMA


def sidecar_schema() -> dict[str, Any]:
    """The JSON Schema of the sidecar, derived afresh from :class:`.records.Sidecar`."""
    return record_schema(Sidecar, SIDECAR_SCHEMA)
