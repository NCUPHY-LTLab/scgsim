"""One definition of a file for its writer, its readers and its JSON Schema: the file's records as ``TypedDict`` classes.

``markers``
    what a record says beyond plain Python types: descriptions, bounds, patterns, the table an id names.
``derive``
    the JSON Schema derived from the records, the text its file holds and the digest that pins it.

The SGB sidecar (``contracts.sgb_sidecar``) and the result summary (``palace.result_summary``) are defined
this way; each keeps its records, its version and its schema file with itself.  The package imports only the
standard library.
"""

from .derive import record_schema, schema_digest, schema_text

__all__ = ["record_schema", "schema_digest", "schema_text"]
