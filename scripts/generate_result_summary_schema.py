"""Write the JSON Schema of the Palace result summary from its definition in ``scgsim.palace.result_summary``.

Run it after changing ``scgsim/palace/result_summary/records.py`` (and pinning the new digest in ``schema.py``
there).  With ``--check`` it writes nothing and fails when the committed file differs from the definition;
``tests/test_palace_result_summary_schema.py`` makes the same comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scgsim.contracts.record_schema import schema_text
from scgsim.palace.result_summary.schema import SCHEMA_FILE, result_summary_schema

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = Path("src/scgsim/palace/result_summary") / SCHEMA_FILE


def main(argv: list[str] | None = None) -> int:
    """Write the schema file, or with ``--check`` report whether it is current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare only; write nothing"
    )
    arguments = parser.parse_args(argv)
    text = schema_text(result_summary_schema())
    path = ROOT / SCHEMA_PATH
    if arguments.check:
        if path.read_text(encoding="utf-8") != text:
            print(
                f"{SCHEMA_PATH} differs from the summary's definition; run "
                "scripts/generate_result_summary_schema.py"
            )
            return 1
        print(f"{SCHEMA_PATH} is current")
        return 0
    # Bytes, not text: no newline translation on any platform.
    path.write_bytes(text.encode("utf-8"))
    print(f"wrote {SCHEMA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
