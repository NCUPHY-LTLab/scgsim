"""The text of a mesh Palace saved compressed, ``palace.meshgz``.

It is a gzip file of several members, each a compressed text with a header and a checksum of its own.  MFEM starts
another one each time it flushes the file, so a mesh it wrote is in three: the text, its last line and nothing.  From
Palace 0.20.0 each process compresses its part of each section of a mesh of nonconforming refinement, so there are
more the more processes solved.  Their number therefore says nothing, and what is limited is the text.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Iterator

_HEAD = re.compile(rb"\x1f\x8b\x08\x00{6}[\x03\x13]")
"""The ten bytes at the start of a gzip member as zlib writes them for Palace: no file name, comment, extra field or
time, and the system, 3 for Unix and 19 for macOS."""
_HEAD_BYTES = 10
_PIECE = 1 << 20
MOST_BYTES = 1 << 34
"""16 GiB, more than ten times the text of the largest mesh Palace has refined a design into.  A made-up file can
unpack into a thousand times its size, and the check would read it all.  A member without text adds nothing to the
text, but takes twenty bytes of the package, so there are no more of them than its size says."""


def unpacked(blocks: Iterator[bytes], most: int = MOST_BYTES) -> Iterator[bytes]:
    """The content of the gzip file ``blocks`` in small pieces, checked to the end of the last member.

    Raises:
        ValueError: it is no whole gzip file as Palace writes one, or it holds more than ``most`` bytes.
    """
    member, whole, rest, left = None, False, b"", most
    for block in _parts(blocks):
        packed, rest = rest + block, b""
        while packed:
            if member is None:
                if len(packed) < _HEAD_BYTES:
                    rest = packed
                    break
                if _HEAD.match(packed) is None:
                    raise ValueError(
                        "is not a gzip file as Palace writes one, which has no file name, time or comment in the "
                        "header of any of its parts"
                    )
                member = zlib.decompressobj(zlib.MAX_WBITS | 16)
            try:
                text = member.decompress(packed, _PIECE)
            except zlib.error as error:
                raise ValueError(f"is not a gzip file: {error}") from error
            left -= len(text)
            if left < 0:
                raise ValueError(f"has more than the {most:,} bytes a mesh can have")
            yield text
            packed = member.unused_data if member.eof else member.unconsumed_tail
            if member.eof:
                member, whole = None, True
    if rest or member is not None or not whole:
        raise ValueError("ends before its compressed mesh does")


def _parts(blocks: Iterator[bytes]) -> Iterator[bytes]:
    """``blocks`` in parts of 64 KiB: what follows a member is copied at its end, and a member can be tiny."""
    for block in blocks:
        for start in range(0, len(block), 1 << 16):
            yield block[start : start + (1 << 16)]


__all__ = ["unpacked"]
