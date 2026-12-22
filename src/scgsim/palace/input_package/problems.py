"""The refusal of an input package as data: what is wrong, where, and how many problems there are.

A check adds every problem it finds to ``Problems`` and raises them together as one ``InputPackageError``.  The
text of a package is untrusted, so each problem is made printable ASCII and is shortened when it is long: a
platform can store it as it is.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Literal, NoReturn, TypedDict

from scgsim.contracts.palace_run_folder import canonical_json
from scgsim.refusal import INTERNAL, found_text

MOST_PROBLEMS = 20
"""How many problems an error lists unless the caller asks for another number."""

ProblemCode = Literal[
    "not_an_input_package",
    "unreadable_archive",
    "unsupported_version",
    "invalid_record",
    "input_id_mismatch",
    "summary_mismatch",
    "unexpected_file",
    "missing_file",
    "duplicate_file",
    "not_a_plain_file",
    "changed_file",
    "too_large",
    "invalid_json",
    "not_a_mesh",
    "not_allowed_value",
    "inconsistent_records",
]
"""What kind of problem it is.  A code keeps its meaning; ``execution-profiles.qmd#package-problems`` explains each."""

# In JSON a printable ASCII character takes at most two bytes, so an item stays below 3,000 bytes.
_PATH_CHARACTERS = 200
_MESSAGE_CHARACTERS = 1000
_ID_CHARACTERS = 40
_IDS = 5
_SHORTENED = " ... (shortened)"
_PROBLEMS_IN_TEXT = 5


class PackageProblem(TypedDict):
    """One problem of a package; it is stored as JSON as it is, in at most 3,000 bytes.

    ``path`` is the file in the package, with ``#`` and a JSON pointer for a value inside it
    (``config.json#/Model/Partitioning``), and empty for the package itself.  ``message`` is one sentence, and
    ``ids`` are the names the problem is about when the path is not enough, mostly none.
    """

    path: str
    code: ProblemCode
    message: str
    ids: list[str]


class InputPackageError(ValueError):
    """An input package that is refused: its first ``problems``, and ``problem_count``, how many there are."""

    def __init__(
        self, problems: tuple[PackageProblem, ...], problem_count: int
    ) -> None:
        shown = [
            f"  {item['path'] or 'the package'}: {item['message']} [{item['code']}]"
            for item in problems[:_PROBLEMS_IN_TEXT]
        ]
        if problem_count > len(shown):
            shown.append(f"  and {problem_count - len(shown)} more")
        plural = "" if problem_count == 1 else "s"
        super().__init__(
            "\n".join(
                [
                    f"the input package is refused for {problem_count} problem{plural}:",
                    *shown,
                ]
            )
        )
        self.problems = problems
        self.problem_count = problem_count


class Problems:
    """The problems found so far, of which the first ``most`` are kept and all are counted."""

    def __init__(self, most: int = MOST_PROBLEMS) -> None:
        self._most = most
        self._kept: list[PackageProblem] = []
        self._count = 0

    def add(
        self, path: str, code: ProblemCode, message: str, ids: Sequence[str] = ()
    ) -> None:
        """Note one problem and go on."""
        self._count += 1
        if len(self._kept) < self._most:
            self._kept.append(
                PackageProblem(
                    path=_printable(path, _PATH_CHARACTERS),
                    code=code,
                    message=_printable(message, _MESSAGE_CHARACTERS),
                    ids=[_printable(name, _ID_CHARACTERS) for name in ids[:_IDS]],
                )
            )

    def stop(self, path: str, code: ProblemCode, message: str) -> NoReturn:
        """Note one problem after which nothing more can be checked, and refuse the package."""
        self.add(path, code, message)
        raise InputPackageError(tuple(self._kept), self._count)

    def refuse_any(self) -> None:
        """Refuse the package when a problem was found."""
        if self._count:
            raise InputPackageError(tuple(self._kept), self._count)

    @contextmanager
    def noted(self, path: str) -> Iterator[None]:
        """Note the refusal of a check that is written for run folders, and go on after the block.

        Such a check reads the records as SCGSim writes them, so a field of another shape can fail in it with
        any of the errors of a lookup.
        """
        try:
            yield
        except (KeyError, IndexError, AttributeError) as error:
            self.add(
                path,
                "inconsistent_records",
                f"the record is not as SCGSim writes it ({type(error).__name__}: {error})",
            )
        except (TypeError, ValueError, OverflowError) as error:
            # The advice of these checks is for a run folder, and the builders of a run call wrong input a defect of
            # SCGSim; here the package is wrong.
            sentence = str(error).removeprefix(INTERNAL).strip()
            for advice in (". Change it in ", ". Nothing in the input is to blame"):
                sentence = sentence.partition(advice)[0]
            self.add(path, "inconsistent_records", sentence)


def require_equal(what: str, found: object, expected: object) -> None:
    """Refuse ``what`` of a record unless it is the ``expected`` value; ``Problems.noted`` notes the refusal.

    They are compared as JSON, which tells 1 from 1.0 and from true.
    """
    if canonical_json(found) != canonical_json(expected):
        raise ValueError(f"{what}: {found_text(found, expected)}")


_ABSENT = "no such field"


def differences(
    found: object,
    expected: object,
    *,
    place: str = "",
    others: bool = False,
    rounding: float = 0.0,
) -> Iterator[tuple[str, object, object]]:
    """Each place where ``found`` is not the ``expected`` JSON value, and what each has there.

    A field that only ``found`` has counts when ``others`` is true.  Two numbers with a fraction may differ by
    ``rounding`` of their size.
    """
    if isinstance(found, Mapping) and isinstance(expected, Mapping):
        for key in sorted({*expected, *(found if others else ())}):
            yield from differences(
                found.get(key, _ABSENT),
                expected.get(key, _ABSENT),
                place=f"{place}.{key}" if place else key,
                others=others,
                rounding=rounding,
            )
    elif (
        isinstance(found, list)
        and isinstance(expected, list)
        and len(found) == len(expected)
    ):
        for number, (here, there) in enumerate(zip(found, expected, strict=True)):
            yield from differences(
                here,
                there,
                place=f"{place}[{number}]",
                others=others,
                rounding=rounding,
            )
    elif isinstance(found, float) and isinstance(expected, float):
        if not math.isclose(found, expected, rel_tol=rounding):
            yield place, found, expected
    elif canonical_json(found) != canonical_json(expected):
        yield place, found, expected


def _printable(text: str, limit: int) -> str:
    """``text`` in printable ASCII, every other character escaped, and shortened to ``limit`` characters."""
    escaped = "".join(
        character if " " <= character <= "~" else ascii(character)[1:-1]
        for character in text[:limit]
    )
    if len(text) <= limit and len(escaped) <= limit:
        return escaped
    return escaped[: limit - len(_SHORTENED)] + _SHORTENED


__all__ = [
    "MOST_PROBLEMS",
    "InputPackageError",
    "PackageProblem",
    "ProblemCode",
    "Problems",
    "differences",
    "require_equal",
]
