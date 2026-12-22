"""Check the version SCGSim states and the release a change makes.

``pyproject.toml`` is the one source of the version. This script compares every
other copy of it with that source, reads ``CHANGELOG.md``, and, given the branch
a pull request goes into, decides whether the change ships to users and so must
be a release. It prints each problem as ``path:line: message`` and exits 1 when
there is one. MAINTAINING.md ("Releases") states the rules it checks.

    python scripts/check_release.py                        # the copies and CHANGELOG.md
    python scripts/check_release.py --base origin/develop  # and the rules for a change into develop
    python scripts/check_release.py --notes 3.1.0          # the Release notes of 3.1.0

The script uses the standard library only, so CI and the Release workflow run it
with a bare Python. It reads tracked files: ``git add`` a new file first.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = "CHANGELOG.md"

# A CHANGELOG section is also the text of its GitHub Release, where a relative target
# does not open and a definition elsewhere in the file is missing. So a section's
# links have one form, `[text](https://...)`: with those taken out, no part of another
# link or image may be left, and the file defines no reference links. Markdown never
# splits any of these parts over two lines, so reading single lines finds every one,
# however the text is wrapped; the rules hold in code too.
FULL_LINK = re.compile(r"\]\((?P<url>[A-Za-z0-9._~:/?#@!$&'*+,;=%-]+)\)")
OTHER_LINK = re.compile(r"(?i)\]\(|://|www\.|<(?:a|img)(?![\w-])|<[a-z][a-z0-9+.-]*:")
LINK_DEFINITION = re.compile(r"\]:")
# A public host, and a port if there is one: at least two labels, the last one no number
# as in an IP address, and none an encoded international name (`xn--`), which can be invalid.
PUBLIC_HOST = re.compile(
    r"(?i)(?:(?!xn--)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?!xn--)[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?(?::[0-9]*)?"
)

# Each CHANGELOG category and the number of the version it raises; the most severe
# category of a section decides. Breaking: code that used SCGSim must change, or
# files an earlier version wrote are refused. Added: new, and nothing breaks.
# Fixed: a correction.
CATEGORIES = {"Breaking": 0, "Added": 1, "Fixed": 2}
NUMBER_NAMES = ("first", "middle", "last")

# The copies of the version a check finds by pattern. Each file listed must hold
# at least one, so a reworded sentence that no pattern matches is noticed.
REQUIRED_COPIES = {
    "_variables.yml": re.compile(r"(?m)^version: (?P<version>\S+)$"),
    "zh-TW/_variables.yml": re.compile(r"(?m)^version: (?P<version>\S+)$"),
    "README.md": re.compile(r"SCGSim `(?P<version>\d[^`]*)`"),
    "zh-TW/README.md": re.compile(r"SCGSim `(?P<version>\d[^`]*)`"),
}
# An install command pins the current version wherever it is written. Quarto pages
# take the version from `{{< var version >}}`, which this pattern does not match.
INSTALL_PIN = re.compile(r"scgsim\.git@v(?P<version>\d[\w.]*)")
INSTALL_PIN_SUFFIXES = (".md", ".qmd", ".yml", ".yaml")
LOCKED_VERSION = re.compile(r'(?m)^name = "scgsim"\nversion = "(?P<version>[^"]+)"$')

# What a release carries to users: the package and its build inputs, and the pages
# and READMEs they read. Contributor pages, tests, CI and tooling go out with the
# next release without being one.
SHIPPED = (
    "src/",
    "docs/",
    "zh-TW/docs/",
    "README.md",
    "zh-TW/README.md",
    "index.qmd",
    "zh-TW/index.qmd",
    "_variables.yml",
    "zh-TW/_variables.yml",
    "build_backend.py",
    "MANIFEST.in",
    "LICENSE",
    "NOTICE",
    "LICENSES/",
)
NOT_SHIPPED = ("docs/contribute/", "zh-TW/docs/contribute/")
# The tables of pyproject.toml the built package is made from; the rest
# (dependency groups, tool settings) configure development only.
SHIPPED_PYPROJECT_TABLES = ("build-system", "project", "tool.setuptools")

# A result or run contract states its version in one of these forms in src/: a
# string `<name>.v<N>` (or `scgsim.<name>/<N>`), a module constant whose name ends
# in SCHEMA_VERSION or SCHEMA_NUMBER, or a `"...schema_version": <N>` entry of a
# dict literal. Changing one refuses files written before: a Breaking release.
CONTRACT_STRING = re.compile(
    r"(?P<name>[a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)*)\.v(?P<number>\d+)"
    r"|(?P<scgsim_name>scgsim(?:\.[a-z0-9_-]+)+)/(?P<scgsim_number>\d+)"
)
CONTRACT_CONSTANT = re.compile(r"SCHEMA_(?:VERSION|NUMBER)$")

VERSION_TEXT = re.compile(
    r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:(?P<kind>rc|\.dev)(?P<serial>\d+))?"
)
PRERELEASE_RANK = {"rc": 1, ".dev": 0}


@dataclass(frozen=True, order=True)
class Version:
    """A SCGSim version, ordered as PEP 440 orders it.

    A release is ``MAJOR.MINOR.PATCH``. ``rcN`` and ``.devN`` exist only in the
    tags and versions before continuous releases; they sort below their release.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[int, int] = (2, 0)
    text: str = field(default="", compare=False)

    @classmethod
    def parse(cls, text: str) -> Version | None:
        """The version ``text`` states, or ``None`` when it is not one."""
        match = VERSION_TEXT.fullmatch(text)
        if match is None:
            return None
        prerelease = (2, 0)
        if match["kind"]:
            prerelease = (PRERELEASE_RANK[match["kind"]], int(match["serial"]))
        return cls(
            int(match["major"]),
            int(match["minor"]),
            int(match["patch"]),
            prerelease,
            text,
        )

    @property
    def is_release(self) -> bool:
        """Whether this is a ``MAJOR.MINOR.PATCH`` release, with no suffix."""
        return self.prerelease == (2, 0)

    def raised(self, number: int) -> Version:
        """The next release that raises ``number`` (0 first, 1 middle, 2 last) and resets the ones after it."""
        parts = [self.major, self.minor, self.patch]
        parts[number] += 1
        parts[number + 1 :] = [0] * (2 - number)
        return Version(*parts, text=".".join(map(str, parts)))

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class Problem:
    """One finding, printed as ``path:line: message``."""

    path: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.message}"


@dataclass(frozen=True)
class Section:
    """One version's section of CHANGELOG.md: its heading line and its categories."""

    version: Version
    line: int
    categories: dict[str, int]
    body: str

    @property
    def raises(self) -> int:
        """The number this section's most severe category raises."""
        return min(CATEGORIES[name] for name in self.categories)


@dataclass(frozen=True)
class Declared:
    """The versions one contract states in a source tree, each with the first place that states it."""

    places: dict[int, tuple[str, int]]

    @property
    def numbers(self) -> frozenset[int]:
        """The version numbers stated."""
        return frozenset(self.places)


def main(argv: list[str] | None = None) -> int:
    """Run the requested check, or print the notes of one release."""
    arguments = _parse_arguments(argv)
    if arguments.notes:
        notes = release_notes(ROOT, arguments.notes)
        if notes is None:
            print(f"{CHANGELOG}:1: no section for {arguments.notes}", file=sys.stderr)
            return 1
        print(notes)
        return 0
    problems = check(ROOT, arguments.base)
    for problem in problems:
        print(problem)
    if not problems:
        print(f"release check: scgsim {read_version(ROOT)[0]}")
    return 1 if problems else 0


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--base", help="the branch or commit a pull request goes into")
    action.add_argument("--notes", help="print the Release notes of this version")
    return parser.parse_args(argv)


def check(root: Path, base: str | None = None) -> list[Problem]:
    """Every problem with the stated versions, CHANGELOG.md and, given ``base``, the change into it."""
    text, line = read_version(root)
    version = Version.parse(text)
    if version is None or not version.is_release:
        return [
            Problem("pyproject.toml", line, f"version {text} is not MAJOR.MINOR.PATCH")
        ]
    problems = check_copies(root, version)
    sections, changelog_problems = read_changelog(root)
    problems += changelog_problems
    problems += check_changelog(sections, version, line)
    if base is not None:
        problems += check_change(root, base, version, line)
    return problems


def read_version(root: Path) -> tuple[str, int]:
    """The version in pyproject.toml and the line it is on."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    version = tomllib.loads(text)["project"]["version"]
    match = re.search(rf'(?m)^version = "{re.escape(version)}"$', text)
    return version, _line_of(text, match.start()) if match else 1


# ---- Copies of the version ------------------------------------------------------------------------------------


def check_copies(root: Path, version: Version) -> list[Problem]:
    """Every copy of the version that differs from pyproject.toml's, or a required copy that is missing."""
    problems = []
    lock = (root / "uv.lock").read_text(encoding="utf-8")
    locked = LOCKED_VERSION.search(lock)
    if locked is None:
        problems.append(Problem("uv.lock", 1, "no scgsim package entry; run uv lock"))
    elif locked["version"] != str(version):
        problems.append(_stale("uv.lock", lock, locked, version, "run uv lock"))
    for path, pattern in REQUIRED_COPIES.items():
        text = (root / path).read_text(encoding="utf-8")
        found = list(pattern.finditer(text))
        if not found:
            problems.append(
                Problem(
                    path,
                    1,
                    "no copy of the version found; state it, or update "
                    "REQUIRED_COPIES in scripts/check_release.py",
                )
            )
        problems += [
            _stale(path, text, match, version)
            for match in found
            if match["version"] != str(version)
        ]
    for path in _tracked(root, INSTALL_PIN_SUFFIXES):
        if path == CHANGELOG:
            continue  # it names past releases on purpose
        text = (root / path).read_text(encoding="utf-8")
        problems += [
            _stale(path, text, match, version)
            for match in INSTALL_PIN.finditer(text)
            if match["version"] != str(version)
        ]
    return problems


def _stale(
    path: str, text: str, match: re.Match[str], version: Version, hint: str = ""
) -> Problem:
    message = f"states version {match['version']}, but pyproject.toml says {version}"
    return Problem(
        path,
        _line_of(text, match.start("version")),
        f"{message}; {hint}" if hint else message,
    )


# ---- CHANGELOG.md ---------------------------------------------------------------------------------------------


def read_changelog(root: Path) -> tuple[list[Section], list[Problem]]:
    """The sections of CHANGELOG.md, newest first, and the problems in their form."""
    if not (root / CHANGELOG).is_file():
        return [], [Problem(CHANGELOG, 1, "missing")]
    lines = (root / CHANGELOG).read_text(encoding="utf-8").splitlines()
    sections: list[Section] = []
    problems = [
        _refused_link(index)
        for index, line in enumerate(lines)
        if LINK_DEFINITION.search(line)
    ]
    for start, end in _blocks(lines, "## "):
        heading = lines[start].removeprefix("## ").strip()
        version = Version.parse(heading)
        if version is None or not version.is_release:
            problems.append(
                Problem(
                    CHANGELOG,
                    start + 1,
                    f"{heading!r} is not a MAJOR.MINOR.PATCH version",
                )
            )
            continue
        categories, category_problems = _categories(lines, start, end)
        problems += category_problems
        problems += [
            _refused_link(index)
            for index in range(start, end)
            if OTHER_LINK.search(FULL_LINK.sub(_without_full_url, lines[index]))
        ]
        if not categories:
            problems.append(
                Problem(
                    CHANGELOG,
                    start + 1,
                    f"{version} lists no Breaking, Added or Fixed change",
                )
            )
            continue
        body = "\n".join(lines[start + 1 : end]).strip()
        sections.append(Section(version, start + 1, categories, body))
    return sections, problems


def _blocks(
    lines: list[str], prefix: str, start: int = 0, end: int | None = None
) -> Iterator[tuple[int, int]]:
    """The ``(first, after last)`` line index of each block headed by ``prefix`` in ``lines[start:end]``."""
    end = len(lines) if end is None else end
    heads = [index for index in range(start, end) if lines[index].startswith(prefix)]
    yield from zip(heads, [*heads[1:], end], strict=True)


def _categories(
    lines: list[str], start: int, end: int
) -> tuple[dict[str, int], list[Problem]]:
    categories: dict[str, int] = {}
    problems = []
    for head, after in _blocks(lines, "### ", start + 1, end):
        name = lines[head].removeprefix("### ").strip()
        if name not in CATEGORIES:
            problems.append(
                Problem(
                    CHANGELOG,
                    head + 1,
                    f"category {name!r} is not Breaking, Added or Fixed",
                )
            )
        elif name in categories:
            problems.append(
                Problem(CHANGELOG, head + 1, f"{name} appears twice in one section")
            )
        elif not any(line.startswith("- ") for line in lines[head + 1 : after]):
            problems.append(Problem(CHANGELOG, head + 1, f"{name} lists no change"))
        else:
            categories[name] = head + 1
    return categories, problems


def _refused_link(index: int) -> Problem:
    return Problem(
        CHANGELOG,
        index + 1,
        "write a link here as [text](https://...), "
        "the only form that opens in the GitHub Release",
    )


def _without_full_url(link: re.Match[str]) -> str:
    """The end of ``link`` taken out when it opens from any page, else left for ``OTHER_LINK`` to find."""
    return "]" if _is_full_url(link["url"]) else link[0]


def _is_full_url(text: str) -> bool:
    """Whether ``text`` is a web address of a public host, with no user name in it."""
    try:
        url = urlsplit(text)
        _ = url.port  # Reading it refuses a number that is no port.
    except ValueError:
        return False
    return (
        url.scheme in ("http", "https")
        and PUBLIC_HOST.fullmatch(url.netloc) is not None
    )


def check_changelog(
    sections: list[Section], version: Version, version_line: int
) -> list[Problem]:
    """The newest section must be pyproject.toml's version, and each the next release after the one below it."""
    if not sections:
        return [Problem(CHANGELOG, 1, f"no section; add one for {version}")]
    problems = []
    if sections[0].version != version:
        problems.append(
            Problem(
                "pyproject.toml",
                version_line,
                f"version {version} has no section in {CHANGELOG}, whose newest is "
                f"{sections[0].version}; add a section for {version} above it",
            )
        )
    for newer, older in pairwise(sections):
        expected = older.version.raised(newer.raises)
        if newer.version != expected:
            category = next(
                name for name, number in CATEGORIES.items() if number == newer.raises
            )
            problems.append(
                Problem(
                    CHANGELOG,
                    newer.line,
                    f"{newer.version} follows {older.version} with a {category} change, "
                    f"which raises the {NUMBER_NAMES[newer.raises]} number: expected {expected}",
                )
            )
    return problems


# ---- A change into a branch -----------------------------------------------------------------------------------


def check_change(
    root: Path, base: str, version: Version, version_line: int
) -> list[Problem]:
    """A change that ships raises the version above ``base``'s and every tag's; a contract change raises the first number.

    The change is the working tree against its merge base with ``base``; the version it
    must exceed is the one ``base`` holds now.
    """
    fork = _git(root, "merge-base", base, "HEAD").strip()
    base_text = tomllib.loads(_git(root, "show", f"{base}:pyproject.toml"))["project"][
        "version"
    ]
    base_version = Version.parse(base_text)
    if base_version is None:
        return [
            Problem(
                "pyproject.toml",
                version_line,
                f"{base} has version {base_text}, which is not one",
            )
        ]
    shipped = shipped_paths(root, fork)
    problems = []
    if shipped or version != base_version:
        reason = (
            f"it changes {shipped[0]}, which ships"
            if shipped
            else "it changes the version"
        )
        if not version > base_version:
            problems.append(
                Problem(
                    "pyproject.toml",
                    version_line,
                    f"version {version} must be above {base_version}, the version of {base}, "
                    f"because {reason}; raise it and add a {CHANGELOG} section",
                )
            )
        elif (latest := latest_tag(root)) is not None and not version > latest:
            problems.append(
                Problem(
                    "pyproject.toml",
                    version_line,
                    f"version {version} must be above the latest tag v{latest}",
                )
            )
    if version.major <= base_version.major:
        problems += [
            _contract_problem(identity, before, after, base_version)
            for identity, (before, after) in changed_contracts(root, fork).items()
        ]
    return problems


def _contract_problem(
    identity: str, before: Declared, after: Declared, base_version: Version
) -> Problem:
    """The problem of one changed contract, at the first place that states a new version, if any."""
    added = sorted(after.numbers - before.numbers)
    path, line = after.places[added[0] if added else min(after.numbers)]
    return Problem(
        path,
        line,
        f"contract {identity} goes from version {_numbers(before)} to {_numbers(after)}; "
        "files written before are refused, so this is a Breaking release: raise the "
        f"first number above {base_version.major}",
    )


def _numbers(declared: Declared) -> str:
    return ", ".join(map(str, sorted(declared.numbers)))


def shipped_paths(root: Path, fork: str) -> list[str]:
    """The tracked paths changed since ``fork`` that ship to users, pyproject.toml when its package tables changed.

    Renames count as a removal and an addition, so a shipped file moved out of what ships
    still counts as changed where it was.
    """
    changed = _git(root, "diff", "--no-renames", "--name-only", "-z", fork).split("\0")
    paths = [
        path
        for path in changed
        if path.startswith(SHIPPED) and not path.startswith(NOT_SHIPPED)
    ]
    before = tomllib.loads(_git(root, "show", f"{fork}:pyproject.toml"))
    after = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    if any(
        _table(before, name) != _table(after, name) for name in SHIPPED_PYPROJECT_TABLES
    ):
        paths.insert(0, "pyproject.toml")
    return paths


def _table(document: Mapping[str, object], dotted: str) -> object:
    value: object = document
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def latest_tag(root: Path) -> Version | None:
    """The highest version among the repository's ``v*`` tags."""
    return max(tag_versions(root), default=None)


def tag_versions(root: Path) -> list[Version]:
    """The version of each ``v*`` tag; a tag that names no version is left out."""
    versions = [
        Version.parse(tag.removeprefix("v"))
        for tag in _git(root, "tag", "--list", "v*").split()
    ]
    return [version for version in versions if version is not None]


def changed_contracts(root: Path, fork: str) -> dict[str, tuple[Declared, Declared]]:
    """Each contract declared both at ``fork`` and in the working tree whose versions differ.

    A contract declared for the first time refuses no earlier file. One no longer declared
    was removed or renamed; a removal that breaks code is a Breaking change the author
    judges, as for any removed API.
    """
    before = contract_versions(_files_at(root, fork))
    after = contract_versions(_working_files(root))
    return {
        identity: (before[identity], declared)
        for identity, declared in after.items()
        if identity in before and before[identity].numbers != declared.numbers
    }


def contract_versions(sources: Mapping[str, str]) -> dict[str, Declared]:
    """Every contract the Python ``sources`` (path to text) declare, with the versions each states."""
    found: dict[str, dict[int, tuple[str, int]]] = {}
    for path, text in sorted(sources.items()):
        for identity, number, line in _declarations(path, ast.parse(text, path)):
            found.setdefault(identity, {}).setdefault(number, (path, line))
    return {identity: Declared(places) for identity, places in found.items()}


def _declarations(path: str, tree: ast.Module) -> Iterator[tuple[str, int, int]]:
    """Each ``(contract, version, line)`` a module states, in the three forms of ``CONTRACT_STRING``'s comment.

    A string names its contract and a module constant is named by itself. A dict entry has
    no name of its own, so it is named by its file, the function or class that holds it and
    its key: not by the dict's other keys, which change with the format it versions.
    """
    for node, scope in _scoped(tree, ""):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = CONTRACT_STRING.fullmatch(node.value)
            if match:
                name = match["name"] or match["scgsim_name"]
                yield name, int(match["number"] or match["scgsim_number"]), node.lineno
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                text, number = _text(key), _integer(value)
                if text and text.endswith("schema_version") and number is not None:
                    yield f"{path}:{scope}[{text}]", number, value.lineno
    for statement in tree.body:
        target, value = _assignment(statement)
        number = _integer(value)
        if target and CONTRACT_CONSTANT.search(target) and number is not None:
            yield target, number, statement.lineno


def _scoped(node: ast.AST, scope: str) -> Iterator[tuple[ast.AST, str]]:
    """Every node below ``node`` with the dotted name of the function or class it is in."""
    for child in ast.iter_child_nodes(node):
        inner = scope
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            inner = f"{scope}.{child.name}" if scope else child.name
        yield child, scope
        yield from _scoped(child, inner)


def _assignment(statement: ast.stmt) -> tuple[str | None, ast.expr | None]:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
        return (target.id if isinstance(target, ast.Name) else None), statement.value
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        return statement.target.id, statement.value
    return None, None


def _integer(value: ast.expr | None) -> int | None:
    if isinstance(value, ast.Constant) and type(value.value) is int:
        return value.value
    return None


def _text(value: ast.expr | None) -> str | None:
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    return None


def _files_at(root: Path, revision: str) -> dict[str, str]:
    """The Python files under src/ at ``revision``, read through one ``git cat-file`` process."""
    listing = _git(root, "ls-tree", "-r", "-z", "--name-only", revision, "--", "src")
    paths = [path for path in listing.split("\0") if path.endswith(".py")]
    request = "".join(f"{revision}:{path}\n" for path in paths).encode()
    output = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=root,
        input=request,
        capture_output=True,
        check=True,
    ).stdout
    files = {}
    position = 0
    for path in paths:
        header_end = output.index(b"\n", position)
        size = int(output[position:header_end].split()[2])
        files[path] = output[header_end + 1 : header_end + 1 + size].decode("utf-8")
        position = header_end + 1 + size + 1
    return files


def _working_files(root: Path) -> dict[str, str]:
    return {
        path: (root / path).read_text(encoding="utf-8")
        for path in _git(root, "ls-files", "-z", "--", "src").split("\0")
        if path.endswith(".py") and (root / path).is_file()
    }


# ---- Release notes --------------------------------------------------------------------------------------------


def release_notes(root: Path, text: str) -> str | None:
    """The notes of release ``text``: its CHANGELOG section, after any untagged section since the previous tag.

    Two changes merged before one promotion leave the lower version without a tag of its
    own; its section joins the notes of the version that ships it.
    """
    version = Version.parse(text)
    sections, _ = read_changelog(root)
    if version is None or version not in [section.version for section in sections]:
        return None
    previous = max((tag for tag in tag_versions(root) if tag < version), default=None)
    included = [
        section
        for section in sections
        if section.version <= version
        and (previous is None or section.version > previous)
    ]
    if len(included) == 1:
        return unwrap(included[0].body) + "\n"
    return (
        "\n\n".join(
            f"## {section.version}\n\n{unwrap(section.body)}" for section in included
        )
        + "\n"
    )


def unwrap(markdown: str) -> str:
    """Join the wrapped lines of each paragraph and list item into one line.

    A GitHub Release shows each line break of its notes, so the source's wrapping at 80
    columns would show as ragged lines. Headings, list items, quotes and code start a
    line of their own.
    """
    lines: list[str] = []
    in_code = False
    for line in markdown.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        continuation = (
            not in_code
            and line.strip()
            and lines
            and lines[-1].strip()
            and not lines[-1].startswith(("#", "```"))
            and not line.lstrip().startswith(("#", "- ", "* ", ">", "|", "```"))
        )
        if continuation:
            lines[-1] = f"{lines[-1]} {line.strip()}"
        else:
            lines.append(line)
    return "\n".join(lines)


# ---- Shared helpers -------------------------------------------------------------------------------------------


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def _tracked(root: Path, suffixes: tuple[str, ...]) -> list[str]:
    return [
        path
        for path in _git(root, "ls-files", "-z").split("\0")
        if path.endswith(suffixes) and (root / path).is_file()
    ]


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


if __name__ == "__main__":
    raise SystemExit(main())
