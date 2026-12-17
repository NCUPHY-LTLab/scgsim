"""Render the latest release and the preview of the documentation into one Pages publication.

The site holds two versions, each from a frozen Git archive: the latest release,
``main``, at ``v<version>/``, and the preview, ``develop``, at ``preview/``. Each
installed package carries its own version's pages, so no earlier version is kept;
the missing page sends a link into an earlier version's root to the same page of
the latest release. An explicit clean export is supported for unpublished
previews, with its own inventory identity.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import NotRequired, TypedDict, cast

REPOSITORY = "NCUPHY-LTLab/scgsim"
REPO_URL = f"https://github.com/{REPOSITORY}"
SITE_URL = "https://ncuphy-ltlab.github.io/scgsim/"
PREFIX = "/scgsim/"
QUARTO_VERSION = "1.10.18"
ASKR_COMMIT = "ab12c10b61d590c00ce1316f700ed56227027d71"
# The Quarto projects of one version: English at its root, Traditional Chinese below it.
LANGUAGE_PROJECTS = ("", "zh-TW/")
DEVELOPMENT_REF = "develop"
STABLE_REF = "main"
PREVIEW_SLUG = "preview"
# The preview's label in the version menu of each language project.
PREVIEW_LABELS = {"": "Preview", "zh-TW/": "預覽"}
GOOGLE_VERIFICATION_FILE = (
    Path(__file__).resolve().parents[1]
    / ".github/pages-assets/google76ef899619e30d2a.html"
)


@dataclass(frozen=True)
class SourceSelection:
    """Choose an unpublished development export or immutable presentation source."""

    candidate_source: Path | None = None
    presentation_commit: str | None = None


class _SourceIdentity(TypedDict, total=False):
    content_commit: str
    candidate_export_sha256: str
    candidate_inventory: dict[str, str]
    presentation_commit: str
    presentation_export_sha256: str


class _CandidateExport(TypedDict):
    candidate_export_sha256: str


class _PresentationExport(TypedDict):
    presentation_export_sha256: str


class _VersionEntry(_SourceIdentity):
    slug: str
    root: str
    package_version: str
    label: str
    branches: list[str]
    askr_version: NotRequired[str]


class _MenuEntry(TypedDict):
    label: str
    root: str
    latest: NotRequired[bool]


class _VersionManifest(TypedDict):
    mode: str
    versions: list[_MenuEntry]


_WebsiteSettings = TypedDict(
    "_WebsiteSettings",
    {"site-url": str, "page-footer": dict[str, str], "repo-branch": NotRequired[str]},
)


def build(
    branches: dict[str, str],
    output: Path,
    quarto: str = "quarto",
    *,
    source_selection: SourceSelection | None = None,
) -> None:
    """Stage both versions before exposing the combined publication."""
    _check_quarto_version(quarto)
    source_selection = source_selection or SourceSelection()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Presentation has an explicit immutable authority; preview uses its exact export.
    if (
        source_selection.candidate_source is None
        and source_selection.presentation_commit is None
    ):
        source_selection = SourceSelection(
            presentation_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
            ).strip()
        )
    with tempfile.TemporaryDirectory(
        prefix="scgsim-pages-", dir=output.parent
    ) as temporary:
        work = Path(temporary)
        sources = _SourceCatalog(branches, work, source_selection)
        sources.collect()
        site = _stage_publication(sources, work, quarto)
        output.parent.mkdir(parents=True, exist_ok=True)
        # No combined output is exposed until every required render completes.
        os.rename(site, output)


def _check_quarto_version(quarto: str) -> None:
    """Require the pinned renderer before staging any sources."""
    actual = subprocess.run(
        [quarto, "--version"], check=True, capture_output=True, text=True
    )
    if actual.stdout.strip() != QUARTO_VERSION:
        raise RuntimeError(f"Pages requires Quarto {QUARTO_VERSION}")


def resolve_branches() -> dict[str, str]:
    """Capture both branch heads in one remote lookup."""
    result = subprocess.run(
        [
            "git",
            "ls-remote",
            "--heads",
            f"{REPO_URL}.git",
            "refs/heads/develop",
            "refs/heads/main",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    branches = {}
    for line in result.stdout.splitlines():
        sha, ref = line.split()
        if ref not in {"refs/heads/develop", "refs/heads/main"} or not re.fullmatch(
            r"[0-9a-f]{40}", sha
        ):
            raise ValueError("remote returned an invalid commit identity")
        branches[ref.removeprefix("refs/heads/")] = sha
    for name in (DEVELOPMENT_REF, STABLE_REF):
        if name not in branches:
            raise RuntimeError(f"remote {name} branch is missing")
    return branches


def snapshot(sha: str, directory: Path) -> Path:
    """Download and unpack the exact archived source identity."""
    directory.mkdir()
    archive = directory / "source.tar.gz"
    url = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{sha}"
    with (
        urllib.request.urlopen(url, timeout=60) as response,
        archive.open("wb") as stream,
    ):
        shutil.copyfileobj(response, stream)
    with tarfile.open(archive) as source:
        source.extractall(directory, filter="data")
    archive.unlink()
    (root,) = directory.iterdir()
    return root


def export_inventory(source: Path) -> dict[str, str]:
    """Bind an explicit export without attributing it to a published commit."""
    if (
        (source / ".git").exists()
        or (source / "_site").exists()
        or (source / ".quarto").exists()
    ):
        raise ValueError(
            "candidate must be a clean source export, not a checkout or render"
        )
    rows = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"candidate export contains a symbolic link: {path}")
        if path.is_file():
            rows[path.relative_to(source).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return rows


def package_version(source: Path) -> str:
    """Read the package version from its original source metadata."""
    return tomllib.loads((source / "pyproject.toml").read_text())["project"]["version"]


def release_slug(version: str) -> str:
    """The root of release ``version`` below the site, ``v<version>``; only a ``MAJOR.MINOR.PATCH`` is one."""
    if re.fullmatch(r"\d+\.\d+\.\d+", version) is None:
        raise ValueError(f"unsupported documentation package version: {version!r}")
    return "v" + version


def _aliases(page: Path) -> list[str]:
    """The ``aliases:`` of a page's front matter, each a URL relative to the page; none if it has none."""
    front = re.match(
        r"---\n(.*?\n)---\n", page.read_text() if page.is_file() else "", re.S
    )
    block = re.search(r"(?m)^aliases:\n((?:  - .*\n)+)", front[1]) if front else None
    return re.findall(r"(?m)^  - (\S+)", block[1]) if block else []


def moved_folders(presentation: Path) -> dict[str, str]:
    """Old folder -> new folder, for each folder whose aliased pages all moved to one folder.

    At least one of those pages must keep its name: then the folder moved as a whole, and the files beside the
    pages moved with them under their names.  A page renamed or merged into another page of the same new folder
    does not stop the move.  Paths are below a version root and end in ``/``; a longer folder comes first, as the
    missing page takes the first that matches.  A folder whose pages went to more than one folder, or that only
    renamed pages left, has none.
    """
    targets: dict[str, set[str]] = {}
    named: set[str] = set()
    for page in sorted(presentation.glob("docs/**/*.qmd")) + sorted(
        presentation.glob("zh-TW/docs/**/*.qmd")
    ):
        folder = page.parent.relative_to(presentation).as_posix()
        for alias in _aliases(page):
            old = posixpath.normpath(posixpath.join(folder, alias))
            old_folder = posixpath.dirname(old) + "/"
            targets.setdefault(old_folder, set()).add(folder + "/")
            if posixpath.basename(old) == page.stem + ".html":
                named.add(old_folder)
    moved = {
        old: next(iter(new))
        for old, new in targets.items()
        if len(new) == 1 and old in named and old not in new
    }
    return dict(sorted(moved.items(), key=lambda item: -len(item[0])))


def _moved_folder_routes(sources: _SourceCatalog) -> dict[str, str]:
    """The missing page's route from each moved folder to its new one, under each version root that moved it.

    A moved page keeps its old URL as a Quarto alias, but the charts, figures and data beside it moved with
    it under the same names and have none, so a request for one reaches the missing page.
    """
    routes = {}
    for entry in sources.entries:
        source = sources.sources[entry["slug"]]
        for old, new in moved_folders(sources.presentation).items():
            if (source / new).is_dir() and not (source / old).exists():
                routes[entry["root"] + old] = entry["root"] + new
    return routes


def redirect_page(destination: str) -> str:
    """Build a redirect that retains the browser query and fragment."""
    safe = html.escape(destination, quote=True)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>SCGSim documentation</title><meta http-equiv="refresh" content="0;url={safe}">'
        f'</head><body><p>Open <a href="{safe}">SCGSim documentation</a>.</p>'
        "<script>location.replace("
        + json.dumps(destination)
        + "+location.search+location.hash);</script></body></html>"
    )


def sitemap_index(site: Path, roots: list[str]) -> str:
    """The sitemap index of the site's root: the sitemap Quarto wrote for each language project of ``roots``.

    A search engine looks for a site's sitemap at its root, and each version's sitemaps sit below its own
    root.  ``roots`` are the versions a search should lead to; a project without a sitemap is left out.
    """
    locations = [
        SITE_URL + root.removeprefix(PREFIX) + language + "sitemap.xml"
        for root in roots
        for language in LANGUAGE_PROJECTS
        if (site / root.removeprefix(PREFIX) / language / "sitemap.xml").is_file()
    ]
    entries = "".join(
        f"<sitemap><loc>{html.escape(location)}</loc></sitemap>"
        for location in locations
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{entries}</sitemapindex>\n'
    )


def missing_page(roots: list[str], aliases: dict[str, str], latest: str) -> str:
    """Route known aliases and version roots without inventing missing pages.

    A path below the root of a version the site no longer (or not yet) publishes, such as an earlier
    release or a development line, goes to the same path below the latest release: an installed
    package links to its own version's root.
    """
    unpublished = "^" + re.escape(PREFIX) + r"v\d+\.\d+\.\d+[^/]*(?:/|$)"
    routes = json.dumps(
        {
            "roots": roots,
            "aliases": aliases,
            "latest": latest,
            "unpublished": unpublished,
        }
    ).replace("<", "\\u003c")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>SCGSim documentation page not found</title></head><body><main>"
        "<h1>Documentation page not found</h1>"
        '<p id="reason">This path is not present in the published documentation.</p>'
        f'<p><a href="{html.escape(latest, quote=True)}">Open latest stable documentation</a></p>'
        "</main><script>const routes="
        + routes
        + ";"
        + r"""
const path = location.pathname;
function within(root) { return path === root.slice(0, -1) || path.startsWith(root); }
const alias = Object.keys(routes.aliases).find(within);
if (alias) {
  const rest = path === alias.slice(0, -1) ? '' : path.slice(alias.length);
  location.replace(routes.aliases[alias] + rest + location.search + location.hash);
} else {
  const root = routes.roots.find(within);
  const version = path.match(new RegExp(routes.unpublished));
  if (root) location.replace(root + location.search + location.hash);
  else if (version) location.replace(routes.latest + path.slice(version[0].length) + location.search + location.hash);
}
</script></body></html>"""
    )


def display_identity(value: str) -> str:
    """Keep complete visible identities while allowing native HTML line wrapping."""
    return "<wbr>".join(
        html.escape(value[index : index + 16]) for index in range(0, len(value), 16)
    )


@dataclass
class _SourceCatalog:
    """Carry the acquired sources, their identities and roots together: the preview first, then the latest release."""

    branches: dict[str, str]
    work: Path
    selection: SourceSelection
    entries: list[_VersionEntry] = field(default_factory=list, init=False)
    sources: dict[str, Path] = field(default_factory=dict, init=False)
    presentation: Path = field(init=False)
    presentation_identity: _SourceIdentity = field(init=False)

    def collect(self) -> None:
        """Acquire the preview, then the latest release."""
        development, identity = self.prepare_development()
        self.add(
            development, PREVIEW_SLUG, PREVIEW_LABELS[""], identity, DEVELOPMENT_REF
        )
        self.include_stable()

    def prepare_development(self) -> tuple[Path, _SourceIdentity]:
        """Bind either the clean preview inventory or immutable source archives."""
        candidate_source = self.selection.candidate_source
        if candidate_source is not None:
            rows = export_inventory(candidate_source)
            digest = hashlib.sha256(
                json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            development = self.work / "candidate"
            shutil.copytree(candidate_source, development)
            self.presentation = development
            self.presentation_identity = {"presentation_export_sha256": digest}
            development_identity: _SourceIdentity = {
                "candidate_export_sha256": digest,
                "candidate_inventory": rows,
            }
        else:
            development = snapshot(
                self.branches[DEVELOPMENT_REF], self.work / "development"
            )
            presentation_commit = cast(str, self.selection.presentation_commit)
            self.presentation = snapshot(
                presentation_commit, self.work / "presentation"
            )
            self.presentation_identity = {"presentation_commit": presentation_commit}
            development_identity = {"content_commit": self.branches[DEVELOPMENT_REF]}
        return development, development_identity

    def add(
        self,
        source: Path,
        slug: str,
        label: str,
        identity: _SourceIdentity,
        branch: str,
    ) -> None:
        """Record one version of the site under its root."""
        entry: _VersionEntry = {
            "slug": slug,
            "root": PREFIX + slug + "/",
            "package_version": package_version(source),
            "label": label,
            "branches": [branch],
            **identity,
        }
        self.entries.append(entry)
        self.sources[slug] = source

    def include_stable(self) -> None:
        """Include ``main``, which must hold a release, under its version's root."""
        stable = snapshot(self.branches[STABLE_REF], self.work / "stable")
        version = package_version(stable)
        self.add(
            stable,
            release_slug(version),
            version,
            {"content_commit": self.branches[STABLE_REF]},
            STABLE_REF,
        )

    @property
    def latest(self) -> _VersionEntry:
        """The latest release, built from ``main``."""
        return self.entries[1]


def _stage_publication(sources: _SourceCatalog, work: Path, quarto: str) -> Path:
    """Render the ordered catalog and write publication routes into one staging tree."""
    latest = sources.latest
    aliases = {
        PREFIX + "develop/": sources.entries[0]["root"],
        PREFIX + "main/": latest["root"],
    }
    folders = _moved_folder_routes(sources)
    menus = {
        language: version_menu(sources, latest, language)
        for language in LANGUAGE_PROJECTS
    }
    site = work / "site"
    site.mkdir()
    _render_versions(sources, site, menus, quarto)
    _write_routes(site, sources.entries, latest, aliases, folders)
    _write_build_manifest(site, sources, latest)
    if sources.selection.candidate_source is None:
        shutil.copyfile(GOOGLE_VERIFICATION_FILE, site / GOOGLE_VERIFICATION_FILE.name)
    return site


def version_menu(
    sources: _SourceCatalog, latest: _VersionEntry, language: str
) -> _VersionManifest:
    """The version menu of every version's ``language`` project.

    Askr resolves a menu root against the folder that holds the menu, the language project's own root,
    not against the site.  Every version is published beside the others under ``PREFIX``, so a root climbs
    out of the project and into the same language of the other version, or into its English root when
    that version has no such language.
    """
    up = "../" * (1 + language.count("/"))

    def root(item: _VersionEntry) -> str:
        source = sources.sources[item["slug"]]
        own = language if (source / language / "_quarto.yml").is_file() else ""
        return up + item["slug"] + "/" + own

    return {
        "mode": "inline",
        "versions": [
            cast(
                _MenuEntry,
                {
                    "label": PREVIEW_LABELS[language]
                    if item["slug"] == PREVIEW_SLUG
                    else item["label"],
                    "root": root(item),
                    **({"latest": True} if item is latest else {}),
                },
            )
            for item in sources.entries
        ],
    }


def _render_versions(
    sources: _SourceCatalog,
    site: Path,
    menus: dict[str, _VersionManifest],
    quarto: str,
) -> None:
    """Bind each original source to its presentation and copy its completed render."""
    for entry in sources.entries:
        source = sources.sources[entry["slug"]]
        actual_presentation: _SourceIdentity
        if "content_commit" in entry:
            actual_presentation = {"presentation_commit": entry["content_commit"]}
        else:
            actual_presentation = {
                "presentation_export_sha256": cast(_CandidateExport, entry)[
                    "candidate_export_sha256"
                ]
            }
        cast(dict[str, object], entry).update(actual_presentation)
        languages = [
            language
            for language in LANGUAGE_PROJECTS
            if (source / language / "_quarto.yml").is_file()
        ]
        # Askr embeds each project's menu in its pages when it renders them, for the first paint, and the
        # browser then reads the menu published beside the pages; both are the publisher's, not the source's.
        _write_menus(source, menus, languages)
        render_source(source, entry, actual_presentation, quarto)
        destination = site / entry["slug"]
        shutil.copytree(source / "_site", destination)
        _write_menus(destination, menus, languages)


def _write_menus(
    project: Path, menus: dict[str, _VersionManifest], languages: list[str]
) -> None:
    """Write the menu of each language project of a version, in its source or its render."""
    for language in languages:
        (project / language / "askr-versions.json").write_text(
            json.dumps(menus[language], indent=2) + "\n"
        )


def _write_routes(
    site: Path,
    entries: list[_VersionEntry],
    latest: _VersionEntry,
    aliases: dict[str, str],
    folders: dict[str, str],
) -> None:
    """Write the stable landing page, the sitemap index, branch aliases and version-aware missing page.

    A moved folder is a route of the missing page only: its old path holds the redirects of its pages.
    The sitemap index names the development version and the latest stable one, the documentation a
    search should lead to; ``entries[0]`` is the development version.
    """
    (site / "index.html").write_text(redirect_page(latest["root"]))
    searched = list(dict.fromkeys([entries[0]["root"], latest["root"]]))
    (site / "sitemap.xml").write_text(sitemap_index(site, searched))
    for alias, destination in aliases.items():
        target = site / alias.removeprefix(PREFIX)
        target.mkdir()
        (target / "index.html").write_text(redirect_page(destination))
    roots = [item["root"] for item in entries]
    (site / "404.html").write_text(
        missing_page(roots, {**aliases, **folders}, latest["root"])
    )


def _write_build_manifest(
    site: Path, sources: _SourceCatalog, latest: _VersionEntry
) -> None:
    """Record source identities and preview status beside the complete publication."""
    (site / "build.json").write_text(
        json.dumps(
            {
                "repository": REPOSITORY,
                "quarto_version": QUARTO_VERSION,
                "askr_commit": ASKR_COMMIT,
                **sources.presentation_identity,
                "branches": sources.branches,
                "versions": sources.entries,
                "latest_stable": latest["root"],
                "preview": sources.selection.candidate_source is not None,
            },
            indent=2,
        )
        + "\n"
    )


def render_source(
    source: Path,
    entry: _VersionEntry,
    presentation_identity: _SourceIdentity,
    quarto: str,
) -> None:
    """Bind source identity, write Pages profiles and require a rendered home page."""
    website = _render_website(source, entry, presentation_identity)
    _write_render_profiles(source, website, entry.get("content_commit"), entry["root"])
    subprocess.run(
        [quarto, "render", str(source), "--profile", "pages", "--no-execute"],
        check=True,
    )
    if not (source / "_site/index.html").is_file():
        raise RuntimeError("render did not produce its home page")


def _render_website(
    source: Path, entry: _VersionEntry, presentation_identity: _SourceIdentity
) -> _WebsiteSettings:
    """Bind original content and presentation identities to the source theme metadata."""
    root = entry["root"]

    content = entry.get("content_commit")

    if content:
        attribution = f'content <a href="{REPO_URL}/tree/{content}">{display_identity(content)}</a>'
    else:
        attribution = "unpublished candidate · export " + display_identity(
            cast(_CandidateExport, entry)["candidate_export_sha256"]
        )

    presentation = presentation_identity.get("presentation_commit")

    if presentation:
        display = f'presentation <a href="{REPO_URL}/tree/{presentation}">{display_identity(presentation)}</a>'
    else:
        display = "unpublished presentation · export " + display_identity(
            cast(_PresentationExport, presentation_identity)[
                "presentation_export_sha256"
            ]
        )

    extension = (source / "_extensions/arfiligol/askr/_extension.yml").read_text()

    match = re.search(r"(?m)^version:\s*([^\s]+)\s*$", extension)

    if match is None:
        raise RuntimeError("source Askr version is missing")

    theme_version = match[1]

    entry["askr_version"] = theme_version

    website: _WebsiteSettings = {
        "site-url": "https://ncuphy-ltlab.github.io" + root,
        "page-footer": {
            "center": f"SCGSim {entry['package_version']} · {attribution} · {display} · Askr {theme_version}"
        },
    }

    if content:
        website["repo-branch"] = content

    return website


def _write_render_profiles(
    source: Path, website: _WebsiteSettings, content: str | None, root: str
) -> None:
    """Configure both language projects without replacing source-owned profiles."""
    _bind_project(source / "_quarto.yml", root, content)

    profile = source / "_quarto-pages.yml"

    if profile.exists():
        raise RuntimeError("source already owns the Pages profile name")

    profile_data = {
        "project": {"output-dir": "_site"},
        "execute": {"enabled": False},
        "website": website,
    }

    chinese = source / "zh-TW"

    if (chinese / "_quarto.yml").is_file():
        _bind_project(chinese / "_quarto.yml", root, content)
        child_profile = chinese / "_quarto-pages.yml"
        if child_profile.exists():
            raise RuntimeError("Chinese source already owns the Pages profile name")
        child_profile.write_text(
            json.dumps(
                {
                    "project": {"output-dir": "../_site/zh-TW"},
                    "execute": {"enabled": False},
                    "website": {**website, "site-url": website["site-url"] + "zh-TW/"},
                }
            )
        )

    profile.write_text(json.dumps(profile_data))


def _bind_project(config_path: Path, root: str, content: str | None) -> None:
    # Bind arrays in the base mapping: profile arrays append in Quarto.
    """Bind array settings in the base project because Quarto profiles append arrays."""
    config = config_path.read_text()
    config = re.sub(
        r"(?m)^  repo-actions:[^\n]*(?:\n[ ]{2,4}-[^\n]*)*\n?",
        "  repo-actions: [source, issue]\n" if content else "  repo-actions: [issue]\n",
        config,
    )
    if content:
        config = re.sub(r"(?m)^  repo-branch:.*\n", "", config)
        config = re.sub(
            r"(?m)^(  repo-url:.*)$", r"\1\n  repo-branch: " + content, config
        )

    def language_roots(block: re.Match[str]) -> str:
        return re.sub(
            r"(?m)^([ ]+href:[ ]*)/(zh-TW/)?[ ]*$",
            lambda link: link[1] + root + (link[2] or ""),
            block[0],
        )

    config = re.sub(r"(?ms)^askr:\n.*?(?=^[A-Za-z][\w-]*:|\Z)", language_roots, config)
    config_path.write_text(config)


def main() -> None:
    """Resolve remote heads and run the requested immutable publication build."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarto", default="quarto")
    parser.add_argument(
        "--candidate-source",
        type=Path,
        help="explicit clean exported development preview, never published-commit attribution",
    )
    parser.add_argument("--presentation-commit")
    arguments = parser.parse_args()
    build(
        resolve_branches(),
        arguments.output,
        arguments.quarto,
        source_selection=SourceSelection(
            arguments.candidate_source, arguments.presentation_commit
        ),
    )


if __name__ == "__main__":
    main()
