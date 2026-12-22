"""Exercise real publication files with explicitly doubled network and render commands."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import runpy
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEVELOP, STABLE, PRESENTATION = (letter * 40 for letter in "abc")


def _source_files(version, label, askr="0.14.0"):
    config = f"""project:
  type: website
  source-label: {label}
execute:
  enabled: false
askr:
  languages:
    current: en
    items:
    - code: en
      href: /
    - code: zh-TW
      href: /zh-TW/
website:
  title: {label}
  repo-url: https://github.com/NCUPHY-LTLab/scgsim
  repo-branch: old
  repo-actions:
  - source
  - issue
  navbar:
    - text: Tutorial
      href: docs/current.qmd
  sidebar:
    - id: tutorial
      contents:
      - docs/current.qmd
      - docs/legacy.qmd
format:
  askr-html:
    label: {label}
"""
    return {
        "pyproject.toml": f'[project]\nversion = "{version}"\n',
        "_quarto.yml": config,
        "zh-TW/_quarto.yml": config,
        "index.qmd": f"Original {label} home body.\n",
        "zh-TW/index.qmd": f"Original {label} Chinese body.\n",
        "docs/legacy.qmd": f"Original {label} legacy body.\n",
        "docs/current.qmd": f"Original {label} current body.\n",
        "docs/styles.css": f"original {label} consumer stylesheet",
        "_extensions/arfiligol/askr/_extension.yml": f"version: {askr}\n",
        "_extensions/arfiligol/askr/theme.txt": f"theme from {label}",
    }


def _archive(files, commit):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, value in files.items():
            data = value.encode()
            info = tarfile.TarInfo(f"scgsim-{commit}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


@dataclass
class _BuildHarness:
    """Own real temporary inputs and observations of doubled external operations."""

    root: Path
    script: Path
    sources: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    branches: dict = field(default_factory=lambda: {"develop": DEVELOP, "main": STABLE})
    render_failure: int | None = None
    missing_home: bool = False
    quarto_version: str = "1.10.18"
    renders: int = 0

    def source_export(self, files):
        """Write a real clean export for preview identity and inventory checks."""
        destination = self.root / "export"
        for name, value in files.items():
            path = destination / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(value)
        return destination

    def open_archive(self, url, *, timeout):
        """Double only the network boundary with genuine tar archive responses."""
        commit = url.rsplit("/", 1)[1]
        assert url == f"https://codeload.github.com/NCUPHY-LTLab/scgsim/tar.gz/{commit}"
        assert timeout == 60
        self.calls.append(["archive", commit])
        return io.BytesIO(_archive(self.sources[commit], commit))

    def run_command(self, args, **kwargs):
        """Double git lookup and Quarto rendering while writing observable output files."""
        assert kwargs["check"] is True
        if args[:3] == ["git", "ls-remote", "--heads"]:
            self.calls.append(["heads", *args])
            stdout = "".join(
                f"{sha}\trefs/heads/{name}\n" for name, sha in self.branches.items()
            )
        elif args == ["quarto-test", "--version"]:
            self.calls.append(["quarto-version"])
            stdout = self.quarto_version + "\n"
        else:
            assert args[:2] == ["quarto-test", "render"]
            assert args[3:] == ["--profile", "pages", "--no-execute"]
            source = Path(args[2])
            self.calls.append(["render", source.name, *args[3:]])
            index = self.renders
            self.renders += 1
            if index == self.render_failure:
                raise subprocess.CalledProcessError(19, ["quarto-test", "render"])
            rendered = source / "_site"
            rendered.mkdir()
            # Quarto writes each project's sitemap, the site-url being set; the real post-render step
            # renders the Chinese project into ``_site/zh-TW``.
            (rendered / "sitemap.xml").write_text("Doubled Quarto sitemap.\n")
            if (source / "zh-TW/_quarto.yml").is_file():
                (rendered / "zh-TW").mkdir()
                (rendered / "zh-TW/sitemap.xml").write_text("Doubled Quarto sitemap.\n")
            if not self.missing_home:
                (rendered / "index.html").write_text("Doubled Quarto home output.\n")
            observed = {
                str(path.relative_to(source)): path.read_text()
                for path in sorted(source.rglob("*"))
                if path.is_file() and "_site" not in path.parts
            }
            (rendered / "render-observation.json").write_text(
                json.dumps(observed, sort_keys=True)
            )
            stdout = ""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    def current_commit(self, args, **kwargs):
        """Double the one local Git identity lookup without changing the checkout."""
        assert args == ["git", "rev-parse", "HEAD"]
        assert kwargs == {"cwd": self.script.resolve().parents[1], "text": True}
        self.calls.append(["presentation-head"])
        return PRESENTATION + "\n"

    def invoke(self, *extra):
        """Run the actual CLI and serialize observations outside its operation catch."""
        output = self.root / "publication"
        sys.argv = [
            str(self.script),
            "--output",
            str(output),
            "--quarto",
            "quarto-test",
            *map(str, extra),
        ]
        caught = None
        try:
            runpy.run_path(str(self.script), run_name="__main__")
        except (
            OSError,
            ValueError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as error:
            caught = error
            outcome = {
                "error": type(error).__name__,
                "message": str(error).replace(str(self.root), "<case>"),
            }
        else:
            outcome = {"status": "success"}
        files = {
            path.relative_to(output).as_posix(): path.read_text()
            for path in sorted(output.rglob("*"))
            if path.is_file()
        }
        if destination := os.environ.get("DOCS_SITE_EVIDENCE"):
            evidence = Path(destination)
            evidence.mkdir(exist_ok=True, parents=True)
            value = {
                "doubles": "Network responses and Quarto/git commands only; archive extraction, config binding, file copies and final rename are real.",
                "outcome": outcome,
                "calls": self.calls,
                "files": files,
            }
            (evidence / (self.root.name + ".json")).write_text(
                json.dumps(value, indent=2, sort_keys=True) + "\n"
            )
        if caught is not None:
            raise caught
        return output


@pytest.fixture
def publisher(tmp_path, monkeypatch):
    """Use real source files with explicit network and render-command test doubles."""
    script = Path(
        os.environ.get("DOCS_SITE_SCRIPT", ROOT / "scripts/build_docs_site.py")
    )
    harness = _BuildHarness(tmp_path, script)
    harness.sources = {
        DEVELOP: _source_files("2.1.0", "development"),
        STABLE: _source_files("2.0.0", "stable"),
        PRESENTATION: _source_files("2.1.0", "presentation"),
    }
    monkeypatch.setattr(urllib.request, "urlopen", harness.open_archive)
    monkeypatch.setattr(subprocess, "run", harness.run_command)
    monkeypatch.setattr(subprocess, "check_output", harness.current_commit)
    monkeypatch.setattr(sys, "argv", [])
    rename = os.rename

    def observed_rename(source, destination):
        harness.calls.append(["rename", Path(source).name, Path(destination).name])
        return rename(source, destination)

    monkeypatch.setattr(os, "rename", observed_rename)
    return harness


def test_both_versions_render_from_their_own_sources_and_publish_after_all_renders(
    publisher,
):
    """The preview from develop and the latest release from main, each with its own presentation."""
    output = publisher.invoke()
    build = json.loads((output / "build.json").read_text())
    assert build["latest_stable"] == "/scgsim/v2.0.0/"
    assert [
        (entry["slug"], entry["label"], entry["branches"])
        for entry in build["versions"]
    ] == [
        ("preview", "Preview", ["develop"]),
        ("v2.0.0", "2.0.0", ["main"]),
    ]
    assert build["preview"] is False
    verification = ROOT / ".github/pages-assets/google76ef899619e30d2a.html"
    assert (output / verification.name).read_bytes() == verification.read_bytes()
    assert [call[1] for call in publisher.calls if call[0] == "archive"] == [
        DEVELOP,
        PRESENTATION,
        STABLE,
    ]
    assert publisher.calls[-1] == ["rename", "site", "publication"]
    assert publisher.renders == 2
    stable = json.loads((output / "v2.0.0/render-observation.json").read_text())
    assert stable["_extensions/arfiligol/askr/theme.txt"] == "theme from stable"
    assert stable["docs/legacy.qmd"] == "Original stable legacy body.\n"
    assert build["versions"][1]["presentation_commit"] == STABLE
    profile = json.loads(stable["_quarto-pages.yml"])
    assert profile["execute"] == {"enabled": False}
    assert profile["website"]["repo-branch"] == STABLE
    assert "/scgsim/v2.0.0/zh-TW/" in stable["zh-TW/_quarto.yml"]
    development = json.loads((output / "preview/render-observation.json").read_text())
    assert development["docs/current.qmd"] == "Original development current body.\n"
    for name in ("index.html", "main/index.html"):
        assert 'content="0;url=/scgsim/v2.0.0/"' in (output / name).read_text()
    assert (
        'content="0;url=/scgsim/preview/"'
        in (output / "develop/index.html").read_text()
    )
    assert "location.search + location.hash" in (output / "404.html").read_text()
    assert sorted(path.name for path in output.iterdir() if path.is_dir()) == [
        "develop",
        "main",
        "preview",
        "v2.0.0",
    ]


def test_an_unpublished_version_root_leads_to_the_same_page_of_the_latest_release(
    publisher,
):
    """An installed package links to its own version's root; once that version is gone, the latest has the page.

    A page missing below a published root leads to that root's home; aliases keep the rest of the path.
    """
    output = publisher.invoke()
    missing = (output / "404.html").read_text()
    assert _missing_page_route(missing, "/scgsim/v1.0.0/docs/start/install.html") == (
        "/scgsim/v2.0.0/docs/start/install.html"
    )
    assert (
        _missing_page_route(missing, "/scgsim/v3.0.0-dev/zh-TW/")
        == "/scgsim/v2.0.0/zh-TW/"
    )
    assert _missing_page_route(missing, "/scgsim/v2.1.0") == "/scgsim/v2.0.0/"
    assert (
        _missing_page_route(missing, "/scgsim/v2.0.0/docs/gone.html")
        == "/scgsim/v2.0.0/"
    )
    assert (
        _missing_page_route(missing, "/scgsim/develop/docs/x.html")
        == "/scgsim/preview/docs/x.html"
    )
    assert _missing_page_route(missing, "/scgsim/elsewhere.html") is None


def test_the_sitemap_index_names_the_development_and_latest_stable_sitemaps(publisher):
    """A search engine reads the index at the site's root; it leads to those two versions, in both languages."""
    output = publisher.invoke()
    index = (output / "sitemap.xml").read_text()
    locations = re.findall(r"<loc>([^<]+)</loc>", index)
    assert locations == [
        "https://ncuphy-ltlab.github.io/scgsim/preview/sitemap.xml",
        "https://ncuphy-ltlab.github.io/scgsim/preview/zh-TW/sitemap.xml",
        "https://ncuphy-ltlab.github.io/scgsim/v2.0.0/sitemap.xml",
        "https://ncuphy-ltlab.github.io/scgsim/v2.0.0/zh-TW/sitemap.xml",
    ]
    for location in locations:
        assert (
            output / location.removeprefix("https://ncuphy-ltlab.github.io/scgsim/")
        ).is_file()
    assert index.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<sitemapindex ')


def test_every_page_menu_leads_to_the_published_versions(publisher):
    """Each language project of each version carries the publisher's menu, when rendered and beside its pages.

    Askr reads a menu root against the folder that holds the menu, the project's own root, so each root
    must lead from there to that version in the same language, or to its English pages when the version
    has no Chinese project. The menu holds the preview and the latest release, the preview labelled in
    the project's language. The source's own menu, with its local preview entry, is replaced.
    """
    for name in ("zh-TW/_quarto.yml", "zh-TW/index.qmd"):
        del publisher.sources[STABLE][name]
    for source in publisher.sources.values():
        source["askr-versions.json"] = (
            '{"versions": [{"label": "Preview", "root": "/"}]}'
        )
    output = publisher.invoke()
    site = "https://ncuphy-ltlab.github.io/scgsim/"
    expected = {
        "": {"Preview": "preview/", "2.0.0": "v2.0.0/"},
        "zh-TW/": {"預覽": "preview/zh-TW/", "2.0.0": "v2.0.0/"},
    }
    projects = [("preview", ""), ("preview", "zh-TW/"), ("v2.0.0", "")]
    for slug, language in projects:
        menu = json.loads((output / slug / language / "askr-versions.json").read_text())
        rendered = json.loads((output / slug / "render-observation.json").read_text())
        assert json.loads(rendered[language + "askr-versions.json"]) == menu
        folder = site + slug + "/" + language
        assert {
            item["label"]: urllib.parse.urljoin(folder, item["root"])
            for item in menu["versions"]
        } == {label: site + root for label, root in expected[language].items()}
        assert [item["label"] for item in menu["versions"] if item.get("latest")] == [
            "2.0.0"
        ]
    assert not (output / "v2.0.0/zh-TW").exists()


def _missing_page_route(missing_page, path):
    """Where the missing page's script sends ``path``: the first alias it is in, else its version root,
    else, below an unpublished version's root, the same path below the latest release."""
    routes = json.loads(re.search(r"const routes=(\{.*?\});", missing_page, re.S)[1])

    def within(root):
        return path == root[:-1] or path.startswith(root)

    alias = next((alias for alias in routes["aliases"] if within(alias)), None)
    if alias:
        return routes["aliases"][alias] + path[len(alias) :]
    root = next((root for root in routes["roots"] if within(root)), None)
    version = re.match(routes["unpublished"], path)
    if root is None and version:
        return routes["latest"] + path[version.end() :]
    return root


def test_a_moved_folder_routes_its_old_files_to_the_new_folder(publisher):
    """A chart beside a moved page keeps its name in the page's new folder; its old URL is routed there.

    Only versions that moved the folder get the route. A page of the folder merged into another page of the
    same new folder does not stop the move; a folder that only a renamed page left gets none.
    """
    moved = "---\ntitle: Moved\naliases:\n  - ../../old/moved.html\n---\n"
    merged = "---\ntitle: Merged\naliases:\n  - ../../old/merged-away.html\n---\n"
    renamed = "---\ntitle: Renamed\naliases:\n  - ../../kept/before.html\n---\n"
    for commit in (DEVELOP, PRESENTATION):
        publisher.sources[commit] |= {
            "docs/area/new/moved.qmd": moved,
            "docs/area/new/receiver.qmd": merged,
            "docs/area/new/chart.html": "<p>chart</p>\n",
            "docs/area/other/after.qmd": renamed,
        }

    output = publisher.invoke()
    missing = (output / "404.html").read_text()
    root = "/scgsim/preview/"
    assert (
        _missing_page_route(missing, root + "docs/old/chart.html")
        == root + "docs/area/new/chart.html"
    )
    assert _missing_page_route(missing, root + "docs/kept/figure.svg") == root
    assert (
        _missing_page_route(missing, "/scgsim/v2.0.0/docs/old/chart.html")
        == "/scgsim/v2.0.0/"
    )
    assert not (output / "preview/docs/old").exists()


def test_preview_binds_inventory_without_published_commit_attribution(publisher):
    """A clean export has its own content and presentation inventory identity."""
    source = publisher.source_export(_source_files("2.1.0", "candidate"))
    inventory = {
        path.relative_to(source).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(source.rglob("*"))
        if path.is_file()
    }
    digest = hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    output = publisher.invoke(
        "--candidate-source", source, "--presentation-commit", PRESENTATION
    )
    manifest = json.loads((output / "build.json").read_text())
    assert manifest["preview"] is True
    assert not (output / "google76ef899619e30d2a.html").exists()
    assert manifest["presentation_export_sha256"] == digest
    candidate = manifest["versions"][0]
    assert candidate["candidate_inventory"] == inventory
    assert candidate["candidate_export_sha256"] == digest
    assert "content_commit" not in candidate
    assert "presentation_commit" not in manifest
    assert [call[1] for call in publisher.calls if call[0] == "archive"] == [STABLE]
    observed = json.loads((output / "preview/render-observation.json").read_text())
    assert "repo-actions: [issue]" in observed["_quarto.yml"]
    assert "repo-branch" not in json.loads(observed["_quarto-pages.yml"])["website"]
    assert not (source / "_quarto-pages.yml").exists()


@pytest.mark.parametrize("failed_render", (0, 1))
def test_render_failure_never_exposes_partial_publication(publisher, failed_render):
    """A failed required version leaves no combined output or staging directory."""
    publisher.render_failure = failed_render
    with pytest.raises(subprocess.CalledProcessError):
        publisher.invoke()
    assert not (publisher.root / "publication").exists()
    assert not list(publisher.root.glob("scgsim-pages-*"))
    assert all(call[0] != "rename" for call in publisher.calls)


@pytest.mark.parametrize("first_error", ("quarto", "output"))
def test_tool_and_output_failure_priority(publisher, first_error):
    """The Quarto version fails before an existing output, and both before any download."""
    (publisher.root / "publication").mkdir()
    if first_error == "quarto":
        publisher.quarto_version = "0"
    expected = {"quarto": RuntimeError, "output": FileExistsError}
    with pytest.raises(expected[first_error]):
        publisher.invoke()
    assert not any(call[0] == "archive" for call in publisher.calls)


@pytest.mark.parametrize("forbidden", (".git", "_site", ".quarto", "symlink"))
def test_candidate_must_be_a_clean_export(publisher, forbidden):
    """Preview identity rejects checkout, render and symbolic-link source exports."""
    source = publisher.source_export(_source_files("2.1.0", "candidate"))
    if forbidden == "symlink":
        (source / "linked").symlink_to(source / "index.qmd")
    else:
        (source / forbidden).mkdir()
    with pytest.raises(ValueError, match="candidate"):
        publisher.invoke("--candidate-source", source)
    assert not any(call[0] == "archive" for call in publisher.calls)


@pytest.mark.parametrize("version", ["2.0.0rc1", "2.0.0.dev3", "2.0"])
def test_a_main_without_a_release_fails_before_any_render(publisher, version):
    """The latest release must be one: main with any other version stops the build."""
    publisher.sources[STABLE] = _source_files(version, "stable")
    with pytest.raises(ValueError, match="unsupported documentation package version"):
        publisher.invoke()
    assert publisher.renders == 0
    assert not (publisher.root / "publication").exists()


@pytest.mark.parametrize("branch", ["develop", "main"])
def test_both_branches_are_required(publisher, branch):
    """The site is the preview and the latest release; without either branch nothing is built."""
    del publisher.branches[branch]
    with pytest.raises(RuntimeError, match=f"remote {branch} branch is missing"):
        publisher.invoke()
    assert not any(call[0] == "archive" for call in publisher.calls)


def test_missing_home_page_is_a_render_failure(publisher):
    """A zero command exit without its required home page never publishes output."""
    publisher.missing_home = True
    with pytest.raises(RuntimeError, match="render did not produce its home page"):
        publisher.invoke()
    assert publisher.renders == 1
    assert not (publisher.root / "publication").exists()


@pytest.mark.parametrize("profile", ("_quarto-pages.yml", "zh-TW/_quarto-pages.yml"))
def test_source_owned_pages_profile_remains_an_error(publisher, profile):
    """Publisher profiles must not replace an existing source-owned profile."""
    source = publisher.source_export(
        {**_source_files("2.1.0", "candidate"), profile: "original profile\n"}
    )
    with pytest.raises(
        RuntimeError, match="source already owns the Pages profile name"
    ):
        publisher.invoke("--candidate-source", source)
    assert publisher.renders == 0
    assert not (publisher.root / "publication").exists()


def test_build_metadata_records_the_askr_of_each_version(publisher):
    """Each version renders with the copy of Askr it holds, so each has the version that copy states."""
    publisher.sources = {
        DEVELOP: _source_files("2.1.0", "development", askr="0.23.1"),
        STABLE: _source_files("2.0.0", "stable", askr="0.14.0"),
        PRESENTATION: _source_files("2.1.0", "presentation", askr="0.18.0"),
    }
    output = publisher.invoke()
    versions = json.loads((output / "build.json").read_text())["versions"]
    assert {version["slug"]: version["askr_version"] for version in versions} == {
        "preview": "0.23.1",
        "v2.0.0": "0.14.0",
    }


def test_every_workflow_installs_the_quarto_the_publisher_requires():
    """One action installs it, at the publisher's version, so a render before a merge and Pages cannot differ."""
    github = ROOT / ".github"
    installers = {
        path.relative_to(github).as_posix()
        for path in github.rglob("*.yml")
        if "quarto-dev/quarto-actions" in path.read_text()
    }
    assert installers == {"actions/quarto/action.yml"}

    action = (github / "actions/quarto/action.yml").read_text()
    read_version = re.search(r'version="\$\((sed .*)\)"$', action, re.MULTILINE)
    assert read_version is not None
    found = subprocess.run(
        ["bash", "-c", read_version[1]],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    publisher = runpy.run_path(str(ROOT / "scripts/build_docs_site.py"))
    assert found.strip() == publisher["QUARTO_VERSION"]
