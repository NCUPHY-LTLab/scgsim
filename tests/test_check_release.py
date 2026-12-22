"""The release check refuses a change that ships without the release the rules require.

Each case builds a small Git repository with the files the check reads: the
version in ``pyproject.toml`` and its copies, ``CHANGELOG.md`` and a contract in
``src/``. ``develop`` holds release 4.0.0, tagged ``v4.0.0``; a branch then
makes one change and the check runs against ``develop``, as CI runs it on a pull
request. The cases are the acceptance cases of #368.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.check_release import Problem, check, release_notes

CONTRACT = (
    '"""Run folder contract."""\n\n'
    'RESULT_SCHEMA = "scgsim.palace.result.v1"\n'
    "INDEX_MAP_SCHEMA_VERSION = 1\n"
    'RECORD = {"schema_version": 1, "ports": []}\n'
)


def _pyproject(version: str, dependencies: str = '"numpy>=2"') -> str:
    return (
        '[build-system]\nrequires = ["setuptools>=77"]\n\n'
        f'[project]\nname = "scgsim"\nversion = "{version}"\n'
        f"dependencies = [{dependencies}]\n\n"
        '[dependency-groups]\ntest = ["pytest"]\n'
    )


def _section(version: str, category: str) -> str:
    return f"## {version}\n\n### {category}\n\n- A change.\n\n"


def _files(version: str) -> dict[str, str]:
    """Every file the check reads, stating ``version`` everywhere."""
    install = (
        f"uv add 'scgsim @ git+https://github.com/NCUPHY-LTLab/scgsim.git@v{version}'\n"
    )
    return {
        "pyproject.toml": _pyproject(version),
        "uv.lock": f'[[package]]\nname = "scgsim"\nversion = "{version}"\nsource = {{ editable = "." }}\n',
        "_variables.yml": f"version: {version}\n",
        "zh-TW/_variables.yml": f"version: {version}\n",
        "README.md": f"# SCGSim\n\nInstall SCGSim `{version}`:\n\n{install}",
        "zh-TW/README.md": f"# SCGSim\n\n安裝 SCGSim `{version}`：\n\n{install}",
        "CHANGELOG.md": "# Changelog\n\nIntro.\n\n" + _section(version, "Breaking"),
        "docs/guide.qmd": "Install with `{{< var version >}}`.\n",
        "docs/contribute/index.qmd": "Contributor page.\n",
        "src/scgsim/contracts.py": CONTRACT,
        "tests/test_contracts.py": "def test_nothing():\n    pass\n",
    }


class Repository:
    """A Git repository whose ``develop`` holds release 4.0.0, on a branch for one change."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "--quiet", "--initial-branch", "develop")
        self.write(_files("4.0.0"))
        self.commit("Release 4.0.0")
        self.git("tag", "v4.0.0")
        self.git("checkout", "--quiet", "-b", "change")

    def git(self, *arguments: str) -> str:
        """Run git in the repository and return its output."""
        return subprocess.run(
            [
                "git",
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.invalid",
                *arguments,
            ],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def write(self, files: dict[str, str]) -> None:
        """Write ``files`` (path to text) and stage them."""
        for path, text in files.items():
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            (self.root / path).write_text(text, encoding="utf-8")
        self.git("add", "--all")

    def commit(self, message: str) -> None:
        """Commit what is staged."""
        self.git("commit", "--quiet", "--allow-empty", "-m", message)

    def release(self, version: str, category: str) -> None:
        """Raise the version everywhere and add its CHANGELOG section above the others."""
        files = _files(version)
        changelog = (self.root / "CHANGELOG.md").read_text(encoding="utf-8")
        intro, sections = changelog.split("## ", 1)
        files["CHANGELOG.md"] = intro + _section(version, category) + "## " + sections
        files.pop("src/scgsim/contracts.py")
        self.write(files)

    def problems(self) -> list[str]:
        """The check's problems for this change into ``develop``, as printed."""
        return [str(problem) for problem in check(self.root, "develop")]


@pytest.fixture
def repository(tmp_path: Path) -> Repository:
    """A repository on its change branch."""
    return Repository(tmp_path)


def test_a_release_that_follows_the_rules_passes(repository):
    """The reference case: a fix to src/ released as 4.0.1 under Fixed."""
    repository.write({"src/scgsim/fix.py": '"""A fix."""\n'})
    repository.release("4.0.1", "Fixed")
    assert repository.problems() == []


@pytest.mark.parametrize(
    ("path", "lines"),
    [
        ("uv.lock", [3]),
        ("_variables.yml", [1]),
        ("zh-TW/_variables.yml", [1]),
        ("README.md", [3, 5]),
        ("zh-TW/README.md", [3, 5]),
    ],
)
def test_a_stale_copy_of_the_version_fails_at_its_place(repository, path, lines):
    """Release 4.0.1 that leaves one file at 4.0.0 is refused at each line that states it."""
    repository.write({"src/scgsim/fix.py": '"""A fix."""\n'})
    repository.release("4.0.1", "Fixed")
    repository.write({path: _files("4.0.0")[path]})
    problems = repository.problems()
    assert [problem.split(": ", 1)[0] for problem in problems] == [
        f"{path}:{line}" for line in lines
    ]
    assert all(
        ": states version 4.0.0, but pyproject.toml says 4.0.1" in problem
        for problem in problems
    )


def test_an_install_command_in_any_page_must_name_the_current_version(repository):
    """A page that writes the install tag out, instead of the Quarto variable, is a copy too."""
    pin = "git+https://github.com/NCUPHY-LTLab/scgsim.git@v3.0.0"
    repository.write({"docs/contribute/old.qmd": f"Intro.\n\n{pin}\n"})
    assert repository.problems() == [
        "docs/contribute/old.qmd:3: states version 3.0.0, but pyproject.toml says 4.0.0"
    ]


def test_a_change_to_src_without_a_new_version_fails(repository):
    """A change to src/ ships, so it must raise the version."""
    repository.write({"src/scgsim/fix.py": '"""A fix."""\n'})
    assert repository.problems() == [
        "pyproject.toml:6: version 4.0.0 must be above 4.0.0, the version of develop, "
        "because it changes src/scgsim/fix.py, which ships; raise it and add a "
        "CHANGELOG.md section"
    ]


def test_a_category_that_does_not_match_the_raised_number_fails(repository):
    """An Added change raises the middle number, so 4.0.1 under Added is refused."""
    repository.write({"src/scgsim/feature.py": '"""A feature."""\n'})
    repository.release("4.0.1", "Added")
    assert repository.problems() == [
        "CHANGELOG.md:5: 4.0.1 follows 4.0.0 with a Added change, which raises the "
        "middle number: expected 4.1.0"
    ]


def test_the_most_severe_category_decides(repository):
    """A section with Added and Fixed is a minor release."""
    repository.write({"src/scgsim/feature.py": '"""A feature."""\n'})
    repository.release("4.1.0", "Added")
    changelog = repository.root / "CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    changelog.write_text(
        text.replace("- A change.\n", "- A change.\n\n### Fixed\n\n- A fix.\n", 1)
    )
    repository.git("add", "--all")
    assert repository.problems() == []


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_contracts.py",
        "docs/contribute/index.qmd",
        ".github/workflows/ci.yml",
    ],
)
def test_tests_ci_and_contributor_pages_need_no_new_version(repository, path):
    """These go out with the next release without being one."""
    repository.write({path: "changed\n"})
    assert repository.problems() == []


@pytest.mark.parametrize(
    ("source", "destination"),
    [
        ("src/scgsim/contracts.py", "tests/contracts.py"),
        ("docs/guide.qmd", "docs/contribute/guide.qmd"),
    ],
)
def test_moving_a_shipped_file_out_of_what_ships_is_a_release(
    repository, source, destination
):
    """The installed package loses the file, so the move ships even though its new place does not."""
    repository.git("mv", source, destination)
    problems = repository.problems()
    assert len(problems) == 1
    assert problems[0].startswith(
        f"pyproject.toml:6: version 4.0.0 must be above 4.0.0, the version of develop, "
        f"because it changes {source}, which ships"
    )


def test_a_development_setting_of_pyproject_needs_no_new_version(repository):
    """A dependency group configures development only."""
    text = (repository.root / "pyproject.toml").read_text(encoding="utf-8")
    repository.write(
        {"pyproject.toml": text.replace('["pytest"]', '["pytest", "hypothesis"]')}
    )
    assert repository.problems() == []


def test_a_package_dependency_ships(repository):
    """The ``[project]`` table is what the package is built from."""
    repository.write({"pyproject.toml": _pyproject("4.0.0", '"numpy>=2", "plotly>=6"')})
    assert repository.problems()[0].startswith(
        "pyproject.toml:6: version 4.0.0 must be above 4.0.0, the version of develop, "
        "because it changes pyproject.toml"
    )


@pytest.mark.parametrize(
    ("before", "after", "line"),
    [
        ('"scgsim.palace.result.v1"', '"scgsim.palace.result.v2"', 3),
        ("INDEX_MAP_SCHEMA_VERSION = 1", "INDEX_MAP_SCHEMA_VERSION = 2", 4),
        ('"schema_version": 1', '"schema_version": 2', 5),
    ],
)
def test_a_contract_version_change_without_a_major_release_fails(
    repository, before, after, line
):
    """A raised contract version refuses earlier files, so 4.1.0 under Added is not enough."""
    repository.release("4.1.0", "Added")
    repository.write({"src/scgsim/contracts.py": CONTRACT.replace(before, after)})
    problems = repository.problems()
    assert len(problems) == 1
    assert problems[0].startswith(f"src/scgsim/contracts.py:{line}: contract ")
    assert " goes from version 1 to 2; " in problems[0]
    assert problems[0].endswith("Breaking release: raise the first number above 4")


def test_a_dict_contract_that_changes_its_fields_and_version_fails(repository):
    """A format change that adds a field and raises its version is still the same contract."""
    repository.release("4.0.1", "Fixed")
    repository.write(
        {
            "src/scgsim/contracts.py": CONTRACT.replace(
                '{"schema_version": 1, "ports": []}',
                '{"schema_version": 2, "ports": [], "units": "um"}',
            )
        }
    )
    problems = repository.problems()
    assert len(problems) == 1
    assert problems[0].startswith(
        "src/scgsim/contracts.py:5: contract src/scgsim/contracts.py:[schema_version] "
        "goes from version 1 to 2; "
    )


def test_a_contract_version_change_in_a_major_release_passes(repository):
    """5.0.0 under Breaking may raise a contract version."""
    repository.release("5.0.0", "Breaking")
    repository.write(
        {"src/scgsim/contracts.py": CONTRACT.replace(".result.v1", ".result.v2")}
    )
    assert repository.problems() == []


def test_a_new_contract_is_not_a_change(repository):
    """A contract declared for the first time refuses no earlier file."""
    repository.release("4.1.0", "Added")
    repository.write(
        {
            "src/scgsim/contracts.py": CONTRACT
            + 'FIELD_SCHEMA = "scgsim.palace.field.v1"\n'
        }
    )
    assert repository.problems() == []


def test_a_contract_moved_to_another_file_is_not_a_change(repository):
    """A refactor that moves a contract constant keeps its name and its version."""
    repository.release("4.0.1", "Fixed")
    repository.write(
        {
            "src/scgsim/contracts.py": CONTRACT.replace(
                "INDEX_MAP_SCHEMA_VERSION = 1\n", ""
            ),
            "src/scgsim/index_map.py": '"""Index map."""\n\nINDEX_MAP_SCHEMA_VERSION = 1\n',
        }
    )
    assert repository.problems() == []


def test_the_version_must_be_above_the_latest_tag(repository):
    """A tag already made for 4.0.1 elsewhere leaves 4.0.1 taken."""
    repository.git("tag", "v4.0.1", "develop")
    repository.write({"src/scgsim/fix.py": '"""A fix."""\n'})
    repository.release("4.0.1", "Fixed")
    assert repository.problems() == [
        "pyproject.toml:6: version 4.0.1 must be above the latest tag v4.0.1"
    ]


def test_a_prerelease_version_is_refused(repository):
    """Releases are continuous: no release candidate or development version."""
    repository.write({"pyproject.toml": _pyproject("4.1.0rc1")})
    assert check(repository.root) == [
        Problem("pyproject.toml", 6, "version 4.1.0rc1 is not MAJOR.MINOR.PATCH")
    ]


@pytest.mark.parametrize(
    ("change", "refused_lines"),
    [
        ("- See [Upgrade](docs/guides/upgrade.qmd).", [0]),
        ("- See\n  [Upgrade](docs/guides/upgrade.qmd).", [1]),
        ("- Ends in `\n- See [Upgrade](upgrade.qmd).\n- Ends in `", [1]),
        ("- See [Upgrade][guide].\n\n[guide]: docs/guides/upgrade.qmd", [2]),
        ("- See [Upgrade].\n- [Upgrade]: docs/guides/upgrade.qmd", [1]),
        ("- See [Upgrade][the guide].\n\n[the\n  guide]: upgrade.qmd", [3]),
        ("- See [Upgrade](\n  docs/guides/upgrade.qmd).", [0]),
        ("- See [Upgrade](https://).", [0]),
        ("- See [Upgrade](https://docs@/upgrade.html).", [0]),
        ("- See [Upgrade](https://docs/upgrade.html).", [0]),
        ("- See [Upgrade](https://256.0.0.1/upgrade.html).", [0]),
        ("- See [Upgrade](https://example.org:port/upgrade.html).", [0]),
        ("- See [Upgrade](https://example.org:65536/upgrade.html).", [0]),
        ("- See [Upgrade](https://example..org/upgrade.html).", [0]),
        ("- See [Upgrade](https://xn--a.org/upgrade.html).", [0]),
        ("- See [Upgrade](https://name@example.org/upgrade.html).", [0]),
        ("- See [One](https://example.org/) and [two](upgrade.qmd).", [0]),
        ("- See [Upgrade](https://example.org/upgrade.html>).", [0]),
        ("- See [Upgrade](https://example.org/upgrade.html", [0]),
        ("- See [Upgrade](<https://example.org/upgrade.html>).", [0]),
        ('- See [Upgrade](https://example.org/ "Upgrade").', [0]),
        ("- See <https://>.", [0]),
        ("- See <https:upgrade.html>.", [0]),
        ("- See https://docs/upgrade.html.", [0]),
        ("- See www.docs.", [0]),
        ("- ![Mesh](docs/mesh.png)", [0]),
        ('- <img src="docs/mesh.png">', [0]),
        ('- See <a href="docs/guides/upgrade.qmd">Upgrade</a>.', [0]),
        ('- See <A\n  href="docs/guides/upgrade.qmd">Upgrade</A>.', [0]),
        ("- See [Upgrade](https://example.org/upgrade.html).", []),
        ("- See [Upgrade](https://example.org:443/upgrade.html).", []),
        ("- See [Upgrade](https://example.org).", []),
        ("- [One](https://example.org/a_b) and [two](https://example.org/#c).", []),
        ("- `matrix[row][column]` and `MA::<conductor>` are not links.", []),
    ],
)
def test_a_link_that_a_release_cannot_open_fails_at_its_line(
    repository, change, refused_lines
):
    """A section is also the text of its GitHub Release, where only a full URL opens."""
    repository.write({"src/scgsim/fix.py": '"""A fix."""\n'})
    repository.release("4.0.1", "Fixed")
    text = (repository.root / "CHANGELOG.md").read_text(encoding="utf-8")
    first = text[: text.index("- A change.")].count("\n") + 1
    repository.write({"CHANGELOG.md": text.replace("- A change.", change, 1)})
    assert repository.problems() == [
        f"CHANGELOG.md:{first + line}: write a link here as [text](https://...), "
        "the only form that opens in the GitHub Release"
        for line in refused_lines
    ]


def test_release_notes_are_the_section_with_its_lines_joined(repository):
    """A Release shows each line break, so a wrapped list item is joined."""
    repository.release("4.0.1", "Fixed")
    changelog = repository.root / "CHANGELOG.md"
    text = changelog.read_text(encoding="utf-8")
    changelog.write_text(text.replace("- A change.", "- A change\n  wrapped.", 1))
    assert (
        release_notes(repository.root, "4.0.1") == "### Fixed\n\n- A change wrapped.\n"
    )


def test_release_notes_join_an_untagged_lower_section(repository):
    """4.0.1 merged and 4.1.0 after it, promoted together: 4.1.0's notes carry both."""
    repository.release("4.0.1", "Fixed")
    repository.release("4.1.0", "Added")
    assert release_notes(repository.root, "4.1.0") == (
        "## 4.1.0\n\n### Added\n\n- A change.\n\n## 4.0.1\n\n### Fixed\n\n- A change.\n"
    )
    assert release_notes(repository.root, "4.2.0") is None
