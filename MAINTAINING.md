# Maintaining SCGSim

This is the maintainer guide: what each CI job checks, how the documentation
site is built and published, and how the generated pages are refreshed. The
contributor pages, in reading order, and the commands that check a change
before a pull request are on
[Contribute to SCGSim](docs/contribute/index.qmd).<a id="implementation-and-project-references"></a>

- [Sources and generated output](#sources-and-generated-output)
- [Source ownership](#source-ownership)
- [Writing documentation](#writing-documentation)
- [Native presentation](#native-presentation)
- [Documentation builds](#documentation-builds)
- [Bilingual authoring](#bilingual-authoring)
- [Generated API references](#generated-api-references) and the [generated code map](#generated-code-map)
- [Releases](#releases)
- [CI jobs](#ci-jobs)
- [Fix pull requests](#fix-pull-requests)

## Sources and generated output

`src/scgsim/` owns reusable product code. `docs/` and the READMEs own authored
explanations; `_quarto.yml` and `zh-TW/_quarto.yml` own site navigation and
execution settings. `scripts/` owns build and version tools; `tests/` owns the
maintained package tests; `CHANGELOG.md` owns what each release changed. Generated HTML, search indexes and the packaged
knowledge bundle are derived output. Public component sources and executable
notebooks belong to OrcaPen SC PDK.

## Source ownership

Palace and AEDT backend implementations, their tests and their technical
documentation are separate source responsibilities, as
[AGENTS.md](AGENTS.md) describes. Native solver observations and result
interpretation stay within their stated technical boundaries. Coordination
and delivery follow [AGENTS.md](AGENTS.md) and the shared `$github-flow`;
a major architecture, cross-package contract or system-wide proposal goes
through that same process.<a id="larger-proposals-across-projects"></a>

## Writing documentation

Follow [DOCS_STYLE.md](DOCS_STYLE.md) for SCGSim's sources, packaging fields,
writing rules and terminology. The shared
[docs-design Skill](https://github.com/arfiligol/agent-skills/blob/main/docs-design/SKILL.md)
owns reader principles; the
[quarto-docs Skill](https://github.com/arfiligol/agent-skills/blob/main/quarto-docs/SKILL.md)
and its Askr adoption reference own site implementation and theme consumption.

## Native presentation

The site uses the complete upstream Askr extension without local CSS or JS.
The copy in `_extensions/` is an Askr release, unchanged; its `_extension.yml`
states its version and the Quarto range it supports. The Quarto version of the
Pages build is `QUARTO_VERSION` of `scripts/build_docs_site.py`. To move to
another release:

1. Run `quarto add arfiligol/askr@v<version> --no-prompt` at the repository root.
2. Stage it with `git add --force _extensions`, so that no ignore rule leaves a
   file out, and compare the staged files with the release's `_extensions/`. A
   missing file can go unnoticed, because the site does not use every format.
3. Look at the built site in both languages: navigation, the language menu and
   the version menu.
4. Write in the pull request which release it is, that the files are the same,
   and the `docs-smoke` run that built the site.

Use native Quarto structures for tables, callouts and navigation; keep source
identity separate from generated presentation identity.

## Documentation builds

The site holds two versions: the latest release, from `main`, at
`v<version>/`, and the preview, from `develop`, at `preview/`. Each installed
package carries its own version's pages, so no earlier version is kept.
`scripts/build_docs_site.py` freezes both source revisions, renders clean
snapshots with code execution disabled and assembles the combined site; each
version renders with its own presentation.

The root and `/main/` lead to the latest release, `/develop/` to the preview.
The missing page sends a path below the root of any other version, such as a
link from an installed earlier version or from an unreleased one, to the same
path below the latest release. Changing version keeps the current page where
it exists, otherwise opens that version's home. The menu is the same on both
versions: the publisher writes it (`askr-versions.json`) for each language
project, before rendering and beside the rendered pages, and each root in it is
relative to that project's folder, as Askr reads it. The committed
`askr-versions.json` files serve a local preview only. Package version, content
revision, presentation revision, Askr version and branch are separate fields
in the generated build records.

`docs-smoke` builds a pull request before the merge, with the action Pages uses
(`.github/actions/documentation-site`) and as Pages will build it afterwards:
the merge commit GitHub made stands for the head of `develop`, so it becomes
the `preview/`, and in a promotion for the head of `main`, so it becomes the new
`v<version>/`. It does so for every pull request that is not a Draft, a change
of prose only included; one into another branch counts as one into `develop`.
The code cells of the pages are not executed; the render hook of `_quarto.yml`,
`scripts/build_bilingual_docs.py`, is.

The publisher downloads its sources from GitHub, so it builds only commits that
are pushed: `python scripts/build_docs_site.py --merge develop <commit>
--output <folder>` builds one of them as the preview. For local changes, render
the project itself with `quarto preview`.

A run checks a pull request together with its base as it was at that moment.
When the base moves on, or the pull request gets another base, no check starts:
push to it when the two may not fit together.

The Documentation Pages workflow builds on pushes to `develop` and `main` and
on manual dispatch; pull requests do not publish. Each deployment replaces the
whole site. A failed required render prevents publication and leaves the last
deployed site in place. Check a change to the publisher with
`tests/test_docs_site_build.py` and `tests/test_documentation_links.py`.

## Bilingual authoring

The root Quarto project owns the English site; `zh-TW/` owns the Traditional
Chinese site, with the same page paths. Each project has its own navigation
and search index, and Askr's language selector links the two homes. Keep page
anchors, code, units and scientific meaning aligned when you translate.

`quarto render --no-execute` at the repository root renders the English site.
Its post-render step, `scripts/build_bilingual_docs.py`, copies the shared
Askr extension, `docs/assets/` and `docs/images/` into `zh-TW/`, renders the
Chinese project into `_site/zh-TW/` (with the `pages` profile when
`zh-TW/_quarto-pages.yml` exists) and writes the redirects of pages whose
sections moved (`SPLIT_PAGES`). The staged copies are derived, not a second
editable theme. No notebook cell and no solver runs. The root project's render
list excludes `zh-TW/**`. Serve the combined site statically so that each
language keeps its own navigation and search, and open `/` and `/zh-TW/`:

```bash
python3 -m http.server 4321 --bind 127.0.0.1 --directory _site
```

## Generated API references

Edit the authored usage Markdown under `docs/reference/api/` and
`zh-TW/docs/reference/api/`, or the owning public Python declarations, then
refresh and check the derived references:

```bash
python scripts/generate_knowledge_reference.py
python scripts/generate_knowledge_reference.py --check
```

The committed QMD pages are derived output. The fast tests check that they
are fresh; package builds copy them into the offline knowledge bundle without
importing SCGSim or starting a solver.

<a id="generated-pages"></a>

## Generated code map

The stage tables of the [code map](docs/contribute/code-map.qmd)
(`docs/contribute/_code-map-stages.md` and its Chinese copy) are generated from
the docstrings of the package folders. To change a row, edit the folder's
`__init__.py` docstring, translate the changed text in
`scripts/code_map_zh_tw.toml`, and run:

```bash
python scripts/generate_code_map.py
python scripts/generate_code_map.py --check
```

The order of the rows is stated once, in `AREAS` of that script, and each
entry of the translation file records the English it translates. The script
refuses a package folder `AREAS` does not list, a stage whose docstring lacks
one of the lines `In:`, `Out:` and `Next:`, a folder without a translation
entry, an entry for a folder that is gone, and an entry whose recorded English
is no longer the docstring's text; that refusal prints the new English to
record and translate. `tests/test_code_map.py` fails while the tables differ
from the docstrings and their translations.

## Releases

SCGSim is released continuously: every fix and every new feature is a
release, with no release candidates. The Human's standing authorization for
the Lead to release is in [AGENTS.md](AGENTS.md#releases).

**The version.** `pyproject.toml` is its one source, and it is
`MAJOR.MINOR.PATCH`. `scripts/check_release.py` compares every other copy with
it: the `scgsim` entry of `uv.lock` (`uv lock` updates it); `version` in
`_variables.yml` and `zh-TW/_variables.yml`, which the Quarto pages read as
`{{< var version >}}`; the sentence "SCGSim `<version>`" of each README; and
every install tag `scgsim.git@v<version>` in a tracked Markdown, QMD or YAML
file except `CHANGELOG.md`; a page that must install an earlier version pins
its commit instead. The READMEs state the version itself because GitHub shows
them without Quarto. The package build (`build_backend.py`) writes the version
into the pages it installs, which are read without Quarto too, and refuses any
other Quarto variable.

**Which change is a release.** A pull request that changes what ships raises
the version and adds its section to `CHANGELOG.md`. What ships is `src/`; the
user pages (`docs/` and `zh-TW/docs/`, except `contribute/`); the READMEs, the
home pages and `_variables.yml`; the package build inputs (`build_backend.py`,
`MANIFEST.in` and the licence files); and the `[build-system]`, `[project]`
and `[tool.setuptools]` tables of `pyproject.toml`. `SHIPPED` in the script is
that list; moving a file out of it changes what ships too. A pull request that changes only tests, CI, tooling, contributor
pages or development settings is not a release; its change goes out with the
next one.

**CHANGELOG.md.** Each release has a section `## X.Y.Z`, newest first, with up
to three headings, `### Breaking`, `### Added` and `### Fixed`, each a list.
The most severe heading decides which number rises from the section below:
Breaking the first, Added the middle, Fixed the last, and the numbers after it
go to 0. The section, from its first line to its last item, is the notes of its
GitHub Release, so write its links as full URLs; for a documentation page, this
version's: `https://ncuphy-ltlab.github.io/scgsim/v<version>/docs/...`.

**Name what other software holds or reads.** A platform that runs SCGSim's
programs on other computers admits them by SHA-256 and reads SCGSim's files by
field, so it has to learn of a change from `CHANGELOG.md`. Write one line, with
the name, when a release changes one of these:

- a program a run folder carries: `metadata/node_check.py`,
  `metadata/record_palace_return.py` or `metadata/run_palace_until_converged.py`.
  `scripts/carried_programs.json` holds the SHA-256 of each. A test fails until
  it has the new one, and `scripts/check_release.py` until the release's section
  has the changed program's path, in backticks. The pull request into `develop`
  is where this is checked, release by release;
- the fields of an input package's `input_package.json`;
- the fields of a returned receipt, or what a status or an exit code means;
- the fields of a result summary.

**A changed contract is Breaking.** A result or run contract states its version
in `src/` in one of three forms: a string `<name>.v<N>` (or
`scgsim.<name>/<N>`), a module constant whose name ends in `SCHEMA_VERSION` or
`SCHEMA_NUMBER`, or a `"...schema_version": <N>` entry of a dict literal. A
pull request that changes the versions a contract states, one the base
declares too, makes files written before unreadable, so its release raises
the first number. A contract named for the first time is new, and one no
longer named was moved, renamed or removed; neither is a version change.
Declare a new contract version in one of these forms, or the check cannot see
it.

The `release-check` CI job runs the check on every pull request into `develop`
and `main`, and prints each problem as `path:line: message`. Run it before a
pull request; it reads tracked files, so `git add` a new one first:

```bash
python scripts/check_release.py --base origin/develop
```

Without `--base` it checks only the copies and `CHANGELOG.md`.

**The flow.**

1. A fix or feature pull request, with its version and `CHANGELOG.md` section,
   merges into `develop`.
2. The Lead opens the `develop` → `main` promotion pull request and merges it
   with a merge commit, never a squash: a squashed promotion leaves `main` with
   a commit `develop` lacks, and the next promotion conflicts.
3. On that push to `main`, the Release workflow (`.github/workflows/release.yml`)
   finds a version without its tag. It builds the wheel from the commit,
   installs it in a clean environment, imports it and checks that the packaged
   documentation is this version's; then it makes the tag `v<version>` and the
   GitHub Release, whose notes come from `CHANGELOG.md` and which carries the
   [files that were checked](#install-from-the-release-files). A push whose version
   already has its tag does nothing. The Documentation Pages workflow publishes
   the release's pages from the same push.
4. Downstream projects pin the tag.

When two releases merge into `develop` before one promotion, only the higher
one gets a tag, and its Release notes carry the lower one's section as well. A
manual run of the Release workflow, and a pull request that changes the
workflow, the check, `pyproject.toml` or `uv.lock`, runs every step except the
tag and the Release.

### Install from the Release files

From 4.3.0, each GitHub Release carries three files, for a host that installs
only versions it has registered:

| File | What it is |
|---|---|
| `scgsim-<version>-py3-none-any.whl` | the wheel the Release workflow built and checked |
| `scgsim-<version>-requirements.txt` | the base dependencies, each locked to the version and the SHA-256 in `uv.lock` |
| `SHA256SUMS` | the SHA-256 of the two files above |

When the host registers a version, it checks the download with `SHA256SUMS` and
writes the two SHA-256 values into its own records. It installs with those
recorded values, never with a `SHA256SUMS` downloaded later: that file comes
from the same Release as the files, so it finds a damaged download, not a
replaced one.

The steps need Bash, GNU `sha256sum`, and a `python3` that is 3.12 or 3.13 and
whose `venv` makes an environment with pip; on Debian and Ubuntu that takes the
`python3-venv` package. Run them where the two files are, in a folder that only
the installing user can write to:

```bash
mkdir -m 700 scgsim-<version> &&
cp scgsim-<version>-py3-none-any.whl scgsim-<version>-requirements.txt scgsim-<version>/ &&
sha256sum --check --strict <<'RECORDED' &&
<recorded SHA-256 of the wheel>  scgsim-<version>/scgsim-<version>-py3-none-any.whl
<recorded SHA-256 of the list>  scgsim-<version>/scgsim-<version>-requirements.txt
RECORDED
python3 -I -m venv scgsim-<version> &&
PIP_CONFIG_FILE=/dev/null scgsim-<version>/bin/python -I -m pip --isolated install --require-hashes --only-binary :all: -r scgsim-<version>/scgsim-<version>-requirements.txt &&
PIP_CONFIG_FILE=/dev/null scgsim-<version>/bin/python -I -m pip --isolated install --no-deps scgsim-<version>/scgsim-<version>-py3-none-any.whl &&
scgsim-<version>/bin/python -I -c "import scgsim"
```

Each step runs only when the one before it succeeded. Every install gets a
folder of its own, and `mkdir` stops when the folder exists: earlier installs
stay as they are, and pip never meets a dependency that is already installed,
which it would keep without checking its hash. The files are copied there first,
and the copies are both compared and installed, so a download that is replaced
meanwhile changes nothing. `-m 700` keeps other users out of the folder; if they
need this SCGSim, open it to them after the last step. `--only-binary :all:`
keeps pip from building a dependency from its source, which would download build
tools that the list does not lock. `-I`, `--isolated` and
`PIP_CONFIG_FILE=/dev/null` keep the host's `PYTHONPATH`, `PIP_*` variables and
pip configuration files from sending the install elsewhere; a host that reaches
PyPI through a mirror adds `--index-url` to the first `pip` line. The last line
fails unless SCGSim is in the new folder. If a step after `mkdir` fails, remove
that folder before you try again. The list covers the base package only, without
the extras that build a mesh or start a solver's application.

The `publish` job uses the files the `build` job checked, which GitHub keeps for
7 days. If `publish` fails, rerun it within that time; later, rerun all jobs of
the run, which builds and checks the files again from the same commit. A job
that was cut off while it uploaded can leave a draft of the Release, which has
no tag yet: delete that draft on the Releases page before you rerun.

<a id="engineering-convergence"></a>

## CI jobs

A change reaches `develop` through a pull request with the required checks
and no bypass. Each CI job is its own check, so a failure names the job:
`change-scope`, `release-check`, `build-and-import (3.12)`,
`build-and-import (3.13)`, `fast-tests`, `quality`, `docs-smoke` and
`pdk-tests` (`.github/workflows/ci.yml`). A job skipped by its condition (a Draft pull
request, or the prose-only lane) reports success. A failed classification also
skips the product jobs, so `change-scope` is itself a required check. Failed or
cancelled jobs are failures.

`change-scope` classifies the exact event comparison first. A Draft pull
request runs only this classification; marking it Ready starts the other
jobs. A change of Markdown prose only, in `README.md` or `docs/**/*.md`, gets
a local check of its Markdown link paths instead of the product jobs.
Documents with inline-code ambiguity, executable or unsupported content, QMD
and notebook files, shared settings, dependencies and source changes take the
product jobs, and so does a comparison that cannot be read.

`release-check` runs [the release check](#releases) on every non-Draft pull
request, against its base, and on pushes to `develop` and `main` and manual
dispatch, where it checks the version copies and `CHANGELOG.md` only. It does
not wait for `change-scope`: a prose change to a README ships, so it is a
release too. `docs-smoke` does not wait for it either: the site is built from
the prose files too.

The product jobs and `docs-smoke` run on a non-Draft pull request, on pushes to `develop` and
`main` and on manual dispatch:

| Job | What it checks |
|---|---|
| `build-and-import (3.12)`, `(3.13)` | The distribution build, the editable import and an isolated wheel import, on Python 3.12 and 3.13. |
| `fast-tests` | The public offline suite except the `slow`, `pdk` and `private_golden` tests. |
| `quality` | `scripts/check_quality.py`: Ruff formatting and lint, the readable-style check, Pyright (standard mode, with the strict files listed in `pyproject.toml`) and the import-layer contracts of `.importlinter`. |
| `docs-smoke` | The current source examples, through file-only preparation, with the pinned public PDK (`scripts/check_docs_examples.py`); it installs OCP at the version of the `aedt` extra, because the AEDT examples export a STEP. For a pull request it also builds the site [as Pages would](#documentation-builds) after the merge. |
| `pdk-tests` | The `pdk`-marked tests against the public OrcaPen SC PDK at the commit `README.md` installs, from that PDK's frozen lock with the current SCGSim wheel; it installs OCP at the version of the `aedt` extra, because its HFSS and Q3D preparation tests export a STEP. |

`fast-tests` and `quality` install the `dev` group, which includes `occt`, so
Pyright resolves OCP and the `occt`-marked checks run. The test jobs pass
`--fail-on-skip`: they install every dependency their tests need, so a skip
fails the run instead of passing unnoticed.

The Nightly workflow (`.github/workflows/nightly.yml`) runs at 18:30 UTC on
`develop`, and on any branch by manual dispatch:

| Job | What it checks |
|---|---|
| `full-tests` | The whole public suite, with the `slow` tests. |
| `docs-render` | The Pages render of `scripts/build_docs_site.py`, without deploying it. |
| `roster` | Each layout of `scripts/roster_cases.py`, built with the PDK at the `pdk-tests` pin and with Surface-EPR bands, must pass `simulation_drc` and then mesh within the default time budget, in a vacuum region padded 0 µm in x and y and 1000 µm below and above (`scripts/check_roster.py`). It uploads one record per layout as the `roster-records` artifact. |

CI uses public inputs only and never runs AEDT or Palace. The Documentation
Pages render is separate from CI: it runs on pushes to `develop` and `main`,
not on pull requests.

## Fix pull requests

A fix pull request includes a regression case, or says why it has none, what
evidence it uses instead and what gap remains. For a calculation change, use
independent public analytic cases to establish normalization, participation
and group identities, and report them apart from compatibility with returned
data. A historical aggregate whose calculation procedure is unknown is not a
correctness oracle: keep it as history and derive no tolerance from it.

The `private_golden` tests read returned data held outside the repository.
They run only with an explicit flag and a manifest, and public CI excludes
them; the manifest is an input to the reader, not permission to access or
publish its data:

```sh
python -m pytest tests/test_private_golden.py \
  --run-private-golden \
  --private-golden-manifest /path/to/authorized-manifest.json
```

A report of such a run names only permitted artifact hashes, identities and
receipt references, never private values, names, paths or payloads. Use the
[pull request template](.github/PULL_REQUEST_TEMPLATE.md) and the linked Issue
for the scope and open items of the change.
