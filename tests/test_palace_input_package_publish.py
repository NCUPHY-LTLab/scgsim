"""How a package and its run folder get their names: a failure leaves nothing behind, and nothing is replaced.

Another process may take a name at any moment; what it put there stays as it is.
"""

from __future__ import annotations

import errno
import os
import shutil
import stat
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from palace_input_package_support import (
    SETTINGS,
    Packed,
    files_of,
    packed,
    simulation,
    tarred,
)

from scgsim.contracts.palace_run_folder import CONFIG, sha256
from scgsim.palace import InputPackageError
from scgsim.palace.input_package import run_folder, write
from scgsim.palace.input_package.publish import is_taken, publish


@pytest.fixture(scope="module")
def simulations(tmp_path_factory):
    """Two simulations, shared by the tests, which only write packages of them."""
    root = tmp_path_factory.mktemp("simulations")
    return {
        problem: simulation(problem, root / problem)
        for problem in ("Eigenmode", "Driven")
    }


@pytest.fixture(scope="module")
def packages(simulations, tmp_path_factory):
    """The package of each simulation."""
    root = tmp_path_factory.mktemp("packages")
    return {
        problem: packed(sim, root / f"{problem}.tar.gz")
        for problem, sim in simulations.items()
    }


def test_an_output_folder_that_is_not_free_is_refused(packages, tmp_path):
    """The same folder twice, a folder inside a run folder, and one whose archive would replace a file."""
    original = packages["Driven"]
    package = original.check()
    first = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    before = {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")}
    with pytest.raises(ValueError, match="exists already"):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    (tmp_path / "submitted").mkdir()
    with pytest.raises(ValueError, match="exists already"):
        package.prepare_handoff(tmp_path / "submitted", **SETTINGS)
    (tmp_path / "submitted").rmdir()
    with pytest.raises(ValueError, match="lies inside the run folder"):
        package.prepare_handoff(first.run_dir / "results" / "again", **SETTINGS)
    assert {path: path.stat().st_mtime_ns for path in tmp_path.rglob("*")} == before
    shutil.copyfile(original.archive, tmp_path / "submitted.tar.gz")
    with pytest.raises(ValueError, match="would write its archive over"):
        package.prepare_handoff(tmp_path / "submitted", **SETTINGS)
    assert sha256(tmp_path / "submitted.tar.gz") == sha256(original.archive)


def test_a_package_that_changed_after_the_check_is_refused(packages, tmp_path):
    """What is written is what was checked, not what the file holds now."""
    archive = tmp_path / "package.tar.gz"
    shutil.copyfile(packages["Driven"].archive, archive)
    package = Packed(archive, packages["Driven"].input_id).check()
    shutil.copyfile(packages["Eigenmode"].archive, archive)
    with pytest.raises(InputPackageError, match="changed since it was checked"):
        package.prepare_handoff(tmp_path / "new" / "job", **SETTINGS)
    # The record as it was, and another mesh.
    files = files_of(packages["Driven"])
    files["palace.msh"] += b"\n"
    tarred(archive, files)
    with pytest.raises(InputPackageError, match=r"palace\.msh"):
        package.prepare_handoff(tmp_path / "new" / "job", **SETTINGS)
    assert list((tmp_path / "new").iterdir()) == []


def test_a_file_larger_than_the_checked_one_is_not_written(
    packages, tmp_path, monkeypatch
):
    """The caller compared the free space with the size the check found, so no more than that is written."""
    archive = tmp_path / "package.tar.gz"
    shutil.copyfile(packages["Driven"].archive, archive)
    package = Packed(archive, packages["Driven"].input_id).check()
    files = files_of(packages["Driven"])
    checked = {path: len(data) for path, data in files.items()}
    files["palace.msh"] += bytes(1 << 22)
    files[CONFIG] += b"\n"
    tarred(archive, files)
    written = {}

    class Seen(tempfile.TemporaryDirectory):
        """The temporary folder of the call; what is in it at the end is noted."""

        def cleanup(self) -> None:
            root = Path(self.name) / "job"
            for path in root.rglob("*"):
                if path.is_file():
                    written[str(path.relative_to(root))] = path.stat().st_size
            super().cleanup()

    monkeypatch.setattr(run_folder.tempfile, "TemporaryDirectory", Seen)
    with pytest.raises(InputPackageError) as refusal:
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert [(item["path"], item["code"]) for item in refusal.value.problems] == [
        (CONFIG, "changed_file"),
        ("palace.msh", "changed_file"),
    ]
    assert written
    assert not {CONFIG, "palace.msh"} & written.keys()
    assert all(size == checked[path] for path, size in written.items())


def test_a_refused_setting_leaves_nothing_behind(packages, tmp_path):
    """The settings are checked by the same code as a simulation's, before anything is written."""
    package = packages["Driven"].check()
    for changed, message in (
        ({"profile": "cloud"}, "is not supported"),
        ({"executable": "palace\nrm"}, "executable"),
        ({"resources": {"processes": 0}}, "processes"),
        ({"setup_commands": ["one\ntwo"]}, "setup command"),
    ):
        with pytest.raises((TypeError, ValueError), match=message):
            package.prepare_handoff(tmp_path / "job", **{**SETTINGS, **changed})
    assert list(tmp_path.iterdir()) == []


FAILURES = {
    "_extract": "the disk is full",
    "write_handoff": "the disk is full",
    "identity of the file": "the disk is full",
    "identity of the copy": "the disk is full",
    "copy": "the disk is full",
    "copy that is gone": "the disk is full",
    "source of the copy": "No such file",
    "end of the source": "the disk is full",
}
"""The step of ``prepare_handoff`` that fails, and the error it fails with, which is the one the caller must see."""


@pytest.mark.parametrize(("step", "message"), FAILURES.items())
def test_a_handoff_that_fails_leaves_nothing_behind(
    packages, tmp_path, monkeypatch, step, message
):
    """No run folder, archive or temporary file, whichever step fails, and a new try works.

    The folder above it stays: another call may have found it there and be about to write into it.
    """
    package = packages["Driven"].check()
    target = tmp_path / "jobs" / "job"
    with monkeypatch.context() as patch:
        if step in ("_extract", "write_handoff"):
            original = getattr(run_folder, step)

            def fail_after(*arguments, **options):
                original(*arguments, **options)
                raise OSError("the disk is full")

            patch.setattr(run_folder, step, fail_after)
        else:
            fail_to_publish(patch, step, tmp_path / "jobs" / "job.tar.gz")
        with pytest.raises(OSError, match=message):
            package.prepare_handoff(target, **SETTINGS)
    assert list(target.parent.iterdir()) == []
    assert package.prepare_handoff(target, **SETTINGS).archive_path.is_file()


@pytest.mark.parametrize(
    ("step", "message"),
    [item for item in FAILURES.items() if item[0] not in ("_extract", "write_handoff")],
)
def test_a_package_that_cannot_get_its_name_leaves_nothing_behind(  # noqa: PLR0913 -- as above
    simulations, packages, tmp_path, monkeypatch, step, message
):
    """As above, for the file ``write_input_package`` writes."""
    archive = tmp_path / "input.tar.gz"
    with monkeypatch.context() as patch:
        fail_to_publish(patch, step, archive)
        with pytest.raises(OSError, match=message):
            simulations["Driven"].write_input_package(archive)
    assert list(tmp_path.iterdir()) == []
    assert (
        packed(simulations["Driven"], archive).input_id == packages["Driven"].input_id
    )


def fail_to_publish(patch: pytest.MonkeyPatch, step: str, archive: Path) -> None:
    """The finished file cannot get the name ``archive``, or the copy that takes its place fails, at ``step``."""
    if step == "identity of the file":
        fail_to_identify(patch, archive)
    else:
        fail_to_copy(patch, step, archive)


def fail_to_identify(patch: pytest.MonkeyPatch, archive: Path) -> None:
    """The finished file cannot be asked what it is once it is checked and closed."""
    ask = Path.stat

    def ask_nothing(path, **options):
        caller = sys._getframe(1).f_globals["__name__"]  # noqa: SLF001 -- others may ask it before
        if path.name == archive.name and caller == publish.__module__:
            raise OSError("the disk is full")
        return ask(path, **options)

    patch.setattr(Path, "stat", ask_nothing)


def fail_to_copy(patch: pytest.MonkeyPatch, step: str, archive: Path) -> None:
    """The file system has no hard links, and the copy to ``archive`` that takes their place fails at ``step``."""
    identify = os.fstat

    def identify_nothing(file: int) -> os.stat_result:
        found = identify(file)
        if archive.exists() and os.path.samestat(found, archive.stat()):
            raise OSError("the disk is full")
        return found

    def link_nothing(source, target) -> None:
        if step == "source of the copy":
            os.unlink(source)
        no_hard_links(source, target)

    def write_some(_content, copy) -> None:
        copy.write(b"some")
        if step == "copy that is gone":
            os.unlink(copy.name)
        raise OSError("the disk is full")

    patch.setattr(os, "link", link_nothing)
    if step == "end of the source":
        fail_to_close(patch, archive.name)
    elif step == "identity of the copy":
        patch.setattr(os, "fstat", identify_nothing)
    else:
        patch.setattr(shutil, "copyfileobj", write_some)


def fail_to_close(patch: pytest.MonkeyPatch, name: str) -> None:
    """A finished file ``name`` that ``publish`` opened to read reports an error when it is closed."""
    open_file = Path.open

    @contextmanager
    def failing(path):
        with open_file(path, "rb") as content:
            yield content
        raise OSError("the disk is full")

    def open_failing(path, mode="r", *arguments, **options):
        caller = sys._getframe(1).f_globals["__name__"]  # noqa: SLF001 -- others may read it before
        if path.name == name and mode == "rb" and caller == publish.__module__:
            return failing(path)
        return open_file(path, mode, *arguments, **options)

    patch.setattr(Path, "open", open_failing)


def no_hard_links(_source, _target) -> None:
    """``os.link`` on a file system that has none, such as exFAT."""
    raise OSError(errno.EPERM, "no hard links here")


def test_what_has_its_name_is_not_failed_by_what_comes_after(
    packages, simulations, tmp_path, monkeypatch
):
    """A temporary folder the file system does not let go of: the package and the run folder are finished."""
    remove = os.rmdir

    def keep_temporary(path, **options) -> None:
        if Path(path).name.startswith("."):
            raise OSError(errno.EBUSY, "in use")
        remove(path, **options)

    monkeypatch.setattr(os, "rmdir", keep_temporary)
    package = packed(simulations["Driven"], tmp_path / "input.tar.gz").check()
    assert package.input_id == packages["Driven"].input_id
    plan = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert plan.archive_path.is_file()
    assert plan.script_path.is_file()


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_file_that_appears_at_the_last_moment_is_kept(
    packages, simulations, tmp_path, monkeypatch, hard_links
):
    """Another process takes the name right before the finished file gets it: its file stays, ours goes."""
    package = packages["Driven"].check()
    taken = tmp_path / "job.tar.gz"
    link = os.link if hard_links else no_hard_links

    def someone_writes_first(source, target) -> None:
        taken.write_text("someone's")
        link(source, target)

    monkeypatch.setattr(os, "link", someone_writes_first)
    with pytest.raises(FileExistsError, match="would write its archive over"):
        package.prepare_handoff(tmp_path / "job", **SETTINGS)
    assert taken.read_text() == "someone's"
    assert list(tmp_path.iterdir()) == [taken]
    taken.unlink()

    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(taken)
    assert taken.read_text() == "someone's"
    assert list(tmp_path.iterdir()) == [taken]


@pytest.mark.parametrize("hard_links", [True, False])
def test_a_folder_that_appears_at_the_last_moment_is_kept(
    packages, tmp_path, monkeypatch, hard_links
):
    """Another process takes its name once the archive has its own, with an empty folder too: ours go."""
    folder = tmp_path / "job"
    if not hard_links:
        monkeypatch.setattr(os, "link", no_hard_links)

    def someone_is_first(staged, target):
        published = publish(staged, target)
        assert target.is_file()
        if someone == "a link":
            folder.symlink_to("nowhere")
        else:
            folder.mkdir()
            folder.chmod(0o700)
        return published

    monkeypatch.setattr(run_folder, "publish", someone_is_first)
    for someone in ("a folder", "a link"):
        with pytest.raises(FileExistsError, match="exists already"):
            packages["Driven"].check().prepare_handoff(folder, **SETTINGS)
        assert list(tmp_path.rglob("*")) == [folder]
        if someone == "a link":
            assert folder.readlink() == Path("nowhere")
        else:
            assert mode_of(folder) == 0o700
            folder.rmdir()


def test_a_file_that_appears_in_the_folder_is_kept(packages, tmp_path, monkeypatch):
    """Another process writes into the folder that holds the name for the finished one: its file stays, ours go."""
    folder = tmp_path / "job"
    replace = Path.replace

    def someone_writes_first(path, target):
        (folder / "notes.txt").write_text("someone's")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", someone_writes_first)
    with pytest.raises(OSError, match="not empty"):
        packages["Driven"].check().prepare_handoff(folder, **SETTINGS)
    assert sorted(tmp_path.rglob("*")) == [folder, folder / "notes.txt"]


@pytest.mark.parametrize("moment", ["after the check", "before the last step"])
def test_a_link_that_appears_at_the_last_moment_is_kept(
    packages, simulations, tmp_path, monkeypatch, moment
):
    """Another process gives the name to a link that leads nowhere: nothing is written where it points."""
    package = packages["Driven"].check()
    name = tmp_path / "job.tar.gz"
    link = os.link

    def link_after_the_check(path) -> bool:
        taken = is_taken(path)
        if path == name:
            name.symlink_to(tmp_path / "elsewhere")
        return taken

    def link_first(source, target) -> None:
        name.symlink_to(tmp_path / "elsewhere")
        link(source, target)

    if moment == "after the check":
        monkeypatch.setattr(run_folder, "is_taken", link_after_the_check)
        monkeypatch.setattr(write, "is_taken", link_after_the_check)
    else:
        monkeypatch.setattr(os, "link", link_first)
    for attempt in (
        lambda: package.prepare_handoff(tmp_path / "job", **SETTINGS),
        lambda: simulations["Driven"].write_input_package(name),
    ):
        with pytest.raises(FileExistsError):
            attempt()
        assert name.readlink() == tmp_path / "elsewhere"
        assert list(tmp_path.iterdir()) == [name]
        name.unlink()


@pytest.mark.parametrize("moment", ["before the copy", "during the copy"])
def test_a_failed_copy_removes_no_file_of_someone_else(
    packages, simulations, tmp_path, monkeypatch, moment
):
    """The copy fails after another process gave the name to a file of its own: that file stays."""
    package = packages["Driven"].check()
    name = tmp_path / "job.tar.gz"

    def someone_writes() -> None:
        name.unlink(missing_ok=True)
        name.write_text("someone's")

    def lose_the_source(source, target) -> None:
        if moment == "before the copy":
            os.unlink(source)
            someone_writes()
        no_hard_links(source, target)

    def fail_to_write(_content, _copy) -> None:
        someone_writes()
        raise OSError("the disk is full")

    monkeypatch.setattr(os, "link", lose_the_source)
    monkeypatch.setattr(shutil, "copyfileobj", fail_to_write)
    for attempt in (
        lambda: package.prepare_handoff(tmp_path / "job", **SETTINGS),
        lambda: simulations["Driven"].write_input_package(name),
    ):
        with pytest.raises(OSError, match="No such file|the disk is full"):
            attempt()
        assert name.read_text() == "someone's"
        assert list(tmp_path.iterdir()) == [name]
        name.unlink()


def test_a_link_that_leads_nowhere_is_not_a_free_name(packages, simulations, tmp_path):
    """Neither writer follows it to make a file or a folder where it points."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="exists already"):
        packages["Driven"].check().prepare_handoff(link, **SETTINGS)
    with pytest.raises(FileExistsError, match="is not replaced"):
        simulations["Driven"].write_input_package(link)
    assert link.readlink() == tmp_path / "elsewhere"
    assert list(tmp_path.iterdir()) == [link]


@pytest.mark.parametrize("hard_links", [True, False])
def test_the_umask_decides_who_may_read_a_new_folder(
    packages, tmp_path, monkeypatch, hard_links
):
    """And its archive, as for any other file."""
    if not hard_links:
        monkeypatch.setattr(os, "link", no_hard_links)
    package = packages["Driven"].check()
    before = os.umask(0o027)
    try:
        plan = package.prepare_handoff(tmp_path / "job", **SETTINGS)
    finally:
        os.umask(before)
    assert mode_of(plan.run_dir) == 0o750
    assert mode_of(plan.archive_path) == 0o640


def mode_of(path: Path) -> int:
    """Who may do what with ``path``."""
    return stat.S_IMODE(path.stat().st_mode)


def test_a_file_system_without_hard_links_gets_the_same_files(
    simulations, packages, tmp_path, monkeypatch
):
    """The copy that takes their place is whole, for the package and for the archive of the run folder."""
    original = packages["Driven"]
    with_links = original.check().prepare_handoff(tmp_path / "one" / "job", **SETTINGS)
    monkeypatch.setattr(os, "link", no_hard_links)
    copied = packed(simulations["Driven"], tmp_path / "input.tar.gz")
    assert sha256(copied.archive) == sha256(original.archive)
    without = copied.check().prepare_handoff(tmp_path / "two" / "job", **SETTINGS)
    assert without.handoff_id == with_links.handoff_id
    with (
        tarfile.open(without.archive_path) as copy,
        tarfile.open(with_links.archive_path) as linked,
    ):
        assert copy.getnames() == linked.getnames()
    assert {path.name for path in tmp_path.iterdir()} == {"one", "two", "input.tar.gz"}
    assert {path.name for path in (tmp_path / "two").iterdir()} == {"job", "job.tar.gz"}
