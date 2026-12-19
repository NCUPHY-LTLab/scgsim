"""An ``srun`` stand-in for the node check of a run script, and the ranks' measurements it reports.

The stand-in takes the place of Slurm's launcher on ``PATH``.  It records every command line it is given.  Given
the node check's probe command, it writes the measurements of ``ranks`` into the folder that command names, as
the probes on each rank would, and exits with ``exit_code``; given any other command (the solver's), it runs it
once.  Its own options (``--mpi=pmix``) are recorded and then passed over.
No rank is started and nothing waits for the check's start time.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scgsim.contracts.palace_run_folder import NODE_CHECK_SCRIPT


def rank(number: int, host: str, cores: list[int], **times: float) -> dict:
    """One rank's measurement: ``cpu_s`` and ``memory_s`` 1 s unless ``times`` says otherwise."""
    return {
        "rank": number,
        "host": host,
        "pid": 1000 + number,
        "cores": cores,
        "late_s": 0.0,
        "cpu_s": times.get("cpu_s", 1.0),
        "memory_s": times.get("memory_s", 1.0),
    }


def healthy(ranks: int, cores_per_rank: int, hosts: int = 1) -> list[dict]:
    """``ranks`` ranks spread over ``hosts`` hosts, each on cores of its own, all equally fast."""
    per_host = -(-ranks // hosts)
    return [
        rank(
            number,
            f"node{number // per_host}",
            list(
                range(
                    (number % per_host) * cores_per_rank,
                    (number % per_host + 1) * cores_per_rank,
                )
            ),
            cpu_s=1.0 + 0.01 * number,
            memory_s=0.5 + 0.01 * number,
        )
        for number in range(ranks)
    ]


def write_srun(directory: Path, ranks: list[dict], *, exit_code: int = 0) -> Path:
    """Write the stand-in ``srun`` into ``directory``; return the file its command lines are recorded in."""
    directory.mkdir(parents=True, exist_ok=True)
    calls = directory / "srun-calls.jsonl"
    spec = directory / "srun-ranks.json"
    spec.write_text(json.dumps({"ranks": ranks, "exit_code": exit_code}))
    srun = directory / "srun"
    srun.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"with open({str(calls)!r}, 'a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "command = sys.argv[1:]\n"
        "# The launcher's own options come first; the command it starts on each rank after them.\n"
        "start = next(i for i, word in enumerate(command) if not word.startswith('-'))\n"
        f"if command[start:start + 3] == ['python3', {NODE_CHECK_SCRIPT!r}, 'probe']:\n"
        f"    spec = json.loads(Path({str(spec)!r}).read_text())\n"
        "    folder = Path(command[start + 3])\n"
        "    for entry in spec['ranks']:\n"
        "        name = f\"{entry['host']}-{entry['pid']}.json\"\n"
        "        (folder / name).write_text(json.dumps(entry))\n"
        "    raise SystemExit(spec['exit_code'])\n"
        "os.execvp(command[start], command[start:])\n"
    )
    srun.chmod(0o755)
    return calls


def srun_calls(calls: Path) -> list[list[str]]:
    """The command lines the stand-in was given, in order."""
    if not calls.is_file():
        return []
    return [json.loads(line) for line in calls.read_text().splitlines()]
