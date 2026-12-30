# Changelog

What each SCGSim release changed. A release is the version in `pyproject.toml`
and the Git tag `v<version>`; a study project installs it by that tag, as
[Install SCGSim](docs/start/install.qmd) shows. The GitHub Release of each tag
carries its section below.

Each section lists its changes under up to three headings. The most severe
heading decides which number of the version rises:

- **Breaking**: code that used SCGSim must change, or a file an earlier
  version wrote (a prepared model, a run folder, a saved result) is refused and
  must be prepared, run or saved again. It raises the first number: 4.0.0 to
  5.0.0. [Upgrade SCGSim](docs/guides/upgrade.qmd) says what to do.
- **Added**: something new that leaves existing code and files working. It
  raises the middle number: 4.0.0 to 4.1.0.
- **Fixed**: a correction. It raises the last number: 4.0.0 to 4.0.1.

## 6.0.0

### Breaking

- Palace: SCGSim now runs with stock Palace 0.20.0 and later, and Palace 0.18.1 is no
  longer supported. Install a newer Palace before you run a model prepared with this
  version. Results of runs made with 0.18.1 can still be read.
  [What to do](https://ncuphy-ltlab.github.io/scgsim/v6.0.0/docs/guides/upgrade.html#to-6-0-0)
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- An input package made with SCGSim 5 is refused, with `unsupported_version`, because its
  `config_schema` is `1-7-0`: write it again.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- For a program that reads the files itself: `config_schema`, in the `palace_identity` of
  the handoff and in an input package, is `6-0-0` instead of `1-7-0`.
  `config.json` no longer has `Model.CrackInternalBoundaryElements`: Palace takes
  the right side of a metal sheet by itself.
  In the receipt, `supported_upstream_release` is `0.20.0` for that release and `null`
  for 0.18.1; the result summary's `upstream_release` is taken from it.
  No exit code has changed.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- Three programs that every run folder carries have changed:
  `metadata/record_palace_return.py`, `metadata/run_palace_until_converged.py` and
  `metadata/node_check.py`. A project that compares their SHA-256 needs the new ones.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- Palace itself computes three quantities in another way from 0.20.0 on, so do not compare
  them with those of 0.18.1. The coupling loss 1/Q_ext of a port with a resistance
  (`external`, `inverse_q`) could be far off in 0.18.1: solve again a run where you rely
  on it. The error indicator is smaller on the same mesh: choose the threshold of
  `ErrorIndicator().below(...)` and `amr_tolerance` again. And Palace's electric energy
  of a mode, `palace_electric_energy_j`, is the time average, half of what it was;
  `field(m).energy_j()` keeps its value and is now twice that.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))

### Added

- `ElectrostaticSim.reuse_mesh(...)` takes any terminals and grounds. The rule that a
  conductor sheet had to be ground, or not, as in the first run is gone, because Palace
  solves exactly the cells of the mesh file.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))

### Fixed

- The refined meshes that Palace 0.20.0 saves can be reused. SCGSim refused them,
  because Palace writes them in another form.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- A pass that Palace had finished is read also when the run ended before Palace 0.20.0
  had written the number of the pass, which it now does last.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- When fewer modes converged than you asked for and Palace still ended normally, as builds
  after 0.20.0 do (0.20.0 itself fails), the message says how many did, and to
  ask for fewer modes or raise `max_iterations`, instead of to fetch the folder again.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))
- The cost of a pass counts the phases that newer Palace times apart: `MPIStartup` in
  `initialization`, `InitialGuess` and `SubdomainSolve` in `linear_solve`.
  ([#472](https://github.com/NCUPHY-LTLab/scgsim/issues/472))

## 5.3.0

### Added

- Palace: `set_numerical(amr_max_dofs=...)` limits how large a run gets. Palace
  refines no further after a pass it solved had more degrees of freedom (DOFs) than
  that. The run ends as a completed one and its passes can be read. The first mesh,
  and the pass after one below the maximum, still have to fit, so choose the number
  from how much a pass grows. It is `Model.Refinement.MaxSize` of `config.json`;
  left out, nothing is written, as before.
  [Limit how large a run gets](https://ncuphy-ltlab.github.io/scgsim/v5.3.0/docs/guides/convergence-and-reports.html#size-limit)
  ([#390](https://github.com/NCUPHY-LTLab/scgsim/issues/390))
- Palace: `set_numerical(column_ordering=...)` chooses how the direct solver orders
  the matrix, such as `"ParMETIS"`. An input package can hold it, so it no longer
  takes a hand edit of `config.json`, which the package check refuses. A name that
  the solver would replace by another ordering without saying so is refused. It is
  `Solver.Linear.ColumnOrdering`; left out, nothing is written, as before.
  [The orderings of each solver](https://ncuphy-ltlab.github.io/scgsim/v5.3.0/docs/reference/specs/palace-eigenmode.html#column-ordering)
  ([#390](https://github.com/NCUPHY-LTLab/scgsim/issues/390))
- For a program that reads the files itself: `config.json` can have the two keys
  above, and `metadata/palace_numerical_controls.json` the fields
  `amr_max_dofs` and `column_ordering`, each only when it was set. In a result
  summary, `stop_reason` of a run that ended at `amr_max_dofs` is
  `ended_before_pass_limit` when passes were left, and `pass_limit_reached` when that
  pass was the last one allowed. SCGSim 5.2.0 and earlier refuse an input package with
  either setting.
  ([#390](https://github.com/NCUPHY-LTLab/scgsim/issues/390))
- `metadata/record_palace_return.py`, a program that every run folder carries, has
  changed: it now ends a run before the solve, with exit code 78, when the config asks
  for ParMETIS and Palace was built without it (possible from Palace 0.20) and would
  use METIS instead. For such a config on a Slurm profile, the run script starts
  Palace's dry run with the launcher.
  ([#390](https://github.com/NCUPHY-LTLab/scgsim/issues/390))

## 5.2.0

### Added

- Palace: `ElectrostaticSim.reuse_mesh(source, pass_number=...)` solves the
  capacitance matrix on the mesh that a completed Eigenmode or Electrostatic run
  solved at one pass, in place of `mesh()`. The plan must build the model of that
  run. The R, L and C of its lumped elements may differ, and so may which of them
  are open, but every port sheet has to carry an element in both plans when the
  source is an Eigenmode run. A pass after the first needs a source run with
  `save_adapt_mesh=True`. An Eigenmode run of an earlier version can be the
  source. An Electrostatic run of an earlier version whose layout has port sheets
  has to be prepared and run again first.
  [Solve on the mesh of another run](https://ncuphy-ltlab.github.io/scgsim/v5.2.0/docs/guides/capacitance-palace.html#reuse-a-mesh)
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: `reuse_mesh`, of `EigenmodeSim` too, takes the meshes a run saved with
  conforming refinement (`amr_nonconformal=False`, the default of Electrostatic).
  Before, only those of nonconforming refinement could be reused. An input package
  can hold such a mesh. A new run solves on the very cells of a mesh that Palace
  refined. So on Route A `write_config()` refuses a conductor as ground that was a
  terminal of the Electrostatic run which refined such a mesh, because Palace would
  cut the mesh again there.
  [Reuse a returned mesh](https://ncuphy-ltlab.github.io/scgsim/v5.2.0/docs/reference/specs/palace-eigenmode.html#reuse-mesh)
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- For a program that reads the files itself: an input package of an Electrostatic
  model can hold `palace.meshgz` or `palace.mesh` in place of `palace.msh`, and
  `metadata/reused_mesh.json`. In that record `source.problem` can be
  `Electrostatic`, and `changed_values` is always empty for an Electrostatic run.
  SCGSim 5.1.0 and earlier refuse such a package.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))

### Fixed

- Palace: `ElectrostaticSim` records in the mesh manifest that its mesh was built
  from the same model as that of `EigenmodeSim` when every port sheet of the
  layout carries a lumped element, and numbers the sheets as the elements are
  numbered. Before, `build_input.stack_sha256` differed, and elements declared in
  another order than the layout's gave the two meshes different attribute numbers.
  The model itself is the same.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: `EigenmodeSim.reuse_mesh` checks every record of the returned run before
  it makes the output folder. Before, a changed one was refused with part of the
  folder written, which the next call then refused as not empty.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: of two calls of `mesh()` or `reuse_mesh` that start in one empty output
  folder at the same time, one is refused. Before, both could write into it.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: `prepare_handoff` refuses a reused mesh that changed since `reuse_mesh`
  copied it, before it removes or writes a file. Before, it handed off the changed
  mesh, and the result of the run was refused. It also refuses a `config.json` whose
  `Model.Mesh` is not the mesh of the run folder, after `mesh()` too, and on a
  reused mesh one that was changed outside `Solver` since `write_config` wrote it,
  because Palace could then solve on other cells than those of the pass.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: `prepare_handoff` and `write_input_package` refuse a run folder in which
  `metadata/reused_mesh.json` is gone or not the one `reuse_mesh` wrote, and
  `write_config` one with another record. Before, a run on a reused `palace.msh`
  without the record was handed on as one that was meshed.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))
- Palace: a run that itself reused a mesh Palace refined can give that mesh to
  `reuse_mesh` only when it solved on exactly the cells its record states for the
  mesh. A record of an earlier version without that number is refused, in an input
  package too: reuse the mesh of the run it came from.
  ([#458](https://github.com/NCUPHY-LTLab/scgsim/issues/458))

## 5.1.0

### Added

- `LumpedElement(sheet, open_circuit=True)` keeps the port sheet of an element in
  the model without an inductance, a port or a boundary condition. Palace
  Eigenmode then solves the layout with a junction taken out, on the mesh of the
  layout with it, and the other elements keep their names and numbers.
  `simulation_drc` and `input_summary()` say which element is open, and
  `EigenmodeSim.reuse_mesh` takes opening an element, or giving it a value again,
  as a changed value. Electrostatic and Q3D leave every element open as before;
  Palace Driven, HFSS Eigenmode and HFSS Driven Terminal refuse an open one.
  [An open element](https://ncuphy-ltlab.github.io/scgsim/v5.1.0/docs/reference/specs/geometry-plan.html#open-element)
  ([#459](https://github.com/NCUPHY-LTLab/scgsim/issues/459))
- For a program that reads the files itself: with an open element, the `Index`
  values of `Boundaries.LumpedPort` in `config.json`, and those of its entries in
  `metadata/palace_index_map.json`, can have gaps, such as 1 and 3. SCGSim 5.0.0 and
  earlier refuse a run folder with such a gap, and any input package with an open
  element.
  ([#459](https://github.com/NCUPHY-LTLab/scgsim/issues/459))

### Fixed

- Palace: `inspect_run_trustworthiness` refuses a folder without a receipt when
  its `config.json`, index map or another prepared record is not the one the run
  was handed off with, or the handoff metadata does not list it. Before, it compared these files only when the receipt was
  there, and could report the results with the records of another run. A folder of
  Route A whose mesh manifest has not come back yet is now reported; it was
  refused.
  ([#459](https://github.com/NCUPHY-LTLab/scgsim/issues/459))

## 5.0.0

Your code, and the models, run folders and results of 4.x, keep working, except
for one Slurm setting and one option of `sbatch`. A program that reads the result
summary file has to change.
[Upgrade SCGSim](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/guides/upgrade.html#to-5-0-0)

### Breaking

- Palace: the result summary has the format `scgsim.palace.result-summary.v2`, so
  a program that reads the file has to accept the new `schema`. The new field
  `last_finished_pass` holds the numbers of the last pass finished by a run that
  did not complete; `physics` stays `null` for such a run. In
  `convergence.stop_reason`, `time_limit` and `cancelled` replace
  `runner_terminated`, and `run.failure.cause` can be either of the two. A job
  whose log does not say which has `reason_not_recorded` and `unknown`. A failed
  run whose input changed while it ran, or that was prepared with 4.5 or earlier,
  has no numbers in `convergence.passes` and no `verdict`.
  [Result summary](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/result-summary.html#last-finished-pass)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))

- Palace: `prepare_handoff` refuses a `signal` with `B:` in `resources`, such as
  `"B:TERM@60"`, also for an input package. It goes to the run script, which it
  ended in 4.x, and the job with it, without a receipt. Leave it out: the script
  now writes the receipt when Slurm ends the job.
  [When a job reaches its time limit](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#ended-early)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))

- Palace: a Slurm job submitted with `sbatch --error` stops with exit code 2 before
  the solve. Slurm writes why it ended a job to the errors, so they have to go into
  the log in the run folder. Submit the script without that option.
  [Execution profiles](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#palace-command-shapes)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))

### Added

- Palace: a run that ended before it was complete keeps the passes it had
  finished. `read_unfinished_run(run_dir, expected_handoff_id=...)` reads them:
  `run.finished_passes`, `run.stopped_by`, and for one pass
  `run.electrostatic_result(palace_iteration=4)`, `run.epr_result(...)` or
  `run.driven_result(...)`. It checks the files as `resolve_palace_result` does,
  which still reads only a completed run. The run folder has to be prepared with
  this version or a later one.
  [A failed or partial run](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/guides/convergence-and-reports.html#failed-or-partial-run)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a Slurm job that reaches its time limit, or is cancelled with
  `scancel`, writes its receipt before Slurm kills it, so its finished passes can
  be read. The receipt has `status="failed"` and the new `ending`
  `job_terminated`, and leaves out the saved fields. A job that is told to end
  while Palace runs is never `completed`, even when Palace finishes just then; its
  last pass is read like the others. A `direct-local` script that
  is told to end writes no receipt, as before.
  [When a job reaches its time limit](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#ended-early)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: the trust report names two more reasons a run failed, `time_limit` and
  `cancelled`. A run that was told to end had the reason `convergence_stop` or
  `solver_error` before. Of a failed run it no longer shows the files at the top
  level of `results/palace` as a pass when they can be a mix of two solves, and
  it ends with the pass that `read_unfinished_run` gives last, whose values,
  mesh and times it shows. It takes the passes from the files the receipt
  records, so one that an earlier run left in the folder no longer changes it.
  Like the other readers it refuses the folder of a run that has ended when a
  file changes while it is read.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- For a program that reads the run folder itself: the returned receipt has the
  new field `changed_inputs`, the sealed inputs that had changed when the run
  ended. The three programs a run folder carries, `metadata/node_check.py`,
  `metadata/record_palace_return.py` and
  `metadata/run_palace_until_converged.py`, have new SHA-256 values, because each
  contains the definition of the receipt.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))

### Fixed

- Palace: a run whose launcher exits with 0 although Palace was ended before it had
  finished is a failed run. Its receipt said `completed`; with
  `save_adapt_iterations=False`, `resolve_palace_result` could then give numbers
  of two solves as one result. A run is now completed only when its log holds the
  line that Palace writes after its last solve, so a script of your own around
  Palace has to let Palace's output through.
  [When Palace has finished](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#palace-finished)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a result asked for with `palace_iteration=`, the sealed Surface EPR
  correction and the mesh of `reuse_mesh` are of the files that were compared with
  the run's records. When the files were replaced in that moment, as when the folder
  is copied back once more, they could be of the new files.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a folder that is run again no longer keeps the record of the fields an
  earlier run saved. A failed run could name it as its own.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a Slurm job whose output does not go into the log in the run folder, as
  with `sbatch --output` or with `chdir` to another folder, stops with exit code 2
  before the solve. It solved everything and was then `failed`, because its log was
  missing. A setup command that sends the output elsewhere with `exec` no longer
  takes Palace's output with it.
  [Execution profiles](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#palace-command-shapes)
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a completed run can be read when Slurm or a launcher wrote into its log
  after the receipt. The folder was refused, because the log was no longer the one
  the receipt records. SCGSim now compares and reads the part it records.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: `driven_result()` reads an adaptive sweep whose launcher puts something
  before each line of the log, as `srun --label` puts the rank. It refused the
  run, saying that the log does not record how the sweep converged.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: `show_run_trustworthiness()` and the other views of a result refuse a run
  folder in which the handoff was run once more. They showed the passes of the new
  run beside the convergence and the cost of the old one. Read the folder again with
  `resolve_palace_result`.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: `inspect_run_trustworthiness` no longer stops when a run started again
  removes the files of a killed one while it reads them.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a run stopped at convergence stays `complete` in its trust report when
  the folder of its last pass has a table that the receipt does not record. The
  report called it `partial`.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: when Slurm starts a job again, it goes on in the same log. What an
  earlier run of the job wrote there, such as an out-of-memory report or the
  sampling of a Driven sweep, is no longer taken for the last run's. This holds
  for run folders prepared with this version or a later one.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: a failed run is `out_of_memory` only when the log has Slurm's own message
  about it, with the number of the run's own job. Any line with `slurm` and
  `out_of_memory` in it was enough, also one of your launcher's.
  ([#399](https://github.com/NCUPHY-LTLab/scgsim/issues/399))
- Palace: the archive manifest of a run folder that is prepared again after a
  run lists `metadata/palace_run.lock` under `archive_members_excluded`. The
  file was already left out of the archive; now anything in a folder of that name
  is left out too.
  ([#439](https://github.com/NCUPHY-LTLab/scgsim/issues/439))
- The notes of 4.5.0 said that a killed run keeps the lock of its run folder
  until Palace has ended. It does so only when convergence was declared, the run
  could take the lock in the first place, its `python3` keeps the files it is
  given open, and the process that guards Palace can see Palace's remaining
  processes through `/proc`. So after you kill a `direct-local` run, check that
  its Palace has ended before you start the folder again.
  [One run at a time](https://ncuphy-ltlab.github.io/scgsim/v5.0.0/docs/reference/specs/execution-profiles.html#one-run-at-a-time)
  ([#439](https://github.com/NCUPHY-LTLab/scgsim/issues/439))

## 4.5.0

### Added

- Palace: a Slurm job on one node now checks its node before Palace starts, as
  a job on several nodes does. `profile="slurm-single-node"` no longer needs
  `node_check=True`; `node_check=False` switches the check off, and the run
  records that. The check takes about half a minute. A single-node job that ran
  before can now stop at the check with exit code 3: when it has 1 GiB of memory
  or less per rank, such as `"mem": "4G"` for 4 ranks, when its ranks are not
  bound to CPUs of their own, or when its launcher enters a container without
  `python3`. The guide says what to set. A run folder prepared with an earlier
  version keeps the setting it was prepared with.
  [The check of the nodes](https://ncuphy-ltlab.github.io/scgsim/v4.5.0/docs/guides/run-elsewhere.html#node-check)
  ([#433](https://github.com/NCUPHY-LTLab/scgsim/issues/433))

### Fixed

- Palace: when fewer ranks report to the node check than the job has, the job's
  log also says how much memory a rank needs. A rank that Slurm had ended for
  lack of memory looked like a bad node.
  ([#433](https://github.com/NCUPHY-LTLab/scgsim/issues/433))
- Palace: while one run of a run folder is going on, a second one, such as a job
  submitted twice, now stops with exit code 2 after its setup commands, before it
  changes a file or starts Palace. Until now, both wrote the same files, and the
  node check could count the ranks of one for the other. The run script holds a
  lock on a new empty file, `metadata/palace_run.lock`, while it runs. Where no
  lock can be had, or the file system does not share locks between computers, the
  second run goes on as before.
  [One run at a time](https://ncuphy-ltlab.github.io/scgsim/v4.5.0/docs/reference/specs/execution-profiles.html#one-run-at-a-time)
  ([#433](https://github.com/NCUPHY-LTLab/scgsim/issues/433))
- Palace: a run whose folder holds files of an earlier run that cannot be
  removed now stops with exit code 2. Until now it went on, and could read them
  as its own.
  ([#433](https://github.com/NCUPHY-LTLab/scgsim/issues/433))
- The programs every Palace run folder carries changed: `metadata/node_check.py`
  as described above; `metadata/record_palace_return.py`, whose first step takes
  the lock; and `metadata/run_palace_until_converged.py`: when the run is killed,
  the process that then ends Palace keeps the lock until Palace has ended.
  ([#433](https://github.com/NCUPHY-LTLab/scgsim/issues/433))

## 4.4.0

### Added

- Palace: `result.write_summary(path)` writes a run as one JSON file that a
  website or another program can show without SCGSim: where the run came from,
  whether it converged and why it stopped, its results in SI units, and what it
  cost. The numbers are those of `electrostatic_result()`, `epr_result()` and
  `driven_result()`, digit for digit, and the file names no folder, computer or
  user. `max_bytes=` refuses a file larger than you allow.
  `write_result_summary(run_dir, path, expected_handoff_id=...)` does the same
  from a run folder, also for a run that failed. The package carries the JSON
  Schema of the format, `scgsim.palace.result-summary.v1`.
  [Every field and its unit](https://ncuphy-ltlab.github.io/scgsim/v4.4.0/docs/reference/specs/result-summary.html)
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))
- The guide lists the files to bring back from another computer when you do
  not need the saved fields.
  [What to bring back](https://ncuphy-ltlab.github.io/scgsim/v4.4.0/docs/guides/run-elsewhere.html#bring-back)
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))

### Fixed

- Palace: when a file of a returned run folder was left on the other computer,
  the error names that file. Before, a missing result table or log was reported
  as a changed file, and a run or resource record that was not brought back by
  its status alone. For a missing file the error is now a `FileNotFoundError`
  everywhere, where some of these raised a `ValueError`.
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))
- Palace: the report of a failed run no longer blames Palace for a failure that
  was not its own. When a run was stopped at convergence and then failed because
  its log could not be written or an input had changed, the report said that
  Palace had ended with an error; when the program that writes the log or the
  one that watches the convergence was killed, it said that Palace had been
  killed.
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))
- Palace: `resolve_palace_result()` refuses a run folder that changes while it
  is read, for example because it is still being copied. Before, a file could be
  exchanged between its check and its reading.
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))
- Palace: a record of a run folder that was cut short, as by a copy that broke
  off, is refused with the name of the file. Before, the error was the JSON
  reader's own and named no file.
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))
- Palace: `driven_result()` of a run with an adaptive sweep refuses a solver log
  that changed after the run was read, instead of reading the later one.
  ([#387](https://github.com/NCUPHY-LTLab/scgsim/issues/387))

## 4.3.3

### Fixed

- Palace: `prepare_handoff()` refuses a Slurm `launcher` written as one string
  with options, such as `"srun --mpi=pmix"`, and shows the list to write,
  `["srun", "--mpi=pmix"]`. Before, the script looked for a program with that
  whole name, so the job failed only after it had started on the cluster.
- Palace: the first word of `launcher` is always the program, for the node check
  and for the solve. The Slurm script now starts a solve without a declared
  convergence as it starts the node check, with `timeout`, here without a limit:
  `timeout --foreground 0 srun ...`. Before, Bash read a path with a `=`, such
  as `mpi=pmix/bin/srun`, as a variable, a name such as `time` as its own word,
  and a name that a setup command had given to a shell function as that function,
  so the solve could start without the launcher. To set a variable for the
  launcher, write `["env", "NAME=value", "srun"]`; without `env` it reached the
  launcher only in a run with neither a node check nor a declared convergence.
- Palace: `prepare_handoff()` checks every value of `resources` before it removes
  the files of an earlier run in the same folder. Before, a refused `threads`,
  `processes` or `#SBATCH` value, or a `pathlib.Path`, left that run without its
  results and logs.
  ([#413](https://github.com/NCUPHY-LTLab/scgsim/issues/413))

## 4.3.2

### Fixed

- Palace: a Gmsh that finds its system libraries through `LD_LIBRARY_PATH` now
  also loads in the process that writes `palace.msh`. Before, this process did
  not get the variable, and the error did not name the missing library; it
  names it now. The installation page lists the libraries Gmsh needs on Linux.
  [System libraries](https://ncuphy-ltlab.github.io/scgsim/v4.3.2/docs/start/install.html#gmsh-libraries)
  ([#414](https://github.com/NCUPHY-LTLab/scgsim/issues/414))

## 4.3.1

### Fixed

- Palace Eigenmode: `write_config()` refuses a simulation without a target
  frequency and names the call that sets it, `set_eigenmode(target=...)` in
  hertz. Palace requires the target, so such a model was refused only on the
  computer that was to solve it. An input package that 4.3.0 wrote without one
  can still be read.
  ([#389](https://github.com/NCUPHY-LTLab/scgsim/issues/389))

## 4.3.0

### Added

- Palace: someone else can solve your model with the settings of their own
  computer, without running anything of yours. `sim.write_input_package(path)`
  writes the mesh, the config and the records a result needs to one file that
  holds data only: no script, setting, path or user name. The other person
  checks it with `check_input_package(path, expected_input_id=...)`, which also
  shows the size of the model, and writes a run folder with
  `package.prepare_handoff(output_dir, ...)`; the scripts come from the SCGSim
  installed there, and neither Gmsh, a layout library nor Palace is needed for
  these two steps. `result.source_input` names the package a run came from.
  [How to use it](https://ncuphy-ltlab.github.io/scgsim/v4.3.0/docs/guides/run-elsewhere.html#input-package)
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))
- Palace: `prepare_handoff(expected_palace=...)` limits a handoff to one Palace
  by the SHA-256 of its files. The run script compares them before the solve and
  exits 4, without solving, when it finds another Palace.
  [What it compares](https://ncuphy-ltlab.github.io/scgsim/v4.3.0/docs/reference/specs/execution-profiles.html#expected-palace)
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))

### Fixed

- Palace: the run script stops before Palace starts when `config.json`, the mesh
  or another input is not the one the run was prepared with, or when the script
  itself was edited or belongs to another run, and names the file. Before, Palace
  solved the other input or ran with the other settings, and only the receipt or
  the reading of the result said so. Prepare a run again to get the new check.
  The computer that runs Palace needs `sha256sum` or `shasum` for it.
  [The exit codes](https://ncuphy-ltlab.github.io/scgsim/v4.3.0/docs/reference/specs/execution-profiles.html#exit-codes)
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))
- Palace: a setup command that changes the folder or a shell option, such as
  `set -e`, or sets a variable the run script uses, or a shell option that comes
  from the environment (`SHELLOPTS`), no longer changes which files
  the script checks and solves, or whether it writes a receipt
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))
- Palace: two convergence criteria on different terminals no longer have the
  same name in a report. A terminal whose own name has a bracket, comma, colon
  or quotation mark is now shown in quotation marks; other names are shown as
  before, and no result changes.
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))
- Palace: `metadata/mesh_manifest.json` and the route provenance no longer hold
  the layout's cell name or the message Gmsh gave when its first algorithm
  failed, which could name a folder of your computer. The message is in the mesh
  quality report, as before.
  ([#379](https://github.com/NCUPHY-LTLab/scgsim/issues/379))

## 4.2.2

### Fixed

- Palace on Slurm: the check of the nodes finds a slow node in a job of two
  nodes with the same number of ranks. It compared every rank with the median
  of all ranks, so when half the ranks or more were slow, the median was slow
  too and the check passed, however slow the node was: Palace then ran on the
  slow node, up to the job's time limit. A rank is now compared with the
  fastest quarter of the ranks, and the copies also by how many ranks share
  the node. The check can still miss slow nodes when fewer than a quarter of
  the ranks are healthy, misses them when all are equally slow, and with
  different numbers of ranks per node finds slow copies later. A measurement
  with a time that no rank can take now fails the check. The limit is
  still 3 times, and `node_check_slowdown_limit` still changes it.
  Results of jobs that ran are not affected, only how long they took. Prepare a
  run again to get the new check; a run folder carries the check of the version
  that prepared it.
  ([#398](https://github.com/NCUPHY-LTLab/scgsim/issues/398))

## 4.2.1

### Fixed

- `scgsim[palace]` installs Gmsh 4 again. Gmsh 5.0.0, released on 2026-12-18,
  changed a call SCGSim uses, so with a new installation `mesh()` stopped with
  `private gmsh_mesh_worker exited with status 1`. SCGSim now requires
  `gmsh<5`. If your project already has Gmsh 5, run `uv add` again with the tag
  `v4.2.1` and the same extras, as
  [Upgrade SCGSim](https://ncuphy-ltlab.github.io/scgsim/v4.2.1/docs/guides/upgrade.html)
  shows; `uv sync` alone keeps the old tag and Gmsh 5. Meshes made with Gmsh 4
  are not affected.

## 4.2.0

### Added

- Palace on Slurm: before the solve, the run script of a `slurm-multi-node`
  job checks every rank's node, and stops the job with exit code 3 before
  Palace starts when a rank is missing, has fewer CPUs than `cpus_per_task`,
  shares a CPU with another rank, or is more than 3 times slower than the
  median of all ranks at a single-core loop or a memory copy. One slow node can otherwise keep a whole
  job running to its time limit; the check takes about half a minute. Every
  rank's measurements are kept in the run folder, and the returned receipt
  records the check. `prepare_handoff(node_check=..., node_check_slowdown_limit=...)`
  switches it on for `slurm-single-node`, off for `slurm-multi-node`, or
  changes the limit; a check switched off is recorded as off.
  ([#376](https://github.com/NCUPHY-LTLab/scgsim/issues/376))

## 4.1.0

### Added

- Palace Eigenmode: `EigenmodeSim.reuse_mesh(result, pass_number=...)` solves
  a plan again on the mesh a completed Eigenmode run solved at one pass, in
  place of `mesh()`, when the plan changes only the R, L and C of its lumped
  elements: no meshing and no further refinement, so a sweep of an inductance
  costs one solve per value. The new run folder records where its mesh comes
  from, and `resolve_palace_result` reads it with its own status, convergence
  and cost. A run reuses the meshes of a run meshed from this version on, which
  saved them with `set_numerical(save_adapt_mesh=True)`. (#324)

## 4.0.0

SCGSim is released continuously from 4.0.0: every fix and every new feature is
a release, with no release candidates. To maintain the work ahead more
steadily, we reorganized the whole release process and removed the versions
and documentation before 4.0.0.

The changes since 3.0.0:

### Breaking

- Prepare models, Palace run folders and AEDT handoffs again. An SGB model is
  now `scgsim.sgb.sidecar.v10` and a Palace index map `schema_version` 6;
  SCGSim refuses ones prepared before, with an error that says to rebuild.
- Save Palace EPR results and HFSS EPR results again: a detached Palace EPR
  result is now `scgsim.palace.epr-result.v6` and an HFSS EPR result
  `scgsim.aedt.epr-result.v3`; earlier ones are refused.
- The substrate-air (SA) bands beside a lumped element's sheet (a port, a
  junction, a resistor or a capacitor) are now measured from the sheet's two
  long edges as well as from the metal edges, in Palace Electrostatic,
  Eigenmode and Driven and in HFSS Eigenmode. SA band values near a lumped
  element are not comparable with earlier ones. Palace Electrostatic and Q3D
  cut each element's sheet to the same rectangle as Eigenmode and HFSS.
  (#359, #361)
- When a conductor's faces have Surface-EPR bands, its metal-air side walls on
  no gap edge are the row `MA::<conductor>__sidewall__no_gap`;
  `MA::<conductor>__sidewall` holds only the side walls along a gap edge.
  (#336)

### Added

- Palace Driven: `DrivenSim` computes swept and adaptive S-parameters, writes
  Touchstone files and reads them back with `driven_result()`, and can stop on
  Maximum Delta S as HFSS does. (#187)
- Palace Electrostatic results: the named Maxwell capacitance matrix, the
  region Cp, terminal energies and participations (#273, #260), and, with
  `save_fields="all"`, every terminal's field as a field basis that can be
  compared with an Eigenmode field on a fixed sampling (#331).
- Surface-EPR edge correction: `plan.set_surface_epr_correction(record)`
  applies one factor per interface to the edge strips (Wang et al. 2015), and
  the correction report lists each surface before and after. (#330)
- `epr_result()` reads each Eigenmode mode's frequency and Q, and any adaptive
  pass. (#329)
- `plan.set_flux_trap_holes(True)` cuts the flux-trap holes a ground plane
  draws on the layer its PDK names; without it the model does not change.
  (#341)
- Each adaptive (AMR) pass records its time and memory by Palace phase. (#353)
- The documentation has a "Why SCGSim" page. (#350)

### Fixed

- A drawn outline that crosses itself, and touching polygons that split on the
  grid, are refused where they are, with the fix, instead of an internal
  error. (#338, #334)
- A component's ports are read only where its `component_semantics` names
  them, so display ports no longer change the model. (#342)
- `mesh()` no longer stalls on a sliver above a thin metal wall. (#352)
- `write_config()` refuses a config attribute that is not a mesh group, and
  `prepare_handoff()` reads its archive back and checks every file. (#356)
- An SA unit is left uncorrected when a conductor its bands are measured from
  has another thickness than the correction record's. (#330)
- Field cells of a very flat adaptive mesh are read instead of refused.
  (#363)
- A Palace run carried to another computer as its archive needs its resource
  record copied beside it; the run script checks for the record after the
  setup commands and before Palace starts, instead of failing after the solve,
  and a refused run keeps the outputs of an earlier run. (#365)
