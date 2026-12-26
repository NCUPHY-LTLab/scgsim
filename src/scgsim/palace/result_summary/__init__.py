"""One run's outcome as one JSON file that a program without SCGSim can read and show.

In: a completed run (``ResolvedRunData``) or one that did not complete (``UnfinishedRunData``), from ``results``.
Out: a file of the format ``scgsim.palace.result-summary.v2``: where the run came from, how it ended, whether it
converged, its results or the last pass it finished, and what it cost.  Next: ``reports`` offers it on the result a user holds; a program
outside SCGSim reads it.

``records``
    the format: every record and field of the file, its unit and its meaning, and the format's version.
``schema``
    the JSON Schema derived from ``records``; its file, ``result-summary.schema.json``, is in this folder.
``summary``
    the whole file from one run: its source, its Palace, how it ended and what it cost.
``convergence``, ``physics``
    the two parts of the file that need more: the declared convergence with its passes, and each problem's results.
``null_reasons``
    the one way a field is null: with the reason beside it.
``write``
    the file on disk: its size limit, and a new file or none.
"""
