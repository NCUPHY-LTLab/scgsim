"""A handoff package another computer prepared, checked and prepared again for the computer that solves it.

In: the archive and the resource record of a handoff nobody has run, and the handoff id they must have.
Out: a ``HandoffPackage``, what the package asks for; then, from this computer's settings, a new run folder with
the package's inputs, the installed SCGSim's scripts and the record of the package it came from (``HandoffPlan``).
Next: the user runs Palace; ``results`` reads the folder it returns.
"""
