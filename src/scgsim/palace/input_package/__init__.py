"""The inputs of a meshed and configured run as one file of data only, for another computer to check and solve.

In: a run folder with its mesh and config (``write_input_package``), or a package someone sent and the input id
it must have (``check_input_package``).
Out: an ``InputPackage``, what the package holds; then, from this computer's settings, a run folder with the
package's inputs, the installed SCGSim's scripts and the record of the package it came from (``HandoffPlan``).
Next: the user runs Palace; ``results`` reads the folder it returns.
"""
