"""
Reference implementations used by the ``test_reference_*`` modules.

Each function is written from a published definition in plain NumPy or pure Python, with the formula
and its source in the docstring. The modules import the standard library, NumPy and, for the linear
programme of ``ollivier``, SciPy. They share no code with ``hyphi``, GraphRicciCurvature, NetworkX,
POT, KDEpy or infomeasure (``test_reference_independence.py`` checks the imports).

Two inputs in ``test_reference_entropy.py`` come from the package: the estimators that break ties are
compared on the sample after the jitter of the package, and with ``bw="ISJ"`` the kernel estimators are
compared at the bandwidth that KDEpy selects. The bandwidth selector is not compared with a reference.

Graphs are passed as a symmetric ``(n, n)`` array with nodes ``0 .. n - 1``. An entry greater than
zero is an edge and carries its weight, zero means no edge, and the diagonal is ignored.

Modules
-------
forman
    Forman-Ricci curvature, without faces and with triangular faces.
ollivier
    Ollivier-Ricci curvature, with the transport cost from a linear programme.
entropy
    Entropy estimators with a closed definition.
null_models
    Quantities that the surrogate generators must preserve.
phase_locking
    Phase-locking value of pairs of phase series.
cases
    Seeded test graphs, their hand-over to the package as NetworkX graphs, and the tally of the
    comparisons.

A comparison test attaches the number of values it compared with a reference function and the largest
deviation it saw to its report, as the properties ``comparisons[<function>]`` and
``largest_deviation[<function>]``. To write them to a file::

    pytest code/tests/test_reference_*.py -o junit_family=xunit1 --junitxml=reference.xml
"""
