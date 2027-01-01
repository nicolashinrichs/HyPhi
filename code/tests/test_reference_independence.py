"""
The reference implementations must stay independent of the code they check.

Each reference module may import the standard library and NumPy; ``ollivier`` may also import SciPy
for its linear programme, and ``cases``, which is test support, NetworkX for the hand-over of graphs
to the package. The tally that every comparison test uses is checked here too.
"""

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from .reference.cases import Tally

REFERENCE = Path(__file__).parent / "reference"
EXTRA = {"ollivier.py": {"scipy"}, "cases.py": {"networkx"}}


@pytest.mark.parametrize("module", sorted(REFERENCE.glob("*.py")), ids=lambda path: path.name)
def test_reference_module_imports_no_code_of_the_package_or_its_libraries(module):
    """Every absolute import of a reference module names the standard library, NumPy or a listed exception."""
    imported = set()
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    allowed = sys.stdlib_module_names | {"numpy"} | EXTRA.get(module.name, set())
    assert imported <= allowed


def test_tally_fails_on_a_value_that_is_not_a_number_and_on_an_empty_comparison():
    """The largest deviation is infinite after a value that is not a number, and nothing compared is an error."""
    properties = {}
    tally = Tally("example")
    with pytest.raises(AssertionError, match="no value was compared"):
        tally.report(properties.__setitem__)

    expected = np.array([[np.nan, 2.0], [2.0, np.nan]])
    tally.edges({(0, 1): 2.0 + 1e-9}, expected)  # relative to the expected size: 1e-9 / 2
    assert tally.report(properties.__setitem__) == pytest.approx(5e-10, rel=1e-3)
    assert properties["comparisons[example]"] == 1

    tally.scalar(math.nan, 1.0)
    assert tally.report(properties.__setitem__) == math.inf
    with pytest.raises(AssertionError, match="edge sets differ"):
        tally.edges({(0, 1): 2.0}, np.full((2, 2), np.nan))
