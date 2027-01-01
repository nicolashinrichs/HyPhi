"""The executable documentation pages must run as written and print what they show.

Each page listed here holds ``python`` blocks, and below each block that prints, a ``text`` block
with its output. The test runs the code of a page in a fresh interpreter and compares the output with
the page.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_DOCS = Path(__file__).resolve().parents[2] / "docs"
_PAGES = ["choosing-a-curvature.md"]
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# The pages print two decimals; a value may differ in the last one between platforms.
_TOLERANCE = 0.02
# One maths thread, Ollivier-Ricci in the calling process instead of a pool of workers (same values),
# and no figure window.
_ENV = {
    "HYPHI_ORC_SERIAL": "1",
    "MPLBACKEND": "Agg",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def _blocks(text: str, language: str) -> list[str]:
    """Return the bodies of the fenced blocks of one language, in page order."""
    return re.findall(rf"```{language}\n(.*?)```", text, re.S)


@pytest.mark.parametrize("page", _PAGES)
def test_page_runs_and_prints_what_it_shows(page):
    """Run the python blocks of a page and compare the output with its text blocks."""
    text = (_DOCS / page).read_text(encoding="utf-8")
    code = _blocks(text, "python")
    assert code, "no python block found"
    run = subprocess.run(
        [sys.executable, "-"],
        input="\n".join(code),
        env={**os.environ, **_ENV},
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    shown, printed = "".join(_blocks(text, "text")), run.stdout
    # The same words in the same order, and every number within the tolerance.
    assert _NUMBER.sub("0", printed).split() == _NUMBER.sub("0", shown).split(), printed
    numbers = zip(_NUMBER.findall(printed), _NUMBER.findall(shown), strict=True)
    assert all(abs(float(a) - float(b)) <= _TOLERANCE for a, b in numbers), printed
