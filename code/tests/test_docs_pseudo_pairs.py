"""The pseudo-pair tutorial's code must run as written."""

import re
from pathlib import Path

_DOC = Path(__file__).resolve().parents[2] / "docs" / "tutorials" / "pseudo-pairs.md"


def test_pseudo_pair_tutorial_runs():
    blocks = re.findall(r"```python\n(.*?)```", _DOC.read_text(encoding="utf-8"), re.S)
    assert blocks, "no python block found"
    exec(compile("\n".join(blocks), str(_DOC), "exec"), {"__name__": "__doc_example__"})  # noqa: S102
