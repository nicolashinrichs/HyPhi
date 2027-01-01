"""The code in the README and the tutorials must run as written."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required

import pytest

_ROOT = Path(__file__).resolve().parents[2]

# Documents whose python blocks are run, each with the size reductions (text in the document, text
# used in the test) that keep it fast. A reduction that no longer matches the document fails the test.
_DOCS = {
    "README.md": {},
    "docs/tutorials/pseudo-pairs.md": {},
    "tutorials/HyPhi_FRC_examples.md": {"n = 1000 ": "n = 60 ", "k = 50 ": "k = 6 ", "trez = 100 ": "trez = 4 "},
}


@pytest.mark.parametrize("doc", sorted(_DOCS))
def test_documented_code_runs(doc, tmp_path, monkeypatch):
    path = _ROOT / doc
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
    assert blocks, "no python block found"
    code = "\n".join(blocks)
    for full, small in _DOCS[doc].items():
        assert code.count(full) == 1, f"{full!r} does not occur exactly once in {doc}"
        code = code.replace(full, small)
    monkeypatch.chdir(tmp_path)  # a figure an example saves lands in the temporary folder
    exec(compile(code, str(path), "exec"), {"__name__": "__doc_example__"})  # noqa: S102
