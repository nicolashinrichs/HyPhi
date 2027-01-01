"""The benchmark script runs at toy size and writes its three files."""

import json
import multiprocessing
import platform
import runpy
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_curvatures.py"
_TIMED_CALLS = 2  # two windows, one repetition
_TABLES = 4  # wall time, CPU time, memory, timed calls


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """Run the script once on two 12-node graphs; return its namespace and its output folder."""
    script = runpy.run_path(str(_SCRIPT), run_name="benchmark_curvatures")
    out = tmp_path_factory.mktemp("benchmark")
    toy = ["--sizes", "12", "--densities", "0.5", "--windows", "2", "--repetitions", "1"]
    script["main"]([*toy, "--output", str(out)])
    return script, out


def test_csv_has_one_timed_row_per_case(bench):
    """Every case, both Ollivier-Ricci modes included, is timed on every window."""
    script, out = bench
    rows = script["read_rows"](out / "benchmark.csv")
    cases = list(script["build_cases"](0))
    if "fork" not in multiprocessing.get_all_start_methods():  # no process pool on this platform
        cases.remove("ollivier_pool")
    assert [row["case"] for row in rows] == cases
    for row in rows:
        assert (row["nodes"], row["edges"], row["calls"]) == (12, 33, _TIMED_CALLS)
        assert 0 < row["wall_ms_min"] <= row["wall_ms_median"]
        assert 0 <= row["cpu_ms_min"] <= row["cpu_ms_median"]
        assert 0 <= row["kept_mib"] <= row["peak_mib"]


def test_graphs_are_seeded(bench):
    """The same arguments draw the same graphs, whatever else a run contains."""
    make_graphs = bench[0]["make_graphs"]
    first, again = make_graphs(12, 0.5, 2, seed=0), make_graphs(12, 0.5, 3, seed=0)
    assert [sorted(g.edges(data="weight")) for g in first] == [sorted(g.edges(data="weight")) for g in again[:2]]
    assert sorted(first[0].edges()) != sorted(first[1].edges())


def test_environment_names_no_host_or_user(bench):
    """The environment record holds versions and the platform; no field can hold a host, user or path."""
    out = bench[1]
    text = (out / "environment.json").read_text()
    environment = json.loads(text)
    assert set(environment) == {
        "python",
        "implementation",
        "versions",
        "platform",
        "architecture",
        "logical_cores",
        "threads",
        "load_average_start",
        "load_average_end",
        "arguments",
    }
    assert environment["python"] == platform.python_version()
    assert environment["architecture"] == platform.machine()
    assert {"numpy", "scipy"} <= environment["versions"].keys()
    assert "output" not in environment["arguments"]
    assert str(out) not in text


def test_markdown_has_one_column_per_configuration(bench):
    """The Markdown file holds the four tables, with one column for the one configuration."""
    text = (bench[1] / "benchmark.md").read_text()
    assert text.count("| group | case | N=12, d=0.5 |") == _TABLES
    assert "| curvature | `ollivier_one_process` |" in text
