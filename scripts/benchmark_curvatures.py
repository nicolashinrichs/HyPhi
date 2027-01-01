"""
Benchmark the HyPhi curvature, entropy and null-model functions on seeded synthetic graphs.

For every graph size and edge density the script draws a series of random weighted graphs, one per
window, times each function once per graph and traces the memory of one call. A graph is drawn when
a case first needs it, so a slow case that stops at its time cap builds only the graphs it times.
The script writes three files to the output folder:

- ``benchmark.csv``: one row per case, size and density;
- ``environment.json``: Python, library and platform versions and the arguments of the run;
- ``benchmark.md``: the same results as Markdown tables with one column per size and density.

Cases
-----
- Forman-Ricci: ``compute_frc`` with ``method="1d"``, ``hyphi.backends.forman_curvature`` for the
  same notion (the NumPy kernel, which returns an array of edge values), and augmented Forman-Ricci
  with area faces and with unit faces.
- Ollivier-Ricci: ``compute_orc`` with the process pool and in one process. HyPhi fixes this mode
  when it is imported (``HYPHI_ORC_SERIAL``), so each mode runs in a process of its own.
- Every estimator in ``hyphi.modeling.entropies.ESTIMATORS``, on graphs that already carry 1d
  Forman-Ricci curvature.
- The two graph null models, ``degree_preserving_rewire`` and ``configuration_model_null``.

Measures
--------
Wall time and CPU time are per call, and the CPU time includes the pool workers. The fastest call
is reported because other work on the machine disturbs it least, and the median next to it. The
memory figures come from ``tracemalloc`` during one further call: the peak, and what is still held
once the call has returned (the returned object and any cache). They count the Python objects and
NumPy arrays of the calling process. Memory allocated inside compiled libraries or in pool workers
is not counted.

Usage
-----
    python scripts/benchmark_curvatures.py --sizes 64 128 --densities 0.1 0.3 --windows 300 --max-seconds 5
"""
# ruff: noqa: INP001  (a stand-alone script; the scripts folder is not a package)

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import multiprocessing
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from hyphi.backends import forman_curvature
from hyphi.modeling.entropies import ESTIMATORS
from hyphi.modeling.graph_curvatures import compute_frc, compute_orc
from hyphi.modeling.windowing import build_graphs_from_matrices
from hyphi.null_models import configuration_model_null, degree_preserving_rewire

if TYPE_CHECKING:
    from collections.abc import Callable

    import networkx as nx

# Columns of benchmark.csv and the type of each.
_FIELDS: dict[str, type] = {
    "nodes": int,
    "density": float,
    "edges": int,
    "group": str,
    "case": str,
    "calls": int,
    "wall_ms_min": float,
    "wall_ms_median": float,
    "cpu_ms_min": float,
    "cpu_ms_median": float,
    "peak_mib": float,
    "kept_mib": float,
}

# The Ollivier-Ricci cases and the value of HYPHI_ORC_SERIAL each needs (None: the variable is unset).
_ORC_ENV = "HYPHI_ORC_SERIAL"
_ORC_CASES: dict[str, str | None] = {"ollivier_pool": None, "ollivier_one_process": "1"}

# Distributions whose versions are recorded, because the timings depend on them.
_DISTRIBUTIONS = ("hyphi", "numpy", "scipy", "networkx", "GraphRicciCurvature", "POT", "networkit", "KDEpy")
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

_MIN_NODES = 2
_MIB = 2**20
_FIXED_DIGITS_FROM = 100  # values from here on are printed without decimals


def make_graph(n_nodes: int, density: float, window: int, seed: int) -> nx.Graph:
    """
    Draw the seeded random weighted graph of one window.

    The graph has ``round(density * n_nodes * (n_nodes - 1) / 2)`` edges between node pairs chosen
    uniformly at random, with weights uniform in ``[0.05, 1]``, as a coupling matrix thresholded to a
    fixed density would give. Its seed depends on the size, the number of edges and the window only,
    so a run split over several calls draws the same graphs.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    density : float
        Share of the node pairs that carry an edge, in ``(0, 1]``.
    window : int
        Position of the graph in the series.
    seed : int
        Base seed.

    Returns
    -------
    networkx.Graph
        A weighted graph without self-loops.

    """
    rows, cols = np.triu_indices(n_nodes, k=1)
    n_edges = round(density * rows.size)
    rng = np.random.default_rng((seed, n_nodes, n_edges, window))
    keep = rng.choice(rows.size, size=n_edges, replace=False)
    matrix = np.zeros((n_nodes, n_nodes))
    matrix[rows[keep], cols[keep]] = rng.uniform(0.05, 1.0, size=n_edges)
    return build_graphs_from_matrices([matrix + matrix.T])[0]


def make_graphs(n_nodes: int, density: float, n_windows: int, seed: int) -> list[nx.Graph]:
    """
    Draw a seeded series of random weighted graphs, one per window (see :func:`make_graph`).

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    density : float
        Share of the node pairs that carry an edge, in ``(0, 1]``.
    n_windows : int
        Number of graphs.
    seed : int
        Base seed.

    Returns
    -------
    list of networkx.Graph
        One weighted graph per window.

    """
    return [make_graph(n_nodes, density, window, seed) for window in range(n_windows)]


def build_cases(seed: int) -> dict[str, tuple[str, Callable]]:
    """
    Return the benchmark cases as ``{name: (group, function of one graph)}``.

    Parameters
    ----------
    seed : int
        Seed of the generator the null models draw from.

    Returns
    -------
    dict
        The cases in the order of the tables: curvatures, entropy estimators, null models.

    """
    rng = np.random.default_rng(seed)
    cases: dict[str, tuple[str, Callable]] = {
        "forman_1d": ("curvature", lambda g: compute_frc(g, method="1d")),
        "forman_1d_kernel": ("curvature", lambda g: forman_curvature(g, method="1d")),
        "forman_augmented_area": ("curvature", lambda g: compute_frc(g, method="augmented", face_weight="area")),
        "forman_augmented_unit": ("curvature", lambda g: compute_frc(g, method="augmented", face_weight="unit")),
    }
    cases.update(dict.fromkeys(_ORC_CASES, ("curvature", compute_orc)))
    seen = set()
    for name, estimator in ESTIMATORS.items():
        if estimator not in seen:  # an alias such as "kde" is timed once, under its first name
            seen.add(estimator)
            cases[name] = ("entropy", estimator)
    cases["degree_preserving_rewire"] = ("null", lambda g: degree_preserving_rewire(g, rng=rng))
    cases["configuration_model_null"] = ("null", lambda g: configuration_model_null(g, rng=rng))
    return cases


def _cpu_seconds() -> float:
    """Return the CPU time of this process and of the child processes it has waited for."""
    times = os.times()
    return time.process_time() + times.children_user + times.children_system


def measure(
    call: Callable, get_input: Callable[[int], object], n_windows: int, repetitions: int, max_seconds: float | None
) -> dict[str, float]:
    """
    Time ``call`` on the input of every window and trace the memory of one further call.

    Parameters
    ----------
    call : callable
        Function of one input.
    get_input : callable
        Returns the input of a window, given its position. It is called outside the timed part.
    n_windows : int
        Number of windows.
    repetitions : int
        Number of timed passes over the windows.
    max_seconds : float or None
        Cap on the seconds of the timed passes, the drawing of their inputs included. Once it is
        reached the remaining calls are skipped; at least one call is always timed.

    Returns
    -------
    dict
        ``calls``, the fastest and the median call in ``wall_ms_min``, ``wall_ms_median``,
        ``cpu_ms_min`` and ``cpu_ms_median``, and ``peak_mib`` and ``kept_mib``.

    """
    call(get_input(0))  # not timed: the first call pays for lazy imports and the first fork
    wall, cpu = [], []
    deadline = time.perf_counter() + (math.inf if max_seconds is None else max_seconds)
    for index in range(n_windows * repetitions):
        if wall and time.perf_counter() >= deadline:
            break
        item = get_input(index % n_windows)
        cpu_start, wall_start = _cpu_seconds(), time.perf_counter()
        call(item)
        wall.append(time.perf_counter() - wall_start)
        cpu.append(_cpu_seconds() - cpu_start)
    item = get_input(0)
    tracemalloc.start()
    result = call(item)
    kept, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return {
        "calls": len(wall),
        "wall_ms_min": 1e3 * min(wall),
        "wall_ms_median": 1e3 * statistics.median(wall),
        "cpu_ms_min": 1e3 * min(cpu),
        "cpu_ms_median": 1e3 * statistics.median(cpu),
        "peak_mib": peak / _MIB,
        "kept_mib": kept / _MIB,
    }


def run_configuration(n_nodes: int, density: float, names: list[str], args: argparse.Namespace) -> list[dict]:
    """
    Run the named cases on one graph size and density.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    density : float
        Edge density.
    names : list of str
        Case names, keys of :func:`build_cases`.
    args : argparse.Namespace
        The parsed arguments (``windows``, ``repetitions``, ``seed``, ``max_seconds``).

    Returns
    -------
    list of dict
        One row per case, with the keys of ``benchmark.csv``.

    """
    cases = build_cases(args.seed)

    @functools.cache
    def graph(window: int) -> nx.Graph:
        return make_graph(n_nodes, density, window, args.seed)

    @functools.cache
    def curved(window: int) -> nx.Graph:  # the same graph with 1d Forman-Ricci curvature, for the entropy cases
        return forman_curvature(graph(window), method="1d", annotate=True)

    rows = []
    for name in names:
        group, call = cases[name]
        get_input = curved if group == "entropy" else graph
        result = measure(call, get_input, args.windows, args.repetitions, args.max_seconds)
        row = {"nodes": n_nodes, "density": density, "edges": graph(0).number_of_edges(), "group": group}
        rows.append(row | {"case": name} | result)
        print(f"N={n_nodes} d={density:g} {name}: {result['wall_ms_min']:.3f} ms ({result['calls']} calls)")
    return rows


def read_rows(path: Path) -> list[dict]:
    """
    Read a ``benchmark.csv`` back into typed rows.

    Parameters
    ----------
    path : pathlib.Path
        The CSV file.

    Returns
    -------
    list of dict
        One row per line, with numbers as numbers.

    """
    with path.open(newline="") as handle:
        return [{key: _FIELDS[key](value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _run_in_child(case: str, args: argparse.Namespace) -> list[dict]:
    """Run one Ollivier-Ricci case in a new process whose environment sets its mode."""
    serial = _ORC_CASES[case]
    if serial is None and "fork" not in multiprocessing.get_all_start_methods():
        print(f"{case}: skipped, this platform cannot fork a process pool")
        return []
    env = {key: value for key, value in os.environ.items() if key != _ORC_ENV}
    if serial is not None:
        env[_ORC_ENV] = serial
    with tempfile.TemporaryDirectory() as folder:
        command = [sys.executable, __file__, "--child", "--cases", case, "--output", folder]
        command += ["--sizes", *map(str, args.sizes), "--densities", *map(str, args.densities)]
        command += ["--windows", str(args.windows), "--repetitions", str(args.repetitions), "--seed", str(args.seed)]
        if args.max_seconds is not None:
            command += ["--max-seconds", str(args.max_seconds)]
        subprocess.run(command, env=env, check=True)  # noqa: S603 (this interpreter, this file, parsed arguments)
        return read_rows(Path(folder) / "benchmark.csv")


def _format(value: float) -> str:
    """Format a number with three significant digits."""
    return f"{value:.0f}" if value >= _FIXED_DIGITS_FROM else f"{value:.3g}"


def markdown_tables(rows: list[dict]) -> str:
    """
    Render benchmark rows as Markdown tables with one column per size and density.

    Parameters
    ----------
    rows : list of dict
        Rows as returned by :func:`run_configuration` or :func:`read_rows`.

    Returns
    -------
    str
        Four tables: wall time, CPU time and memory per call, and the number of timed calls.

    """
    configurations = sorted({(row["nodes"], row["density"]) for row in rows})
    cases = list(dict.fromkeys((row["group"], row["case"]) for row in rows))
    lookup = {(row["group"], row["case"], row["nodes"], row["density"]): row for row in rows}

    def table(title: str, cell: Callable[[dict], str]) -> str:
        header = " | ".join(f"N={n}, d={d:g}" for n, d in configurations)
        lines = [f"## {title}", "", f"| group | case | {header} |", "|---|---|" + "---:|" * len(configurations)]
        for group, case in cases:
            found = [lookup.get((group, case, n, d)) for n, d in configurations]
            cells = " | ".join(cell(row) if row else "" for row in found)
            lines.append(f"| {group} | `{case}` | {cells} |")
        return "\n".join(lines)

    def pair(first: str, second: str) -> Callable[[dict], str]:
        return lambda row: f"{_format(row[first])} / {_format(row[second])}"

    tables = [
        table("Wall time per call in milliseconds, fastest / median", pair("wall_ms_min", "wall_ms_median")),
        table("CPU time per call in milliseconds, fastest / median", pair("cpu_ms_min", "cpu_ms_median")),
        table("Memory per call in MiB, peak / kept after the call", pair("peak_mib", "kept_mib")),
        table("Timed calls", lambda row: str(row["calls"])),
    ]
    return "\n\n".join(tables) + "\n"


def _version(distribution: str) -> str | None:
    """Return the installed version of a distribution, or None when it is absent."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _load_average() -> list[float] | None:
    """Return the system load averages, or None where the platform does not report them."""
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def describe_environment(args: argparse.Namespace) -> dict:
    """
    Describe the software, the platform and the run, without any host or user name.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments. The output folder is left out because a path can hold a user name.

    Returns
    -------
    dict
        Versions, platform, architecture, core count, thread settings, load and arguments.

    """
    arguments = {key: value for key, value in vars(args).items() if key not in ("output", "child")}
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "versions": {name: _version(name) for name in _DISTRIBUTIONS},
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "logical_cores": os.cpu_count(),
        "threads": {name: os.environ.get(name) for name in _THREAD_VARIABLES},
        "load_average_start": _load_average(),
        "arguments": arguments,
    }


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark and write ``benchmark.csv``, ``environment.json`` and ``benchmark.md``."""
    cases = build_cases(0)
    parser = argparse.ArgumentParser(description="Benchmark HyPhi curvatures, entropies and null models.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[32, 64], help="numbers of nodes")
    parser.add_argument("--densities", type=float, nargs="+", default=[0.1, 0.3], help="edge densities in (0, 1]")
    parser.add_argument("--windows", type=int, default=20, help="graphs per size and density")
    parser.add_argument("--repetitions", type=int, default=3, help="timed passes over the graphs")
    parser.add_argument("--output", type=Path, default=Path("results/benchmarks"), help="output folder")
    parser.add_argument("--seed", type=int, default=0, help="base seed of the graphs and the null models")
    parser.add_argument("--max-seconds", type=float, default=None, help="cap on the timed seconds of one case")
    parser.add_argument("--cases", nargs="+", choices=list(cases), default=list(cases), help="cases to run")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if min(args.sizes) < _MIN_NODES or min(args.windows, args.repetitions) < 1:
        parser.error("sizes must be at least 2, windows and repetitions at least 1")
    if any(not 0 < d <= 1 or round(d * n * (n - 1) / 2) < 1 for n in args.sizes for d in args.densities):
        parser.error("every density must lie in (0, 1] and give at least one edge at every size")

    environment = describe_environment(args)
    inline = [name for name in args.cases if args.child or name not in _ORC_CASES]
    rows = [row for n in args.sizes for d in args.densities for row in run_configuration(n, d, inline, args)]
    if not args.child:
        for name in args.cases:
            if name in _ORC_CASES:
                rows += _run_in_child(name, args)
    order = list(cases)
    rows.sort(key=lambda row: (row["nodes"], row["density"], order.index(row["case"])))
    environment["load_average_end"] = _load_average()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "benchmark.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    (args.output / "benchmark.md").write_text(markdown_tables(rows))
    print(f"Wrote benchmark.csv, environment.json and benchmark.md to {args.output}/")


if __name__ == "__main__":
    main()
