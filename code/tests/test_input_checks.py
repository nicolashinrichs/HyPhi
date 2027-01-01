"""Error messages for a wrong shape, a missing file or a missing extra."""

import subprocess
import sys

import hyphi.simulation
import networkx as nx
import numpy as np
import pytest
from hyphi.analyses import build_sliding_window_graphs
from hyphi.io_brainhack import build_kuramoto_paths, build_prebase_paths
from hyphi.modeling.windowing import build_graphs_from_matrices, sliding_window_plv
from hyphi.null_models import circular_time_shift, phase_randomize
from hyphi.stats import required_sample_size


# --- windows and graph builders ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("win_size", "win_stride", "match"), [(0, 10, "win_size"), (-3, 10, "win_size"), (50, 0, "win_stride")]
)
def test_sliding_window_plv_rejects_an_empty_window_or_stride(win_size, win_stride, match):
    """The window and the stride are at least one sample."""
    phases = np.random.default_rng(0).uniform(-np.pi, np.pi, (6, 200))
    with pytest.raises(ValueError, match=match):
        sliding_window_plv(phases, win_size, win_stride)


def test_sliding_window_plv_accepts_a_nested_list():
    """A list of rows is read like the array it describes."""
    phases = np.random.default_rng(0).uniform(-np.pi, np.pi, (4, 120))
    from_list = sliding_window_plv(phases.tolist(), 60, 60)
    from_array = sliding_window_plv(phases, 60, 60)
    assert len(from_list) == len(from_array) == 2
    for a, b in zip(from_list, from_array, strict=True):
        np.testing.assert_array_equal(nx.to_numpy_array(a), nx.to_numpy_array(b))


def test_graph_builders_name_a_wrong_shape():
    """One 2-D matrix is no sequence of matrices, and a 1-D array is no matrix."""
    matrix = np.array([[0.0, 0.9, 0.3], [0.9, 0.0, 0.5], [0.3, 0.5, 0.0]])
    with pytest.raises(ValueError, match="sequence of 2-D matrices"):
        build_graphs_from_matrices(matrix)
    assert build_graphs_from_matrices([matrix])[0].number_of_edges() == 3
    with pytest.raises(ValueError, match="connectivity must be"):
        build_sliding_window_graphs(np.arange(4.0))
    assert build_sliding_window_graphs(matrix.tolist())[0].number_of_edges() == 3


# --- surrogates -------------------------------------------------------------------------------------


@pytest.mark.parametrize("surrogate", [phase_randomize, circular_time_shift])
def test_signal_surrogates_name_a_wrong_shape(surrogate):
    """A 3-D array is refused; a list is read as an array."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"\(T,\) or \(n_channels, T\)"):
        surrogate(np.zeros((2, 3, 16)), rng=rng)
    signal = rng.standard_normal((3, 64))
    np.testing.assert_array_equal(
        surrogate(signal.tolist(), rng=np.random.default_rng(1)), surrogate(signal, rng=np.random.default_rng(1))
    )


# --- data loaders -----------------------------------------------------------------------------------


@pytest.mark.parametrize("builder", [build_kuramoto_paths, build_prebase_paths])
def test_missing_data_files_name_the_folder_searched(builder, tmp_path):
    """The message gives the folder besides the missing indices."""
    with pytest.raises(FileNotFoundError, match=tmp_path.name):
        builder(indices=[1], base_dir=tmp_path)


# --- optional extras --------------------------------------------------------------------------------


def test_a_missing_extra_names_its_install_command(monkeypatch):
    """A missing optional package keeps its ImportError and gains a note with the extra to install."""
    monkeypatch.setitem(sys.modules, "statsmodels.stats.power", None)
    with pytest.raises(ImportError) as info:
        required_sample_size(0.5)
    assert any("hyphi[stats]" in note for note in info.value.__notes__)


def test_simulation_names_the_sim_extra_for_its_jax_functions():
    """Without JAX the simulator names are absent; asking for one says which extra brings it."""
    with pytest.raises(AttributeError, match=r"hyphi\[sim\]"):
        hyphi.simulation.__getattr__("simulate_kuramoto")
    with pytest.raises(AttributeError, match="no attribute 'no_such_name'"):
        hyphi.simulation.__getattr__("no_such_name")


_WITHOUT_JAX = """
import importlib.abc
import sys


class NoJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("jax", "jaxlib"):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)


sys.meta_path.insert(0, NoJax())
import hyphi.simulation
from hyphi.simulation import gen_weighted_sw  # the generators that do not need JAX still import

assert "simulate_kuramoto" not in hyphi.simulation.__all__
try:
    hyphi.simulation.simulate_kuramoto
except AttributeError as exc:
    assert "hyphi[sim]" in str(exc), exc
else:
    raise AssertionError("attribute access raised nothing")
try:
    from hyphi.simulation.kuramoto_simulations import simulate_kuramoto
except ModuleNotFoundError as exc:
    assert exc.name == "jax", exc.name
    assert any("hyphi[sim]" in note for note in getattr(exc, "__notes__", ())), "no install note"
else:
    raise AssertionError("the import raised nothing")
"""


def test_without_jax_the_simulation_imports_name_the_sim_extra():
    """In an interpreter where JAX cannot be imported, attribute access and the module import name the extra."""
    out = subprocess.run([sys.executable, "-c", _WITHOUT_JAX], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
