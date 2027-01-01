"""
Tests for the loader of adjacency pickles (``hyphi.io_brainhack``).

The matrix equals the one of NetworkX, the two older import paths give the same function, and a pickle
of another NetworkX version can be read.
"""

# %% Import
import pickle

import hyphi.communities_centrality.adjacency_from_pickle as comm_mod
import hyphi.io_brainhack as io_mod
import hyphi.spectral.adjacency_from_pickle as spec_mod
import networkx as nx
import numpy as np
import pytest
from hyphi import communities_centrality as comm_pkg
from hyphi import spectral as spec_pkg
from hyphi.io_brainhack import load_pickle_adjacency


def _pickle_graph(graph, tmp_path):
    """Write ``graph`` to a pickle under ``tmp_path`` and return the path."""
    path = tmp_path / "graph.pickle"
    with path.open("wb") as f:
        pickle.dump(graph, f)
    return path


class _ScalarAdjGraph:
    """Graph-like object whose ``_adj`` maps neighbors to bare scalar weights, not attr dicts."""

    # At module level, so that pickle finds it.
    def __init__(self, adj):
        self._adj = adj


# %% Round-trip >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def test_round_trip_matches_networkx(tmp_path):
    """A pickled weighted graph gives the adjacency matrix of NetworkX."""
    g = nx.Graph()
    g.add_edge("a", "b", weight=0.7)
    g.add_edge("b", "c", weight=0.2)
    g.add_edge("a", "c", weight=0.5)
    path = _pickle_graph(g, tmp_path)

    loaded = load_pickle_adjacency(path)
    expected = nx.to_numpy_array(g, nodelist=list(g.nodes()), weight="weight")
    np.testing.assert_allclose(loaded, expected)


def test_custom_weight_key_and_missing_default(tmp_path):
    """weight_key names the attribute; an edge without it has weight 1.0."""
    g = nx.Graph()
    g.add_edge("a", "b", plv=0.4)
    g.add_edge("b", "c")  # without 'plv'
    path = _pickle_graph(g, tmp_path)

    loaded = load_pickle_adjacency(path, weight_key="plv")
    nodes = list(g.nodes())
    i_a, i_b, i_c = nodes.index("a"), nodes.index("b"), nodes.index("c")
    assert loaded[i_a, i_b] == pytest.approx(0.4)
    assert loaded[i_b, i_c] == pytest.approx(1.0)


def test_return_nodes_preserves_order(tmp_path):
    """return_nodes=True yields the node order used to index the matrix."""
    g = nx.Graph()
    g.add_edge("x", "y", weight=1.0)
    g.add_edge("y", "z", weight=2.0)
    path = _pickle_graph(g, tmp_path)

    matrix, nodes = load_pickle_adjacency(path, return_nodes=True)
    assert nodes == list(g.nodes())
    assert matrix.shape == (len(nodes), len(nodes))


def test_symmetrize_takes_elementwise_max(tmp_path):
    """symmetrize=True returns max(A, A.T)."""
    g = nx.DiGraph()
    g.add_edge("a", "b", weight=0.9)
    g.add_edge("b", "a", weight=0.3)  # both directions, different weights
    path = _pickle_graph(g, tmp_path)

    raw = load_pickle_adjacency(path)
    sym = load_pickle_adjacency(path, symmetrize=True)
    np.testing.assert_allclose(sym, np.maximum(raw, raw.T))
    # the maximum is 0.9, the sum would be 1.2
    assert not np.allclose(np.maximum(raw, raw.T), raw + raw.T)
    assert not np.allclose(raw, raw.T)


# %% Dedup contract and compatibility >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def test_shims_are_identity_reexports():
    """The older import paths give the same function."""
    assert spec_mod.load_pickle_adjacency is load_pickle_adjacency
    assert comm_mod.load_pickle_adjacency is load_pickle_adjacency
    assert spec_pkg.load_pickle_adjacency is load_pickle_adjacency
    assert comm_pkg.load_pickle_adjacency is load_pickle_adjacency


def test_list_wrapped_pickle_uses_first_item(tmp_path):
    """Of a pickled list the first graph is read."""
    g = nx.Graph()
    g.add_edge("a", "b", weight=0.5)
    path = tmp_path / "wrapped.pickle"
    with path.open("wb") as f:
        pickle.dump([g], f)

    loaded = load_pickle_adjacency(path)
    np.testing.assert_allclose(loaded, nx.to_numpy_array(g, weight="weight"))


def test_scalar_edge_attribute_branch(tmp_path):
    """Edge values can be plain numbers."""
    obj = _ScalarAdjGraph({"a": {"b": 0.5}, "b": {"a": 0.5}})
    path = tmp_path / "scalar.pickle"
    with path.open("wb") as f:
        pickle.dump(obj, f)

    loaded = load_pickle_adjacency(path)
    np.testing.assert_allclose(loaded, np.array([[0.0, 0.5], [0.5, 0.0]]))


def test_compat_fallback_recovers_when_fast_unpickle_fails(tmp_path, monkeypatch):
    """When pickle.load fails, the compatibility loader reads the matrix."""
    # pickle.load fails as it does for a pickle of another NetworkX version (issue #79).
    g = nx.Graph()
    g.add_edge("a", "b", weight=0.7)
    path = _pickle_graph(g, tmp_path)

    calls = {"n": 0}

    def _raising_load(_f):
        calls["n"] += 1
        raise ModuleNotFoundError("simulated cross-networkx-version class path")

    monkeypatch.setattr(io_mod.pickle, "load", _raising_load)
    loaded = load_pickle_adjacency(path)
    np.testing.assert_allclose(loaded, nx.to_numpy_array(g, weight="weight"))
    assert calls["n"] == 1  # pickle.load was tried


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
