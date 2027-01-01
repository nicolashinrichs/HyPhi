"""
Seeded test graphs, their hand-over to the package, and a tally of the comparisons.

The package takes its graphs as ``networkx.Graph`` objects, so the weight matrices of the reference
functions are converted here.
"""

from collections.abc import Callable

import networkx as nx
import numpy as np


def random_weights(
    n: int,
    density: float,
    seed: int,
    *,
    low: float = 0.05,
    high: float = 0.95,
    connected: bool = True,
    weighted: bool = True,
) -> np.ndarray:
    """
    Seeded random graph as a symmetric weight matrix.

    Each pair of nodes is joined with probability ``density``. A connected graph also gets a random
    path through all nodes. A disconnected graph has no edge between the first and the second half
    of the nodes, and its last node is isolated. Weights are uniform on ``[low, high]``, or 1 for an
    unweighted graph.
    """
    rng = np.random.default_rng(seed)
    edge = np.triu(rng.random((n, n)) < density, 1)
    if connected:
        order = rng.permutation(n)
        edge[np.minimum(order[:-1], order[1:]), np.maximum(order[:-1], order[1:])] = True
    else:
        edge[: n // 2, n // 2 :] = False
        edge[:, n - 1] = False
    weights = np.where(edge, rng.uniform(low, high, (n, n)) if weighted else 1.0, 0.0)
    return weights + weights.T


def to_networkx(
    weights: np.ndarray,
    *,
    weight_attribute: bool = True,
    labels: list | None = None,
    shuffle: np.random.Generator | None = None,
) -> nx.Graph:
    """
    Build the graph of a weight matrix for the package.

    Parameters
    ----------
    weights : np.ndarray
        Symmetric weight matrix; entries greater than zero above the diagonal become edges.
    weight_attribute : bool
        If False the edges carry no ``weight`` attribute (an unweighted graph).
    labels : list, optional
        Label of node ``i``; the index itself if omitted.
    shuffle : np.random.Generator, optional
        If given, nodes and edges are inserted in random order and each edge in a random direction.

    """
    n = weights.shape[0]
    names = list(range(n)) if labels is None else list(labels)
    nodes = list(range(n))
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(weights, 1) > 0), strict=True)]
    if shuffle is not None:
        nodes = [nodes[k] for k in shuffle.permutation(n)]
        edges = [edges[k] if shuffle.integers(2) else edges[k][::-1] for k in shuffle.permutation(len(edges))]
    graph = nx.Graph()
    graph.add_nodes_from(names[i] for i in nodes)
    for i, j in edges:
        if weight_attribute:
            graph.add_edge(names[i], names[j], weight=float(weights[i, j]))
        else:
            graph.add_edge(names[i], names[j])
    return graph


def edge_values(graph: nx.Graph, attribute: str, labels: list | None = None) -> dict[tuple[int, int], float]:
    """Read an edge attribute into a dictionary keyed by the node indices ``(i, j)`` with ``i < j``."""
    index = None if labels is None else {label: i for i, label in enumerate(labels)}
    values = {}
    for u, v, data in graph.edges(data=True):
        i, j = (u, v) if index is None else (index[u], index[v])
        values[min(i, j), max(i, j)] = float(data[attribute])
    return values


class Tally:
    """
    Count the comparisons with one reference function and keep the largest deviation.

    The deviation of a value is ``|got - expected| / max(1, |expected|)``: absolute for an expected
    value up to 1 in size, relative above. A value that is not a number has an infinite deviation,
    and a tally without any comparison cannot be reported.
    """

    def __init__(self, reference: str) -> None:
        self.reference = reference
        self.count = 0
        self.worst = 0.0

    def scalar(self, got: float, expected: float) -> None:
        """Compare one value with its reference."""
        self.count += 1
        deviation = abs(float(got) - float(expected)) / max(1.0, abs(float(expected)))
        self.worst = max(self.worst, deviation if np.isfinite(deviation) else np.inf)

    def edges(self, got: dict[tuple[int, int], float], expected: np.ndarray) -> None:
        """Compare a value per edge with a reference matrix that holds NaN where there is no edge."""
        n = expected.shape[0]
        reference_edges = {(i, j) for i in range(n) for j in range(i + 1, n) if not np.isnan(expected[i, j])}
        if set(got) != reference_edges:
            raise AssertionError(f"edge sets differ: {sorted(set(got) ^ reference_edges)}")
        for (i, j), value in got.items():
            self.scalar(value, expected[i, j])

    def report(self, record_property: Callable[[str, object], None]) -> float:
        """Attach the tally to the test report (``--junitxml``) and return the largest deviation."""
        if self.count == 0:
            raise AssertionError(f"no value was compared with {self.reference}")
        record_property(f"comparisons[{self.reference}]", self.count)
        record_property(f"largest_deviation[{self.reference}]", self.worst)
        return self.worst
