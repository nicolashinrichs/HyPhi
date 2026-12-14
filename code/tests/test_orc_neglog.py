"""Regression test: Ollivier-Ricci curvature must map coupling SIMILARITY weights to a
transport DISTANCE before the optimal transport; otherwise the transport runs on the
wrong geometry.

GraphRicciCurvature treats the edge ``weight`` as the DISTANCE in its transport shortest
paths. HyPhi maps similarity to length (stronger coupling -> shorter distance):
``metric="inverse"`` (``1 / w``, the default since 2.3.0) or ``metric="neglog"``
(``-log(w)``, the 2.2.0 default, tested here against a golden). ``metric="raw"`` keeps the
pre-2.2.0 behaviour, which is incorrect for similarity weights. See ``_orc_distance_graph``.
"""

import math

import networkx as nx
import pytest

from hyphi.modeling.graph_curvatures import _GRC_MIN_LENGTH, _orc_distance_graph, compute_orc

# A small fixed coupling-similarity graph and the neglog ORC it must reproduce
# (alpha=0.5, exp_power=2.0, method="OTD"). Regenerate GOLDEN only if the
# ORC convention is deliberately changed.
_EDGES = [(0, 1, 0.9), (1, 2, 0.5), (2, 3, 0.7), (3, 0, 0.4), (0, 2, 0.3), (1, 3, 0.6)]
_GOLDEN = {
    (0, 1): 0.16567,
    (0, 3): 0.642108,
    (0, 2): 0.662712,
    (1, 2): 0.540963,
    (1, 3): 0.530118,
    (2, 3): 0.660607,
}


def _graph():
    g = nx.Graph()
    for u, v, w in _EDGES:
        g.add_edge(u, v, weight=w)
    return g


def _orc(metric):
    kwargs = {} if metric is None else {"metric": metric}
    h = compute_orc(_graph(), alpha=0.5, base=math.e, exp_power=2.0, method="OTD", **kwargs)
    return {tuple(sorted(e)): h[e[0]][e[1]]["ricciCurvature"] for e in h.edges()}


def test_transform_formula():
    """neglog: weight clipped to [1e-6, 1], dist = -log(w), floored at 1e-6; inverse: dist = 1 / w."""
    h = _orc_distance_graph(_graph(), "neglog")
    for u, v, w in _EDGES:
        expected = max(-math.log(min(max(w, 1e-6), 1.0)), 1e-6)
        assert h[u][v]["weight"] == pytest.approx(expected, abs=1e-12)
    h = _orc_distance_graph(_graph(), "inverse")
    for u, v, w in _EDGES:
        assert h[u][v]["weight"] == pytest.approx(1.0 / w, abs=1e-12)


def test_neglog_length_stays_above_the_library_cut_off():
    """A weight of 1 (or more) must not fall below GraphRicciCurvature's 1e-7 length cut-off."""
    g = nx.Graph()
    g.add_edge(0, 1, weight=1.0)
    g.add_edge(1, 2, weight=5.0)
    h = _orc_distance_graph(g, "neglog")
    assert min(d["weight"] for _, _, d in h.edges(data=True)) > _GRC_MIN_LENGTH


def test_default_metric_is_inverse():
    """The default metric is inverse (since 2.3.0)."""
    default, inverse = _orc(None), _orc("inverse")
    for k, v in inverse.items():
        assert default[k] == pytest.approx(v, abs=1e-12)


def test_golden_neglog_orc():
    got = _orc("neglog")
    for k, v in _GOLDEN.items():
        assert got[k] == pytest.approx(v, abs=1e-4), f"edge {k}: {got[k]} != golden {v}"


def test_neglog_differs_from_raw():
    """The bug this guards against: raw similarity weights give a different (wrong) ORC."""
    neglog, raw = _orc("neglog"), _orc("raw")
    max_diff = max(abs(neglog[k] - raw[k]) for k in neglog)
    assert max_diff > 1e-2, "neglog and raw ORC are indistinguishable; the transform is not applied"


def test_bad_metric_raises():
    with pytest.raises(ValueError):
        _orc_distance_graph(_graph(), "similarity")


@pytest.mark.parametrize("w", [0.0, -0.3, math.inf, math.nan])
def test_inverse_rejects_non_positive_weights(w):
    """Lengths 1 / w need positive finite weights."""
    g = _graph()
    g.add_edge(0, 9, weight=w)
    with pytest.raises(ValueError, match="positive finite"):
        _orc_distance_graph(g, "inverse")
