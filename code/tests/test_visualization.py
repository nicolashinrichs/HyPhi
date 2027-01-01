"""Smoke tests: every function exported by hyphi.visualization draws on a small graph without raising."""

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required

import hyphi.visualization as vis
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from hyphi.modeling.graph_curvatures import compute_frc, extract_curvatures
from matplotlib.collections import LineCollection


def _calls(out_dir):
    graph = compute_frc(nx.karate_club_graph(), method="1d")
    nx.set_edge_attributes(graph, dict.fromkeys(graph.edges(), 0.1), "ricciCurvature")
    parts = [set(range(17)), set(range(17, 34))]
    curv = extract_curvatures(graph)
    by_edge = dict(zip(graph.edges(), curv.tolist(), strict=True))
    return {
        "curvature_distribution": lambda: vis.curvature_distribution(
            [curv, curv + 1], ["a", "b"], "d", out_dir, save=False
        ),
        "plot_curvature_distribution": lambda: vis.plot_curvature_distribution(curv),
        "plot_curvature_network": lambda: vis.plot_curvature_network(graph),
        "plot_curvature_network_layouts": lambda: vis.plot_curvature_network_layouts(graph),
        "plot_gdd_heatmap": lambda: vis.plot_gdd_heatmap(np.abs(np.random.default_rng(0).standard_normal((4, 4)))),
        "plot_network": lambda: vis.plot_network(graph),
        "plot_successive_gdd": lambda: vis.plot_successive_gdd({1: 0.2, 2: 0.4, 3: 0.1}),
        "plot_weight_distribution": lambda: vis.plot_weight_distribution(graph),
        "plot_weight_distributions_by_matrix": lambda: vis.plot_weight_distributions_by_matrix(
            {1: by_edge, 2: by_edge}
        ),
        "visualize_graph_partitions_colors": lambda: vis.visualize_graph_partitions_colors(
            graph, parts, "x", save=False
        ),
        "visualize_graph_partitions_markers": lambda: vis.visualize_graph_partitions_markers(
            graph, parts, "x", save=False
        ),
        "visualize_graph_with_curvature": lambda: vis.visualize_graph_with_curvature(graph, "x", save_dir=out_dir),
    }


def test_every_exported_function_has_a_smoke_call(tmp_path):
    assert set(_calls(tmp_path)) == set(vis.__all__)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("name", sorted(vis.__all__))
def test_exported_plotting_function_runs(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # any file a helper saves lands in the temporary folder
    try:
        _calls(tmp_path)[name]()
    finally:
        plt.close("all")


@pytest.mark.parametrize("plot", [vis.plot_curvature_network, vis.plot_curvature_network_layouts])
def test_curvature_network_plots_colour_the_smallest_value_red(plot):
    """By default the scale of both network plots runs from red at the smallest value to blue at the largest."""
    fig = plot(compute_frc(nx.karate_club_graph(), method="1d"))
    (edges,) = [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]
    smallest, largest = edges.get_cmap()([0.0, 1.0])
    assert smallest[0] > smallest[2]  # more red than blue
    assert largest[2] > largest[0]  # more blue than red
    plt.close(fig)
