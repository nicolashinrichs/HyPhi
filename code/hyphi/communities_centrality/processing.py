"""
Communities and centrality of graphs, one by one or for a folder.

:func:`find_centrality` reads a graph pickle and returns the adjacency matrix, the graph, and a table with
the Louvain community and the degree and betweenness centrality of every node. :func:`process_folder` does
this for every ``*.pkl`` of a folder and writes ``<prefix>_processed_{graph.pkl, matrix.npy, stats.csv}``.
:func:`plot_processed_graph` draws one result. The module can be run with
``python -m hyphi.communities_centrality.processing`` from the root of the repository.

Author: Nicolás Hinrichs
Years: 2024
"""

# %% Import

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms import community

from .adjacency_from_pickle import load_pickle_adjacency

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def find_centrality(file_path: str | Path):
    """Calculate matrix, graph, communities, and centrality."""
    adj_matrix = load_pickle_adjacency(file_path)
    graph = nx.from_numpy_array(adj_matrix)

    # Calculate communities
    found_communities = community.louvain_communities(graph, weight="weight", seed=42)
    node_to_community = {node: i for i, comm in enumerate(found_communities) for node in comm}

    # Calculate centrality
    deg_centrality = nx.degree_centrality(graph)
    bet_centrality = nx.betweenness_centrality(graph, weight="weight")

    # Build results table
    results = pd.DataFrame(
        {
            "Community": pd.Series(node_to_community),
            "Degree": pd.Series(deg_centrality),
            "Betweenness": pd.Series(bet_centrality),
        }
    )

    return adj_matrix, graph, results


def process_folder(
    input_folder: str | Path,
    output_folder: str | Path,
    pattern: str = "*.pkl",
):
    """
    Find centrality measures in a set of files.

    Parameters
    ----------
    input_folder
        Folder containing ...

    output_folder
        Folder containing sample-based results of ``find_centrality``

    pattern
        file pattern to detect in input_folder

    Returns
    -------
    Returns the list of processed prefixes.

    """
    output_folder = Path(output_folder)
    output_folder.mkdir(exist_ok=True)

    processed = []
    for file_path in sorted(Path(input_folder).glob(pattern)):
        adj_matrix, graph, results = find_centrality(file_path)

        prefix = file_path.name.split("_")[0]
        output_base = f"{prefix}_processed"

        with (output_folder / f"{output_base}_graph.pkl").open("wb") as f:
            pickle.dump(graph, f)

        np.save(output_folder / f"{output_base}_matrix.npy", adj_matrix)
        results.to_csv(output_folder / f"{output_base}_stats.csv")

        processed.append(prefix)

    return processed


# %% Graph visualization


def plot_processed_graph(
    graph_pkl_path: str | Path,
    stats_csv_path: str | Path,
    figsize: tuple[int, int] = (10, 8),
    cmap: str = "tab20",
    seed: int = 42,
    show: bool = False,
) -> plt.Figure:
    """
    Render a community / centrality plot for a single ``find_centrality`` result.

    Parameters
    ----------
    graph_pkl_path
        Path to the ``..._processed_graph.pkl`` produced by :func:`process_folder`.
    stats_csv_path
        Path to the matching ``..._processed_stats.csv``.
    figsize, cmap, seed
        Forwarded to matplotlib / networkx.
    show
        If True, also call :func:`matplotlib.pyplot.show`.

    Returns
    -------
    matplotlib.figure.Figure

    """
    with Path(graph_pkl_path).open("rb") as f:
        G: nx.Graph = pickle.load(f)
    df: pd.DataFrame = pd.read_csv(filepath_or_buffer=stats_csv_path, index_col=0)

    node_colors = [df.loc[node, "Community"] for node in G.nodes()]
    node_sizes = [df.loc[node, "Betweenness"] * 5000 + 50 for node in G.nodes()]

    fig = plt.figure(figsize=figsize)
    pos = nx.spring_layout(G, seed=seed)
    nx.draw(
        G,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        cmap=cmap,
        with_labels=False,
        edge_color="gray",
        alpha=0.8,
        width=0.5,
    )
    plt.axis("off")
    if show:
        plt.show()
    return fig


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
