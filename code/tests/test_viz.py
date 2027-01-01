"""
Tests for the viz package.

Render every figure on a headless backend and check its curvature scale, its layout, its text and its
two themes. No test compares pixels with a stored image.
"""

# %% Import
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pytest
from hyphi.modeling.graph_curvatures import compute_frc
from hyphi.viz import (
    CURVATURE_CMAP,
    PERSON_COLORS,
    THEMES,
    animate_curvature_entropy,
    curvature_cmap,
    curvature_norm,
    plot_curvature_distribution,
    plot_curvature_entropy,
    plot_dyadic_graph,
    plot_node_topography,
    rc_params,
)
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.colors import BoundaryNorm, TwoSlopeNorm, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import StepPatch
from matplotlib.text import Text

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o

_NUMBER = re.compile(r"[\N{MINUS SIGN}-]?\d+(\.\d+)?")
_LABELS = {"curvature", "edge curvature", "edges", "window", "curvature entropy (nats)"}


def _dyadic_graph(n_per_brain=4, seed=0):
    """Return a graph of two complete groups joined by three edges, with a signed value on every edge."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_brain
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from((u, v) for u in range(n) for v in range(u + 1, n) if (u < n_per_brain) == (v < n_per_brain))
    graph.add_edges_from([(0, n_per_brain), (1, n_per_brain), (0, n - 1)])
    nx.set_edge_attributes(graph, {edge: float(rng.normal(0, 5)) for edge in graph.edges}, "formanCurvature")
    return graph


def _edge_collections(fig):
    return [c for c in fig.axes[0].collections if isinstance(c, LineCollection)]


def _node_collections(fig):
    return [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]


def _node_positions(fig):
    return np.vstack([c.get_offsets() for c in _node_collections(fig)])


def _all_axes(fig):
    return [each for ax in fig.axes for each in (ax, *ax.child_axes)]


def _strings(fig):
    fig.canvas.draw()  # tick labels get their text when the figure is drawn
    return {text.get_text() for text in fig.findobj(Text) if text.get_text().strip()}


def _figures(theme):
    """One figure of every plotting function, with every optional mark switched on."""
    rng = np.random.default_rng(1)
    graph = _dyadic_graph()
    values = np.array([k for _, _, k in graph.edges(data="formanCurvature")])
    entropy = rng.uniform(0, 3, 12)
    animation = animate_curvature_entropy(entropy, theme=theme)
    animation._fig.canvas.draw()  # the first draw starts the animation, as showing or saving it would
    return {
        "dyadic": plot_dyadic_graph(graph, theme=theme),
        "distribution": plot_curvature_distribution(values, reference=values + 1, theme=theme),
        "entropy": plot_curvature_entropy(entropy, onset=5.5, mark=8, theme=theme),
        "topography": plot_node_topography(rng.standard_normal(8), rng.standard_normal((8, 2)), theme=theme),
        "animation": animation._fig,
    }


def _structure(fig):
    """Return what a figure shows apart from its colours: where the axes are and what they hold."""
    fig.canvas.draw()
    axes = _all_axes(fig)
    return {
        "positions": [np.round(ax.get_position().bounds, 6).tolist() for ax in axes],
        "limits": [np.round([*ax.get_xlim(), *ax.get_ylim()], 6).tolist() for ax in axes],
        "artists": [(len(ax.lines), len(ax.collections), len(ax.patches), len(ax.texts)) for ax in axes],
        "lines": [np.round(line.get_xydata(), 6).tolist() for ax in axes for line in ax.lines],
        "offsets": [np.round(c.get_offsets(), 6).tolist() for ax in axes for c in ax.collections],
        "bars": [np.round(patch.get_extents().bounds, 6).tolist() for ax in axes for patch in ax.patches],
        "strings": sorted(text.get_text() for text in fig.findobj(Text) if text.get_text().strip()),
    }


class TestCurvatureNorm:
    """The shared curvature normalisation is symmetric about 0 and clips only when asked to."""

    def test_symmetric_and_no_clip(self):
        """Limits are symmetric and cover the most extreme value, even beyond [-1, 1]."""
        extreme = 5.0
        norm = curvature_norm([-4.0, -1.0, 0.0, 2.0, extreme])
        assert norm.vcenter == 0.0
        assert norm.vmin == -extreme
        assert norm.vmax == extreme

    def test_all_zero_falls_back_to_unit(self):
        """Without a value other than 0 the limits are -1 and 1."""
        for values in ([0.0, 0.0, 0.0], []):
            norm = curvature_norm(values)
            assert norm.vmin == -1.0
            assert norm.vmax == 1.0

    def test_quantile_sets_a_symmetric_limit_below_the_maximum(self):
        """With a quantile the limit is that quantile of the magnitudes, the same on both sides of 0."""
        values = np.array([-20.0, -3.0, -2.0, -1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, np.nan])
        norm = curvature_norm(values, quantile=0.9)
        assert norm.vcenter == 0.0
        assert norm.vmax == pytest.approx(np.quantile(np.abs(values[:-1]), 0.9))
        assert norm.vmin == -norm.vmax
        assert norm.vmax < np.abs(values[:-1]).max()

    def test_quantile_on_mostly_zero_values_falls_back_to_the_maximum(self):
        """A quantile that falls on the zeros does not collapse the scale."""
        norm = curvature_norm([0.0] * 20 + [4.0], quantile=0.9)
        assert (norm.vmin, norm.vmax) == (-4.0, 4.0)

    @pytest.mark.parametrize("quantile", [0, 2])
    def test_quantile_outside_its_range_is_rejected(self, quantile):
        """A quantile outside (0, 1] raises."""
        with pytest.raises(ValueError, match="must be"):
            curvature_norm([1.0, 2.0], quantile=quantile)


class TestCurvatureColours:
    """Negative curvature is red and positive curvature blue, in both themes."""

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_negative_end_is_red_and_positive_end_is_blue(self, theme):
        """The two ends of the scale keep their meaning in both themes; the middle is the text colour."""
        cmap = curvature_cmap(theme)
        red, _, blue = to_rgb(cmap(0.0))
        assert red > blue
        red, _, blue = to_rgb(cmap(1.0))
        assert blue > red
        assert to_hex(cmap(0.5)) == THEMES[theme]["ink"].lower()

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_lightness_runs_one_way_on_each_arm(self, theme):
        """From either end to 0 the colours only darken (light theme) or only lighten (dark theme)."""
        cmap = curvature_cmap(theme)
        luma = cmap(np.linspace(0, 1, 201))[:, :3] @ np.array([0.2126, 0.7152, 0.0722])
        towards_zero = np.r_[np.diff(luma[:101]), -np.diff(luma[100:])]
        assert (towards_zero <= 0).all() or (towards_zero >= 0).all()
        assert (luma[100] < luma[[0, -1]].min()) == (theme == "light")

    def test_default_colormap_is_the_light_one(self):
        """CURVATURE_CMAP keeps its name and holds the colormap of the light theme."""
        assert np.array_equal(CURVATURE_CMAP(np.linspace(0, 1, 9)), curvature_cmap("light")(np.linspace(0, 1, 9)))

    def test_unknown_theme_is_rejected(self):
        """A theme that does not exist raises and names the ones that do."""
        with pytest.raises(ValueError, match=r"dark.*light"):
            curvature_cmap("sepia")
        with pytest.raises(ValueError, match=r"dark.*light"):
            rc_params("sepia")


class TestStyle:
    """The settings of a theme name one font and scale with the base size."""

    def test_font_family_is_one_installed_family(self):
        """The settings name a single family that Matplotlib finds without falling back."""
        (family,) = rc_params()["font.family"]
        assert font_manager.findfont(family, fallback_to_default=False)

    def test_font_size_scales_labels_and_ticks(self):
        """A larger base size gives larger axis labels, with tick labels one point below."""
        settings = rc_params("dark", font_size=15)
        assert (settings["axes.labelsize"], settings["xtick.labelsize"], settings["ytick.labelsize"]) == (15, 14, 14)


class TestFigures:
    """Every plotting function returns a Figure on a headless backend."""

    def test_plot_dyadic_graph(self):
        """A dyadic graph with curvature renders to a Figure."""
        graph = compute_frc(nx.complete_graph(6), method="1d")
        fig = plot_dyadic_graph(graph, split=3)
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_node_topography(self):
        """Per-node values at 2D positions render to a Figure with a colour key and no title."""
        rng = np.random.default_rng(0)
        for diverging in (True, False):
            fig = plot_node_topography(rng.standard_normal(8), rng.standard_normal((8, 2)), diverging=diverging)
            assert isinstance(fig, Figure)
            assert len(fig.axes[0].child_axes) == 1
            assert fig.axes[0].get_title() == ""
            plt.close(fig)

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_plot_node_topography_clips_at_the_quantile_and_outlines_in_the_text_colour(self, theme):
        """The diverging scale has its limits at the 0.9 quantile of the magnitudes; the outline is the text colour."""
        values = np.r_[np.linspace(-1, 1, 19), 50.0]
        fig = plot_node_topography(values, np.random.default_rng(0).standard_normal((20, 2)), theme=theme)
        (nodes,) = fig.axes[0].collections
        assert nodes.norm.vmax == pytest.approx(np.quantile(np.abs(values), 0.9))
        assert nodes.norm.vmin == -nodes.norm.vmax
        assert to_hex(nodes.get_edgecolors()[0]) == THEMES[theme]["ink"].lower()
        plt.close(fig)

    def test_key_of_a_scale_that_does_not_cross_zero_has_no_tick_at_zero(self):
        """A sequential scale is labelled at its two ends only."""
        positions = np.random.default_rng(0).standard_normal((5, 2))
        fig = plot_node_topography(np.arange(1.0, 6.0), positions, diverging=False)
        fig.canvas.draw()
        (key,) = fig.axes[0].child_axes
        assert [label.get_text() for label in key.get_xticklabels()] == ["1", "5"]
        plt.close(fig)

    def test_plot_node_topography_draws_a_title_only_when_given(self):
        """The title is an option, off by default."""
        fig = plot_node_topography(np.arange(4.0), np.random.default_rng(0).standard_normal((4, 2)), title="alpha")
        assert fig.axes[0].get_title() == "alpha"
        plt.close(fig)

    def test_plot_node_topography_draws_on_given_axes(self):
        """With ax the nodes and the key land on that axes and no new figure is made."""
        fig, ax = plt.subplots()
        positions = np.random.default_rng(0).standard_normal((4, 2))
        assert plot_node_topography(np.arange(4.0), positions, ax=ax) is fig
        assert len(ax.collections) == 1
        assert len(ax.child_axes) == 1
        plt.close(fig)

    def test_plot_node_topography_rejects_bad_positions(self):
        """Mismatched positions raise a clear error."""
        with pytest.raises(ValueError, match="positions must be"):
            plot_node_topography(np.zeros(4), np.zeros((3, 2)))

    def test_plot_curvature_entropy(self):
        """An entropy series renders to a Figure."""
        fig = plot_curvature_entropy(np.array([0.1, 0.5, 0.3, 0.8]))
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_plot_curvature_distribution(self):
        """A set of curvature values renders to a Figure."""
        fig = plot_curvature_distribution(np.random.default_rng(0).standard_normal(40))
        assert isinstance(fig, Figure)
        plt.close(fig)

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_figures_hold_no_words_beyond_their_labels(self, theme):
        """Every string in a figure is a number or an axis label; no function sets a title."""
        for name, fig in _figures(theme).items():
            strings = _strings(fig)
            words = {s for s in strings if not _NUMBER.fullmatch(s)}
            assert words <= _LABELS, f"{name}: {words - _LABELS}"
            assert all(ax.get_title(loc) == "" for ax in _all_axes(fig) for loc in ("left", "center", "right")), name
        plt.close("all")


class TestThemes:
    """The light and the dark variant of a figure differ in colour only, and nothing else is touched."""

    def test_light_and_dark_draw_the_same_figure(self):
        """Both themes give the same axes, limits, artists, data and strings."""
        light, dark = _figures("light"), _figures("dark")
        for name in light:
            assert _structure(light[name]) == _structure(dark[name]), name
        plt.close("all")

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_page_colour_is_the_one_of_the_theme(self, theme):
        """The figure and its axes have the page colour of the theme."""
        for name, fig in _figures(theme).items():
            assert to_hex(fig.get_facecolor()) == THEMES[theme]["page"].lower(), name
        plt.close("all")

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_edges_and_bars_use_the_scale_of_the_theme(self, theme):
        """The same curvature value has the colour of its theme's scale on the graph and in the histogram."""
        graph = _dyadic_graph()
        fig = plot_dyadic_graph(graph, theme=theme)
        fig.canvas.draw()
        (lines,) = _edge_collections(fig)
        assert np.allclose(lines.get_edgecolors(), curvature_cmap(theme)(lines.norm(lines.get_array())))
        values = lines.get_array()
        edges = np.histogram_bin_edges(values, 10)
        bars = plot_curvature_distribution(values, bins=edges, norm=lines.norm, theme=theme).axes[0].patches
        centres = (edges[:-1] + edges[1:]) / 2
        assert np.allclose([bar.get_facecolor() for bar in bars], curvature_cmap(theme)(lines.norm(centres)))
        plt.close("all")

    def test_global_settings_are_left_alone(self):
        """No plotting function changes Matplotlib's global settings."""
        before = dict(matplotlib.rcParams)
        for theme in THEMES:
            _figures(theme)
        plt.close("all")
        assert dict(matplotlib.rcParams) == before

    def test_import_leaves_the_global_settings_alone(self, tmp_path):
        """networkit, which GraphRicciCurvature imports, calls ``seaborn.set_style`` at its import.

        A stand-in for seaborn lets the test see that call without the ``viz`` extra.
        """
        stand_in = 'import matplotlib\n\n\ndef set_style(_):\n    matplotlib.rcParams["axes.grid"] = True\n'
        (tmp_path / "seaborn.py").write_text(stand_in)
        code = (
            f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import matplotlib; matplotlib.use('Agg'); "
            "before = dict(matplotlib.rcParams); import hyphi; assert 'seaborn' in sys.modules; "
            "assert dict(matplotlib.rcParams) == before"
        )
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_figure_keeps_its_theme_when_drawn_later(self, theme):
        """A figure drawn after the call, as savefig does, has the text and page colours of its theme."""
        fig = plot_curvature_entropy(np.array([0.1, 0.5, 0.3, 0.8]), onset=1.5, mark=2, theme=theme)
        fig.canvas.draw()
        ax = fig.axes[0]
        labels = [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]
        assert {to_hex(label.get_color()) for label in labels} == {THEMES[theme]["ink"].lower()}
        onset, series, marked = ax.lines
        assert {to_hex(line.get_color()) for line in (onset, series)} == {THEMES[theme]["ink"].lower()}
        assert to_hex(marked.get_markeredgecolor()) == THEMES[theme]["ink"].lower()
        assert to_hex(marked.get_markerfacecolor()) == THEMES[theme]["page"].lower()
        assert to_hex(fig.get_facecolor()) == to_hex(ax.get_facecolor()) == THEMES[theme]["page"].lower()
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
        plt.close(fig)

    def test_unknown_theme_is_rejected_by_every_function(self):
        """A plotting function raises for a theme that does not exist, before it draws anything."""
        graph = _dyadic_graph()
        open_before = plt.get_fignums()
        calls = [
            lambda: plot_dyadic_graph(graph, theme="sepia"),
            lambda: plot_curvature_distribution(np.arange(5.0), theme="sepia"),
            lambda: plot_curvature_entropy(np.arange(5.0), theme="sepia"),
            lambda: animate_curvature_entropy(np.arange(5.0), theme="sepia"),
            lambda: plot_node_topography(np.arange(4.0), np.zeros((4, 2)), theme="sepia"),
        ]
        for call in calls:
            with pytest.raises(ValueError, match=r"dark.*light"):
                call()
        assert plt.get_fignums() == open_before

    def test_person_colours_are_the_same_in_both_themes(self):
        """Person A and person B keep their colours; only the outline of the nodes follows the theme."""
        graph = _dyadic_graph()
        for theme in THEMES:
            fig = plot_dyadic_graph(graph, theme=theme)
            nodes = _node_collections(fig)
            assert [to_hex(c.get_facecolors()[0]) for c in nodes] == [colour.lower() for colour in PERSON_COLORS]
            assert {to_hex(c.get_edgecolors()[0]) for c in nodes} == {THEMES[theme]["outline"].lower()}
            plt.close(fig)


class TestDyadicCurvature:
    """plot_dyadic_graph auto-detects the curvature attribute, draws every edge, and adds a colour key."""

    def test_orc_attribute_is_auto_detected_and_coloured(self):
        """A graph with ricciCurvature is coloured by default."""
        graph = nx.complete_graph(6)
        nx.set_edge_attributes(graph, {e: float(i) - 3.0 for i, e in enumerate(graph.edges)}, "ricciCurvature")
        fig = plot_dyadic_graph(graph, split=3)  # curvature=None -> auto-detect
        (lines,) = _edge_collections(fig)
        assert sorted(lines.get_array()) == sorted(float(i) - 3.0 for i in range(graph.number_of_edges()))
        assert len(fig.axes[0].child_axes) == 1  # the colour key sits inside the axes of the graph
        plt.close(fig)

    def test_missing_explicit_attribute_warns(self):
        """A missing attribute gives a warning when the graph has another curvature."""
        graph = compute_frc(nx.complete_graph(6), method="1d")  # carries formanCurvature
        with pytest.warns(UserWarning, match="ricciCurvature"):
            fig = plot_dyadic_graph(graph, curvature="ricciCurvature")
        plt.close(fig)

    def test_draws_every_edge_with_partial_curvature(self):
        """Edges without the curvature attribute are drawn in grey."""
        graph = nx.path_graph(6)  # 5 edges
        edges = list(graph.edges)
        nx.set_edge_attributes(graph, dict.fromkeys(edges[:3], 1.0), "formanCurvature")
        fig = plot_dyadic_graph(graph, split=3)
        drawn = sum(len(c.get_segments()) for c in fig.axes[0].collections if isinstance(c, LineCollection))
        assert drawn == graph.number_of_edges()  # all 5 edges drawn, coloured + grey
        plain = next(c for c in _edge_collections(fig) if c.get_array() is None)
        assert to_hex(plain.get_colors()[0]) == THEMES["light"]["muted"].lower()
        plt.close(fig)

    def test_graph_without_curvature_has_text_coloured_edges_and_no_key(self):
        """A plain coupling graph is drawn in the text colour, without a colour key."""
        graph = nx.complete_graph(6)
        fig = plot_dyadic_graph(graph)
        (lines,) = _edge_collections(fig)
        assert len(lines.get_segments()) == graph.number_of_edges()
        assert to_hex(lines.get_colors()[0]) == THEMES["light"]["ink"].lower()
        assert fig.axes[0].child_axes == []
        plt.close(fig)

    def test_default_scale_is_symmetric_and_clips_at_the_quantile(self):
        """Without a norm the scale is centred on 0 with its limits at the 0.9 quantile of the magnitudes."""
        graph = _dyadic_graph()
        fig = plot_dyadic_graph(graph)
        (lines,) = _edge_collections(fig)
        values = np.abs([k for _, _, k in graph.edges(data="formanCurvature")])
        assert lines.norm.vcenter == 0.0
        assert lines.norm.vmin == -lines.norm.vmax
        assert lines.norm.vmax == pytest.approx(np.quantile(values, 0.9))
        plt.close(fig)

    def test_given_norm_is_used_and_shown_in_the_key(self):
        """A norm that is passed in colours the edges, and a stepped one gives the key one swatch per class."""
        norm = BoundaryNorm(np.arange(-11, 12, 2), curvature_cmap().N, clip=True)
        fig = plot_dyadic_graph(_dyadic_graph(), norm=norm)
        (lines,) = _edge_collections(fig)
        assert lines.norm is norm
        fig.canvas.draw()
        centres = np.clip(2 * np.round(lines.get_array() / 2), -10, 10)  # the class each value falls in
        on_the_scale = curvature_cmap()(TwoSlopeNorm(vcenter=0.0, vmin=-10.0, vmax=10.0)(centres))
        assert np.allclose(lines.get_edgecolors(), on_the_scale, atol=0.01)  # to one level of the colormap
        (key,) = fig.axes[0].child_axes
        fig.canvas.draw()
        assert key.get_xticks().tolist() == [-10.0, 0.0, 10.0]
        assert [label.get_text() for label in key.get_xticklabels()] == ["\N{MINUS SIGN}10", "0", "10"]
        (swatches,) = key.collections
        assert swatches.get_array().size == len(norm.boundaries) - 1
        plt.close(fig)

    @pytest.mark.parametrize(
        ("limit", "labels"),
        [(63.4, ["\N{MINUS SIGN}63", "0", "63"]), (0.1234, ["\N{MINUS SIGN}0.12", "0", "0.12"])],
    )
    def test_key_numbers_have_two_significant_digits(self, limit, labels):
        """The key of a continuous scale is labelled at its two limits and at 0, with two significant digits."""
        fig = plot_dyadic_graph(_dyadic_graph(), norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit))
        fig.canvas.draw()
        (key,) = fig.axes[0].child_axes
        assert [label.get_text() for label in key.get_xticklabels()] == labels
        plt.close(fig)

    def test_key_can_be_left_out_or_moved(self):
        """key=False draws no key; a tuple places it at those fractions of the axes."""
        graph = _dyadic_graph()
        fig = plot_dyadic_graph(graph, key=False)
        assert fig.axes[0].child_axes == []
        plt.close(fig)
        fig = plot_dyadic_graph(graph, key=(0.8, 0.5, 0.1, 0.04))
        fig.canvas.draw()
        ax, (key,) = fig.axes[0], fig.axes[0].child_axes
        placed = key.get_position().bounds
        box = ax.get_position()
        expected = (box.x0 + 0.8 * box.width, box.y0 + 0.5 * box.height, 0.1 * box.width, 0.04 * box.height)
        assert np.allclose(placed, expected)
        plt.close(fig)

    def test_inter_brain_edges_are_drawn_last_and_the_most_negative_on_top(self):
        """Within-brain edges come first; in each group the values fall, so the most negative is on top."""
        graph = _dyadic_graph()
        fig = plot_dyadic_graph(graph)
        (lines,) = _edge_collections(fig)
        values = lines.get_array()
        n_between, split = 3, 4
        within, between = values[:-n_between], values[-n_between:]
        expected = sorted(k for u, v, k in graph.edges(data="formanCurvature") if (u < split) != (v < split))
        assert sorted(between) == expected
        assert (np.diff(within) <= 0).all()
        assert (np.diff(between) <= 0).all()
        plt.close(fig)


class TestDyadicLayout:
    """The two-ring layout depends on the number of nodes only."""

    def test_same_positions_for_every_graph_of_one_size(self):
        """Two different graphs on the same nodes put every node in the same place, with the same limits."""
        first, second = plot_dyadic_graph(_dyadic_graph(seed=0)), plot_dyadic_graph(nx.path_graph(8))
        assert np.array_equal(_node_positions(first), _node_positions(second))
        assert first.axes[0].get_xlim() == second.axes[0].get_xlim()
        assert first.axes[0].get_ylim() == second.axes[0].get_ylim()
        plt.close("all")

    def test_rings_mirror_each_other_and_face_at_node_zero(self):
        """Brain B is the mirror image of brain A, and node 0 of each is the one nearest the other brain."""
        xy = _node_positions(plot_dyadic_graph(nx.empty_graph(10)))
        a, b = xy[:5], xy[5:]
        assert np.allclose(a * [-1, 1], b)
        assert a[:, 0].argmax() == 0
        assert b[:, 0].argmin() == 0
        assert np.allclose(np.hypot(a[:, 0] - a[:, 0].mean(), a[:, 1] - a[:, 1].mean()), 1.0)
        plt.close("all")

    def test_edges_bend_away_from_the_centre(self):
        """An edge within a brain bends away from the centre of the ring, an inter-brain edge away from the gap."""
        graph = nx.empty_graph(8)
        graph.add_edges_from([(0, 1), (1, 5)])  # within brain A, and between the brains
        fig = plot_dyadic_graph(graph)
        xy = _node_positions(fig)
        (lines,) = _edge_collections(fig)
        within, between = lines.get_segments()
        clearly = 0.05  # in units of the ring radius
        for curve, (u, v), centre in ((within, (0, 1), xy[:4].mean(axis=0)), (between, (1, 5), xy.mean(axis=0))):
            assert np.allclose(curve[[0, -1]], xy[[u, v]])
            half = len(curve) // 2
            middle_of_curve, middle_of_chord = curve[half - 1 : half + 1].mean(axis=0), xy[[u, v]].mean(axis=0)
            assert np.hypot(*(middle_of_curve - centre)) > np.hypot(*(middle_of_chord - centre)) + clearly
        plt.close(fig)

    def test_edges_lie_under_the_nodes(self):
        """Every edge, coloured or plain, is drawn below the nodes."""
        graph = nx.path_graph(6)
        nx.set_edge_attributes(graph, dict.fromkeys(list(graph.edges)[:3], 1.0), "formanCurvature")
        fig = plot_dyadic_graph(graph)
        plain_and_coloured = 2
        assert len(_edge_collections(fig)) == plain_and_coloured
        lowest_node = min(c.get_zorder() for c in _node_collections(fig))
        assert all(c.get_zorder() < lowest_node for c in _edge_collections(fig))
        plt.close(fig)

    def test_marks_get_smaller_for_larger_graphs(self):
        """Node size, outline and edge width are at their largest for a small graph and shrink for a large one."""
        largest_size, largest_width, smallest_width, largest_outline = 330.0, 2.6, 0.6, 1.3
        small = plot_dyadic_graph(_dyadic_graph(4))
        large = plot_dyadic_graph(_dyadic_graph(32))
        sizes = [_node_collections(fig)[0].get_sizes()[0] for fig in (small, large)]
        widths = [_edge_collections(fig)[0].get_linewidths()[0] for fig in (small, large)]
        outlines = [_node_collections(fig)[0].get_linewidths()[0] for fig in (small, large)]
        assert sizes == [largest_size, largest_size * 8 / 32]
        assert widths[0] == pytest.approx(largest_width)
        assert smallest_width <= widths[1] < widths[0]
        assert outlines[0] == pytest.approx(largest_outline)
        assert outlines[1] == pytest.approx(0.11 * np.sqrt(sizes[1]))  # a ninth of the diameter of the node
        fixed = plot_dyadic_graph(_dyadic_graph(32), node_size=50.0, edge_width=1.0)
        assert _node_collections(fixed)[0].get_sizes()[0] == pytest.approx(50.0)
        assert _edge_collections(fixed)[0].get_linewidths()[0] == pytest.approx(1.0)
        plt.close("all")


class TestDistribution:
    """plot_curvature_distribution draws the histogram in the colours of the curvature scale."""

    def test_bars_count_every_value(self):
        """The bar heights add up to the number of finite values."""
        values = np.r_[np.random.default_rng(0).normal(0, 4, 50), np.nan]
        fig = plot_curvature_distribution(values, bins=12)
        heights = [patch.get_height() for patch in fig.axes[0].patches]
        n_bins, n_values = 12, 50
        assert len(heights) == n_bins
        assert sum(heights) == n_values
        plt.close(fig)

    @pytest.mark.parametrize("theme", sorted(THEMES))
    def test_bar_colours_follow_the_norm_at_the_bin_centres(self, theme):
        """Each bar has the colour its centre has on the scale of the theme."""
        values = np.random.default_rng(0).normal(0, 4, 50)
        edges = np.arange(-12.0, 13.0, 2.0)
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-10.0, vmax=10.0)
        fig = plot_curvature_distribution(values, bins=edges, norm=norm, theme=theme)
        centres = (edges[:-1] + edges[1:]) / 2
        colours = np.array([patch.get_facecolor() for patch in fig.axes[0].patches])
        assert np.allclose(colours, curvature_cmap(theme)(norm(centres)))
        assert colours[0, 0] > colours[0, 2]  # a negative bin is red
        assert colours[-1, 2] > colours[-1, 0]  # a positive bin is blue
        plt.close(fig)

    def test_default_scale_is_the_default_scale_of_the_graph(self):
        """Without a norm the limits sit at the 0.9 quantile of the magnitudes, as in plot_dyadic_graph."""
        values = np.r_[np.random.default_rng(0).normal(0, 4, 50), 60.0]
        edges = np.histogram_bin_edges(values, 12)
        fig = plot_curvature_distribution(values, bins=edges)
        centres = (edges[:-1] + edges[1:]) / 2
        colours = np.array([patch.get_facecolor() for patch in fig.axes[0].patches])
        assert np.allclose(colours, curvature_cmap()(curvature_norm(values, quantile=0.9)(centres)))
        plt.close(fig)

    def test_reference_adds_one_outline_on_the_same_bins(self):
        """A second set of values is drawn as one outline and widens the bins to hold both sets."""
        values, reference = np.array([1.0, 2.0, 3.0]), np.array([8.0, 9.0, 9.5, 10.0])
        default_bins = 20
        fig = plot_curvature_distribution(values)
        assert len(fig.axes[0].patches) == default_bins  # bars only, no outline
        fig = plot_curvature_distribution(values, reference=reference)
        (outline,) = [patch for patch in fig.axes[0].patches if isinstance(patch, StepPatch)]
        assert outline.get_data().values.sum() == len(reference)
        assert to_hex(outline.get_edgecolor()) == THEMES["light"]["muted"].lower()
        assert outline.get_data().edges[[0, -1]].tolist() == [values.min(), reference.max()]
        plt.close("all")


class TestEntropyMarks:
    """plot_curvature_entropy marks a known change and single windows on request."""

    def test_onset_adds_one_dashed_line(self):
        """A known change is drawn as one dashed vertical line at its position."""
        entropy = np.array([0.1, 0.5, 0.3, 0.8])
        plain = plot_curvature_entropy(entropy)
        with_onset = plot_curvature_entropy(entropy, onset=1.5)
        assert len(with_onset.axes[0].lines) == len(plain.axes[0].lines) + 1
        (dashed,) = [line for line in with_onset.axes[0].lines if line.get_linestyle() != "-"]
        assert set(dashed.get_xdata()) == {1.5}
        plt.close("all")

    def test_mark_adds_one_open_marker_per_window(self):
        """An open circle is drawn on each window that mark names."""
        entropy, x = np.array([0.1, 0.5, 0.3, 0.8]), np.array([10.0, 20.0, 30.0, 40.0])
        fig = plot_curvature_entropy(entropy, x=x, mark=2)
        (marker,) = [line for line in fig.axes[0].lines if line.get_linestyle() == "None"]
        assert marker.get_xydata().tolist() == [[30.0, 0.3]]
        assert to_hex(marker.get_markerfacecolor()) == THEMES["light"]["page"].lower()
        fig = plot_curvature_entropy(entropy, x=x, mark=[0, 3])
        (marker,) = [line for line in fig.axes[0].lines if line.get_linestyle() == "None"]
        assert marker.get_xydata().tolist() == [[10.0, 0.1], [40.0, 0.8]]
        plt.close("all")

    def test_labels_are_the_ones_given(self):
        """The two axis labels are the ones passed in; the defaults name the window and the entropy."""
        fig = plot_curvature_entropy(np.array([0.1, 0.5]))
        assert (fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()) == ("window", "curvature entropy (nats)")
        fig = plot_curvature_entropy(np.array([0.1, 0.5]), xlabel="time (s)", ylabel="entropy")
        assert (fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()) == ("time (s)", "entropy")
        plt.close("all")

    def test_given_axes_are_drawn_on(self):
        """With ax the series lands on that axes and no new figure is made."""
        fig, ax = plt.subplots()
        assert plot_curvature_entropy(np.array([0.1, 0.5, 0.3]), ax=ax, onset=1.0, mark=1) is fig
        series_onset_and_marker = 3
        assert len(ax.lines) == series_onset_and_marker
        plt.close(fig)

    def test_series_shows_on_a_dark_axes_of_the_caller(self):
        """On an axes that is passed in, the series has the colour of its labels and the marks its background."""
        with plt.style.context("dark_background"):
            fig, ax = plt.subplots()
        plot_curvature_entropy(np.array([0.1, 0.5, 0.3]), ax=ax, onset=1.0, mark=1)
        onset, series, marked = ax.lines
        label_colour = to_hex(ax.xaxis.label.get_color())
        assert label_colour != THEMES["light"]["ink"].lower()
        assert {to_hex(onset.get_color()), to_hex(series.get_color()), to_hex(marked.get_markeredgecolor())} == {
            label_colour
        }
        assert to_hex(marked.get_markerfacecolor()) == to_hex(ax.get_facecolor())
        plt.close(fig)


class TestAnimation:
    """The animation returns a FuncAnimation that renders frames without error."""

    def test_animate_curvature_entropy(self):
        """The animation object is a FuncAnimation and a frame can be drawn."""
        entropy = np.array([0.1, 0.4, 0.2, 0.9, 0.5])
        anim = animate_curvature_entropy(entropy)
        assert isinstance(anim, FuncAnimation)
        # Drawing the canvas exercises the frame-update function.
        anim._fig.canvas.draw()
        plt.close(anim._fig)

    def test_animate_empty_series_does_not_crash(self):
        """An empty series gives an animation with default limits."""
        anim = animate_curvature_entropy(np.array([]))
        assert isinstance(anim, FuncAnimation)
        plt.close(anim._fig)

    def test_length_mismatch_raises(self):
        """x needs one value per window, in the plot and in the animation."""
        with pytest.raises(ValueError, match="must match"):
            plot_curvature_entropy(np.array([0.1, 0.2, 0.3]), x=np.array([0.0, 1.0]))
        with pytest.raises(ValueError, match="must match"):
            animate_curvature_entropy(np.array([0.1, 0.2, 0.3]), x=np.array([0.0, 1.0]))


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
