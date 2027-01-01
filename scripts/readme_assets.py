"""
Draw the images of the README and of the documentation front page.

Every image is written twice, for a light and for a dark page, with the plotting functions of
``hyphi.viz``:

- ``banner-<theme>.png``: the name of the package, one line on what it does, and two seconds of the
  signals of four channels of each person;
- ``overview-<theme>.png``: the coupling graph of one window, the distribution of its edge
  curvatures, and the entropy of that distribution in every window;
- ``step-1-graph-<theme>.webp`` to ``step-4-entropy-<theme>.webp``: the four steps of the analysis,
  each as a loop over the windows of the recording;
- ``example-<theme>.png``: the figure that the example of the README saves.

Data
----
The recording is the one of the README example: two simulated people with eight channels each,
40 s at 250 Hz, random numbers from seed 0. Every channel of a person carries that person's own
rhythm. From 20 s on, three channels of each person also carry the rhythm of the other person, at
half the strength of their own. One coupling graph is built per 8-s window (stride 1 s) from the
phase-locking values in the 8 to 12 Hz band; its edges are the channel pairs with a phase-locking
value of at least 0.5. Every edge gets its augmented Forman-Ricci curvature, and every window the
entropy of its edge curvatures. With this seed and this cut the edges within each brain stay in every
window.

Usage
-----
    python scripts/readme_assets.py            # writes docs/assets; the same as `make assets`
    python scripts/readme_assets.py --output some/folder

The text is set in Arial where it is installed (see ``hyphi.viz.rc_params`` for the other
families), so the files differ between machines with different fonts.
"""
# ruff: noqa: INP001  (a stand-alone script; the scripts folder is not a package)

from __future__ import annotations

import argparse
import functools
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")  # the script writes files and opens no window

import matplotlib.pyplot as plt
import numpy as np
from hyphi.modeling import compute_afrc_vec, extract_curvatures, vec_entropy
from hyphi.preprocessing import epochs_to_plv_graphs
from hyphi.viz import (
    PERSON_COLORS,
    THEMES,
    curvature_cmap,
    plot_curvature_distribution,
    plot_curvature_entropy,
    plot_dyadic_graph,
    rc_params,
)
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MultipleLocator
from PIL import Image
from scipy.signal import butter, sosfiltfilt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.figure import Figure

SFREQ = 250  # samples per second
N_CHANNELS = 8  # per person
SECONDS = 40  # length of the recording
ONSET = 20  # second from which three channels of each person also carry the other person's rhythm
WINDOW = 8  # seconds per window; the windows are 1 s apart
COUPLED = ([0, 1, 7], [8, 9, 15])  # the three channels of each person that face the other person in the layout
MIN_PLV = 0.5  # an edge is a channel pair with at least this phase-locking value
LIMIT, CLASS_WIDTH = 10, 2  # the colour scale of all images: its limit and the width of one flat class
BEFORE, AFTER = 10, 30  # centres, in seconds, of the two windows that the overview compares
BANNER_LINE = "Tracks the curvature of two-person coupling graphs\nand the entropy of its distribution over time"
BANNER_CHANNELS = [0, 1, 2, 3, 8, 9, 10, 11]  # the first four channels of each person
STEPS = {1: "graph", 2: "curvature", 3: "distribution", 4: "entropy"}
FIRST_STEP_SECOND = 12  # centre of the first window that the steps show; they go on in steps of 2 s
FRAME_MS, HOLD_MS = 400, 1000  # duration of one frame of a step, and of the first and the last window
STEP_FONT_SIZE = 15.0  # the steps are shown at half the width of the page
DASHES = (0, (4, 3))  # the line style that marks the onset


@functools.cache
def recording() -> SimpleNamespace:
    """Simulate the recording of the README example once and analyse it window by window."""
    rng = np.random.default_rng(0)
    n_t = SFREQ * SECONDS
    t = np.arange(n_t) / SFREQ
    own = rng.standard_normal((2, n_t))  # each person's own rhythm
    signals = rng.standard_normal((2 * N_CHANNELS, n_t)) + 3 * np.repeat(own, N_CHANNELS, axis=0)  # rows: A, then B
    signals[COUPLED[0]] += 1.5 * own[1] * (t >= ONSET)  # three channels of A also carry B's rhythm
    signals[COUPLED[1]] += 1.5 * own[0] * (t >= ONSET)  # and three channels of B carry A's
    alpha = sosfiltfilt(butter(4, [8, 12], btype="band", fs=SFREQ, output="sos"), signals, axis=1)

    coupling = epochs_to_plv_graphs(alpha, win_size=WINDOW * SFREQ, win_stride=SFREQ)
    for graph in coupling:
        graph.remove_edges_from([(u, v) for u, v, plv in graph.edges(data="weight") if plv < MIN_PLV])
    graphs = compute_afrc_vec(coupling)
    curvatures = [extract_curvatures(graph) for graph in graphs]
    pooled = np.concatenate(curvatures)
    # One scale for all images, in flat classes with the middle one centred on 0. The histograms have one bin
    # per class, so a bar has the colour of its edges on the graph; the bins go on beyond the ends of the scale.
    half = CLASS_WIDTH / 2
    first = CLASS_WIDTH * np.floor((pooled.min() + half) / CLASS_WIDTH) - half
    last = CLASS_WIDTH * np.ceil((pooled.max() + half) / CLASS_WIDTH) - half
    bins = np.arange(first, last + half, CLASS_WIDTH)
    return SimpleNamespace(
        alpha=alpha,
        coupling=coupling,  # the graphs before the curvature step, drawn without colour
        graphs=graphs,
        curvatures=curvatures,
        entropy=vec_entropy(graphs),
        centres=WINDOW / 2 + np.arange(len(graphs)),  # seconds
        bins=bins,
        most_edges_in_a_bin=max(np.histogram(values, bins)[0].max() for values in curvatures),
        norm=BoundaryNorm(np.arange(-LIMIT - half, LIMIT + CLASS_WIDTH, CLASS_WIDTH), curvature_cmap().N, clip=True),
    )


def _window(seconds: float) -> int:
    """Return the index of the window centred at a time."""
    return int(np.argmin(np.abs(recording().centres - seconds)))


def _mark_change(ax: plt.Axes, theme: str) -> None:
    """Shade the windows that contain the onset and fix the time axis of an entropy panel."""
    ax.axvspan(ONSET - WINDOW / 2, ONSET + WINDOW / 2, color=THEMES[theme]["faint"], linewidth=0, zorder=0)
    ax.set_xlim(0, SECONDS)
    ax.xaxis.set_major_locator(MultipleLocator(10))


def overview(theme: str) -> Figure:
    """Draw the graph of the window at 30 s, the distribution of its curvatures and the entropy series."""
    rec, colors = recording(), THEMES[theme]
    before, after = _window(BEFORE), _window(AFTER)
    with mpl.rc_context(rc_params(theme)):
        fig = plt.figure(figsize=(10, 3.2))
        ax_a = fig.add_axes((0.0, 0.0, 0.5, 1.0))
        ax_b = fig.add_axes((0.578, 0.215, 0.15, 0.69))
        ax_c = fig.add_axes((0.802, 0.215, 0.188, 0.69))
        plot_dyadic_graph(rec.graphs[after], ax=ax_a, norm=rec.norm, node_size=330, edge_width=2.6, theme=theme)
        plot_curvature_distribution(
            rec.curvatures[after], rec.bins, ax_b, norm=rec.norm, reference=rec.curvatures[before], theme=theme
        )
        ax_b.xaxis.set_major_locator(MultipleLocator(10))
        ax_b.yaxis.set_major_locator(MultipleLocator(10))
        plot_curvature_entropy(rec.entropy, rec.centres, ax_c, xlabel="time (s)", onset=ONSET, mark=after, theme=theme)
        _mark_change(ax_c, theme)
        circle = ax_c.lines[-1]  # on the window of panel a; the window that panel b outlines gets the same in grey
        ax_c.plot(
            rec.centres[before],
            rec.entropy[before],
            marker="o",
            markersize=circle.get_markersize(),
            markerfacecolor=colors["page"],
            markeredgecolor=colors["muted"],
            markeredgewidth=circle.get_markeredgewidth(),
            zorder=3,
        )
        for letter, x in (("a", 0.006), ("b", 0.516), ("c", 0.742)):
            fig.text(x, 0.97, letter, fontsize=14, fontweight="bold", va="top", ha="left")
    return fig


def example(theme: str) -> Figure:
    """Draw what the last line of the README example saves."""
    rec = recording()
    return plot_curvature_entropy(rec.entropy, x=rec.centres, xlabel="time (s)", onset=ONSET, theme=theme)


def banner(theme: str) -> Figure:
    """Draw the name, one line on what the package does, and two seconds of the signals of the two people."""
    with mpl.rc_context(rc_params(theme)):
        fig = plt.figure(figsize=(9.0, 2.25))
        fig.text(0.035, 0.66, "HyPhi(\N{GREEK CAPITAL LETTER PHI})", fontsize=36, fontweight="bold", va="center")
        fig.text(0.037, 0.27, BANNER_LINE, fontsize=15, va="center", linespacing=1.35)
        ax = fig.add_axes((0.62, 0.08, 0.365, 0.84))
        traces = recording().alpha[BANNER_CHANNELS, AFTER * SFREQ : (AFTER + 2) * SFREQ]
        traces = 0.62 * traces / np.abs(traces).max()
        seconds = np.arange(traces.shape[1]) / SFREQ
        for row, trace in enumerate(traces):
            person = row // (len(traces) // 2)
            ax.plot(seconds, trace - row - 0.9 * person, color=PERSON_COLORS[person], linewidth=1.9)
        ax.set_xlim(0, 2)
        ax.set_axis_off()
    return fig


def _time_strip(fig: Figure, bounds: tuple[float, float, float, float], window: int, theme: str) -> None:
    """Draw the recording as a short time axis, with the window as a bar and the onset as a dashed line."""
    colors = THEMES[theme]
    centre = recording().centres[window]
    ax = fig.add_axes(bounds)
    ax.axvspan(centre - WINDOW / 2, centre + WINDOW / 2, color=colors["muted"], linewidth=0)
    ax.axvline(ONSET, color=colors["ink"], linewidth=0.9, linestyle=DASHES)
    ax.set_xlim(0, SECONDS)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, ONSET, SECONDS])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)", labelpad=1)


def step_frame(step: int, window: int, theme: str) -> Figure:
    """Draw one window of one of the four steps; the axes are the same for every window."""
    rec, colors = recording(), THEMES[theme]
    graph_axes, strip = (0.0, 0.25, 1.0, 0.75), (0.20, 0.165, 0.60, 0.06)
    with mpl.rc_context(rc_params(theme, font_size=STEP_FONT_SIZE)):
        fig = plt.figure(figsize=(8.0, 4.0), dpi=100)  # 800 x 400 pixels
        if step == 1:  # the coupling graph, its edges in the text colour
            ax = fig.add_axes(graph_axes)
            plot_dyadic_graph(rec.coupling[window], ax=ax, node_size=300, edge_width=2.6, theme=theme)
            ax.set_ylim(-1.26, 1.24)
            _time_strip(fig, strip, window, theme)
        elif step == 2:  # noqa: PLR2004  (the same graph coloured by curvature, with the key at the right)
            ax = fig.add_axes(graph_axes)
            plot_dyadic_graph(
                rec.graphs[window],
                ax=ax,
                norm=rec.norm,
                node_size=300,
                edge_width=2.6,
                key=(0.815, 0.50, 0.16, 0.04),
                theme=theme,
            )
            ax.set_ylim(-1.26, 1.24)
            ax.set_xlim(-2.73, 3.93)  # the graph sits left of the middle, and the time axis below it
            _time_strip(fig, (0.11, *strip[1:]), window, theme)
        elif step == 3:  # noqa: PLR2004  (a small graph beside the distribution of its curvatures)
            ax = fig.add_axes((0.0, 0.25, 0.47, 0.75))
            plot_dyadic_graph(
                rec.graphs[window], ax=ax, norm=rec.norm, node_size=120, edge_width=1.8, key=False, theme=theme
            )
            ax.set_ylim(-1.5, 1.5)
            ax = fig.add_axes((0.585, 0.215, 0.385, 0.70))
            plot_curvature_distribution(rec.curvatures[window], rec.bins, ax, norm=rec.norm, theme=theme)
            ax.set_ylim(0, rec.most_edges_in_a_bin + 2)
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.yaxis.set_major_locator(MultipleLocator(10))
            _time_strip(fig, (0.02, 0.165, 0.43, 0.06), window, theme)
        else:  # the entropy up to this window, the windows not yet reached in grey
            ax = fig.add_axes((0.125, 0.215, 0.845, 0.70))
            ax.plot(rec.centres, rec.entropy, color=colors["muted"], linewidth=1.2, zorder=1)
            upto = slice(0, window + 1)
            plot_curvature_entropy(
                rec.entropy[upto], rec.centres[upto], ax, xlabel="time (s)", onset=ONSET, mark=window, theme=theme
            )
            _mark_change(ax, theme)
            ax.set_ylim(rec.entropy.min() - 0.2, rec.entropy.max() + 0.2)
    return fig


def _image(fig: Figure) -> Image.Image:
    """Render a figure, close it and return the picture."""
    fig.canvas.draw()
    size = fig.canvas.get_width_height()
    image = Image.frombuffer("RGBA", size, fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
    plt.close(fig)
    return image


def write_step(path: Path, step: int, windows: Sequence[int], theme: str) -> None:
    """Write a step as an animated WebP that runs forwards and backwards through the windows and rests at each end."""
    stills = {window: _image(step_frame(step, window, theme)) for window in windows}
    order = [*windows, *windows[-2:0:-1]]  # back again without repeating the two ends, so the loop has no jump
    frames = [stills[window] for window in order]
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=[HOLD_MS if window in (windows[0], windows[-1]) else FRAME_MS for window in order],
        loop=0,
        lossless=True,
        quality=100,
        method=4,
        minimize_size=True,
    )


def build(output: Path, windows: Sequence[int] | None = None) -> list[Path]:
    """
    Write every image in both themes into a folder and return the paths.

    ``windows`` are the indices of the windows that the steps run through, by default every second
    window from the one centred at 12 s on: three windows that end before the onset or at it, then
    the ten that reach beyond it.
    """
    output.mkdir(parents=True, exist_ok=True)
    windows = range(_window(FIRST_STEP_SECOND), len(recording().graphs), 2) if windows is None else windows
    paths = []
    for theme in THEMES:
        for name, draw, dpi in (("banner", banner, 200), ("overview", overview, 190), ("example", example, 150)):
            paths.append(output / f"{name}-{theme}.png")
            fig = draw(theme)
            fig.savefig(paths[-1], dpi=dpi)
            plt.close(fig)
        for step, name in STEPS.items():
            paths.append(output / f"step-{step}-{name}-{theme}.webp")
            write_step(paths[-1], step, list(windows), theme)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and write the images."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    default = Path(__file__).resolve().parents[1] / "docs" / "assets"
    parser.add_argument("--output", type=Path, default=default, help="folder for the images (default: docs/assets)")
    for path in build(parser.parse_args(argv).output):
        print(f"{path.name:32s} {path.stat().st_size / 1000:6.0f} kB")


if __name__ == "__main__":
    main()
