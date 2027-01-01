"""
The images of the README and of the documentation front page.

``scripts/readme_assets.py`` draws every image for a light and for a dark page. The tests run it at a
small size and check the two variants, the statements of the README about the recording, the sizes of
the committed files, and the markup of the README. No test compares pixels with a stored image.
"""

import re
import runpy
from html.parser import HTMLParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, no display required

import matplotlib.pyplot as plt
import numpy as np
import pytest
from hyphi.viz import THEMES
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import StepPatch
from PIL import Image

from .test_viz import _node_positions, _structure

_ROOT = Path(__file__).resolve().parents[2]
_ASSETS = _ROOT / "docs" / "assets"
_STILLS = ("banner", "overview", "example")
_STEPS = ("step-1-graph", "step-2-curvature", "step-3-distribution", "step-4-entropy")
_NAMES = sorted(
    [f"{name}-{theme}.png" for name in _STILLS for theme in THEMES]
    + [f"{name}-{theme}.webp" for name in _STEPS for theme in THEMES]
)
_WINDOWS = (6, 16, 26)  # the windows of the test run, centred at 10, 20 and 30 s
_FRAMES = 24  # of a committed step: 13 windows forwards, 11 back
_HOLD_MS, _FRAME_MS = 1000, 400  # duration of the first and the last window of a step, and of the others
_N_CHANNELS = 8  # per person in the recording of the example
_PIXELS = {"banner": (1800, 450), "overview": (1900, 608), "example": (1050, 600), "step": (800, 400)}
_KB = 1000
_LIMITS_KB = {"banner": 1200, "overview": 400, "example": 400, "step": 700}
_TOTAL_KB = 8000
_MIN_ALT_WORDS = 5


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    """Run the script once with three windows per step; return its namespace and its output folder."""
    script = runpy.run_path(str(_ROOT / "scripts" / "readme_assets.py"), run_name="readme_assets")
    out = tmp_path_factory.mktemp("assets")
    script["build"](out, windows=_WINDOWS)
    return script, out


def _kind(name):
    return "step" if name.startswith("step") else name.split("-")[0]


def _page(name):
    """Return the page colour of the theme a file is for, as 8-bit RGB."""
    theme = name.rsplit("-", 1)[1].split(".")[0]
    return tuple(round(255 * channel) for channel in to_rgb(THEMES[theme]["page"]))


def _frames(path):
    image = Image.open(path)
    frames = []
    for index in range(getattr(image, "n_frames", 1)):
        image.seek(index)
        frames.append(np.asarray(image.convert("RGB")))
    return frames


def _durations(path):
    """Return the duration of every frame of an animation in milliseconds."""
    image = Image.open(path)
    durations = []
    for index in range(image.n_frames):
        image.seek(index)
        image.load()
        durations.append(image.info["duration"])
    return durations


def _within_and_between(graph):
    """Return the curvatures of the edges within a brain and of the inter-brain edges."""
    edges = list(graph.edges(data="formanCurvature"))
    within = [k for u, v, k in edges if (u < _N_CHANNELS) == (v < _N_CHANNELS)]
    between = [k for u, v, k in edges if (u < _N_CHANNELS) != (v < _N_CHANNELS)]
    return np.array(within), np.array(between)


class _Images(HTMLParser):
    """Collect the pictures of an HTML text: for each, its sources and its img, and every tag name."""

    def __init__(self):
        super().__init__()
        self.tags, self.pictures, self.attributes = set(), [], []

    def handle_starttag(self, tag, attrs):
        """Record the tag and, for a picture, a source or an img, where it belongs."""
        self.tags.add(tag)
        self.attributes += [name for name, _ in attrs]
        if tag == "picture":
            self.pictures.append({"sources": [], "img": None})
        elif tag == "source":
            self.pictures[-1]["sources"].append(dict(attrs))
        elif tag == "img":
            if not self.pictures or self.pictures[-1]["img"] is not None:  # an img outside a picture
                self.pictures.append({"sources": [], "img": None})
            self.pictures[-1]["img"] = dict(attrs)


@pytest.fixture(scope="module")
def readme():
    """Parse the README once; return its text and the pictures in it."""
    text = (_ROOT / "README.md").read_text(encoding="utf-8")
    parser = _Images()
    parser.feed(re.sub(r"```.*?```", "", text, flags=re.S))  # code blocks hold no markup
    return text, parser


class TestScript:
    """The script writes every image in both themes."""

    def test_writes_the_fourteen_files(self, assets):
        """Three still images and four steps, each for a light and for a dark page."""
        assert sorted(path.name for path in assets[1].iterdir()) == _NAMES

    def test_light_and_dark_have_the_same_size_and_their_own_page_colour(self, assets):
        """The two variants of an image have the same number of pixels; the corner has the page colour."""
        out = assets[1]
        for name in _NAMES:
            first = _frames(out / name)[0]
            twin = _frames(out / name.replace("light", "dark"))[0]
            assert first.shape == twin.shape, name
            assert first.shape[1::-1] == _PIXELS[_kind(name)], name
            assert tuple(first[0, 0]) == _page(name), name

    def test_steps_loop_forwards_and_backwards(self, assets):
        """A step is an endless loop over the windows and back that rests on the first and the last window."""
        script, out = assets
        forwards_and_back = [*_WINDOWS, *_WINDOWS[-2:0:-1]]
        hold, frame = script["HOLD_MS"], script["FRAME_MS"]
        for name in (name for name in _NAMES if name.endswith(".webp")):
            image = Image.open(out / name)
            frames = _frames(out / name)
            assert image.is_animated, name
            assert image.info["loop"] == 0, name
            assert len(frames) == len(forwards_and_back), name
            assert np.array_equal(frames[1], frames[3]), name  # the middle window, on the way out and back
            assert not np.array_equal(frames[0], frames[2]), name
            assert _durations(out / name) == [hold, frame, hold, frame], name

    def test_node_positions_do_not_move_between_windows(self, assets):
        """Every frame of the graph steps puts the nodes in the same place."""
        step_frame = assets[0]["step_frame"]
        for step in (1, 2, 3):
            figures = [step_frame(step, window, "light") for window in _WINDOWS]
            nodes = [_node_positions(fig) for fig in figures]  # the graph is the first axes of a frame
            layouts = [_structure(fig) for fig in figures]
            for other in (1, 2):
                assert np.array_equal(nodes[0], nodes[other])
                assert layouts[0]["positions"] == layouts[other]["positions"]
                assert layouts[0]["limits"] == layouts[other]["limits"]
            plt.close("all")

    def test_both_themes_draw_the_same_figures(self, assets):
        """The dark variant of every image differs from the light one in colour only."""
        script = assets[0]
        for draw in (script["banner"], script["overview"], script["example"]):
            assert _structure(draw("light")) == _structure(draw("dark")), draw.__name__
        for step in script["STEPS"]:
            light, dark = (script["step_frame"](step, _WINDOWS[2], theme) for theme in ("light", "dark"))
            assert _structure(light) == _structure(dark), step
        plt.close("all")

    def test_recording_shows_what_the_readme_says(self, assets):
        """The caption, the text alternatives and the example describe the recording as it is."""
        rec = assets[0]["recording"]()
        centres, entropy = rec.centres, rec.entropy
        n_windows, edges_within, edges_between, first_between = 33, 2 * 28, 9, 21
        parts = {centre: _within_and_between(graph) for centre, graph in zip(centres, rec.graphs, strict=True)}
        assert len(parts) == n_windows
        # Every edge within a brain stays and is blue; every inter-brain edge is red.
        assert all(len(within) == edges_within and within.min() > 1 for within, _ in parts.values())
        assert all(between.max() < -1 for _, between in parts.values() if between.size)
        # No inter-brain edge at 10 s, the first in the window centred at 21 s, nine at 30 s.
        assert min(centre for centre, (_, between) in parts.items() if between.size) == first_between
        assert (len(parts[10][1]), len(parts[30][1])) == (0, edges_between)
        # The entropy is low up to 20 s and higher after it, and rises before the first inter-brain edge.
        assert entropy[centres <= 20].max() < entropy[centres > 20].min()  # noqa: PLR2004
        assert entropy[(centres >= 18) & (centres <= 20)].min() > entropy[centres <= 16].max()  # noqa: PLR2004
        # The histogram is one bar while the window lies before 20 s; at 30 s one bar holds the nine edges.
        bars = [np.histogram(values, rec.bins)[0] for values in rec.curvatures]
        assert all(np.count_nonzero(bars[index]) == 1 for index in np.flatnonzero(centres <= 16))  # noqa: PLR2004
        assert edges_between in bars[int(np.flatnonzero(centres == 30)[0])]  # noqa: PLR2004
        assert np.unique(np.digitize(parts[30][1], rec.bins)).size == 1

    def test_histogram_bins_are_the_classes_of_the_colour_scale(self, assets):
        """A bar holds the edges of one colour class, so it has the colour of those edges on the graph."""
        script = assets[0]
        rec = script["recording"]()
        boundaries = np.asarray(rec.norm.boundaries)
        on_the_scale = rec.bins[(rec.bins >= boundaries[0]) & (rec.bins <= boundaries[-1])]
        assert np.isin(on_the_scale, boundaries).all()
        assert np.allclose(np.diff(rec.bins), script["CLASS_WIDTH"])
        pooled = np.concatenate(rec.curvatures)
        assert rec.bins[0] <= pooled.min()
        assert pooled.max() < rec.bins[-1]

    def test_overview_shows_the_windows_that_its_caption_names(self, assets):
        """Panel a and the bars of panel b show the window at 30 s, the outline the one at 10 s; panel c marks both."""
        script = assets[0]
        rec = script["recording"]()
        after, before = (int(np.flatnonzero(rec.centres == seconds)[0]) for seconds in (30, 10))
        ax_a, ax_b, ax_c = script["overview"]("light").axes
        (edges,) = [c for c in ax_a.collections if isinstance(c, LineCollection)]
        assert sorted(edges.get_array()) == sorted(rec.curvatures[after])
        (outline,) = [patch for patch in ax_b.patches if isinstance(patch, StepPatch)]
        bars = [patch for patch in ax_b.patches if not isinstance(patch, StepPatch)]
        assert sum(bar.get_height() for bar in bars) == len(rec.curvatures[after])
        assert outline.get_data().values.sum() == len(rec.curvatures[before])
        circles = [line for line in ax_c.lines if len(line.get_xdata()) == 1]
        assert sorted(float(circle.get_xdata()[0]) for circle in circles) == [10.0, 30.0]
        plt.close("all")

    def test_overview_holds_no_words_beyond_letters_and_labels(self, assets):
        """The main figure carries its three panel letters, the axis labels and numbers, and nothing else."""
        strings = set(_structure(assets[0]["overview"]("light"))["strings"])
        words = {s for s in strings if not re.fullmatch(r"[\N{MINUS SIGN}-]?\d+(\.\d+)?", s)}
        assert words == {"a", "b", "c", "curvature", "edge curvature", "edges", "curvature entropy (nats)", "time (s)"}
        plt.close("all")


class TestCommittedFiles:
    """The files in docs/assets have the names, the sizes and the frames of the ones the script writes."""

    def test_folder_holds_the_fourteen_files(self):
        """Nothing is missing from the folder and nothing else is in it, apart from hidden files of the system."""
        assert sorted(path.name for path in _ASSETS.iterdir() if not path.name.startswith(".")) == _NAMES

    def test_sizes_stay_within_the_limits(self):
        """A step stays under 700 kB, a still image under 400 kB, the banner under 1.2 MB, all under 8 MB."""
        sizes = {name: (_ASSETS / name).stat().st_size / _KB for name in _NAMES}
        for name, size in sizes.items():
            assert size < _LIMITS_KB[_kind(name)], f"{name}: {size:.0f} kB"
        assert sum(sizes.values()) < _TOTAL_KB

    def test_pairs_match_and_steps_are_full_loops(self):
        """Both variants have the same pixels and frames; a step has 24 frames, rests at its two ends and loops."""
        between = [_FRAME_MS] * (_FRAMES // 2 - 1)  # the frames between the first and the last window, each way
        for name in _NAMES:
            image, twin = Image.open(_ASSETS / name), Image.open(_ASSETS / name.replace("light", "dark"))
            assert image.size == twin.size == _PIXELS[_kind(name)], name
            assert np.asarray(image.convert("RGB"))[0, 0].tolist() == list(_page(name)), name
            if name.endswith(".webp"):
                assert image.n_frames == twin.n_frames == _FRAMES, name
                assert image.info["loop"] == 0, name
                assert _durations(_ASSETS / name) == [_HOLD_MS, *between, _HOLD_MS, *between], name


class TestReadme:
    """The README shows every image in both themes, with markup that GitHub keeps."""

    def test_every_image_has_a_dark_variant_and_a_text_alternative(self, readme):
        """Each picture has one source for dark pages, the twin of its light img, and a descriptive alt."""
        pictures = readme[1].pictures
        shown = set()
        for picture in pictures:
            (source,), img = picture["sources"], picture["img"]
            assert source["media"] == "(prefers-color-scheme: dark)"
            assert source["srcset"] == img["src"].replace("light", "dark")
            assert "light" in img["src"]
            assert len(img["alt"].split()) >= _MIN_ALT_WORDS, img["src"]
            shown |= {source["srcset"], img["src"]}
        assert shown == {f"docs/assets/{name}" for name in _NAMES}

    def test_image_paths_are_relative_and_exist(self, readme):
        """A relative path works on GitHub for every branch and fork; each one names a file."""
        for picture in readme[1].pictures:
            for path in (picture["img"]["src"], *(source["srcset"] for source in picture["sources"])):
                assert "://" not in path
                assert (_ROOT / path).is_file(), path

    def test_markup_is_kept_by_github(self, readme):
        """GitHub removes style and script elements and style attributes from a README; it uses none."""
        _, parser = readme
        assert parser.tags <= {"p", "picture", "source", "img", "sub", "a", "table", "tr", "td", "b"}
        assert "style" not in parser.attributes

    def test_example_gives_the_entropy_of_the_images(self, assets, readme, tmp_path, monkeypatch):
        """The example of the README computes the series that the images show."""
        code = "\n".join(re.findall(r"```python\n(.*?)```", readme[0], re.S))
        monkeypatch.chdir(tmp_path)  # the figure the example saves lands in the temporary folder
        namespace = {"__name__": "__readme_example__"}
        exec(compile(code, "README.md", "exec"), namespace)  # noqa: S102
        recording = assets[0]["recording"]()
        assert np.array_equal(namespace["entropy"], recording.entropy)
        assert np.array_equal(namespace["seconds"], recording.centres)
        assert (tmp_path / "entropy.png").is_file()
        plt.close("all")

    def test_docs_front_page_shows_the_light_overview(self):
        """The documentation stays white: its front page shows the light variant, with a text alternative."""
        text = (_ROOT / "docs" / "index.md").read_text(encoding="utf-8")
        ((alt, path),) = re.findall(r"!\[(.*?)\]\((.*?)\)", text)
        assert path == "assets/overview-light.png"
        assert (_ROOT / "docs" / path).is_file()
        assert len(alt.split()) >= _MIN_ALT_WORDS
