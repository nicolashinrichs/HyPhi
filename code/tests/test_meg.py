"""
Tests for the MEG module: FIF input, PLV graphs, wPLI, and the way to curvature entropies.
"""

# %% Import
import numpy as np
import pytest
from hyphi.analyses import build_sliding_window_graphs, compute_entropy, compute_windowed_curvatures
from hyphi.meg import load_fif, meg_to_plv_graphs, windowed_wpli

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def _meg_raw(n_channels=6, n_times=800, freq=10.0, fs=200.0, seed=0):
    """Build a tiny synthetic narrowband MEG Raw with magnetometer channels."""
    mne = pytest.importorskip("mne")
    mne.set_log_level("ERROR")
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / fs
    data = np.stack([np.cos(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi)) for _ in range(n_channels)])
    info = mne.create_info([f"MEG{i:03d}" for i in range(n_channels)], fs, ch_types="mag")
    return mne.io.RawArray(data, info)


class TestLoadFif:
    """load_fif reads a FIF file back into an MNE Raw."""

    def test_fif_roundtrip(self, tmp_path):
        """A Raw written to FIF reads back with the same channels."""
        raw = _meg_raw(n_channels=5)
        path = tmp_path / "sample_raw.fif"
        raw.save(path, overwrite=True)
        loaded = load_fif(path)
        assert loaded.ch_names == raw.ch_names


class TestMEGPLV:
    """meg_to_plv_graphs gives PLV graphs as for EEG."""

    def test_returns_graphs(self):
        """A MEG recording yields one PLV graph per window with n_channels nodes."""
        n_channels = 6
        graphs = meg_to_plv_graphs(_meg_raw(n_channels=n_channels), win_size=200, win_stride=100)
        assert len(graphs) > 0
        for graph in graphs:
            assert graph.number_of_nodes() == n_channels


class TestWindowedWPLI:
    """windowed_wpli produces a (windows, nodes, nodes) tensor in [0, 1] with a zero diagonal."""

    def test_shape_and_properties(self):
        """The tensor is (windows, nodes, nodes), symmetric, zero-diagonal, and bounded in [0, 1]."""
        rng = np.random.default_rng(0)
        signal = rng.standard_normal((5, 400))
        tensor = windowed_wpli(signal, win_size=100, win_stride=50)
        n_windows = (400 - 100) // 50 + 1
        assert tensor.shape == (n_windows, 5, 5)
        for mat in tensor:
            np.testing.assert_allclose(mat, mat.T, atol=1e-10)
            np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-12)
            assert np.all(mat >= 0.0)
            assert np.all(mat <= 1.0 + 1e-9)

    def test_rejects_non_2d(self):
        """A non-2D input is rejected (connectivity expects (n_channels, n_times))."""
        with pytest.raises(ValueError, match="n_channels, n_times"):
            windowed_wpli(np.zeros((2, 3, 4)), win_size=2, win_stride=1)

    def test_suppresses_zero_lag_coupling(self):
        """wPLI is about 0 at zero lag and high for a constant phase lag."""
        fs, n = 200.0, 800
        t = np.arange(n) / fs
        x = np.cos(2 * np.pi * 10 * t)
        w_zero = windowed_wpli(np.vstack([x, x]), win_size=400, win_stride=200)  # identical -> zero lag
        w_lag = windowed_wpli(np.vstack([x, np.cos(2 * np.pi * 10 * t + np.pi / 2)]), win_size=400, win_stride=200)
        suppressed_max, preserved_min = 0.2, 0.8
        assert w_zero[0, 0, 1] < suppressed_max
        assert w_lag[0, 0, 1] > preserved_min

    def test_rejects_dead_channel(self):
        """A constant sensor is refused, because its wPLI would not be zero."""
        signal = np.random.default_rng(0).standard_normal((4, 400))
        signal[2, :] = 3.0  # a sensor railed at a nonzero constant
        with pytest.raises(ValueError, match="constant"):
            windowed_wpli(signal, win_size=200, win_stride=100)

    def test_rejects_nonfinite_input(self):
        """NaN or infinite input is refused."""
        signal = np.random.default_rng(0).standard_normal((4, 300))
        signal[0, 10] = np.inf
        with pytest.raises(ValueError, match="inf or NaN"):
            windowed_wpli(signal, win_size=100, win_stride=50)

    def test_rejects_overflowing_amplitude(self):
        """An amplitude that overflows in the cross-spectrum is refused."""
        signal = np.random.default_rng(0).standard_normal((3, 400)) * 1e200
        with pytest.raises(ValueError, match="overflowed"):
            windowed_wpli(signal, win_size=200, win_stride=100)

    @pytest.mark.parametrize(
        ("win_size", "win_stride", "match"),
        [(1, 1, "at least 2"), (500, 50, "exceeds the series length"), (100, 0, "win_stride must be at least 1")],
    )
    def test_rejects_bad_window_params(self, win_size, win_stride, match):
        """win_size and win_stride outside their range raise a ValueError."""
        signal = np.random.default_rng(0).standard_normal((4, 400))
        with pytest.raises(ValueError, match=match):
            windowed_wpli(signal, win_size=win_size, win_stride=win_stride)


class TestEndToEnd:
    """A MEG wPLI series flows to a finite curvature-entropy time series."""

    def test_wpli_to_curvature_entropy(self):
        """Flow wPLI connectivity through graphs and Forman curvature to a finite entropy series."""
        rng = np.random.default_rng(1)
        signal = rng.standard_normal((8, 500))
        tensor = windowed_wpli(signal, win_size=100, win_stride=50)
        graphs = build_sliding_window_graphs(tensor)
        entropies = compute_entropy(compute_windowed_curvatures(graphs))
        assert len(entropies) == len(graphs)
        assert np.all(np.isfinite(entropies))


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
