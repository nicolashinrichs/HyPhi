"""Tests for the two-brain inter-brain noise simulator and the window-length calculator."""

# %% Import
import numpy as np
import pytest

from hyphi.simulation.interbrain_noise import (
    augmented_forman,
    bipartite_threshold,
    population_correlation,
    predicted_noise_share,
    proportional_threshold,
    required_window_length,
    simulate,
)

# %% Tests >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def test_population_correlation_inter_block_scales_with_g():
    k = population_correlation(1.0)[:40, 40:]
    assert np.allclose(population_correlation(0.2)[:40, 40:], 0.2 * k)
    assert np.allclose(np.diag(population_correlation(0.3)), 1.0)


def test_bipartite_threshold_keeps_only_inter_brain_edges():
    w = bipartite_threshold(population_correlation(0.2), 40, density=0.2)
    assert np.count_nonzero(np.triu(w, 1)) == round(0.2 * 40 * 40)
    assert not w[:40, :40].any() and not w[40:, 40:].any()


def test_proportional_threshold_density():
    w = proportional_threshold(population_correlation(0.2), density=0.2)
    assert np.count_nonzero(np.triu(w, 1)) == round(0.2 * 80 * 79 / 2)


def test_area_faces_are_gain_invariant_unit_faces_are_not():
    w = proportional_threshold(population_correlation(0.2), density=0.2)
    assert np.allclose(augmented_forman(w, "area")[2], augmented_forman(3.0 * w, "area")[2])
    assert not np.allclose(augmented_forman(w, "unit")[2], augmented_forman(3.0 * w, "unit")[2])


def test_predicted_noise_share_falls_with_window_length():
    shares = [predicted_noise_share(0.3, n) for n in (10, 40, 160, 640)]
    assert all(a > b for a, b in zip(shares, shares[1:]))


def test_required_window_length_scales_as_inverse_g_squared():
    n03, n01 = required_window_length(0.3), required_window_length(0.1)
    assert 100 < n03 < 250
    assert 6 < n01 / n03 < 12
    with pytest.raises(ValueError, match="no window length suffices"):
        required_window_length(0.0)


def test_simulate_returns_finite_readouts():
    out = simulate(0.3, 60, reps=5)
    assert set(out) >= {"bip_noise", "joint_noise", "bip_fid_area", "bip_mean_area"}
    assert all(v.shape == (5,) for v in out.values())
    assert np.all((out["bip_noise"] >= 0) & (out["bip_noise"] <= 1))
