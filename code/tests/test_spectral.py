"""
Tests for the heat-diffusion distance, the edge-deletion perturbation
(:mod:`hyphi.spectral.diffusion_distance`) and the Laplacian eigenvalues (:mod:`hyphi.spectral.laplace`).
"""

import numpy as np
import pytest
from hyphi.spectral.diffusion_distance import EDP, diffusion_distance, edge_deletion
from hyphi.spectral.laplace import eigen_in_time, laplace

# Numerical tolerance for eigenvalue ordering / sign comparisons.
_TOL = 1e-9

# Small deterministic adjacency matrices.
_A_PATH = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)  # path 0-1-2
_A_TRIANGLE = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)  # K3
_A_WEIGHTED = np.array([[0, 2, 0], [2, 0, 3], [0, 3, 0]], dtype=float)  # weighted path


def test_diffusion_distance_runs_and_is_zero_for_identical_graphs():
    """The distance of a graph from itself is 0 (issue #106)."""
    distance = diffusion_distance(_A_TRIANGLE, _A_TRIANGLE, time_limit=10.0, fs=2.0)
    assert distance == pytest.approx(0.0, abs=1e-9)


def test_diffusion_distance_distinct_graphs_is_positive_and_finite():
    """The distance of two graphs has its stored value."""
    distance = diffusion_distance(_A_PATH, _A_TRIANGLE, time_limit=10.0, fs=2.0)
    assert np.isfinite(distance)
    assert distance > 0.0
    # t in [0, 10) at fs=2
    assert distance == pytest.approx(0.3834, abs=2e-3)


def test_diffusion_distance_is_symmetric():
    """The diffusion distance is symmetric in its two graph arguments."""
    forward = diffusion_distance(_A_PATH, _A_TRIANGLE, time_limit=10.0, fs=2.0)
    backward = diffusion_distance(_A_TRIANGLE, _A_PATH, time_limit=10.0, fs=2.0)
    assert forward == pytest.approx(backward, abs=1e-9)


def test_edge_deletion_removes_symmetric_edge_and_returns_a_copy():
    """edge_deletion removes the edge in both directions from a copy."""
    pruned = edge_deletion(_A_TRIANGLE, 0, 1)

    assert pruned[0, 1] == 0.0
    assert pruned[1, 0] == 0.0
    # Other edges are untouched, and the original matrix is unchanged.
    assert pruned[0, 2] == 1.0
    assert _A_TRIANGLE[0, 1] == 1.0
    assert pruned is not _A_TRIANGLE


def test_edp_present_edge_normalizes_by_edge_weight():
    """For a present edge, EDP returns chi = diffusion_distance / weight and the pruned matrix."""
    chi, pruned = EDP(_A_WEIGHTED, 1, 2, fs=2.0)

    assert pruned[1, 2] == 0.0
    assert pruned[2, 1] == 0.0
    assert np.isfinite(chi)
    assert chi > 0.0
    # chi is the diffusion distance normalized by the edge weight A[1, 2] == 3.
    expected = diffusion_distance(_A_WEIGHTED, pruned, 100, 2.0) / _A_WEIGHTED[1, 2]
    assert chi == pytest.approx(expected, rel=1e-9)


def test_edp_absent_edge_returns_zero_and_unmodified_copy():
    """Without the edge, EDP returns chi == 0 and a copy."""
    chi, pruned = EDP(_A_PATH, 0, 2, fs=2.0)  # no 0-2 edge in the path

    assert chi == 0
    assert pruned[0, 2] == 0.0
    assert np.array_equal(pruned, _A_PATH)
    assert pruned is not _A_PATH


def test_laplace_returns_psd_laplacian_with_zero_smallest_eigenvalue():
    """Laplace returns L = D - A (symmetric), ascending eigenvalues with a zero mode, orthonormal vectors."""
    eigenvalues, eigenvectors, laplacian = laplace(_A_TRIANGLE)

    degree = np.diag(_A_TRIANGLE.sum(axis=1))
    assert np.allclose(laplacian, degree - _A_TRIANGLE)
    assert np.allclose(laplacian, laplacian.T)
    # Connected graph: smallest Laplacian eigenvalue is 0; eigenvalues are ascending and non-negative.
    assert eigenvalues[0] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(eigenvalues) >= -_TOL)
    assert np.all(eigenvalues >= -_TOL)
    # eigh yields orthonormal eigenvectors.
    assert np.allclose(eigenvectors.T @ eigenvectors, np.eye(3))


def test_eigen_in_time_tracks_fiedler_value_and_eigengap():
    """eigen_in_time returns the per-matrix Fiedler value and the non-negative lambda_3 - lambda_2 eigengap (issue #70)."""
    lambdas, gaps = eigen_in_time(np.array([_A_PATH, _A_TRIANGLE]))

    assert lambdas.shape == (2,)
    assert gaps.shape == (2,)
    for i, matrix in enumerate((_A_PATH, _A_TRIANGLE)):
        eigenvalues, _, _ = laplace(matrix)
        assert lambdas[i] == pytest.approx(eigenvalues[1])
        assert gaps[i] == pytest.approx(eigenvalues[2] - eigenvalues[1])
    # The eigengap lambda_3 - lambda_2 is non-negative (eigenvalues are ascending).
    assert np.all(gaps >= -_TOL)


def test_eigen_in_time_degenerate_small_graphs_give_nan_not_crash():
    """Two nodes have a Fiedler value and no eigengap, one node has neither."""
    two_node = np.array([[0.0, 1.0], [1.0, 0.0]])
    one_node = np.array([[0.0]])
    lambdas, gaps = eigen_in_time(np.array([two_node, one_node], dtype=object))

    assert np.isfinite(lambdas[0])  # lambda_2 defined for 2 nodes
    assert np.isnan(gaps[0])  # no lambda_3
    assert np.isnan(lambdas[1])  # no lambda_2 for a single node
    assert np.isnan(gaps[1])
