# Gain invariance

A uniform gain multiplies every edge weight of a graph by the same factor `c > 0`. It is what a
change in the overall coupling level looks like when the pattern of coupling stays the same, for
example when a weaker interaction scales all inter-brain correlations down together. This page lists
which HyPhi read-outs ignore such a gain and under which settings, so that a difference between
conditions can be read as a difference in the pattern of coupling and not in its level.

The statements hold in exact arithmetic. In floating point the curvatures agree to rounding: about
`1e-12` on graphs of up to 128 nodes, and the tests in `code/tests/test_gain_invariance.py` assert
`1e-9`.

## Invariant to a uniform gain

| Read-out | Settings | Why |
| --- | --- | --- |
| 1d Forman-Ricci (`compute_frc(method="1d")`, `backends.forman_curvature(method="1d")`) | unit node weights (the default) | `F(e) = 2 - sum_x sqrt(w_e / w_ux)` over the other edges at each end: only weight ratios enter. |
| Augmented Forman-Ricci (`compute_afrc`, `compute_frc(method="augmented")`, `backends.forman_curvature(method="augmented")`, `interbrain_noise.augmented_forman`, the `"afrc"` option of `curvature_entropy_matrix`, `modeling.curvatures.compute_forman_curvature`) | `face_weight="area"` (the default since 2.3.0), unit node weights | The triangle weight `(w_e w_a w_b)^(2/3)` scales as `c^2`, like the face term `w_e^2` it divides. |
| Ollivier-Ricci (`compute_orc`, `get_orc`, the `"orc"` option of `curvature_entropy_matrix`) | `metric="inverse"` (the default since 2.3.0) and walk masses that do not depend on the lengths: `exp_power=0` (the default, any `base`) or `base=1` (any `exp_power`); exact transport (see below); all weights below `1e7` | Every length `1 / w` is divided by `c`, so the transport cost and the edge length `l` scale alike and `1 - W1 / l` is unchanged. |
| Entropies, quantiles and other summaries of the curvature distributions above | as above | They are functions of the curvature values only. The estimators' tie-breaking jitter is seeded from the values rounded to 9 decimals, so a rounding difference leaves the entropy unchanged unless it moves a value across a step of the ninth decimal. With thousands of edges that happens for some gains; the jitter is then drawn anew and the entropy agrees to about `1e-4`. |
| Von Neumann entropy (`entropy_von_neumann`) | none | It is computed from `L / tr(L)`, in which the gain cancels. |
| Proportional thresholds (`interbrain_noise.proportional_threshold`, `interbrain_noise.bipartite_threshold`) | none | Keeping the strongest share of edges picks the same edges after a gain: `T(c * C) = c * T(C)`. |

Exact transport means `method="OTD"`, or the default `method="OTDSinkhornMix"` on every edge whose
two endpoints do not both have 2000 or more neighbours. Beyond that size GraphRicciCurvature switches
to a regularised Sinkhorn solver, whose fixed regularisation does not scale with the lengths.
GraphRicciCurvature also returns curvature 0 for any edge shorter than `1e-7`; with `1 / w` lengths
this only concerns weights above `1e7`.

`metric="raw"` (the weight itself as length) is also gain-invariant under the same mass and
transport settings, but it treats stronger coupling as a longer distance, which is why it is not
the default.

## Not invariant to a uniform gain

| Read-out | How the gain enters |
| --- | --- |
| Ollivier-Ricci with `metric="neglog"` (the 2.2.0 default) | Every length `-log(w)` shifts by `-log(c)`, which changes their ratios. Weights at or above 1 are clipped to length `1e-6`. |
| Ollivier-Ricci with `exp_power != 0` and `base != 1` | The walk masses `base^(-d^exp_power)` depend on the absolute lengths. |
| Augmented Forman-Ricci with `face_weight="unit"` (GraphRicciCurvature's convention, the value before 2.3.0) | The face term grows as `c^2` on every edge in a triangle; the other terms do not change. |
| Laplacian read-outs (`spectral.laplace.eigen_in_time`: Fiedler value, eigengap) | `L = D - A` is linear in the weights, so every eigenvalue is multiplied by `c`. The ratio of the eigengap to the Fiedler value, and the Fiedler value divided by the mean node strength, are invariant. |
| Absolute thresholds (`analyses.prune_graph_by_weight`, `--plv-threshold` of `ricci_flow_analysis`, `build_merged_plv_graph(plv_threshold=...)`) | Which edges pass a fixed cut-off depends on the coupling level, so the graph, and every curvature on it, changes with the gain. |

## Complete graphs and thresholds

A complete (unthresholded) graph, as built by `build_sliding_window_graphs`, `sliding_window_plv`
or `build_graphs_from_matrices`, keeps every edge at any coupling level. A uniform gain leaves its
edge set alone, so the invariant read-outs above ignore the gain on it too. The overall coupling
level enters a complete-graph analysis when the graph is read with a read-out from the second table
(for example neglog Ollivier-Ricci, unit faces or the Laplacian spectrum) or is thresholded at an
absolute value. A proportional threshold keeps the edge set independent of the level by
construction, whatever read-out follows.

Ollivier-Ricci curvature needs care on a complete graph. With uniform walk masses (`exp_power=0`,
the default) the neighbourhood measures of the two ends of an edge differ only at those two ends, and
the curvature reduces to

`kappa(u, v) = 1 - |alpha - (1 - alpha) / (n - 1)| * d(u, v) / l(u, v)`

with `n` the number of nodes, `l(u, v)` the length of the edge and `d(u, v)` the shortest-path
distance between its ends. Every edge that is its own shortest path reads the same constant,
whatever its weight. With `1 / w` lengths that is every edge once the largest weight is at most
twice the smallest, and with `-log(w)` lengths once the smallest weight is at least the square of
the largest. The distribution of Ollivier-Ricci curvature over such a graph says nothing about its
weights, and its entropy is that of a constant. Threshold the graph first, or use walk masses that
depend on the lengths (`exp_power != 0`, at the price of gain invariance). Unit-face augmented
Forman-Ricci curvature on a complete graph is `2 + (n - 2) * w_e^2`, a function of the weight of the
edge alone.

With either kind of graph, finite windows add estimation noise, and a lower coupling level makes
that noise larger relative to the coupling. The level can reach even an invariant read-out that way
(see `hyphi.simulation.interbrain_noise`).

To compare conditions on the pattern of coupling alone, use a proportional threshold at a fixed
density and an invariant read-out. To study the coupling level itself, use an absolute threshold, a
complete graph with a non-invariant read-out, or the weights themselves.

## Getting the 2.2.0 values

- Ollivier-Ricci: `compute_orc(G, metric="neglog")`. Only an edge of weight 1 differs: it now has the
  length `1e-6`, above GraphRicciCurvature's cut-off, where 2.2.0 gave it curvature 0.
- Augmented Forman-Ricci: `compute_afrc(G, face_weight="unit")`, or `face_weight="unit"` in
  `compute_frc`, `backends.forman_curvature` and `compute_forman_curvature`.

On binary graphs (all weights 1) area and unit faces give identical values.
