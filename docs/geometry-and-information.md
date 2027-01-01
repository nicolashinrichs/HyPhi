# Geometry and information

HyPhi computes the curvature of a coupling graph and summarises the distribution of that curvature.
Both describe the geometry of an undirected graph with positive edge weights. This page says what each
read-out is a function of, and how it differs from three other questions that are often asked of the
same recordings: whether activity circulates in a direction, whether three or more signals share
information jointly, and whether one signal causally feeds back on another.

## What the curvature is computed on

Every curvature in HyPhi takes one graph. Its nodes are channels or sources, and each edge carries
one positive weight, the strength of coupling between its two ends.

- The graphs that HyPhi builds are undirected. `build_sliding_window_graphs` takes the absolute
  value of the connectivity matrix, and `modeling.windowing` builds an undirected graph without
  self-loops. A directed graph passed to `hyphi.backends` is converted to an undirected one first.
- Take the absolute value of a signed coupling such as CCORR before you build a graph with
  `modeling.windowing`, which keeps the sign. Most curvature functions refuse a negative weight, but
  `compute_frc` with `method="1d"` or `face_weight="unit"` can miss one, and `compute_orc` with
  `metric="neglog"` clips it to `1e-6`.
- The weight of an edge is the same in both directions, `w(u, v) = w(v, u)`, also for a coupling
  measure that is sensitive to lag. `compute_imaginary_coherence` in `hyphi.benchmarks` returns
  `|Im(coherence)|`, and the modulus removes the sign that would say which signal leads.

## What each curvature reads

| Read-out | Function of | Notes |
| --- | --- | --- |
| 1d Forman-Ricci (`compute_frc(method="1d")`) | the weight of the edge and the weights of the other edges at its two ends | `F(e) = 2 - sum_x sqrt(w_e / w_ux)` over the other edges at each end, with unit node weights. |
| Augmented Forman-Ricci (`compute_afrc`, `compute_frc(method="augmented")`) | as above, and the triangles that contain the edge | Each triangle `f` on the edge adds `w_e^2 / w_f`, and its two other edges leave the sum over the other edges. `face_weight="area"` (the default since 2.3.0) sets `w_f = (w_e w_ux w_vx)^(2/3)`; `face_weight="unit"` sets `w_f = 1`. On an edge that lies in no triangle the value equals the 1d value. |
| Ollivier-Ricci (`compute_orc`, `get_orc`) | the neighbourhoods of the two ends and the lengths of the paths between them | `kappa = 1 - W1(m_u, m_v) / l(u, v)`, where `W1` is the optimal-transport cost between the neighbourhood masses of the two ends, measured along shortest paths, and `l(u, v)` is the length of the edge itself. This is GraphRicciCurvature's convention; Ollivier's definition divides by the shortest-path distance between the two ends, and the two agree on every edge that is its own shortest path. `metric` turns each weight into a length: `"inverse"` (`1 / w`, the default since 2.3.0), `"neglog"` (`-log(w)`, the 2.2.0 default) or `"raw"` (the weight itself). |

Forman-Ricci curvature uses the coupling weight itself as the weight of the edge. Ollivier-Ricci
curvature first turns it into a length, so that stronger coupling is shorter.
`modeling.curvatures.compute_forman_curvature` differs from the other Forman functions in its input: it
keeps the entries at or below its threshold and uses them as weights.

The triangles in augmented Forman-Ricci curvature are two-dimensional faces filled in wherever three
edges close, with weights built from the three pairwise weights. A triangle says that three pairwise
couplings are present together, not that the three signals interact beyond those pairs.

## What the entropy is

The estimators in `hyphi.modeling.entropies` score the distribution of edge curvatures of one graph:
how widely its curvature values are spread. The signals do not enter, so this entropy is not an
entropy rate or information rate of them. Three estimators in the same module take other inputs:
`von_neumann` scores the graph itself, and `permutation_entropy` and `sample_entropy` score the series
of entropy values over windows.

## Four questions to keep apart

### Undirected graph geometry

This is what HyPhi computes. Curvature describes how an edge sits among its neighbours: whether it
bridges two sparsely connected neighbourhoods or lies inside a densely connected one. The answer
depends on the pattern of pairwise coupling strengths.

### Signed edge circulation

A circulation is a property of an edge flow, a function on edges that changes sign when the edge is
reversed, `X(i, j) = -X(j, i)`. The Hodge decomposition splits such a flow into three orthogonal
parts: a gradient part, a curl part that circulates around triangles, and a harmonic part that
circulates around longer loops (Jiang et al. 2011; Lim 2020). Such a flow needs a signed,
direction-dependent quantity for each pair, which requires timing. The weights of a HyPhi graph are
symmetric, so HyPhi computes no circulation.

"Ricci flow" in HyPhi (see [Ricci-Flow analysis](ricci-flow.md)) is a different use of the word: an
evolution of the edge weights of an undirected graph under their curvature.

### Statistical dependence among three or more signals

Measures such as the O-information (Rosas et al. 2019) and the O-information rate for time series
(Faes et al. 2022) ask whether a group of three or more signals carries information jointly, and
whether that dependence is mainly redundant or mainly synergistic. Partial information decomposition
(Williams and Beer 2010) separates unique, redundant and synergistic contributions of sources about
a target. These are computed from the joint distribution of the signals, not from a graph of pairwise
weights.

### Causal feedback

A claim that one signal drives another and is driven in return needs an intervention or a validated
dynamical model.

## How curvature and Hodge theory are related

Forman (2003) obtained his curvature from a combinatorial analogue of the Bochner-Weitzenböck formula,
in which the curvature appears as one term in a decomposition of the combinatorial Hodge Laplacian of a
weighted complex (as described by Sreejith et al. 2016 and Samal et al. 2018). The Hodge decomposition
of an edge flow uses the Hodge Laplacian of the same complex. The curvature term depends only on the
complex and its weights; the gradient, curl and harmonic parts depend on a given signed flow on that
complex. The complex matters: 1d Forman-Ricci curvature uses the graph with no faces, while augmented
Forman-Ricci curvature and the three-part decomposition of Jiang et al. (2011) fill the triangles.

## Null models

The generators in `hyphi.null_models` test whether a read-out exceeds what is expected from the
spectra of the single channels (`phase_randomize`, `circular_time_shift`), from the pairing of
people (`dyad_subject_swap`, `dyad_label_shuffle`), from the condition labels
(`condition_label_shuffle_within_dyad`) or from the degree sequence of the graph
(`degree_preserving_rewire`, `configuration_model_null`). `phase_randomize` randomises each channel on
its own, so it also removes the correlations among the channels of one brain.

## What to use when

| Question | Object needed | In HyPhi |
| --- | --- | --- |
| How is coupling arranged across the network, and does that arrangement change over time or between conditions? | an undirected graph with positive weights | Yes: `compute_frc`, `compute_afrc`, `compute_orc`, then the entropies and quantiles of the curvature distribution. |
| Does a difference reflect the pattern of coupling or only its overall level? | the same graph | Yes: see [Gain invariance](gain-invariance.md). |
| Does activity circulate around a loop, and in which direction? | a signed, antisymmetric edge flow from a lagged or directed measure | No. Use a Hodge decomposition of such a flow (Jiang et al. 2011; Lim 2020). |
| Do three or more signals share information jointly, redundantly or synergistically? | the signals themselves | No. Use the O-information or the O-information rate (Rosas et al. 2019; Faes et al. 2022). |
| Does one signal causally feed back on another? | an intervention or a validated dynamical model | No. |

## References

- Faes, L. et al. (2022). A new framework for the time- and frequency-domain assessment of
  high-order interactions in networks of random processes. *IEEE Transactions on Signal Processing*
  70, 5766-5777. <https://doi.org/10.1109/TSP.2022.3221892>
- Forman, R. (2003). Bochner's method for cell complexes and combinatorial Ricci curvature.
  *Discrete & Computational Geometry* 29, 323-374. <https://doi.org/10.1007/s00454-002-0743-x>
- Jiang, X., Lim, L.-H., Yao, Y. and Ye, Y. (2011). Statistical ranking and combinatorial Hodge
  theory. *Mathematical Programming* 127, 203-244. <https://doi.org/10.1007/s10107-010-0419-x>
- Lim, L.-H. (2020). Hodge Laplacians on graphs. *SIAM Review* 62, 685-715.
  <https://doi.org/10.1137/18M1223101>
- Rosas, F. E., Mediano, P. A. M., Gastpar, M. and Jensen, H. J. (2019). Quantifying high-order
  interdependencies via multivariate extensions of the mutual information. *Physical Review E* 100,
  032305. <https://doi.org/10.1103/PhysRevE.100.032305>
- Samal, A. et al. (2018). Comparative analysis of two discretizations of Ricci curvature for
  complex networks. *Scientific Reports* 8, 8650. <https://doi.org/10.1038/s41598-018-27001-3>
- Sreejith, R. P., Mohanraj, K., Jost, J., Saucan, E. and Samal, A. (2016). Forman curvature for
  complex networks. *Journal of Statistical Mechanics* 2016, 063206.
  <https://doi.org/10.1088/1742-5468/2016/06/063206>
- Williams, P. L. and Beer, R. D. (2010). Nonnegative decomposition of multivariate information.
  arXiv:1004.2515. <https://arxiv.org/abs/1004.2515>
