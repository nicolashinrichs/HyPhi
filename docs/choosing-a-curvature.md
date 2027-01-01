# Choosing a curvature

HyPhi computes three discrete Ricci curvatures: 1d Forman-Ricci, augmented Forman-Ricci and
Ollivier-Ricci. Each takes one undirected graph with positive edge weights and returns one number
per edge. This page says what each one reads from the graph, what its options set, how it reacts to a
uniform gain, when two of them agree, and what each costs.

The code blocks need the core package only (`pip install hyphi`). They build on each other, so run
them in order. The output of a block is shown below it.

## Overview

| | 1d Forman-Ricci | Augmented Forman-Ricci | Ollivier-Ricci |
| --- | --- | --- | --- |
| Call | `compute_frc(G, method="1d")` | `compute_afrc(G)` | `compute_orc(G)` |
| Reads | the weight of the edge and the weights of the other edges at its two ends | the same, and the triangles that contain the edge | the neighbourhoods of the two ends and the lengths of the paths between them |
| Options | none | `face_weight` | `metric`, `alpha`, `exp_power`, `base`, `method` |
| Edge attribute of the result | `formanCurvature` | `formanCurvature` | `ricciCurvature` |
| Values | at most 2 | no upper limit | at most 1 |
| A uniform gain | changes nothing | changes nothing with `face_weight="area"` (the default) | changes nothing with `metric="inverse"` and `exp_power=0` (the defaults) |
| Cost (see [Cost](#cost)) | lowest with `hyphi.backends.forman_curvature` | low | highest |

All three describe the geometry of an undirected graph of pairwise weights;
[Geometry and information](geometry-and-information.md) sets this apart from direction, circulation
and dependence among several signals.

## Two example graphs

The examples use the two-brain model of `hyphi.simulation.interbrain_noise` with 16 channels per
brain. Its true correlation matrix gives two graphs: the joint graph, which keeps the strongest 20%
of all pairs, and the complete graph.

```python
import networkx as nx
import numpy as np

from hyphi.modeling import build_graphs_from_matrices, compute_afrc, compute_frc, compute_orc, extract_curvatures
from hyphi.simulation.interbrain_noise import population_correlation, proportional_threshold

n_ch = 16
correlation = population_correlation(0.5, n_regions=n_ch)
joint, complete = build_graphs_from_matrices([proportional_threshold(correlation, 0.2), correlation])


def forman(G):
    return extract_curvatures(compute_frc(G, method="1d"), "formanCurvature")


def augmented(G, face_weight="area"):
    return extract_curvatures(compute_afrc(G, face_weight=face_weight), "formanCurvature")


def ollivier(G, **options):
    return extract_curvatures(compute_orc(G, **options), "ricciCurvature")


values = {
    "1d Forman-Ricci": forman(joint),
    "augmented Forman-Ricci": augmented(joint),
    "Ollivier-Ricci": ollivier(joint),
}
print(f"joint graph: {joint.number_of_edges()} edges, {sum(nx.triangles(joint).values()) // 3} triangles")
for name, v in values.items():
    print(f"{name:22s}  min {v.min():6.2f}  median {np.median(v):6.2f}  max {v.max():6.2f}")

assert values["1d Forman-Ricci"].max() <= 2 and values["Ollivier-Ricci"].max() <= 1
```

```text
joint graph: 99 edges, 146 triangles
1d Forman-Ricci         min -18.33  median  -8.72  max  -4.13
augmented Forman-Ricci  min -10.13  median   4.50  max  17.87
Ollivier-Ricci          min  -0.48  median   0.42  max   0.62
```

`extract_curvatures` returns the values in the order of `G.edges()`, so the arrays of the three
curvatures line up edge by edge.

## What each curvature reads

### 1d Forman-Ricci

`F(e) = 2 - sum_x sqrt(w_e / w_x)`, where `x` runs over the other edges at the two ends of `e`. Every
other edge at an end lowers the value, and a weak one lowers it more than a strong one. An edge between
two nodes with many edges therefore has a low value. The value cannot exceed 2.

### Augmented Forman-Ricci

The same sum, corrected for triangles. Each triangle `f` that contains the edge adds `w_e^2 / w_f`, and
the two other edges of that triangle leave the sum. `face_weight` sets the weight of a triangle:
`"area"` gives `w_f = (w_e w_a w_b)^(2/3)` from its three edge weights, and `"unit"` gives `w_f = 1`.
The augmented value is never below the 1d value.

### Ollivier-Ricci

`kappa(u, v) = 1 - W1(m_u, m_v) / d(u, v)`. Each end of the edge spreads one unit of mass over itself
and its neighbours: the share `alpha` stays at the node, and the rest goes to the neighbours. `W1` is
the least cost of moving the mass of one end onto the mass of the other, where moving an amount of mass
costs that amount times the length of the shortest path it takes. `d(u, v)` is the length of the edge
itself, and `metric` turns the weight of an edge into its length. The value is positive when the
neighbourhoods of the two ends lie closer together than the two ends themselves, as inside a densely
connected group, and negative when they lie further apart, as on an edge that bridges two groups. It
cannot exceed 1.

The next block computes the two Forman-Ricci curvatures from these formulas and compares them with
the functions.

```python
import math


def by_hand(G, u, v, triangles=None):
    """Forman-Ricci curvature of the edge (u, v) from the formula; `triangles` is None, "area" or "unit"."""
    w = G[u][v]["weight"]
    shared = set(G[u]) & set(G[v]) if triangles else set()  # each shared neighbour closes a triangle
    faces = sum(
        w**2 / ((w * G[u][x]["weight"] * G[v][x]["weight"]) ** (2 / 3) if triangles == "area" else 1.0) for x in shared
    )
    others = [G[a][x]["weight"] for a, b in ((u, v), (v, u)) for x in G[a] if x != b and x not in shared]
    return 2 + faces - sum(math.sqrt(w / w_x) for w_x in others)


assert np.allclose(forman(joint), [by_hand(joint, u, v) for u, v in joint.edges()])
assert np.allclose(augmented(joint), [by_hand(joint, u, v, "area") for u, v in joint.edges()])
assert np.allclose(augmented(joint, "unit"), [by_hand(joint, u, v, "unit") for u, v in joint.edges()])
for face_weight in ("area", "unit"):  # never below the 1d value, up to rounding
    assert (augmented(joint, face_weight) - forman(joint)).min() > -1e-9
```

## Options

| Function | Option | Values | What it sets |
| --- | --- | --- | --- |
| `compute_frc` | `method` | `"1d"` (default), `"augmented"` | Which Forman-Ricci curvature. `compute_afrc(G)` is `compute_frc(G, method="augmented")`. |
| `compute_afrc`, `compute_frc` | `face_weight` | `"area"` (default since 2.3.0), `"unit"` | The weight of a triangle. `"unit"` is the convention of GraphRicciCurvature and the value before 2.3.0. 1d Forman-Ricci ignores the option. |
| `compute_orc` | `metric` | `"inverse"` (default since 2.3.0), `"neglog"`, `"raw"` | The length of an edge of weight `w`: `1 / w`, `-log(w)` or `w` itself. With `"raw"` a stronger coupling counts as a longer distance. |
| `compute_orc` | `alpha` | 0.5 (default) | The share of the mass that stays at the node. |
| `compute_orc` | `exp_power`, `base` | 0 and `e` (defaults) | The neighbour `x` of `u` gets mass in proportion to `base ** -(d(u, x) ** exp_power)`. With `exp_power=0` all neighbours get equal shares. Where these numbers sum to less than `1e-7` at a node, as they do when all its edges are long, GraphRicciCurvature also gives the neighbours equal shares. |
| `compute_orc` | `method` | `"OTDSinkhornMix"` (default), `"OTD"`, `"Sinkhorn"`, `"ATD"` | How GraphRicciCurvature computes the transport cost. `"OTD"` solves the transport problem exactly. The default does the same, except on an edge whose two ends both have 2000 or more neighbours. `"Sinkhorn"` approximates the exact cost, and `"ATD"` replaces it by the average distance between the neighbours of the two ends, which gives other values. |

The `*_vec` functions (`compute_frc_vec`, `compute_afrc_vec`, `compute_orc_vec`) take the same
options and apply them to every graph of a list.

## A uniform gain

A uniform gain multiplies every edge weight by the same factor. Under the defaults none of the three
curvatures changes. Three options give this up, as the block shows by halving every weight of the
joint graph.

```python
half = joint.copy()
for u, v in half.edges():
    half[u][v]["weight"] *= 0.5

settings = {
    "1d Forman-Ricci": forman,
    'augmented, face_weight="area"': augmented,
    'augmented, face_weight="unit"': lambda G: augmented(G, "unit"),
    'Ollivier, metric="inverse"': ollivier,
    'Ollivier, metric="raw"': lambda G: ollivier(G, metric="raw"),
    'Ollivier, metric="neglog"': lambda G: ollivier(G, metric="neglog"),
    'Ollivier, metric="inverse", exp_power=2': lambda G: ollivier(G, exp_power=2),
    'Ollivier, metric="inverse", exp_power=2, base=1': lambda G: ollivier(G, exp_power=2, base=1),
}
for name, curvature in settings.items():
    change = np.abs(curvature(half) - curvature(joint)).max()
    print(f"{name:48s} {'unchanged' if change < 1e-9 else f'changed by up to {change:.2f}'}")
```

```text
1d Forman-Ricci                                  unchanged
augmented, face_weight="area"                    unchanged
augmented, face_weight="unit"                    changed by up to 1.69
Ollivier, metric="inverse"                       unchanged
Ollivier, metric="raw"                           unchanged
Ollivier, metric="neglog"                        changed by up to 0.22
Ollivier, metric="inverse", exp_power=2          changed by up to 0.68
Ollivier, metric="inverse", exp_power=2, base=1  unchanged
```

[Gain invariance](gain-invariance.md) gives the reason for each line and the same list for the
other read-outs of HyPhi.

## When two of them agree

- Augmented and 1d Forman-Ricci are equal on every edge that lies in no triangle.
- Area and unit faces give the same augmented values on a graph whose weights are all 1. On such a
  graph 1d Forman-Ricci is `4 - deg(u) - deg(v)`, augmented Forman-Ricci adds 3 for every triangle on
  the edge, and the three `metric` settings of Ollivier-Ricci agree.
- `compute_frc` and `hyphi.backends.forman_curvature` compute the same Forman-Ricci values. The second
  works on arrays and is faster (see [Acceleration](acceleration.md)).
- Forman-Ricci and Ollivier-Ricci are different definitions. Samal et al. (2018) found them highly
  correlated in many model and real networks, more so for the augmented variant, and suggest
  Forman-Ricci curvature for large networks where a coarse analysis is enough.
- On a complete graph Ollivier-Ricci with equal shares reduces to `1 - c * dist(u, v) / d(u, v)`, where
  `dist` is the length of the shortest path between the two ends, `n` is the number of nodes and
  `c = |alpha - (1 - alpha) / (n - 1)|`. Every edge that is itself the shortest path between its ends
  then has the same value `1 - c`, whatever the weights.

```python
from hyphi import backends

in_triangle = np.array([len(set(joint[u]) & set(joint[v])) for u, v in joint.edges()])
assert np.allclose(augmented(joint)[in_triangle == 0], forman(joint)[in_triangle == 0])
assert (augmented(joint)[in_triangle > 0] > forman(joint)[in_triangle > 0]).all()

ones = joint.copy()
for u, v in ones.edges():
    ones[u][v]["weight"] = 1.0
degrees = np.array([4 - ones.degree(u) - ones.degree(v) for u, v in ones.edges()])
assert np.allclose(forman(ones), degrees) and np.allclose(augmented(ones), degrees + 3 * in_triangle)
assert np.allclose(augmented(ones, "unit"), augmented(ones))
for metric in ("neglog", "raw"):
    assert np.allclose(ollivier(ones, metric=metric), ollivier(ones))

assert np.allclose(backends.forman_curvature(joint, method="1d"), forman(joint))
assert np.allclose(backends.forman_curvature(joint, method="augmented", face_weight="area"), augmented(joint))

n = complete.number_of_nodes()
c = abs(0.5 - 0.5 / (n - 1))
paths = dict(nx.all_pairs_dijkstra_path_length(complete, weight=lambda u, v, d: 1 / d["weight"]))
# dist(u, v) / d(u, v): the shortest path between the ends of an edge, relative to the edge itself
detour = np.array([paths[u][v] * d["weight"] for u, v, d in complete.edges(data=True)])
assert np.allclose(ollivier(complete), 1 - c * detour)
shortest = np.isclose(detour, 1)
assert np.allclose(ollivier(complete)[shortest], 1 - c)
print(f"complete graph: {len(detour)} edges, {shortest.sum()} of them the shortest path between their ends")
print(f"Ollivier-Ricci on each of these {shortest.sum()} edges: {1 - c:.4f}")
print(f"different 1d Forman-Ricci values on the same edges: {np.unique(forman(complete)[shortest].round(9)).size}")
```

```text
complete graph: 496 edges, 140 of them the shortest path between their ends
Ollivier-Ricci on each of these 140 edges: 0.5161
different 1d Forman-Ricci values on the same edges: 140
```

## Cost

1d Forman-Ricci needs one sum per node. Augmented Forman-Ricci also needs the triangles of every
edge. Ollivier-Ricci needs the shortest paths between all pairs of nodes and solves one transport
problem per edge, so it costs the most.

The table gives the computing time for one graph on one processor core of a laptop, in milliseconds,
with release 2.3.1. [Benchmarks](benchmarks.md) has measured times and memory for graphs of 64 and 128
nodes, for the entropy estimators and for the graph null models.

| Graph | Edges | `backends.forman_curvature`, 1d, `annotate=True` | `compute_frc`, 1d | `compute_afrc` | `compute_orc` |
| --- | --- | --- | --- | --- | --- |
| joint, density 0.2 | 99 | 0.2 | 0.8 | 1.0 | 9 |
| complete | 496 | 0.8 | 11 | 2.3 | 51 |

- `compute_frc` with `method="1d"` runs a Python loop over the edges, and its cost grows fastest with
  the number of edges. For many windows or dense graphs,
  `hyphi.backends.forman_curvature(graphs, method="1d", annotate=True)` returns graphs with the same
  `formanCurvature` on every edge in less time.
- On Linux and macOS, `compute_orc` starts a pool of worker processes on every call, which takes longer
  than the computation on graphs with up to about 500 edges. The environment variable
  `HYPHI_ORC_SERIAL=1`, set before HyPhi is imported, makes it compute in the calling process, with the
  same values. The times in the table were measured that way.

## The entropy of each curvature

The entropy estimators and `extract_curvatures` read the attribute `formanCurvature` unless told
otherwise. For an Ollivier-Ricci graph, pass the attribute name.

```python
from functools import partial

from hyphi.modeling import entropy_kozachenko, vec_entropy

h_forman = vec_entropy([compute_frc(joint, method="1d")])[0]
h_ollivier = vec_entropy([compute_orc(joint)], partial(entropy_kozachenko, curvature="ricciCurvature"))[0]
print(f"entropy of the 1d Forman-Ricci values: {h_forman:.2f}")
print(f"entropy of the Ollivier-Ricci values:  {h_ollivier:.2f}")
```

```text
entropy of the 1d Forman-Ricci values: 2.26
entropy of the Ollivier-Ricci values:  -1.31
```

The entropy says how widely the curvature values of one graph are spread, and its level depends on
their scale: Ollivier-Ricci values stay below 1, so the second entropy is lower, here negative. Compare
entropies only for the same curvature with the same options, the same estimator and graphs of the same
size and density.

## Which one to use

- For a graph with many triangles use augmented Forman-Ricci with area faces, which reads the triangles
  that 1d Forman-Ricci ignores.
- To compare the whole neighbourhoods of the two ends of an edge, through the paths between them, use
  Ollivier-Ricci. It is the slowest of the three.
- For a complete graph use a Forman-Ricci curvature, or threshold the graph first: with equal shares,
  Ollivier-Ricci gives the same value to every edge that is the shortest path between its ends.
- For many windows or many recordings use `hyphi.backends.forman_curvature`.

When reporting a result, name the curvature, its options and the graph it was computed on.

## References

HyPhi computes Ollivier-Ricci curvature, 1d Forman-Ricci curvature and augmented Forman-Ricci
curvature with unit faces with GraphRicciCurvature, version 0.5.3.1 (Apache-2.0,
<https://github.com/saibalmars/GraphRicciCurvature>). Augmented Forman-Ricci curvature with area
faces and the array kernels of `hyphi.backends` are HyPhi's own code, tested against that library.
Its authors ask for a citation of Ni et al. (2019); its Ollivier-Ricci curvature follows Ni et al.
(2015), and its Forman-Ricci curvature Sreejith et al. (2016) and Samal et al. (2018).

- Ni, C.-C., Lin, Y.-Y., Gao, J., Gu, X. and Saucan, E. (2015). Ricci curvature of the Internet
  topology. *2015 IEEE Conference on Computer Communications (INFOCOM)*, 2758–2766.
  <https://doi.org/10.1109/INFOCOM.2015.7218668>
- Ni, C.-C., Lin, Y.-Y., Luo, F. and Gao, J. (2019). Community detection on networks with Ricci
  flow. *Scientific Reports* 9, 9984. <https://doi.org/10.1038/s41598-019-46380-9>
- Samal, A. et al. (2018). Comparative analysis of two discretizations of Ricci curvature for
  complex networks. *Scientific Reports* 8, 8650. <https://doi.org/10.1038/s41598-018-27001-3>
- Sreejith, R. P., Mohanraj, K., Jost, J., Saucan, E. and Samal, A. (2016). Forman curvature for
  complex networks. *Journal of Statistical Mechanics* 2016, 063206.
  <https://doi.org/10.1088/1742-5468/2016/06/063206>
