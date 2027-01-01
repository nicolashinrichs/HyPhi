# Verification

The curvature and entropy functions are checked against values derived by hand, against reference
implementations and for their documented behaviour under a gain and under relabelling.

The reference implementations are in `code/tests/reference`. Each evaluates a published formula in
plain NumPy and Python, with the transport cost of Ollivier-Ricci curvature from a linear programme,
and imports neither `hyphi` nor GraphRicciCurvature, NetworkX, POT, KDEpy or infomeasure. The
deviation from a reference is `|x - ref| / max(1, |ref|)`.

| What is verified | On what | Test file |
|---|---|---|
| Forman-Ricci curvature equals closed forms | K5, C10 and a star: `4 - deg(u) - deg(v)`; a triangle with weights 8, 1, 27, without faces, with a unit face and with an area face | `test_known_answers.py`, `test_curvatures.py`, `test_backends.py` |
| Ollivier-Ricci curvature equals closed forms | K_n with equal weights: `1 - abs(alpha - (1 - alpha) / (n - 1))`; a weighted K12; C10; point masses (`alpha=1`) | `test_known_answers.py` |
| Forman-Ricci curvature equals the reference on every edge, to 1e-12 | 32 seeded graphs of 9 to 15 nodes, 17 entry points | `test_reference_forman.py` |
| Ollivier-Ricci curvature equals the reference on every edge, to 1e-9, with the transport cost divided by the length of the edge as in the package | 4 seeded graphs, 3 weight ranges, 3 length maps, 4 settings of the masses | `test_reference_ollivier.py` |
| Entropy estimators equal their published formulas, to 1e-12 on the dithered sample of the package; kernel estimators within 1e-3 of the untruncated kernel sum | 22 samples and 13 estimator settings; the kernel estimators on 5 samples, 7 settings and 3 bandwidths | `test_reference_entropy.py` |
| Entropy estimators recover known entropies | N(0, 1) and U(0, 1), within 0.1; three equiprobable integers, within 0.03 of `ln 3`; the von Neumann entropy of K_n is `ln(n - 1)` | `test_known_answers.py`, `test_entropies.py` |
| The NumPy kernels equal GraphRicciCurvature, to 1e-10 | weighted Watts-Strogatz graph of 120 nodes, without faces and with unit faces | `test_backends.py` |
| A common gain on all weights leaves the invariant read-outs unchanged and changes the others as documented | gains 0.05, 0.5, 3 and 40 | `test_reference_invariances.py`, `test_gain_invariance.py` |
| Relabelled nodes, another edge order and self-loops leave each curvature value with its edge | integer labels and channel names | `test_reference_invariances.py`, `test_self_loops.py` |
| Surrogates keep what defines them | Fourier amplitudes and circular autocorrelation under phase randomisation and circular shift; derangements; degrees under rewiring | `test_reference_null_models.py` |
| One process and several give the same values | Ollivier-Ricci curvature in one process and in the process pool; a series in four processes | `test_orc_serial.py`, `test_backends.py` |

## Departures

Where the package departs from a definition or from its documentation, a test that is required to
fail records it, so every run reports it as an expected failure.

- Ollivier-Ricci curvature is divided by the length of the edge and not by the shortest-path distance
  between its ends, it uses equal neighbour masses where their sum falls below 1e-7, and `alpha`
  outside [0, 1] is not refused.
- The tie-breaking jitter is drawn in edge order, so on tied curvature values the entropies other than
  the binned one depend on that order, and one value very close to another narrows the jitter for all.
  On a complete graph of 8,128 edges a gain changes the entropy, by less than 1e-3.
- The kernel estimators depend on the unit of the values and raise for widely spread values. The binned
  estimator misreads two kinds of near-integer values. `sample_entropy` forms one more template than
  the definition.
- `compute_frc` with `method="1d"` or `face_weight="unit"` does not refuse a graph whose weights are all
  negative.
- A rewired graph keeps weights on the edges it did not touch.

## Running the tests

```shell
uv run --extra develop pytest \
  code/tests/test_known_answers.py code/tests/test_reference_*.py \
  code/tests/test_gain_invariance.py code/tests/test_backends.py code/tests/test_curvatures.py \
  code/tests/test_entropies.py \
  code/tests/test_orc_neglog.py code/tests/test_orc_serial.py code/tests/test_self_loops.py
```

Add `-o junit_family=xunit1 --junitxml=reference.xml` to write, for every comparison with a reference,
the number of values compared and the largest deviation.
