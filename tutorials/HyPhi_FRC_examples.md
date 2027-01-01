## HyPhi Example Code

The snippets below assume `hyphi` is installed in editable mode (`uv sync`); they can be pasted into a notebook or a script under `experiments/scripts/`.
Most examples build on the previous ones and together illustrate a typical workflow when using this package.

### Generating Small World Networks

Below, we demonstrate how to generate unweighted and weighted small world networks. We show example code for both the single network case and the "time varying" case in which the rewiring probability is varied.

All functions utilized in this example are defined in `hyphi/simulation/graph_simulations.py`.

```python
import networkx as nx
from hyphi.simulation.graph_simulations import gen_weighted_sw, gen_tv_sw, gen_tv_weighted_sw

# Pseudorandom number generation seed
# Needed for reproducibility
seed_val = 42

# Parameters for single small world network simulation
n = 1000  # Number of nodes in the network
k = 50  # Average node degree
p = 0.2  # Edge rewiring probability
epsilon = 1.0  # Unit spacing of nodes around the ring

# Generate a single unweighted small world network
# This is just the networkx implementation
# G is a networkx graph
G = nx.watts_strogatz_graph(n, k, p, seed=seed_val)

# Generate a single weighted small world network
# Gw is a networkx graph
Gw = gen_weighted_sw(n, k, p, epsilon, seed_val=seed_val)

# Parameters for "time varying" small world networks
minpow = -4  # Exponent for lower bound of rewiring probability
maxpow = 0  # Exponent for upper bound of rewiring probability
trez = 100  # Number of sample points for rewiring probability

# Generate a sequence of "time varying" unweighted small world networks
# Where the rewiring probability evolves from 10^minpow to 10^maxpow
# pt is the array of rewiring probabilities
# Gt is a list of networkx graphs at those rewiring probabilities
pt, Gt = gen_tv_sw(n, k, trez, minpow, maxpow, seed_val)

# Generate a sequence of "time varying" weighted small world networks
# Where the rewiring probability evolves from 10^minpow to 10^maxpow
# ptw is the array of rewiring probabilities
# Gtw is a list of networkx graphs at those rewiring probabilities
ptw, Gtw = gen_tv_weighted_sw(n, k, epsilon, trez, minpow, maxpow, seed_val)
```

### Computing Graph Curvatures

Below, we demonstrate the method for computing the edge Forman-Ricci curvatures of single networks and arrays of networks. Ollivier-Ricci curvature is computed the same way with `compute_orc` and `compute_orc_vec`, which write the edge attribute `ricciCurvature`; their docstrings describe the settings.

All functions utilized in this example are defined in `graph_curvatures.py`.

```python

from hyphi.modeling.graph_curvatures import compute_frc, extract_curvatures, compute_frc_vec, extract_curvatures_vec

# Compute the Forman-Ricci curvature for a
# single weighted network (same for unweighted)
# The "method" argument can be '1d' or 'augmented'
# FRC is a new network where edges have the property "formanCurvature"
FRC = compute_frc(Gw, method="1d")

# Extract the Forman-Ricci curvatures of the network into an array
curvatures = extract_curvatures(FRC, curvature="formanCurvature")

# Compute the Forman-Ricci curvature for an array
# of weighted small world networks (same for unweighted)
# The "method" argument can be '1d' or 'augmented'
# FRCt is a list of new networks where edges have the property "formanCurvature"
FRCt = compute_frc_vec(Gtw, method="1d")

# Extract the Forman-Ricci curvatures of the networks into a list of arrays
curvatures_t = extract_curvatures_vec(FRCt, curvature="formanCurvature")
```

### Kernel Density Estimation of Graph Curvature Distributions

We can compute nonparametric estimates of the graph curvature densities from the array of edge curvature values. This functionality is based heavily on the KDEpy package.

The KDE classes (`TreeKDE`, `FFTKDE`, `NaiveKDE`) come from the third-party `KDEpy` package; `hyphi.modeling.density_estimation` wraps them in `fit_kde` and `select_kde`.

```python
from KDEpy import TreeKDE

# Parameters for the kernel density estimation
kernel_type = "gaussian"    # Gaussian kernel
bw = "ISJ"                  # Sheather-Jones algorithm to optimize bandwidth
norm = 2                    # Exponent for the vector norm

# Fit the TreeKDE estimator
# We use the TreeKDE because it is faster than naive
# But unlike the FFTKDE, we can evaluate at arbitrary points
f = TreeKDE(kernel=kernel_type, bw=bw, norm=norm).fit(curvatures)

# Evaluate KDE at the original data points
fvals = f.evaluate(curvatures)
```

### Computing Entropies and Quantiles of Graph Curvature Distributions

We can compute entropies and quantiles of the graph curvature distributions. There are many methods available for computing the entropy; the default is the Kozachenko-Leonenko nearest neighbor estimator.

All functions utilized in this example are defined in `entropies.py`.

```python

from hyphi.modeling.entropies import entropy_kozachenko, vec_entropy, vec_quantiles

# Number of nearest neighbors to use for the Kozachenko-Leonenko entropy estimate
nn_val = 4

# Get the Kozachenko-Leonenko estimate of the entropy of the Forman-Ricci curvatures
# Single network case
H = entropy_kozachenko(FRC, curvature="formanCurvature", k=nn_val)

# Get the Kozachenko-Leonenko estimate of the entropy of the Forman-Ricci curvatures
# Array of multiple networks
# We first need to create a lambda function for the estimator we want to use
# vec_entropy applies the estimator to each network in turn
# (in parallel with parallel=True, which needs the "parallel" extra)
hKL = lambda X: entropy_kozachenko(X, curvature="formanCurvature", k=nn_val)
# Now we pass this function to vec_entropy
Ht = vec_entropy(FRCt, hKL)

# We can also get quantiles of the curvature distribution
quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
Qt = vec_quantiles(FRCt, qs=quantiles)
```
