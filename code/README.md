# hyphi – **code**

***

## The `hyphi` Python package

The package is in `./code/hyphi/` and its tests are in `./code/tests/`.

| Module | Contents |
|---|---|
| `modeling` | graphs from phases or matrices (`windowing`), Forman-Ricci and Ollivier-Ricci curvature (`graph_curvatures`), entropy estimators (`entropies`), the Ricci-flow workflow (`ricci_flow_analysis`) |
| `backends` | NumPy, GPU and reference kernels for Forman-Ricci curvature, and helpers for long series |
| `preprocessing`, `meg`, `fnirs`, `fmri` | from MNE, HyPyP and nilearn objects to connectivity graphs |
| `null_models`, `stats`, `benchmarks` | null models, permutation and mixed-effects tests, standard synchrony metrics |
| `simulation` | small-world graphs, Kuramoto models and the two-brain noise simulator |
| `viz`, `visualization` | figures |
| `analyses`, `main` | the pipeline from connectivity to curvature entropy and its command line (`python -m hyphi.main`) |
| `embeddings`, `spectral`, `communities_centrality`, `io_brainhack` | specialised analyses and loaders |
| `configs`, `io` | project configuration and file loading |

To install the package from the project root:

```shell
uv sync [--extra develop] [--extra notebook]
```

`pip install -e .` works as well. Run the tests with `uv run --extra develop pytest code/tests`.

### Tutorials

A [marimo](https://marimo.io/) notebook and two written tutorials are in `../tutorials/` (run `make tutorial` for the notebook); the pages of the documentation site are under `../docs/`.

### Configs

Paths to data and parameter settings are stored in the config file `./configs/config.toml`.

Private config files (starting with `_`), which hold what should not be shared or mirrored to a remote repository, go next to it, for example `./configs/_private_config.toml`.

Both are read by `./code/hyphi/configs.py`:

```python
from hyphi.configs import config

# initialize the config (will be created if it does not exist)
config.init()

# check out which paths are set in config.toml
config.paths.show()

# get the path to data
path_to_data: str = config.paths.DATA
```

## COPYRIGHT/LICENSE

See the [LICENSE](../LICENSE) file for details.
