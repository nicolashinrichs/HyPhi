# Contributing to HyPhi

Thanks for your interest in contributing.
This document collects the project conventions,
plus the commands you need to develop locally.

## Setting up the repository

Clone to a desired location on your device

```shell
git clone https://github.com/nicolashinrichs/HyPhi
cd HyPhi
```

### Install dependencies

We recommend using the [`uv`](https://docs.astral.sh/uv/) package manager
(if not installed yet, see: https://docs.astral.sh/uv/getting-started/installation/)

Use either the `make` command

```shell
make install
```

or

```shell
uv sync --extra develop --extra notebook
```

*(leave out the `--extra notebook` flag, if not required)*

Use `--extra develop` to install development dependencies (e.g., testing, linting) and `--extra notebook` to install `Jupyter`|`marimo`-related dependencies for running the notebook in the `tutorials` directory.

Add `--extra experiments` if you plan to run anything under `experiments/scripts/`.

To check that the package is installed correctly, you can run:

```shell
uv pip list | grep hyphi
```

For convenience, you can also use the `Makefile` targets. To get an overview run:

```shell
make
```

### Create a feature branch

Create a branch to develop your feature:

```shell
git checkout -b my-feature-branch
```

## Adding modules to the `hyphi` package

The `hyphi` package code resides in `./code/hyphi/`.

To add new functionality, there are three ways:

### 1. Add a function to an existing module

For instance, add a function to the existing `./code/hyphi/stats.py`

```python
# ./code/hyphi/stats.py
def my_new_function():
    # do something great
    ...
```

This can be used in another script or notebook in the following way:

```python
from hyphi.stats import my_new_function

# Use the new function
my_new_function()
```

### 2. Add a new submodule with its own functionality in an existing module

Create a new Python file, becoming a submodule of `hyphi` with several functions and or classes.
Place the file where it makes sense:

```shell
touch code/hyphi/visualization/my_viz_tools.py
```

Here, we add a submodule to the `visualization` module of `hyphi`.


Provide functionality in this new submodule:

```python
# code/hyphi/visualization/my_viz_tools.py

def my_viz_function1():
    # great visualization 1
    ...

def my_viz_function2():
    # great visualization 2
    ...
```

Again, this new submodule can be now used in other scripts or notebooks in the following way:

```python
from hyphi.visualization.my_viz_tools import my_viz_function1, my_viz_function2

# Use the new functions
my_viz_function1()
my_viz_function2()
```

### 3. Create a separate module

First, create the container for the new module, that is just a folder:

```shell
mkdir code/hyphi/my_module
```

Then drop an `__init__.py` file in that folder such that Python recognizes the folder as module.

```shell
touch code/hyphi/my_module/__init__.py
```

Then, similar to Option 2 (see [above](#2-add-a-new-submodule-with-its-own-functionality-in-an-existing-module)), create a submodule with its functionality.

```shell
touch code/hyphi/my_module/my_sub_module.py
```

And add functions to it:

```python
# code/hyphi/my_module/my_sub_module.py

def foo():
    # great foo function
    ...

def bar():
    # great bar function
    ...
```

To expose the module directly via `import hyphi` (so that `hyphi.my_module` works without an explicit import), add one line to the main `__init__.py`
at the root of the package folder `./code/hyphi/__init__.py`.

*Note: explicit imports like `from hyphi.my_module.my_sub_module import foo` will work regardless of this step.*

```python
# ./code/hyphi/__init__.py
...

# add this line
import hyphi.my_module  # matches the folder containing the module

...
```

Again, this new module and its submodules can be now used in other scripts or notebooks in the following way:

> **Note:** When adding new functionality, make sure to also add tests (see [below](#add-tests-for-added-functionality)).

```python
from hyphi.my_module.my_sub_module import foo, bar

# Use the new functions
foo()
bar()
```

### Module template

Files in `code/hyphi/` use a lightweight section-marker template:

```python
"""Single-line description of what the module is for."""

# %% Import
import ...

# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


def public_function(...):
    """Add a docstring here."""
    ...

# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
```

Keep the markers when editing existing files.
New files do not have to introduce them.

## Add tests for added functionality

Tests live in `./code/tests/` and use [pytest](https://docs.pytest.org/) conventions.

### 1. Create a test file

For each new (sub)module, create a corresponding test file prefixed with `test_`:

```shell
touch code/tests/test_my_sub_module.py
```

### 2. Write test functions

Test functions must also be prefixed with `test_`. Import the functionality you want to test and assert expected behaviour:

```python
# code/tests/test_my_sub_module.py

from hyphi.my_module.my_sub_module import foo, bar


def test_foo():
    result = foo()
    assert result is not None


def test_bar():
    result = bar()
    assert result == expected_value
```

For related tests, you can group them in a class:

```python
# code/tests/test_my_sub_module.py

class TestFoo:
    """Tests for the foo function."""

    def test_foo_returns_value(self):
        assert foo() is not None

    def test_foo_edge_case(self):
        assert foo(edge_input) == expected_output
```

### 3. Run the tests

Use the `make` command:

```shell
make test
```

Or run pytest directly:

```shell
uv run --extra develop pytest code/tests --cov=hyphi --cov-report=html -v
```

To run only a specific test file:

```shell
uv run pytest code/tests/test_my_sub_module.py -v
```

## Code style

Linting and formatting are handled by [ruff](https://docs.astral.sh/ruff/), configured in
`pyproject.toml`.  Key rules:

- Line length 119.
- PEP 8 naming throughout (no `mixed_Case` filenames, no all-caps function names, ASCII
  parameter names only).
- Internal helpers use a leading underscore; the public surface of every submodule is
  defined by its `__init__.py` `__all__` list.
- `from __future__ import annotations` is fine in new files but not required.

Run `make format`, `make lint`, and `make typecheck` (or for all shortly: `make check`) before opening a PR.

## Docstrings

NumPy style, and short:

- One line when the name and the signature say what the function does (for example
  `compute_global_efficiency` in `hyphi/benchmarks.py`).
- `Parameters` and `Returns` where shapes, parameters or special cases need an explanation
  (for example `phase_randomize` in `hyphi/null_models.py`).
- No `Examples` section unless the surrounding module already uses them.


## Running the tutorials

The quickstart in `./tutorials/` is a [marimo](https://marimo.io/) notebook that runs the workflow (config,
adjacency loading, Forman-Ricci curvature, entropy, a network plot) on a small shipped Kuramoto
connectome:

```shell
make tutorial
# or, equivalently:
uv run --extra notebook --extra tutorial marimo edit tutorials/01_quickstart.py
```

The other tutorials (`tutorials/02_dual_eeg_pipeline.md`,
`tutorials/HyPhi_FRC_examples.md`) and the rendered docs (`docs/tutorials/`) cover
the dual-EEG pipeline and the Forman-Ricci examples.

> **Note:** Make sure the notebook kernel points to the project's virtual environment (`.venv`) so that `import hyphi` works.




## Configuration

There are two loaders:

- `hyphi.configs.config` holds the settings of the project (`config.paths`, `config.params`) from
  `configs/*config.toml` at the project root. Scripts and notebooks call `config.init()` once at the
  start, which loads the file, makes every path under `config.paths` absolute and configures logging. The
  working directory does not change.
- `hyphi.io.load_config(path)` reads any other TOML file (e.g. `experiments/configs/*.toml`) into a
  dictionary and leaves its paths as they are. The experiment scripts call
  `hyphi.configs.resolve_loc_paths(load_config(...))`, which makes every relative `*_loc` value an absolute
  path under the project root. A new key that holds a path should end in `_loc`.

## Reproducibility

`uv.lock` pins every dependency, so

```shell
uv sync
```

installs the same versions on every machine. `GraphRicciCurvature` is also pinned to an exact version in
`pyproject.toml`, because another version can change the curvature values. Run `uv lock` after changing a
dependency.

Random functions take a seed. The pipeline (`python -m hyphi.main` or `make pipeline`) writes an
`environment.json` beside its results, with the Python version, the platform, the versions of `hyphi` and
of the numerical libraries, and the arguments of the run.

## Images of the README and the documentation

The images under `docs/assets/` are drawn by `scripts/readme_assets.py` with the functions of
`hyphi.viz`, from the simulated recording of the README example (seed 0). Every image exists for a
light and for a dark page; the README picks one with `prefers-color-scheme`, and the documentation
shows the light one. After a change to `hyphi.viz` or to the example, draw them again, look at them
and commit them with the change:

```shell
make assets
```

Two runs on one machine give the same files. The committed files are set in Arial; where it is not
installed, `hyphi.viz.rc_params` names the family that is used in its place. `code/tests/test_readme_assets.py`
checks that both variants of every image are written and differ in colour only, and that the README
shows each of them with a text alternative.

## Tests

```shell
make test
```

Tests are in `code/tests/`, shared fixtures in `code/tests/conftest.py`. New code needs a
`test_<module>.py`.

## Versioning

Versions are bumped with [bumpver](https://github.com/mbarkhau/bumpver):

```shell
uv run bumpver update --patch --no-fetch --dry   # preview
uv run bumpver update --patch                    # actually bump
```

The patterns in `[tool.bumpver.file_patterns]` keep `pyproject.toml`, the README citation and
`CITATION.cff` in sync. Run `uv lock` afterwards, which writes the new version into `uv.lock`, and set
`date-released` in `CITATION.cff` by hand.

PyPI shows the README but serves none of the repository's files, so the release workflow points the
image paths and the links of the README at the files of the release tag before it builds the package.
The change is made in the workflow's checkout only and is not committed.

## Pull request checklist

- `make check` clean
- `make test` green
- The quickstart notebook still runs end-to-end (`make tutorial` opens it in the marimo editor)
- Public API additions appear in the relevant submodule `__all__`
- Docstrings present on new public functions
- No new TODO / FIXME comments without a tracked issue
