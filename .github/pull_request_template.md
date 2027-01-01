## What this changes

A short description of the change and why it is needed. Link the issue it closes (`Closes #N`).

## Tests

The commands you ran and their results. If the change touches the analysis pipeline, run it end to end.

## Checklist

CI checks the first four:

- [ ] `uv run --extra develop ruff format --check code/hyphi code/tests` is clean
- [ ] `uv run --extra develop pytest code/tests` is green
- [ ] Every module imports
- [ ] `uv run --extra develop ruff check code/hyphi` is clean
- [ ] New public API additions appear in the relevant submodule `__all__`
- [ ] NumPy-style docstrings are present on new public functions, with the method reference
- [ ] No new `TODO` or `FIXME` comments without a tracked issue
