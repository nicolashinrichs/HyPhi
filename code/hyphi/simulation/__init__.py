"""
Simulated data: Kuramoto oscillators, small-world graphs, and two coupled brains.

Each simulation has a known transition or a known coupling, which the curvature entropy can be compared
with. ``gen_weighted_sw`` comes from ``graph_simulations``, which also has the time-varying generators.
The connectome delayed-Kuramoto functions and the JAX Kuramoto simulator need the ``sim`` extra.
"""

# %% Imports
from .graph_simulations import (
    gen_nature_sw,
    gen_neureps_wsw,
    gen_tv_sw,
    gen_tv_weighted_sw,
    gen_weighted_sw,
)

try:  # the JAX Kuramoto simulator is an optional extra: pip install "hyphi[sim]"
    from .kuramoto_simulations import (
        get_avg_plv,
        get_plv_graphs,
        get_plv_matrix,
        kuramoto_test_sim,
        simulate_kuramoto,
    )
except ModuleNotFoundError as _err:
    if _err.name not in ("jax", "jaxlib"):
        raise
from .simulations import (
    create_virtual_partner_connectome,
    load_connectome,
    run_delayed_kuramoto,
    run_ws_sweep,
    setup_delayed_kuramoto,
)

__all__ = [
    "create_virtual_partner_connectome",
    "gen_nature_sw",
    "gen_neureps_wsw",
    "gen_tv_sw",
    "gen_tv_weighted_sw",
    # Small-world graph generators
    "gen_weighted_sw",
    "get_avg_plv",
    "get_plv_graphs",
    "get_plv_matrix",
    "kuramoto_test_sim",
    # Connectome and sweeps
    "load_connectome",
    "run_delayed_kuramoto",
    "run_ws_sweep",
    "setup_delayed_kuramoto",
    # Kuramoto oscillator dynamics
    "simulate_kuramoto",
]
_JAX_NAMES = {"get_avg_plv", "get_plv_graphs", "get_plv_matrix", "kuramoto_test_sim", "simulate_kuramoto"}
__all__ = [_n for _n in __all__ if _n in globals()]  # without the sim extra the JAX names are absent


def __getattr__(name: str):
    """
    Name the extra when a JAX-based simulator is asked for without JAX installed.

    ``from hyphi.simulation import simulate_kuramoto`` shows Python's own "cannot import name"
    message; an import from ``hyphi.simulation.kuramoto_simulations`` names the extra again.
    """
    if name in _JAX_NAMES:
        raise AttributeError(f"hyphi.simulation.{name} needs JAX. Install it with: pip install 'hyphi[sim]'")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
