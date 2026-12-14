"""Ollivier-Ricci curvature must give the same values in one process (the Windows path)."""

import json
import os
import subprocess
import sys

_CODE = """
import json, networkx as nx
from hyphi.modeling.graph_curvatures import compute_orc
g = nx.Graph()
g.add_weighted_edges_from([(0, 1, 0.9), (1, 2, 0.5), (2, 3, 0.7), (3, 0, 0.4), (0, 2, 0.3), (1, 3, 0.6)])
h = compute_orc(g, method="OTD")
# A second, larger graph in the same process: the library's per-node caches must not carry over.
k = compute_orc(nx.karate_club_graph(), method="OTD")
out = {f"{u}-{v}": d["ricciCurvature"] for u, v, d in h.edges(data=True)}
out.update({f"k{u}-{v}": d["ricciCurvature"] for u, v, d in k.edges(data=True)})
print(json.dumps(out))
"""


def _run(serial: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "HYPHI_ORC_SERIAL"}
    if serial:
        env["HYPHI_ORC_SERIAL"] = "1"
    out = subprocess.run([sys.executable, "-c", _CODE], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_serial_matches_pool():
    pooled, serial = _run(serial=False), _run(serial=True)
    assert pooled.keys() == serial.keys()
    for k in pooled:
        assert abs(pooled[k] - serial[k]) < 1e-12, k
