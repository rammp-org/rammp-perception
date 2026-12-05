"""SupportGrid: the surface fill and the bounded, fading grid. No ROS. Run: python3 -m pytest object_detection/odom3d/rammp_odom3d."""

import numpy as np

from rammp_odom3d.support import _OFF, SupportGrid

K = np.array([[284.0, 0, 320], [0, 284.0, 200], [0, 0, 1]])


def grid(**params):
    return SupportGrid(K, params)


def put(g, cells, z, votes=10.0):
    """Votes at height z (m) into cells [(i, j), ...], in the grid's stored units."""
    k = int((z - g.p["z_range"][0]) / g.p["z_bin"])
    for i, j in cells:
        r = g._row(((i + _OFF) << 21) | (j + _OFF))  # first: it may grow g.V
        g.V[r, k] += votes / g.g


def rect(i0, i1, j0, j1):
    return [(i, j) for i in range(i0, i1) for j in range(j0, j1)]


def query(g, i0=0, i1=2, j0=0, j1=2, z=0.70):
    r = g.p["res"]
    return g.surface_at(np.array([i0, j0]) * r, np.array([i1, j1]) * r, z, 0.08)


def test_fill_follows_a_gentle_slope():
    # a counter whose measured height rises 6 cm from front to back (depth bias at a grazing angle): one surface
    g = grid()
    for n in range(4):
        put(g, rect(10 * n, 10 * n + 10, 0, 10), 0.70 + 0.02 * n + 0.001)
    s = query(g)
    assert s is not None and len(s["cells"]) == 400


def test_fill_stops_at_a_step():
    # 8 cm up in one cell: a shelf or the microwave's top, not more counter
    g = grid()
    put(g, rect(0, 10, 0, 10), 0.701)
    put(g, rect(10, 20, 0, 10), 0.781)
    s = query(g)
    assert s is not None and len(s["cells"]) == 100


def test_fill_bridges_a_one_cell_gap_only():
    # the stereo shadow beside an object leaves a strip without depth; one cell is bridged, three are not
    g = grid()
    put(g, rect(0, 10, 0, 10), 0.701)
    put(g, rect(0, 10, 11, 20), 0.701)
    put(g, rect(0, 10, 23, 30), 0.701)
    s = query(g)
    assert s is not None and len(s["cells"]) == 100 + 90


def test_old_votes_fade_and_faded_cells_are_dropped():
    g = grid()
    put(g, rect(0, 5, 0, 5), 0.701, votes=5.0)
    empty = np.zeros((40, 64), np.uint16)
    assert query(g) is not None
    for _ in range(200):  # 0.998^200 = 0.67: 5 votes fade to 3.3, under min_votes
        g.add(empty, np.eye(4))
    assert query(g) is None and g.n == 25
    for _ in range(
        2000
    ):  # faded below prune_votes: gone, so the grid cannot grow without bound
        g.add(empty, np.eye(4))
    assert g.n == 0 and len(g.skeys) == 0 and 0.25 <= g.g <= 1.0


def test_counter_seen_almost_edge_on_is_found():
    # the chair's view: camera 0.9 m up, level, a counter top at 0.7 m from 1.2 m to 2.0 m ahead, a strip of ~20 image
    # rows. Sampling every 4th pixel finds nothing there (bag 2026-12-05_110229); every 2nd finds the near part, and
    # the rest fills in as the view moves
    from test_core import T_odom_cam, render_scene

    T = T_odom_cam(0.0)
    D, _ = render_scene(T, [(np.array([1.2, -0.6, 0.0]), np.array([2.0, 0.6, 0.7]))])
    found = {}
    for step in (2, 4):
        g = grid(step=step)
        for _ in range(5):
            g.add(D, T)
        found[step] = g.surface_at(
            np.array([1.6, -0.2]), np.array([1.9, 0.2]), 0.7, 0.08
        )
    assert found[4] is None
    s = found[2]
    assert s is not None and abs(s["z"] - 0.7) < 0.02 and s["area"] > 0.05


def test_grid_grows_past_its_first_allocation():
    g = grid()
    put(g, rect(0, 60, 0, 50), 0.701)  # 3000 cells > the 1024 rows allocated at first
    assert g.n == 3000 and len(g.V) >= 3000
    s = query(g)
    assert s is not None and len(s["cells"]) == 3000
    assert np.isclose(g.cell(59, 49)[int((0.701 - 0.2) / 0.02)], 10.0)


def test_a_single_cell_is_a_surface_not_a_crash():
    # one seed and no neighbours: no edges at all (the caller drops it as smaller than table_min_area_m2)
    g = grid()
    put(g, [(0, 0)], 0.701)
    s = query(g)
    assert s is not None and len(s["cells"]) == 1
