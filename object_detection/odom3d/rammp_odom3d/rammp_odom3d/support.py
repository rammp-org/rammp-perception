"""Horizontal support surfaces (counters, tables) from depth + the camera pose in odom; numpy only.

Every depth frame's upward-facing points (surface normal within ~14 deg of odom +z) vote into a sparse top-down grid
in odom: one height histogram per cell. A surface at height h is then the 8-connected set of cells with enough
votes near h. Odom is gravity-aligned with z up, so a counter top is one height everywhere on it.

odom3d uses it for the table: the surface a confirmed microwave stands on (see Odom3DTracker), so a counter is found
from its geometry even where the detector misses it, and nothing else is ever called a table.
"""

from __future__ import annotations

import numpy as np

SUPPORT_DEFAULTS = dict(
    res=0.03,  # m, grid cell
    z_range=(0.2, 1.6),  # odom z of the surfaces kept
    z_bin=0.02,  # m, height histogram bin
    step=2,  # depth pixels sampled every step x step (4 misses a counter top seen almost edge-on: a strip ~8 px tall)
    max_depth=4.0,  # m
    min_up=0.9,  # |normal z| of an upward point (~25 deg: depth noise tilts the normals of a surface seen at a grazing angle)
    max_jump=0.05,  # second difference of inverse depth beyond this fraction of it: a depth edge, not a surface
    min_votes=4.0,  # votes near a height for a cell to be on a surface
    min_frac=0.0,  # and at least this share of the cell's votes: a horizontal surface's points sit at one height
    forget=0.998,  # per update: old votes fade, so moved things drop out
    max_extent=4.0,  # m, a surface grows at most this far from its seed
    grow_votes=4.0,  # votes near the height for a cell the surface grows into (seeds need min_votes)
    step_bins=1,  # height bins a surface may rise or fall from one cell to the next as it grows
    bridge=2,  # cells: the surface grows across gaps up to bridge - 1 cells wide (1 = 8-connected)
)


class SupportGrid:
    def __init__(self, K, params: dict | None = None):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.p = dict(SUPPORT_DEFAULTS, **(params or {}))
        z0, z1 = self.p["z_range"]
        self.nz = int(round((z1 - z0) / self.p["z_bin"]))
        self.cells: dict[tuple[int, int], np.ndarray] = {}

    # ------------------------------------------------------------ input
    def add(self, depth_mm, T_odom_cam):
        """Vote one depth frame (HxW uint16 mm, 0 = invalid) seen from T_odom_cam (optical -> odom)."""
        p, K, s = self.p, self.K, int(self.p["step"])
        d = depth_mm[::s, ::s].astype(np.float32) / 1000.0
        h, w = d.shape
        if h < 3 or w < 3:
            return
        v, u = np.mgrid[0:h, 0:w]
        P = np.stack(
            [(u * s - K[0, 2]) / K[0, 0] * d, (v * s - K[1, 2]) / K[1, 1] * d, d], -1
        )
        T = np.asarray(T_odom_cam, dtype=np.float64)
        Po = P @ T[:3, :3].T + T[:3, 3]
        a = Po[1:-1, 2:] - Po[1:-1, :-2]
        b = Po[2:, 1:-1] - Po[:-2, 1:-1]
        n = np.cross(a, b)
        nz = np.abs(n[..., 2]) / (np.linalg.norm(n, axis=-1) + 1e-9)
        dc = d[1:-1, 1:-1]
        # all four neighbours valid and on the same surface: at holes and depth edges the normal is meaningless
        # on a plane, inverse depth is affine in the pixel coordinates (also at grazing angles, where depth itself
        # jumps between rows), so its second difference ~0; at a depth edge it is not
        nb = np.stack([d[1:-1, 2:], d[1:-1, :-2], d[2:, 1:-1], d[:-2, 1:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            inv, ic = 1.0 / nb, 1.0 / dc
            bend = np.maximum(
                np.abs(inv[0] + inv[1] - 2 * ic), np.abs(inv[2] + inv[3] - 2 * ic)
            )
        valid = (nb > 0).all(0) & (dc > 0) & (bend < p["max_jump"] * ic)
        Q = Po[1:-1, 1:-1]
        z0, z1 = p["z_range"]
        ok = (
            valid
            & (dc > 0.2)
            & (dc < p["max_depth"])
            & (nz > p["min_up"])
            & (Q[..., 2] > z0)
            & (Q[..., 2] < z1)
        )
        for arr in self.cells.values():
            arr *= p["forget"]
        if not ok.any():
            return
        Q = Q[ok]
        ij = np.floor(Q[:, :2] / p["res"]).astype(np.int64)
        kz = np.clip(((Q[:, 2] - z0) / p["z_bin"]).astype(np.int64), 0, self.nz - 1)
        key, cnt = np.unique(
            np.stack([ij[:, 0], ij[:, 1], kz], 1), axis=0, return_counts=True
        )
        for (i, j, k), c in zip(key.tolist(), cnt.tolist(), strict=True):
            arr = self.cells.get((i, j))
            if arr is None:
                arr = self.cells[(i, j)] = np.zeros(self.nz, np.float32)
            arr[k] += c

    # ------------------------------------------------------------ queries
    def surface_at(self, lo_xy, hi_xy, z, tol=0.06):
        """The surface at height ~z touching the footprint [lo_xy, hi_xy] (odom): dict(z, lo, hi, area, cells) or None.
        z is refined to the votes' mean near it; cells is an (N, 2) array of cell centres in odom."""
        p = self.p
        z0 = p["z_range"][0]
        k0 = int((z - tol - z0) / p["z_bin"])
        k1 = int((z + tol - z0) / p["z_bin"]) + 1
        k0, k1 = max(k0, 0), min(k1, self.nz)
        if k1 <= k0:
            return None
        zc = z0 + (np.arange(k0, k1) + 0.5) * p["z_bin"]
        # the height first: the strongest layer near z under the footprint
        i0, j0 = np.floor(np.asarray(lo_xy) / p["res"]).astype(int)
        i1, j1 = np.floor(np.asarray(hi_xy) / p["res"]).astype(int)
        hist = np.zeros(k1 - k0)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                a = self.cells.get((i, j))
                if a is not None:
                    hist += a[k0:k1]
        if hist.sum() < p["min_votes"]:
            return None
        kb = int(np.argmax(hist))
        lo_k, hi_k = (
            max(kb - 2, 0),
            min(kb + 3, k1 - k0),
        )  # +-2 bins (4 cm) around the peak
        zh = float((hist[lo_k:hi_k] * zc[lo_k:hi_k]).sum() / hist[lo_k:hi_k].sum())
        kb += k0

        # each cell's own height (its strongest 3-bin layer within z +- tol) and the votes there: a counter's measured
        # height drifts a few cm across it (depth bias at grazing angles, a slightly tilted camera), so the fill below
        # follows that slope from cell to cell instead of cutting at one height band (2026-12-05_111343: 0.67 m near
        # the microwave, 0.70-0.72 m at the back, and the table jumped from 0.09 to 0.32 m2 when the band moved 1 cm)
        memo = {}

        def layer(c):
            if c not in memo:
                a = self.cells.get(c)
                if a is None:
                    memo[c] = None
                else:
                    w = np.convolve(a[k0:k1], np.ones(3), "same")
                    k = int(np.argmax(w))
                    v = float(w[k])
                    memo[c] = (k0 + k, v) if v >= p["min_frac"] * a.sum() else None
            return memo[c]

        def on(c, need, near_k, dk):
            h = layer(c)
            return h is not None and h[1] >= need and abs(h[0] - near_k) <= dk

        seeds = [
            (i, j)
            for i in range(i0, i1 + 1)
            for j in range(j0, j1 + 1)
            if on((i, j), p["min_votes"], kb, 2)
        ]
        if not seeds:
            return None
        # flood fill, each step to a neighbour at most step_bins higher or lower, all within z +- tol, and bounded
        # so one surface cannot run along a whole room
        lim = int(p["max_extent"] / p["res"])
        ci, cj = (i0 + i1) // 2, (j0 + j1) // 2
        seen, stack = set(seeds), list(seeds)
        nb = range(-int(p["bridge"]), int(p["bridge"]) + 1)
        while stack:
            c0 = stack.pop()
            k_here = layer(c0)[0]
            for di in nb:
                for dj in nb:
                    c = (c0[0] + di, c0[1] + dj)
                    if c in seen or abs(c[0] - ci) > lim or abs(c[1] - cj) > lim:
                        continue
                    if on(c, p["grow_votes"], k_here, p["step_bins"]):
                        seen.add(c)
                        stack.append(c)
        cells = (np.array(sorted(seen), float) + 0.5) * p["res"]
        lo = np.array(
            [cells[:, 0].min() - p["res"] / 2, cells[:, 1].min() - p["res"] / 2, zh]
        )
        hi = np.array(
            [cells[:, 0].max() + p["res"] / 2, cells[:, 1].max() + p["res"] / 2, zh]
        )
        return dict(z=zh, lo=lo, hi=hi, area=len(seen) * p["res"] ** 2, cells=cells)
