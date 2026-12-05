"""Horizontal support surfaces (counters, tables) from depth + the camera pose in odom; numpy and scipy.

Every depth frame's upward-facing points (surface normal within ~25 deg of odom +z) vote into a sparse top-down grid
in odom: one height histogram per cell. A surface near height h is then the connected set of cells with enough votes
there, grown from cell to cell while the height changes by at most step_bins (odom is gravity-aligned with z up, so a
counter top is one height, give or take the depth's bias). Old votes fade, and cells whose votes have faded are dropped,
so the grid stays bounded however far the robot drives.

odom3d uses it for the table: the surface a confirmed microwave stands on (see Odom3DTracker), so a counter is found
from its geometry even where the detector misses it, and nothing else is ever called a table.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_OFF = (
    1 << 20
)  # cell indices are packed into one int64 key: |i|, |j| < 2^20 cells (31 km at 3 cm)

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
    prune_votes=0.5,  # cells whose votes have faded below this are dropped (when the fade is applied: every ~690 updates, ~2 min at 5 Hz)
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
        # the cells: row r of V is the height histogram of cell IJ[r]
        self.V = np.zeros((1024, self.nz), np.float32)
        self.IJ = np.zeros((1024, 2), np.int64)
        self.n = 0
        # packed (i, j) keys, sorted, and their rows: a vectorized lookup for a whole frame's cells at once
        self.skeys = np.zeros(0, np.int64)
        self.srows = np.zeros(0, np.int64)
        self._ray_key = None
        # votes are stored divided by g, the fade so far, so fading costs nothing per update; the fade is applied to
        # the stored votes (and faded-out cells dropped) once g falls below 0.25
        self.g = 1.0

    # ------------------------------------------------------------ input
    def add(self, depth_mm, T_odom_cam):
        """Vote one depth frame (HxW uint16 mm, 0 = invalid) seen from T_odom_cam (optical -> odom)."""
        p, s = self.p, int(self.p["step"])
        d = depth_mm[::s, ::s].astype(np.float32) / 1000.0
        h, w = d.shape
        if h < 3 or w < 3:
            return
        rx, ry = self._rays(h, w, s)
        X, Y = rx * d, ry * d
        T = np.asarray(T_odom_cam, dtype=np.float64)
        R = T[:3, :3].astype(np.float32)
        # the normal from the horizontal and vertical neighbours, in the camera frame (float32; only its odom z is
        # needed, so the cloud is not rotated); upward: n_z^2 > min_up^2 |n|^2, no square root
        ax, ay, az = (A[1:-1, 2:] - A[1:-1, :-2] for A in (X, Y, d))
        bx, by, bz = (A[2:, 1:-1] - A[:-2, 1:-1] for A in (X, Y, d))
        nx, ny, nc = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        nzo = R[2, 0] * nx + R[2, 1] * ny + R[2, 2] * nc
        up = nzo * nzo > np.float32(p["min_up"] ** 2) * (nx * nx + ny * ny + nc * nc)
        Xc, Yc, dc = X[1:-1, 1:-1], Y[1:-1, 1:-1], d[1:-1, 1:-1]
        zo = R[2, 0] * Xc + R[2, 1] * Yc + R[2, 2] * dc + np.float32(T[2, 3])
        # all four neighbours valid and on the same surface: at holes and depth edges the normal is meaningless
        # on a plane, inverse depth is affine in the pixel coordinates (also at grazing angles, where depth itself
        # jumps between rows), so its second difference ~0; at a depth edge it is not
        nb = np.stack([d[1:-1, 2:], d[1:-1, :-2], d[2:, 1:-1], d[:-2, 1:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            inv, ic = 1.0 / nb, 1.0 / dc
            bend = np.maximum(
                np.abs(inv[0] + inv[1] - 2 * ic), np.abs(inv[2] + inv[3] - 2 * ic)
            )
        z0, z1 = p["z_range"]
        ok = (
            (nb > 0).all(0)
            & (dc > 0.2)
            & (dc < p["max_depth"])
            & (bend < p["max_jump"] * ic)
            & up
            & (zo > z0)
            & (zo < z1)
        )
        self.g *= p["forget"]
        if self.g < 0.25:
            self._apply_fade()
        if not ok.any():
            return
        Pc = np.stack([Xc[ok], Yc[ok], dc[ok]], 1).astype(np.float64)
        xy = Pc @ T[:2, :3].T + T[:2, 3]
        ij = np.floor(xy / p["res"]).astype(np.int64)
        kz = np.clip(((zo[ok] - z0) / p["z_bin"]).astype(np.int64), 0, self.nz - 1)
        ukey, inv = np.unique(
            ((ij[:, 0] + _OFF) << 21) | (ij[:, 1] + _OFF), return_inverse=True
        )
        rows = self._rows(ukey)
        flat, cnt = np.unique(rows[inv.ravel()] * self.nz + kz, return_counts=True)
        self.V.reshape(-1)[flat] += cnt.astype(np.float32) / self.g

    def _rays(self, h, w, s):
        if self._ray_key != (h, w, s):
            v, u = np.mgrid[0:h, 0:w].astype(np.float32)
            K = self.K
            self._ray = ((u * s - K[0, 2]) / K[0, 0], (v * s - K[1, 2]) / K[1, 1])
            self._ray = tuple(r.astype(np.float32) for r in self._ray)
            self._ray_key = (h, w, s)
        return self._ray

    def _rows(self, ukey):
        """Rows of the cells with these sorted, unique packed keys; cells not seen before get new rows."""
        pos = np.searchsorted(self.skeys, ukey)
        found = pos < len(self.skeys)
        found[found] = self.skeys[pos[found]] == ukey[found]
        rows = np.empty(len(ukey), np.int64)
        rows[found] = self.srows[pos[found]]
        new = ukey[~found]
        m = len(new)
        if m:
            while self.n + m > len(self.V):
                self.V = np.concatenate([self.V, np.zeros_like(self.V)])
                self.IJ = np.concatenate([self.IJ, np.zeros_like(self.IJ)])
            r = np.arange(self.n, self.n + m)
            self.IJ[r, 0] = (new >> 21) - _OFF
            self.IJ[r, 1] = (new & ((1 << 21) - 1)) - _OFF
            self.n += m
            rows[~found] = r
            # new keys are sorted, and pos says where each goes in the old array
            self.skeys = np.insert(self.skeys, pos[~found], new)
            self.srows = np.insert(self.srows, pos[~found], r)
        return rows

    def _row(self, key):
        return int(self._rows(np.array([key], np.int64))[0])

    def cell(self, i, j):
        """Cell (i, j)'s height histogram in votes, or None (a copy)."""
        key = ((i + _OFF) << 21) | (j + _OFF)
        k = int(np.searchsorted(self.skeys, key))
        if k == len(self.skeys) or self.skeys[k] != key:
            return None
        return self.V[self.srows[k]] * self.g

    def _apply_fade(self):
        V = self.V[: self.n]
        V *= self.g
        keep = np.nonzero(V.sum(1) >= self.p["prune_votes"])[0]
        m = len(keep)
        self.V[:m], self.IJ[:m] = V[keep], self.IJ[keep]
        self.V[m : self.n] = 0
        self.n = m
        keys = ((self.IJ[:m, 0] + _OFF) << 21) | (self.IJ[:m, 1] + _OFF)
        order = np.argsort(keys)
        self.skeys, self.srows = keys[order], order.astype(np.int64)
        self.g = 1.0

    # ------------------------------------------------------------ queries
    def surface_at(self, lo_xy, hi_xy, z, tol=0.06):
        """The surface at height ~z touching the footprint [lo_xy, hi_xy] (odom): dict(z, lo, hi, area, cells) or None.
        z is refined to the votes' mean near it; cells is an (N, 2) array of cell centres in odom."""
        p = self.p
        votes = p["min_votes"] / self.g  # thresholds in stored units (see __init__)
        grow = p["grow_votes"] / self.g
        z0 = p["z_range"][0]
        k0 = int((z - tol - z0) / p["z_bin"])
        k1 = int((z + tol - z0) / p["z_bin"]) + 1
        k0, k1 = max(k0, 0), min(k1, self.nz)
        if k1 - k0 < 3 or self.n == 0:
            return None
        i0, j0 = np.floor(np.asarray(lo_xy) / p["res"]).astype(int)
        i1, j1 = np.floor(np.asarray(hi_xy) / p["res"]).astype(int)
        # the cells in reach: a surface grows at most max_extent from the footprint's centre
        lim = int(p["max_extent"] / p["res"])
        ci, cj = (i0 + i1) // 2, (j0 + j1) // 2
        IJ = self.IJ[: self.n]
        rows = np.nonzero(
            (np.abs(IJ[:, 0] - ci) <= lim) & (np.abs(IJ[:, 1] - cj) <= lim)
        )[0]
        ci_, cj_ = IJ[rows, 0], IJ[rows, 1]  # the cells' indices
        A = self.V[rows, k0:k1]
        foot = (ci_ >= i0) & (ci_ <= i1) & (cj_ >= j0) & (cj_ <= j1)
        # the height first: the strongest layer near z under the footprint
        hist = A[foot].sum(0)
        if hist.sum() < votes:
            return None
        kb = int(np.argmax(hist))
        lo_k, hi_k = max(kb - 2, 0), min(kb + 3, k1 - k0)  # +-2 bins (4 cm) around it
        zc = z0 + (np.arange(k0, k1) + 0.5) * p["z_bin"]
        zh = float((hist[lo_k:hi_k] * zc[lo_k:hi_k]).sum() / hist[lo_k:hi_k].sum())

        # each cell's own height (its strongest 3-bin layer within z +- tol) and the votes there: a counter's measured
        # height drifts a few cm across it (depth bias at grazing angles, a slightly tilted camera), so the fill below
        # follows that slope from cell to cell instead of cutting at one height band (2026-12-05_111343: 0.67 m near
        # the microwave, 0.70-0.72 m at the back, and the table jumped from 0.09 to 0.32 m2 when the band moved 1 cm)
        w = A.copy()
        w[:, 1:] += A[:, :-1]
        w[:, :-1] += A[:, 1:]
        k = np.argmax(w, 1)
        v = w[np.arange(len(k)), k]
        if p["min_frac"] > 0:
            v = np.where(v >= p["min_frac"] * self.V[rows].sum(1), v, 0)
        seed = foot & (v >= votes) & (np.abs(k - kb) <= 2)
        if not seed.any():
            return None
        node = np.nonzero((v >= grow) | seed)[0]
        # the fill: neighbours within bridge cells whose heights differ by at most step_bins are joined; the surface is
        # every cell joined to a seed
        gi, gj, k = ci_[node] - ci_[node].min(), cj_[node] - cj_[node].min(), k[node]
        grid = np.full((gi.max() + 1, gj.max() + 1), -1, np.int64)
        grid[gi, gj] = np.arange(len(node))
        e = np.zeros(
            0, np.int64
        )  # a lone cell has no neighbours, so start with no edges rather than none at all
        b, src, dst = int(p["bridge"]), [e], [e]
        for di in range(0, b + 1):
            for dj in range(-b, b + 1):
                if di == 0 and dj <= 0:
                    continue
                R, C = grid.shape[0] - di, grid.shape[1] - abs(dj)
                if R <= 0 or C <= 0:
                    continue
                a = grid[:R, max(0, -dj) : max(0, -dj) + C]  # cell (r, c) ...
                c = grid[
                    di:, max(0, dj) : max(0, dj) + C
                ]  # ... and its neighbour (r + di, c + dj)
                m = (a >= 0) & (c >= 0)
                a, c = a[m], c[m]
                m = np.abs(k[a] - k[c]) <= p["step_bins"]
                src.append(a[m])
                dst.append(c[m])
        src, dst = np.concatenate(src), np.concatenate(dst)
        n = len(node)
        _, lab = connected_components(
            coo_matrix((np.ones(len(src), np.int8), (src, dst)), shape=(n, n)),
            directed=False,
        )
        on = np.isin(lab, lab[seed[node]])
        sel = rows[node[on]]
        cells = (self.IJ[sel].astype(float) + 0.5) * p["res"]
        r2 = p["res"] / 2
        lo = np.array([cells[:, 0].min() - r2, cells[:, 1].min() - r2, zh])
        hi = np.array([cells[:, 0].max() + r2, cells[:, 1].max() + r2, zh])
        return dict(z=zh, lo=lo, hi=hi, area=len(sel) * p["res"] ** 2, cells=cells)
