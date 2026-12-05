"""The scene camera's stereo depth as the fisheyes' metric reference.

The scene camera (OAK, depth registered to its colour image, 16-bit millimetres) is metric on its own. Its
depth becomes 3D points in base_link through its mount, and the points give:

  - the floor's height in base_link (floor_height), which every view scaled by its own floor rests on: a
    few centimetres wrong there is several percent of scale on every such view;
  - each fisheye view's affine map (1 / z = a p + b, as align.py's views are fitted to each other), fitted
    to the points that fall in it. By default only the points on the floor: the scene camera looks down on
    the chair's surroundings from 0.9 m, the fisheyes from 0.4-0.5 m, so much of what it sees (a table
    top, a counter) the fisheyes see from below or not at all. On snorlax at a table (2026-12-05), fitting
    the front fisheye to all the points left 36% median error on the floor; to the floor points, 3.4%.

The views fitted this way are the alignment's references; the others are linked to them, or scaled by
their own floor, as before.
"""

import numpy as np

from .align import bilinear, depth_of, fit_affine


class SceneDepth:
    """One depth camera: pixel rays cached for a `stride` grid; points() turns a depth image into base_link."""

    def __init__(
        self, K, width, height, base_from_optical, stride=4, z_range=(0.3, 4.0)
    ):
        K = np.asarray(K, float).reshape(3, 3)
        self.width, self.height, self.stride, self.z_range = (
            int(width),
            int(height),
            int(stride),
            z_range,
        )
        self.T = np.asarray(base_from_optical, float)
        uu, vv = np.meshgrid(
            np.arange(stride // 2, width, stride),
            np.arange(stride // 2, height, stride),
        )
        self._u, self._v = uu.ravel(), vv.ravel()
        self._rays = np.stack(
            [
                (self._u - K[0, 2]) / K[0, 0],
                (self._v - K[1, 2]) / K[1, 1],
                np.ones(len(self._u)),
            ],
            1,
        )

    def points(self, depth, scale=1e-3):
        """Depth image (H, W; uint16 mm, or metres with scale=1) -> (N, 3) points in base_link."""
        d = np.asarray(depth)
        if d.shape != (self.height, self.width):
            raise ValueError(
                f"depth image is {d.shape[1]}x{d.shape[0]}, camera_info says {self.width}x{self.height}"
            )
        z = d[self._v, self._u].astype(float) * scale
        ok = (z > self.z_range[0]) & (z < self.z_range[1])
        p = self._rays[ok] * z[ok, None]
        return p @ self.T[:3, :3].T + self.T[:3, 3]


def floor_height(points, guess=0.0, window=0.3, bin=0.01, min_points=300):
    """The floor's height in base_link from metric points: the densest 1 cm layer within `window` of `guess`,
    refined by the median of the points within 2 cm of it. None when too few points lie near the guess
    (the camera sees no floor). Objects on the floor are above it and spread over many layers; the floor is
    one dense layer."""
    z = points[:, 2]
    z = z[np.abs(z - guess) < window]
    if len(z) < min_points:
        return None
    hist, edges = np.histogram(
        z, bins=np.arange(guess - window, guess + window + bin, bin)
    )
    k = int(np.argmax(hist))
    if hist[k] < min_points // 3:
        return None
    peak = (edges[k] + edges[k + 1]) / 2
    near = z[np.abs(z - peak) < 0.02]
    return float(np.median(near))


def fit_to_points(
    view,
    rel,
    keep,
    points,
    cell=4,
    min_points=150,
    tol=0.1,
    min_inliers=0.4,
    iters=200,
    seed=0,
    floor_z=None,
    floor_tol=0.03,
):
    """A view's affine map (1 / z = a p + b) from metric points in base_link that fall inside it.

    Points seen by another camera can be hidden from this view behind something nearer (the two are tens of
    centimetres apart); only the nearest point per `cell`-pixel square is kept, and the robust fit treats
    the rest of the disagreement as outliers. Returns (metric depth map, (a, b), points used, inlier
    fraction), or None when too few points land in the view or too few agree with one map. With floor_z,
    only the points within floor_tol of the floor are used."""
    if floor_z is not None:
        points = points[np.abs(points[:, 2] - floor_z) < floor_tol]
    q = (points - view.base_from_view[:3, 3]) @ view.base_from_view[:3, :3]
    uv, ok = view.project(q)
    uv, z = uv[ok], q[ok, 2]
    if len(z):
        k = keep[uv[:, 1].astype(int), uv[:, 0].astype(int)]
        uv, z = uv[k], z[k]
    if len(z) < min_points:
        return None
    cells = (uv[:, 1] // cell).astype(np.int64) * (view.width // cell + 1) + (
        uv[:, 0] // cell
    ).astype(np.int64)
    order = np.lexsort((z, cells))  # by cell, nearest first
    first = np.r_[True, cells[order][1:] != cells[order][:-1]]
    pick = order[first]
    uv, z = uv[pick], z[pick]
    if len(z) < min_points:
        return None
    p, inv = bilinear(rel, uv), 1.0 / z
    # RANSAC over point pairs first: a hidden surface's points can sit where p is small and 1/z large, and
    # pull a least-squares start (even a Huber one) to the wrong map; then a robust refit on the inliers
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(p), iters), rng.integers(0, len(p), iters)
    dp = p[i] - p[j]
    good = np.abs(dp) > 1e-6
    a = np.where(good, (inv[i] - inv[j]) / np.where(good, dp, 1.0), -1.0)
    b = inv[i] - a * p[i]
    good &= a > 0
    if not good.any():
        return None
    a, b = a[good], b[good]
    n_in = (
        np.abs(a[:, None] * p[None] + b[:, None] - inv[None]) < tol * inv[None]
    ).sum(1)
    k = int(np.argmax(n_in))
    inl = np.abs(a[k] * p + b[k] - inv) < tol * inv
    ab = fit_affine(p[inl], inv[inl], huber=tol / 2) or (float(a[k]), float(b[k]))
    frac = float((np.abs(ab[0] * p + ab[1] - inv) < tol * inv).mean())
    if frac < min_inliers:
        return None
    d = depth_of(ab, rel)
    d[~keep] = np.nan
    return d, ab, len(z), frac


def references(views, rel, keep, points, **kw):
    """{view name: metric depth map} for every view the points scale, and {view name: (n, inlier fraction)}."""
    out, info = {}, {}
    for v in views:
        if v.name not in rel:
            continue
        got = fit_to_points(v, rel[v.name], keep[v.name], points, **kw)
        if got is not None:
            out[v.name] = got[0]
            info[v.name] = (got[2], got[3], got[1])
    return out, info
