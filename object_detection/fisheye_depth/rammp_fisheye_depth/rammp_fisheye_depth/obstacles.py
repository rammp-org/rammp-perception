"""Obstacles around the robot from metric depth: points in base_link, then the clearance between the robot's
outline and the nearest obstacle in each direction (the parking-sensor zones)."""

import numpy as np


def points_base(view, depth, keep, step=4, floor_z=None, short_of_floor=0.3):
    """Metric depth map of a view -> (N, 3) points in base_link (every `step` px, finite and kept).

    With floor_z, only pixels whose ray stops well short of where it would hit the floor: depth below
    (1 - short_of_floor) of the floor's along that ray, or rays that never reach the floor. The test scales
    with the depth error, which a fixed height threshold does not: floor seen 20% too near lands 20% of the
    lens height up (9 cm for a 0.47 m lens), which a height test alone takes for an obstacle."""
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    z = depth[vv, uu]
    ok = np.isfinite(z) & keep[vv, uu] & (z > 0.05)
    uv = np.stack([uu[ok], vv[ok]], 1).astype(float)
    rays = view.rays(uv)
    p = (rays * z[ok][:, None]) @ view.base_from_view[:3, :3].T + view.base_from_view[
        :3, 3
    ]
    if floor_z is not None:
        rz = (rays @ view.base_from_view[:3, :3].T)[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (
                floor_z - view.base_from_view[2, 3]
            ) / rz  # depth (z) at which the ray meets the floor
        p = p[~(s > 0) | (z[ok] < (1 - short_of_floor) * np.where(s > 0, s, np.inf))]
    return p


def inside(poly, xy):
    """Points (N, 2) inside a convex counter-clockwise polygon (K, 2)."""
    d = np.ones(len(xy), bool)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        d &= (b[0] - a[0]) * (xy[:, 1] - a[1]) - (b[1] - a[1]) * (xy[:, 0] - a[0]) >= 0
    return d


def distance_to(poly, xy):
    """Distance (N,) from points to a polygon's boundary (0 inside)."""
    best = np.full(len(xy), np.inf)
    for a, b in zip(poly, np.roll(poly, -1, 0)):
        ab = b - a
        t = np.clip(((xy - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        best = np.minimum(best, np.linalg.norm(xy - (a + t[:, None] * ab), axis=1))
    best[inside(poly, xy)] = 0.0
    return best


class OutlineDistance:
    """distance_to(outline, xy) by table lookup: the distance outside the outline, rasterised once at `res`
    out to `reach` (cv2.distanceTransform). Points past the reach get inf."""

    def __init__(self, outline, reach, res=0.01):
        import cv2

        self.res = res
        self.lo = np.asarray(outline, float).min(0) - reach
        hi = np.asarray(outline, float).max(0) + reach
        w, h = (np.ceil((hi - self.lo) / res).astype(int) + 1).tolist()
        px = np.round((np.asarray(outline, float) - self.lo) / res).astype(np.int32)
        free = cv2.fillPoly(
            np.full((h, w), 255, np.uint8), [px], 0
        )  # 0 inside the outline
        self.table = (
            cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
        )

    def __call__(self, xy):
        ij = np.round((np.asarray(xy, float) - self.lo) / self.res).astype(np.int64)
        h, w = self.table.shape
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
        d = np.full(len(ij), np.inf, np.float32)
        d[ok] = self.table[ij[ok, 1], ij[ok, 0]]
        return d


class Zones:
    """Clearance per direction around the outline (sectors about its centre), smoothed over time.

    obstacle points: floor_z + min_height < z < max_height, outside the outline (+ ignore margin). A sector's
    clearance is a low percentile of its points' distances (robust to stray depth), capped at max_range.
    A sector is seen when depth of any height (the floor included) reaches it: `seen`. No obstacle in a seen
    sector is clear (max_range); a sector nothing sees is unknown, NaN in published(), never clear."""

    def __init__(
        self,
        outline,
        sectors=72,
        floor_z=-0.055,
        min_height=0.08,
        max_height=1.8,
        max_range=2.0,
        ignore=0.05,
        percentile=20.0,
        min_points=20,
        smooth=0.5,
    ):
        self.outline = np.asarray(outline, float)
        self.centre = self.outline.mean(0)
        self.n, self.floor_z, self.zmin, self.zmax = (
            sectors,
            floor_z,
            floor_z + min_height,
            max_height,
        )
        self.max_range, self.ignore, self.pct, self.min_points, self.smooth = (
            max_range,
            ignore,
            percentile,
            min_points,
            smooth,
        )
        self.clearance = np.full(sectors, max_range)
        self.seen = np.zeros(sectors, bool)
        self.max_points = 20000
        self.distance = OutlineDistance(self.outline, max_range + 0.1)
        self.points = np.zeros((0, 3))

    def sector_of(self, xy):
        a = np.arctan2(xy[:, 1] - self.centre[1], xy[:, 0] - self.centre[0])
        return ((a + np.pi) / (2 * np.pi) * self.n).astype(int) % self.n

    def obstacle_points(self, points):
        """The points that can be obstacles: within the height band (the floor and ceiling are not)."""
        p = np.asarray(points, float)
        return p[(p[:, 2] > self.zmin) & (p[:, 2] < self.zmax)]

    def update(self, points, self_map=None, seen_points=None):
        """points (N, 3) in base_link -> clearance (sectors,), m; also kept as self.clearance. Points on
        self_map's robot cells are left out. seen_points: depth of any height (the floor included); the
        sectors it reaches are `seen` (None: every sector with obstacle points)."""
        p = self.obstacle_points(points)
        if (
            len(p) > self.max_points
        ):  # evenly thinned: the percentile per sector barely moves
            p = p[:: int(np.ceil(len(p) / self.max_points))]
        if self_map is not None and len(p):
            p = p[~self_map.is_self(p)]
        xy = p[:, :2]
        d = self.distance(xy)
        keep = (d > self.ignore) & (d < self.max_range)
        self.points = p[
            keep
        ]  # the obstacle points this update used (thinned, robot removed)
        xy, d = xy[keep], d[keep]
        s = self.sector_of(xy)
        # every sector's percentile at once: sort by (sector, distance), pick each sector's rank by index
        cnt = np.bincount(s, minlength=self.n)
        ds = d[np.lexsort((d, s))]
        start = np.r_[0, np.cumsum(cnt)[:-1]]
        ok = cnt >= self.min_points
        now = np.full(self.n, self.max_range)
        if ok.any():
            rank = start + np.floor(self.pct / 100.0 * (cnt - 1)).astype(int)
            now[ok] = ds[rank[ok]]
        if seen_points is not None:
            sp = np.asarray(seen_points, float).reshape(-1, 3)
            ds = self.distance(sp[:, :2]) if len(sp) else np.zeros(0)
            m = (ds > self.ignore) & (ds < self.max_range)
            self.seen = (
                np.bincount(self.sector_of(sp[m, :2]), minlength=self.n)
                >= self.min_points
            )
        else:
            self.seen = ok
        # approach immediately, recede smoothly: a new obstacle must show at once
        self.clearance = np.where(
            now < self.clearance,
            now,
            self.smooth * self.clearance + (1 - self.smooth) * now,
        )
        return self.clearance

    def published(self):
        """The clearance per sector as published: NaN where nothing is seen (unknown is not clear)."""
        return np.where(self.seen, self.clearance, np.nan)

    def nearest(self):
        """The nearest clearance over the seen sectors; NaN when none is seen."""
        c = self.clearance[self.seen]
        return float(c.min()) if len(c) else float("nan")

    def angles(self):
        """Sector centre angles (rad) about the outline centre."""
        return -np.pi + (np.arange(self.n) + 0.5) * 2 * np.pi / self.n


class SelfMap:
    """Where the robot itself shows up in its own depth, in base_link: a top-down grid of how often each cell
    holds obstacle points, counted only while the robot moves. Obstacles move through base_link as the robot
    drives; its own parts (feet, footrest, arm, frame the outline misses) stay put. Cells hit in more than
    `rate` of the moving frames and within `near` m of the outline are the robot: the robot has no parts
    farther out, so nothing beyond can be hidden, however often depth noise lands there. Learned once per
    robot (save / load), like its masks. On snorlax's drive the robot's cells were hit in >80% of frames;
    at 40% the map took in half the area around the chair."""

    def __init__(self, half=2.0, res=0.05, rate=0.8, grow=1, outline=None, near=0.6):
        self.half, self.res, self.rate, self.grow, self.near = (
            half,
            res,
            rate,
            grow,
            near,
        )
        self.outline = None if outline is None else np.asarray(outline, float)
        self.n = int(round(2 * half / res))
        self.hits = np.zeros((self.n, self.n))
        self.frames = 0

    def _cells(self, xy):
        i = np.floor((xy[:, 0] + self.half) / self.res).astype(int)
        j = np.floor((xy[:, 1] + self.half) / self.res).astype(int)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        return i[ok], j[ok], ok

    def update(self, points):
        """Count one moving frame's obstacle points (N, 3) in base_link."""
        i, j, _ = self._cells(np.asarray(points)[:, :2])
        hit = np.zeros((self.n, self.n), bool)
        hit[i, j] = True
        self.hits += hit
        self.frames += 1
        self._mask = None

    def mask(self):
        """(n, n) bool: robot cells (cached until the next update)."""
        if getattr(self, "_mask", None) is not None:
            return self._mask
        m = self.hits > self.rate * max(self.frames, 1)
        for _ in range(self.grow):
            m = (
                m
                | np.roll(m, 1, 0)
                | np.roll(m, -1, 0)
                | np.roll(m, 1, 1)
                | np.roll(m, -1, 1)
            )
        if self.outline is not None:
            i, j = np.mgrid[0 : self.n, 0 : self.n]
            xy = np.stack(
                [(i + 0.5) * self.res - self.half, (j + 0.5) * self.res - self.half], -1
            ).reshape(-1, 2)
            m &= (distance_to(self.outline, xy) < self.near).reshape(self.n, self.n)
        self._mask = m
        return m

    def is_self(self, xy):
        """(N,) bool: points on robot cells."""
        out = np.zeros(len(xy), bool)
        i, j, ok = self._cells(np.asarray(xy)[:, :2])
        out[np.nonzero(ok)[0]] = self.mask()[i, j]
        return out

    def save(self, path):
        np.savez(
            path,
            hits=self.hits,
            frames=self.frames,
            half=self.half,
            res=self.res,
            rate=self.rate,
            grow=self.grow,
            near=self.near,
            outline=self.outline if self.outline is not None else np.zeros((0, 2)),
        )

    @classmethod
    def load(cls, path):
        d = np.load(path)
        outline = d["outline"] if "outline" in d and len(d["outline"]) else None
        m = cls(
            float(d["half"]),
            float(d["res"]),
            float(d["rate"]),
            int(d["grow"]),
            outline,
            float(d["near"]) if "near" in d else 0.6,
        )
        m.hits, m.frames = d["hits"], int(d["frames"])
        return m
