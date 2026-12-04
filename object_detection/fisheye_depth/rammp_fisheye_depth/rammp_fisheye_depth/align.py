"""Metric, mutually consistent depth for every view from a relative depth network and one metric reference.

Each view's network output p (relative inverse depth) is mapped to metric inverse depth by its own affine
map, 1 / z = a p + b. A reference view comes with metric depth (on the robot, the scene camera's stereo
depth; offline, a stand-in). Every other view is fitted to 3D points that already-aligned views place:

  - views of the same fisheye share its centre, so a pixel's ray continues straight into the next view;
  - views of different fisheyes: an aligned view's metric depth is a 3D point per pixel; projected into the
    neighbour, the neighbour's network output where it lands must give that point's depth ("projection",
    the default: thousands of constraints, occlusions are outliers to the robust fit). Or feature matches
    kept by the calibrated epipolar geometry ("features": few between views 60+ degrees apart).

Aligned views become references for the rest (breadth first over the overlap graph), so depth spreads from
the reference around the rig. Refinement sweeps then refit every view against all its aligned neighbours at
once, so error spreads across the rig instead of piling up at the end of one chain. With floor_z given, a
view's pixels whose depth is within floor_tol of the floor plane's are added as floor constraints: a second
anchor that keeps cameras far from the reference from drifting (objects on the floor are nearer, so they
are left out). The fit is weighted least squares with Huber weights (IRLS), in inverse depth.
"""

import numpy as np


def bilinear(img, uv):
    """img (H, W) sampled at (N, 2) pixel coordinates (x, y)."""
    h, w = img.shape
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    return (
        img[y0, x0] * (1 - fx) * (1 - fy)
        + img[y0, x0 + 1] * fx * (1 - fy)
        + img[y0 + 1, x0] * (1 - fx) * fy
        + img[y0 + 1, x0 + 1] * fx * fy
    )


def _wls(p, y, w):
    """Weighted least squares for y ~ a p + b by the 2 x 2 normal equations (much cheaper than lstsq for
    the many small fits per frame, which on the Jetson's cores are mostly call overhead)."""
    sw, swp, swy = w.sum(), (w * p).sum(), (w * y).sum()
    swpp, swpy = (w * p * p).sum(), (w * p * y).sum()
    det = sw * swpp - swp * swp
    if abs(det) < 1e-12:
        return None
    a = (sw * swpy - swp * swy) / det
    return a, (swy - a * swp) / sw


def fit_affine(p, inv_z, w=None, iters=5, huber=0.15):
    """(a, b) with inv_z ~ a p + b; Huber on the relative inverse-depth residual. None if degenerate."""
    p, inv_z = np.asarray(p, float), np.asarray(inv_z, float)
    ok = np.isfinite(p) & np.isfinite(inv_z) & (inv_z > 0)
    p, inv_z = p[ok], inv_z[ok]
    w = np.ones_like(p) if w is None else np.asarray(w, float)[ok]
    if len(p) < 8 or np.ptp(p) < 1e-6:
        return None
    ab, r = None, None
    for _ in range(iters):
        ab = _wls(p, inv_z, w)
        if ab is None:
            return None
        r = (
            np.abs(ab[0] * p + ab[1] - inv_z) / inv_z
        )  # relative error in inverse depth = relative depth error
        w = np.where(r < huber, 1.0, huber / np.maximum(r, 1e-12))
    inl = (
        r < 2 * huber
    )  # Huber only down-weights: refit on the inliers so outliers no longer pull
    if inl.sum() >= 8:
        ab = _wls(p[inl], inv_z[inl], np.ones(int(inl.sum()))) or ab
    if ab[0] <= 0:
        return None
    return float(ab[0]), float(ab[1])


def depth_of(ab, p):
    """Metric depth (z) from relative inverse depth p and (a, b); inf where the map gives <= 0."""
    inv = ab[0] * p + ab[1]
    return np.where(inv > 1e-4, 1.0 / np.maximum(inv, 1e-4), np.inf)


class Aligner:
    """Align a frame's views to the reference views' metric depth. One instance per rig; call align()."""

    def __init__(
        self,
        views,
        link="projection",
        max_epipolar_px=10.0,
        min_constraints=30,
        ratio=0.75,
        grid=16,
        max_range=8.0,
        floor_z=None,
        floor_tol=0.15,
        floor_range=(0.4, 4.0),
        sweeps=3,
        floor_only_min=0.4,
    ):
        import cv2

        self.floor_only_min = (
            floor_only_min  # inlier share for a view scaled by its floor alone
        )
        self.link, self.floor_z, self.floor_tol, self.floor_range, self.sweeps = (
            link,
            floor_z,
            floor_tol,
            floor_range,
            sweeps,
        )
        self.views = {v.name: v for v in views}
        self.sift = cv2.SIFT_create(nfeatures=1500)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.max_epi, self.min_n, self.ratio, self.grid, self.max_range = (
            max_epipolar_px,
            min_constraints,
            ratio,
            grid,
            max_range,
        )
        self.pairs = self._overlapping_pairs()

    def _overlapping_pairs(self):
        """View pairs whose frusta overlap: (a, b, same_camera)."""
        names = list(self.views)
        out = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                va, vb = self.views[a], self.views[b]
                ang = np.degrees(
                    np.arccos(
                        np.clip(
                            va.base_from_view[:3, 2] @ vb.base_from_view[:3, 2], -1, 1
                        )
                    )
                )
                hf = np.degrees(2 * np.arctan(va.width / 2 / va.f))
                if ang < hf * 1.05:
                    out.append((a, b, va.camera == vb.camera))
        return out

    # ------------------------------------------------------------------ correspondences
    def _shared_ray(self, src, dst):
        """Same-centre views: a pixel grid of dst whose rays fall inside src -> (uv_src, uv_dst)."""
        vs, vd = self.views[src], self.views[dst]
        uu, vv = np.meshgrid(
            np.linspace(0, vd.width - 1, self.grid),
            np.linspace(0, vd.height - 1, self.grid),
        )
        uv_d = np.stack([uu.ravel(), vv.ravel()], 1)
        rays_base = vd.rays(uv_d) @ vd.base_from_view[:3, :3].T
        uv_s, ok = vs.project(rays_base @ vs.base_from_view[:3, :3])
        return uv_s[ok], uv_d[ok]

    def _projected(self, src, dst, depth_src):
        """Different-centre views: a pixel grid of src with metric depth, projected into dst -> (uv_src, uv_dst)."""
        vs, vd = self.views[src], self.views[dst]
        g = int(self.grid * 1.5)
        uu, vv = np.meshgrid(
            np.linspace(0, vs.width - 1, g), np.linspace(0, vs.height - 1, g)
        )
        uv_s = np.stack([uu.ravel(), vv.ravel()], 1)
        zs = bilinear(depth_src, uv_s)
        ok = (zs > 0.05) & (zs < self.max_range)
        p_base = (vs.rays(uv_s[ok]) * zs[ok, None]) @ vs.base_from_view[
            :3, :3
        ].T + vs.base_from_view[:3, 3]
        uv_d, inside = vd.project(
            (p_base - vd.base_from_view[:3, 3]) @ vd.base_from_view[:3, :3]
        )
        return uv_s[ok][inside], uv_d[inside]

    def _features(self, images, keeps):
        import cv2

        feats = {}
        for n, im in images.items():
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
            kp, des = self.sift.detectAndCompute(g, (keeps[n] * 255).astype(np.uint8))
            feats[n] = (np.array([k.pt for k in kp], float).reshape(-1, 2), des)
        return feats

    def _matches(self, a, b, feats):
        """Feature matches a <-> b that fit the calibrated relative pose (epipolar distance in b, px)."""
        (ka, da), (kb, db) = feats[a], feats[b]
        if da is None or db is None or len(ka) < 8 or len(kb) < 8:
            return np.zeros((0, 2)), np.zeros((0, 2))
        good = [
            m
            for m, n in (p for p in self.matcher.knnMatch(da, db, k=2) if len(p) == 2)
            if m.distance < self.ratio * n.distance
        ]
        if not good:
            return np.zeros((0, 2)), np.zeros((0, 2))
        ua = ka[[m.queryIdx for m in good]]
        ub = kb[[m.trainIdx for m in good]]
        va, vb = self.views[a], self.views[b]
        T = np.linalg.inv(vb.base_from_view) @ va.base_from_view  # b <- a
        R, t = T[:3, :3], T[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        F = np.linalg.inv(vb.K).T @ tx @ R @ np.linalg.inv(va.K)
        ha, hb = np.c_[ua, np.ones(len(ua))], np.c_[ub, np.ones(len(ub))]
        lb = ha @ F.T  # epipolar lines in b
        d = np.abs(np.sum(lb * hb, 1)) / np.maximum(np.hypot(lb[:, 0], lb[:, 1]), 1e-12)
        keep = d < self.max_epi
        return ua[keep], ub[keep]

    # ------------------------------------------------------------------ alignment
    def _constraints(self, n, rel, images, keeps, depth, feats):
        """(uv in n, metric z in n, sources) from every aligned view overlapping n."""
        uv_dst, z_dst, srcs = [], [], []
        for a, b, same in self.pairs:
            if n not in (a, b):
                continue
            src = b if a == n else a
            if src not in depth:
                continue
            if same:
                uv_s, uv_d = self._shared_ray(src, n)
            elif self.link == "projection":
                uv_s, uv_d = self._projected(src, n, depth[src])
            else:
                if feats[0] is None:
                    feats[0] = self._features(images, keeps)
                uv_s, uv_d = (
                    self._matches(src, n, feats[0])
                    if src == a
                    else self._matches(n, src, feats[0])[::-1]
                )
            if not len(uv_s):
                continue
            zs = bilinear(
                depth[src], uv_s
            )  # depth maps here are clean: 0 where unknown
            ok = (
                (zs > 0.05)
                & (zs < self.max_range)
                & bilinear(keeps[src].astype(float), uv_s).round().astype(bool)
                & bilinear(keeps[n].astype(float), uv_d).round().astype(bool)
            )
            if not ok.any():
                continue
            vs, vd = self.views[src], self.views[n]
            p_base = (vs.rays(uv_s[ok]) * zs[ok, None]) @ vs.base_from_view[
                :3, :3
            ].T + vs.base_from_view[:3, 3]
            p_dst = (p_base - vd.base_from_view[:3, 3]) @ vd.base_from_view[:3, :3]
            front = p_dst[:, 2] > 0.05
            uv_dst.append(uv_d[ok][front])
            z_dst.append(p_dst[front, 2])
            srcs.append(src)
        if not uv_dst:
            return np.zeros((0, 2)), np.zeros(0), []
        return np.concatenate(uv_dst), np.concatenate(z_dst), srcs

    def _floor(self, n, rel, keep):
        """Floor constraints for view n, found on their own (RANSAC on the floor plane, as for a reference)
        -> (uv, z_floor); none when the view sees too little floor."""
        got = floor_inliers(
            self.views[n],
            rel,
            keep,
            self.floor_z,
            *self.floor_range,
            tol=self.floor_tol / 2,
        )
        if got is None or got[2] < 0.3:
            return np.zeros((0, 2)), np.zeros(0)
        return got[0], got[1]

    def _fit(self, n, rel, images, keeps, depth, feats, floors):
        uv, z, srcs = self._constraints(n, rel, images, keeps, depth, feats)
        if len(z) < self.min_n:
            return None, len(z), srcs
        ab = fit_affine(bilinear(rel[n], uv), 1.0 / z)
        if ab is not None and self.floor_z is not None:
            if (
                n not in floors
            ):  # the floor pixels of a view do not change within a frame
                floors[n] = self._floor(n, rel[n], keeps[n])
            fu, fz = floors[n]
            if len(fz) >= self.min_n:
                ab = (
                    fit_affine(
                        np.r_[bilinear(rel[n], uv), bilinear(rel[n], fu)],
                        np.r_[1.0 / z, 1.0 / fz],
                    )
                    or ab
                )
                srcs = srcs + ["floor"]
        return ab, len(z), srcs

    def align(self, rel, images, keeps, reference):
        """rel {view: relative inverse depth}, images {view: BGR}, keeps {view: bool mask},
        reference {view: metric depth map (z, m; nan where unknown)} -> {view: metric depth map},
        {view: (a, b)}, {view: (constraints, source)}. Views that cannot be linked stay unaligned."""
        clean = {
            n: np.nan_to_num(np.asarray(z, float), nan=0.0, posinf=0.0)
            for n, z in reference.items()
        }
        depth = {n: np.asarray(z, float) for n, z in reference.items()}
        floors = {}
        neighbours = {}
        for a, b, _ in self.pairs:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
        params, info = (
            {},
            {n: (int(np.isfinite(z).sum()), "reference") for n, z in reference.items()},
        )
        feats = [None]

        def set_view(n, ab):
            params[n] = ab
            z = depth_of(ab, rel[n])
            z[~keeps[n]] = np.nan
            depth[n] = z
            clean[n] = np.nan_to_num(z, nan=0.0, posinf=0.0)

        todo = [n for n in rel if n not in depth]
        tried = set()
        while todo:
            # breadth first: the unaligned view with the most aligned neighbours next (cheap to count; the
            # constraints are computed for that one only)
            cand = [
                (len(neighbours.get(n, set()) & clean.keys()), n)
                for n in todo
                if n not in tried
            ]
            cand = [c for c in cand if c[0] > 0]
            if not cand:
                # nothing links the rest to aligned views: scale each by its own floor where it sees enough
                if self.floor_z is None:
                    break
                done = False
                for n in list(todo):
                    got = floor_inliers(
                        self.views[n],
                        rel[n],
                        keeps[n],
                        self.floor_z,
                        *self.floor_range,
                        tol=self.floor_tol / 2,
                    )
                    if got is not None and got[2] >= self.floor_only_min:
                        ab = (
                            fit_affine(bilinear(rel[n], got[0]), 1.0 / got[1]) or got[3]
                        )
                        todo.remove(n)
                        set_view(n, ab)
                        info[n] = (len(got[1]), "floor only")
                        done = True
                if not done:
                    break
                tried.clear()
                continue
            _, n = max(cand)
            ab, k, srcs = self._fit(n, rel, images, keeps, clean, feats, floors)
            if ab is None:
                tried.add(n)  # may link later, once more neighbours are aligned
                info[n] = (
                    k,
                    "fit failed" if k >= self.min_n else "too few constraints",
                )
                continue
            todo.remove(n)
            tried.clear()
            set_view(n, ab)
            info[n] = (k, "+".join(sorted(set(srcs))))
        for _ in range(self.sweeps):  # refit each view against all aligned neighbours
            for n in [n for n in params if n not in reference]:
                ab, k, srcs = self._fit(
                    n,
                    rel,
                    images,
                    keeps,
                    {m: z for m, z in clean.items() if m != n},
                    feats,
                    floors,
                )
                if ab is not None:
                    set_view(n, ab)
                    info[n] = (k, "+".join(sorted(set(srcs))))
        for n in todo:
            info.setdefault(n, (0, "no overlap with aligned views"))
        return depth, params, info


def floor_inliers(
    view, rel, keep, floor_z, min_range=0.4, max_range=4.0, iters=200, tol=0.08, seed=0
):
    """RANSAC for the affine map that makes the most floor-plane pixels (rays hitting z = floor_z within
    range) agree with the floor -> (uv of the inliers, their floor depth, inlier fraction, (a, b)); None
    when there is too little floor."""
    h, w = rel.shape
    uu, vv = np.meshgrid(np.arange(0, w, 6), np.arange(0, h, 6))
    uv = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    rays_base = view.rays(uv) @ view.base_from_view[:3, :3].T
    c = view.base_from_view[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (floor_z - c[2]) / rays_base[
            :, 2
        ]  # ray parameter: z_view = s (rays have z = 1 in the view)
    rng_xy = np.hypot(rays_base[:, 0] * s, rays_base[:, 1] * s)
    cand = (
        (s > 0)
        & (rng_xy > min_range)
        & (rng_xy < max_range)
        & keep[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    )
    if cand.sum() < 50:
        return None
    p = rel[uv[cand, 1].astype(int), uv[cand, 0].astype(int)].astype(float)
    inv_floor = 1.0 / s[cand]
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(p), iters), rng.integers(0, len(p), iters)
    dp = p[i] - p[j]
    good = np.abs(dp) > 1e-6
    a = np.where(good, (inv_floor[i] - inv_floor[j]) / np.where(good, dp, 1.0), -1.0)
    b = inv_floor[i] - a * p[i]
    good &= a > 0
    if not good.any():
        return None
    a, b = a[good], b[good]  # every hypothesis scored at once: (hypotheses, pixels)
    n_in = (
        np.abs(a[:, None] * p[None] + b[:, None] - inv_floor[None])
        < tol * inv_floor[None]
    ).sum(1)
    k = int(np.argmax(n_in))
    best = (float(a[k]), float(b[k]))
    inl = np.abs(best[0] * p + best[1] - inv_floor) / inv_floor < tol
    return uv[cand][inl], s[cand][inl], float(inl.mean()), best


def reference_from_floor(
    view, rel, keep, floor_z, min_range=0.4, max_range=4.0, iters=200, tol=0.08, seed=0
):
    """A stand-in metric reference for one view without a depth sensor: the floor fit of floor_inliers,
    refined on its inliers. Returns the metric depth map, (a, b) and the inlier fraction; None when there is
    too little floor."""
    got = floor_inliers(
        view, rel, keep, floor_z, min_range, max_range, iters, tol, seed
    )
    if got is None:
        return None
    uv, zf, frac, best = got
    ab = fit_affine(bilinear(rel, uv), 1.0 / zf) or best
    z = depth_of(ab, rel)
    z[~keep] = np.nan
    return z, ab, frac
