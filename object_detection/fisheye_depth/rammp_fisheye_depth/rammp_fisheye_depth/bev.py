"""The surround view: fisheyes projected onto the floor, the robot drawn from above in its blind spot, and the
parking zone, a band around the robot's outline that pulls in to the nearest obstacle in each direction
(coloured by distance, like a car's 360-degree camera with parking sensors)."""

import math

import numpy as np

# clearance thresholds (m) and BGR colours, nearest first
ZONE_COLOURS = [
    (0.3, (40, 40, 230)),
    (0.6, (0, 140, 255)),
    (1.0, (0, 215, 255)),
    (math.inf, (80, 200, 80)),
]
LAYER_COLOURS = {
    "platform": (62, 62, 66),
    "seat": (104, 106, 112),
    "person": (118, 146, 186),
}


class Grid:
    """Top-down pixels around base_link: up = +x (forward), right = -y."""

    def __init__(self, half=3.0, res=0.01):
        self.half, self.res = half, res
        self.n = int(round(2 * half / res))

    def px(self, xy):
        xy = np.atleast_2d(xy)
        return np.stack(
            [(self.half - xy[:, 1]) / self.res, (self.half - xy[:, 0]) / self.res], 1
        )

    def xy(self):
        v, u = np.mgrid[0 : self.n, 0 : self.n]
        return np.stack(
            [self.half - (v + 0.5) * self.res, self.half - (u + 0.5) * self.res], -1
        )


class FloorProjector:
    """Per-fisheye lookup tables from the floor plane into each image, and the blend of all of them."""

    def __init__(
        self,
        cams,
        grid,
        floor_z=-0.055,
        max_theta=75.0,
        sharp=3.0,
        masks=None,
        device=None,
    ):
        """device: a torch device ("cuda") to project and blend on the GPU (grid_sample); None = OpenCV on
        the CPU. Same result either way."""
        import cv2

        self.grid, self.maps = grid, {}
        xy = grid.xy().reshape(-1, 2)
        P = np.c_[xy, np.full(len(xy), floor_z)]
        for name, cam in cams.items():
            q = (P - cam.base_from_optical[:3, 3]) @ cam.base_from_optical[:3, :3]
            uv, th = cam.project(q)
            mx = uv[:, 0].reshape(grid.n, grid.n).astype(np.float32)
            my = uv[:, 1].reshape(grid.n, grid.n).astype(np.float32)
            w = (np.cos(np.minimum(th, math.pi / 2)) ** (2 * sharp)).reshape(
                grid.n, grid.n
            )
            w[
                (th.reshape(grid.n, grid.n) > math.radians(max_theta))
                | (q[:, 2].reshape(grid.n, grid.n) <= 0)
            ] = 0
            if masks and name in masks:
                w *= (
                    cv2.remap(masks[name], mx, my, cv2.INTER_NEAREST, borderValue=0)
                    / 255.0
                )
            self.maps[name] = (mx, my, w.astype(np.float32))
        self.gain = {n: 1.0 for n in cams}
        # the blend weights never change: normalised once, and the total kept for compose's alpha
        self.wsum = sum(w for _, _, w in self.maps.values())
        self.wnorm = {
            c: (w / np.maximum(self.wsum, 1e-6))[..., None].astype(np.float32)
            for c, (_, _, w) in self.maps.items()
        }
        self.frames = 0
        self.device, self.size = device, None
        if device:
            import torch

            self.cams = list(self.maps)
            self._w = torch.stack(
                [torch.from_numpy(self.wnorm[c][..., 0]) for c in self.cams]
            )[:, None].to(device)

    def _gpu_grids(self, h, w):
        """grid_sample grids for images of h x w (built once, on the first frame)."""
        import torch

        g = []
        for c in self.cams:
            mx, my, _ = self.maps[c]
            g.append(np.stack([2 * mx / (w - 1) - 1, 2 * my / (h - 1) - 1], -1))
        self._grid = (
            torch.from_numpy(np.stack(g).astype(np.float32)).to(self.device).half()
        )
        self.size = (h, w)

    def upload(self, images):
        """The fisheye images as one (cameras, 3, h, w) half tensor on the GPU, in self.cams order."""
        import torch

        x = torch.from_numpy(np.stack([images[c] for c in self.cams])).to(self.device)
        return x.permute(0, 3, 1, 2).half()

    def render_tensor(self, x, alpha=None, ring=(0.5, 2.5), smooth=0.7, gain_every=5):
        """The GPU blend from uploaded images (upload()); with alpha (n, n, 1) it is composited on the GPU
        and returned as uint8 (n, n, 3), else as float."""
        import torch

        h, w = x.shape[-2:]
        if self.size != (h, w):
            self._gpu_grids(h, w)
        warped = torch.nn.functional.grid_sample(
            x, self._grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )  # (6, 3, n, n)
        if self.frames % gain_every == 0:
            small = (
                warped[:, :, ::4, ::4]
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            self._update_gains(
                {c: small[k] for k, c in enumerate(self.cams)}, ring, smooth, sub=4
            )
        self.frames += 1
        g = torch.tensor([self.gain[c] for c in self.cams], device=self.device).view(
            -1, 1, 1, 1
        )
        acc = (warped.float() * g * self._w).sum(0).permute(1, 2, 0)  # (n, n, 3)
        if alpha is None:
            return acc.contiguous().cpu().numpy(), self.wsum
        if getattr(self, "_alpha_src", None) is not alpha:
            self._alpha_src = alpha
            self._alpha = torch.from_numpy(alpha).to(self.device)
            self._bg = torch.from_numpy(BACKGROUND).to(self.device)
        out = acc * self._alpha + self._bg * (1 - self._alpha)
        return out.clamp(0, 255).to(torch.uint8).cpu().numpy(), self.wsum

    def _render_gpu(self, images, ring, smooth, gain_every):
        return self.render_tensor(self.upload(images), None, ring, smooth, gain_every)

    def render(self, images, ring=(0.5, 2.5), smooth=0.7, gain_every=5):
        """Blended floor image (n, n, 3) float, and the total weight (n, n). Exposure is matched per camera
        from the floor where cameras overlap (one gain each, smoothed over time; refreshed every
        `gain_every` frames from a quarter-size copy: exposure changes slowly)."""
        if self.device and all(c in images for c in self.maps):
            return self._render_gpu(images, ring, smooth, gain_every)
        import cv2

        warped = {
            c: cv2.remap(images[c], mx, my, cv2.INTER_LINEAR, borderValue=0)
            for c, (mx, my, _) in self.maps.items()
            if c in images
        }
        if self.frames % gain_every == 0:
            self._update_gains(warped, ring, smooth, step=4)
        self.frames += 1
        acc = 0.0
        for c, im in warped.items():
            acc = acc + im.astype(np.float32) * (self.gain[c] * self.wnorm[c])
        return acc, self.wsum

    def _update_gains(self, warped, ring, smooth, step=1, sub=1):
        """sub: the warped images are already subsampled by this (the grid and weights are not)."""
        g = self.grid
        r = np.linalg.norm(g.xy(), axis=-1)[:: step * sub, :: step * sub]
        band = (r > ring[0]) & (r < ring[1])
        cams = list(warped)
        n = len(cams)
        A = np.zeros((n, n))
        gray = {c: warped[c][::step, ::step].mean(-1) for c in cams}
        wts = {c: self.maps[c][2][:: step * sub, :: step * sub] for c in cams}
        for i in range(n):
            for j in range(i + 1, n):
                ov = (wts[cams[i]] > 0.01) & (wts[cams[j]] > 0.01) & band
                k = int(ov.sum()) * (step * sub) ** 2
                if k < 500:
                    continue
                mi, mj, w = (
                    float(gray[cams[i]][ov].mean()),
                    float(gray[cams[j]][ov].mean()),
                    k / 1e4,
                )
                A[i, i] += w * mi * mi
                A[j, j] += w * mj * mj
                A[i, j] -= w * mi * mj
                A[j, i] -= w * mi * mj
        sigma = 0.1 * max(1.0, np.trace(A) / max(n, 1))
        gnew = np.linalg.solve(A + sigma * np.eye(n), np.full(n, sigma))
        for k, c in enumerate(cams):
            self.gain[c] = smooth * self.gain[c] + (1 - smooth) * float(
                np.clip(gnew[k], 0.5, 2.0)
            )


def zone_colour(d):
    for lim, col in ZONE_COLOURS:
        if d < lim:
            return col
    return ZONE_COLOURS[-1][1]


def boundary_radius(outline, centre, angles):
    """Distance from centre to a convex outline along each angle."""
    out = np.zeros(len(angles))
    for k, a in enumerate(angles):
        d = np.array([math.cos(a), math.sin(a)])
        best = 0.0
        for p, q in zip(outline, np.roll(outline, -1, 0)):
            e = q - p
            m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            if abs(np.linalg.det(m)) < 1e-12:
                continue
            t, s = np.linalg.solve(m, p - centre)
            if t > 0 and -1e-9 <= s <= 1 + 1e-9:
                best = max(best, t)
        out[k] = best
    return out


def draw_robot(img, grid, boxes):
    import cv2

    for name, (x0, y0), (x1, y1), zt in sorted(boxes, key=lambda b: b[3]):
        c = np.array(LAYER_COLOURS.get(name, (100, 100, 100)), float) * (
            0.75 + 0.35 * min(1.0, max(0.0, zt / 1.2))
        )
        a, b = grid.px([x1, y1])[0], grid.px([x0, y0])[0]
        cv2.rectangle(
            img,
            tuple(int(v) for v in a),
            tuple(int(v) for v in b),
            tuple(int(v) for v in c),
            -1,
            cv2.LINE_AA,
        )
        cv2.rectangle(
            img,
            tuple(int(v) for v in a),
            tuple(int(v) for v in b),
            (30, 30, 32),
            1,
            cv2.LINE_AA,
        )


def zone_edge(outline, zones, nominal=1.0, band=0.12):
    """The zone's geometry in base_link: (edge (K, 2), inner edge (K, 2), drawn clearance (K,), direction
    (K, 2), boundary radius (K,)) per sector. The edge is the outline grown by min(clearance, nominal); a
    3-sector circular minimum then mean pulls neighbours of a near obstacle in too and keeps edges smooth."""
    ang = zones.angles()
    if (
        getattr(zones, "_rb", None) is None
    ):  # the outline does not move: intersect it once
        zones._rb = boundary_radius(outline, zones.centre, ang)
    rb = zones._rb
    c = np.minimum(zones.clearance, nominal)
    cm = np.minimum(np.minimum(c, np.roll(c, 1)), np.roll(c, -1))
    c = (np.roll(cm, 1) + cm + np.roll(cm, -1)) / 3
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    edge = zones.centre + dirs * (rb + c)[:, None]
    inner = zones.centre + dirs * (rb + np.maximum(c - band, 0.0))[:, None]
    return edge, inner, c, dirs, rb


_ZONE_CACHE = {}


def draw_zone(img, grid, outline, zones, nominal=1.0, band=0.12):
    """The parking zone: the outline grown by min(clearance, nominal) per direction; a translucent fill,
    and its edge as a coloured band where something is within `nominal`. One draw call per colour."""
    import cv2

    edge, inner, c, dirs, rb = zone_edge(outline, zones, nominal, band)
    key = (img.shape, id(grid), np.asarray(outline).tobytes())
    cached = _ZONE_CACHE.get(key)
    if cached is None:  # the robot's own outline and the tint never change
        robot = (
            cv2.fillPoly(
                np.zeros(img.shape[:2], np.uint8),
                [grid.px(outline).astype(np.int32)],
                255,
            )
            > 0
        )
        tint = np.empty_like(img)
        tint[:] = (170, 150, 60)
        _ZONE_CACHE.clear()
        _ZONE_CACHE[key] = cached = (robot, tint)
    robot, tint = cached
    pe = grid.px(edge).astype(np.int32)
    x0, y0 = np.maximum(pe.min(0), 0)
    x1, y1 = np.minimum(pe.max(0) + 1, img.shape[1::-1])
    if x1 > x0 and y1 > y0:  # tint only the zone's bounding box
        zone = (
            cv2.fillPoly(np.zeros((y1 - y0, x1 - x0), np.uint8), [pe - (x0, y0)], 255)
            > 0
        )
        zone &= ~robot[y0:y1, x0:x1]
        roi = img[y0:y1, x0:x1]
        np.copyto(
            roi,
            cv2.addWeighted(roi, 0.75, tint[y0:y1, x0:x1], 0.25, 0),
            where=zone[..., None],
        )
    n = len(edge)
    nxt = np.roll(np.arange(n), -1)
    near = np.minimum(zones.clearance, zones.clearance[nxt])
    free = near >= nominal
    if free.any():
        segs = [
            grid.px(np.array([edge[k], edge[nxt[k]]])).astype(np.int32)
            for k in np.nonzero(free)[0]
        ]
        cv2.polylines(img, segs, False, (200, 200, 200), 1, cv2.LINE_AA)
    by_colour = {}
    for k in np.nonzero(~free)[0]:
        quad = np.array([edge[k], edge[nxt[k]], inner[nxt[k]], inner[k]])
        by_colour.setdefault(zone_colour(near[k]), []).append(
            grid.px(quad).astype(np.int32)
        )
    for colour, quads in by_colour.items():
        cv2.fillPoly(img, quads, colour, cv2.LINE_AA)
    k = int(np.argmin(zones.clearance))
    if zones.clearance[k] < nominal:
        p = grid.px(zones.centre + dirs[k] * (rb[k] + c[k] + 0.25))[0]
        at = (int(p[0]) - 30, int(p[1]) + 5)
        cv2.putText(
            img,
            f"{zones.clearance[k]:.2f} m",
            at,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            f"{zones.clearance[k]:.2f} m",
            at,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            zone_colour(zones.clearance[k]),
            1,
            cv2.LINE_AA,
        )


_ALPHA = {}
BACKGROUND = np.array([38, 36, 34], np.float32)


def surround_alpha(grid, wsum, outline, pad=0.12, fade=0.6):
    """(n, n, 1) float32: seen by a camera, faded with distance, clear of the robot. Depends only on the rig
    and the outline, so it is computed once per grid."""
    import cv2

    key = (
        id(grid),
        id(wsum),
        round(pad, 4),
        round(fade, 4),
        np.asarray(outline).tobytes(),
    )
    a = _ALPHA.get(key)
    if a is None:
        seen = cv2.GaussianBlur((wsum > 1e-4).astype(np.float32), (7, 7), 0)
        r = np.linalg.norm(grid.xy(), axis=-1)
        radial = np.clip((grid.half - r) / (grid.half * (1 - fade)), 0, 1)
        k = max(1, int(round(pad / grid.res)))
        fp = cv2.dilate(
            cv2.fillPoly(
                np.zeros((grid.n, grid.n), np.uint8),
                [grid.px(outline).astype(np.int32)],
                255,
            ),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)),
        )
        a = (
            seen
            * radial
            * (1 - cv2.GaussianBlur(fp.astype(np.float32) / 255, (9, 9), 0))
        )[..., None]
        a = a.astype(np.float32)
        _ALPHA.clear()
        _ALPHA[key] = a
    return a


def compose(floor, wsum, grid, boxes, outline, zones, pad=0.12, fade=0.6, nominal=1.0):
    """The finished surround view (uint8 BGR). A uint8 floor is already blended with the alpha (the GPU
    path); a float one is blended here."""
    if floor.dtype == np.uint8:
        img = floor.copy()
    else:
        a = surround_alpha(grid, wsum, outline, pad, fade)
        img = np.clip(floor * a + BACKGROUND * (1 - a), 0, 255).astype(np.uint8)
    if zones is not None:
        draw_zone(img, grid, outline, zones, nominal)
    if boxes:
        draw_robot(img, grid, boxes)
    return img
