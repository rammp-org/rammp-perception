"""One frame of the six fisheyes -> metric depth per view, obstacle clearance around the robot, and the surround
view. The depth network, the reference and the robot are passed in, so the same pipeline runs offline on a
bag and on the robot. The reference is the scene camera's stereo depth as points in base_link (scene.py), or
metric depth maps per view, or, without either, the reference camera's floor fit."""

import numpy as np

from .align import Aligner, depth_of, reference_from_floor
from .bev import FloorProjector, Grid, compose, surround_alpha
from .camera import make_views, sample
from .obstacles import Zones, points_base
from .scene import references as scene_references


class LazyViews(dict):
    """The views' images, left on the GPU and downloaded only when one is read (publishing, debugging)."""

    def __init__(self, tensor, names):
        super().__init__()
        self._t, self._names = tensor, list(names)

    def __missing__(self, name):
        k = self._names.index(name)
        im = (
            self._t[k]
            .clamp(0, 255)
            .to(dtype=__import__("torch").uint8)
            .permute(1, 2, 0)
            .contiguous()
            .cpu()
            .numpy()
        )
        self[name] = im
        return im

    def __contains__(self, name):
        return name in self._names

    def __iter__(self):
        return iter(self._names)

    def keys(self):
        return list(self._names)

    def __len__(self):
        return len(self._names)


class Pipeline:
    def __init__(
        self,
        cams,
        depth_net,
        outline,
        boxes=(),
        masks=None,
        reference_camera="fisheye_front_left",
        yaws=(-50.0, 0.0, 50.0),
        hfov=100.0,
        view_size=(416, 256),
        floor_z=-0.055,
        half=3.0,
        res=0.01,
        nominal=1.0,
        bev_masks=None,
        ignore=0.15,
        sweeps=3,
        device=None,
        align="every_frame",
        align_period=1.0,
        scene_points="floor",
    ):
        """masks: robot masks for depth (white = keep); bev_masks: for the surround view (default: masks).
        ignore: m around the outline where nothing counts as an obstacle (the robot's own frame, feet).
        scene_points: which of the scene camera's points scale a view, "floor" (those on the floor plane) or
        "all" (scene.py)."""
        self.cams, self.net, self.masks = cams, depth_net, masks or {}
        self.views = [
            v for c in cams.values() for v in make_views(c, yaws, hfov, view_size)
        ]
        self.aligner = Aligner(self.views, floor_z=floor_z, sweeps=sweeps)
        self.ref_cam, self.floor_z, self.nominal = reference_camera, floor_z, nominal
        self.scene_points = scene_points
        self.outline, self.boxes = np.asarray(outline, float), list(boxes)
        self.zones = Zones(
            self.outline,
            floor_z=floor_z,
            max_range=max(2.0, nominal * 2),
            ignore=ignore,
        )
        self.grid = Grid(half, res)
        self._pool = None
        self.device = device
        # align: "every_frame", or "background": the full alignment runs in a worker thread on the newest
        # frame at most every align_period s, and every frame uses the latest per-view (a, b). On snorlax's
        # drive the maps moved 3-7% between keyframes; held ~3.5 s they cost ~2.5 points of median error
        # within 3 m. Aligning back to back would compete for the GIL with every frame's own Python work.
        self.align_mode, self.align_period, self._align_t = align, align_period, -np.inf
        self._params, self._params_info, self._align_job = {}, {}, None
        self._scene_ab = {}  # each view's latest map from the scene camera's points (background mode's fallback)
        self._align_pool = None
        self.floor = FloorProjector(
            cams,
            self.grid,
            floor_z,
            masks=bev_masks if bev_masks is not None else self.masks,
            device=device,
        )

    def central_views(self):
        """Each camera's middle view (the one shown per camera)."""
        out = {}
        for c in {v.camera for v in self.views}:
            vs = [v for v in self.views if v.camera == c]
            out[c] = vs[len(vs) // 2]
        return out

    def reference_view(self):
        """The reference camera's central view (the one the floor fallback fits)."""
        mid = len([v for v in self.views if v.camera == self.ref_cam]) // 2
        return next(
            v for v in self.views if v.camera == self.ref_cam and v.index == mid
        )

    def _gpu_views(self, x):
        """The views cut from uploaded fisheyes (cameras, 3, H, W) on the GPU -> (views, 3, h, w) BGR."""
        import torch
        import torch.nn.functional as F

        h, w = x.shape[-2:]
        if getattr(self, "_vsize", None) != (h, w):
            idx = {c: k for k, c in enumerate(self.floor.cams)}
            g = [
                np.stack([2 * v.map_x / (w - 1) - 1, 2 * v.map_y / (h - 1) - 1], -1)
                for v in self.views
            ]
            self._vgrid = (
                torch.from_numpy(np.stack(g).astype(np.float32)).to(self.device).half()
            )
            self._vcam = torch.tensor(
                [idx[v.camera] for v in self.views], device=self.device
            )
            self._vsize = (h, w)
        return F.grid_sample(
            x[self._vcam],
            self._vgrid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

    def _keeps(self):
        """Each view's keep mask (inside the lens, not robot): fixed, so sampled once."""
        if getattr(self, "_keep_cache", None) is None:
            import cv2

            self._keep_cache = {}
            for v in self.views:
                keep = v.valid.copy()
                m = self.masks.get(v.camera)
                if m is not None:
                    keep &= (
                        cv2.remap(m, v.map_x, v.map_y, cv2.INTER_NEAREST, borderValue=0)
                        > 127
                    )
                self._keep_cache[v.name] = keep
        return self._keep_cache

    def depth(self, images, reference=None, uploaded=None):
        """images {camera: BGR fisheye} -> ({view: metric depth}, {view: keep}, {view: BGR view}, info).
        reference: (N, 3) metric points in base_link (the scene camera's depth: every view they scale is a
        reference), or {view name: metric depth map}; None, or points that scale no view = the reference
        camera's central view fitted to the floor."""
        import time

        t0 = time.perf_counter()
        vimg, keep, rel = {}, {}, {}
        if uploaded is not None and hasattr(
            self.net, "batch_tensor"
        ):  # everything stays on the GPU
            vt = self._gpu_views(uploaded)
            names = [v.name for v in self.views]
            keep = self._keeps()
            vimg = LazyViews(vt, names)
            t1 = time.perf_counter()
            rel = dict(zip(names, self.net.batch_tensor(vt), strict=True))
            return self._finish_depth(
                rel, vimg, keep, reference, t0, t1, time.perf_counter()
            )
        for v in self.views:
            if v.camera not in images:
                continue
            vimg[v.name], keep[v.name] = sample(
                images[v.camera], v, self.masks.get(v.camera)
            )
        names = list(vimg)
        t1 = time.perf_counter()
        if hasattr(self.net, "batch"):  # one forward pass for every view
            rel = dict(
                zip(names, self.net.batch([vimg[n] for n in names]), strict=True)
            )
        else:
            rel = {n: self.net(vimg[n]) for n in names}
        t2 = time.perf_counter()
        return self._finish_depth(rel, vimg, keep, reference, t0, t1, t2)

    def _background_align(self, rel, vimg, keep, reference):
        """This frame's depth from the latest background alignment's (a, b) per view (the reference views
        from their own fresh metric depth), and a new alignment started on this frame if the worker is free.
        The very first frame waits for its alignment."""
        from concurrent.futures import ThreadPoolExecutor

        if self._align_pool is None:
            self._align_pool = ThreadPoolExecutor(1)
        job = self._align_job
        if job is not None and job.done():
            self._align_job = None  # cleared first: a failed alignment must not fail every later frame
            _, params, links = (
                job.result()
            )  # raises its error once, for this frame's log
            self._params, self._params_info = params, links
        import time

        now = time.monotonic()
        if self._align_job is None and (
            not self._params or now - self._align_t >= self.align_period
        ):
            self._align_t = now
            snap = (
                {n: r.copy() for n, r in rel.items()},
                {},
                keep,
                {n: np.array(z) for n, z in reference.items()},
            )
            self._align_job = self._align_pool.submit(self.aligner.align, *snap)
            if not self._params:  # nothing to reuse yet: wait for the first one
                job, self._align_job = self._align_job, None
                _, params, links = job.result()
                self._params, self._params_info = params, links
        depth = {n: np.asarray(z, float) for n, z in reference.items()}
        # a view the scene camera scaled on an earlier frame but not this one keeps that map until the
        # alignment links it
        for n, ab in {**self._scene_ab, **self._params}.items():
            if n in depth or n not in rel:
                continue
            z = depth_of(ab, rel[n])
            z[~keep[n]] = np.nan
            depth[n] = z
        return depth, dict(
            self._params_info, **{n: (0, "reference") for n in reference}
        )

    def _finish_depth(self, rel, vimg, keep, reference, t0, t1, t2):
        import time

        info = {}
        if isinstance(reference, np.ndarray):
            refs, scene_info = scene_references(
                self.views,
                rel,
                keep,
                reference,
                floor_z=self.floor_z if self.scene_points == "floor" else None,
            )
            info["scene"] = scene_info
            self._scene_ab.update({n: v[2] for n, v in scene_info.items()})
            reference = refs or None  # no view sees the points: the floor fit below
        if reference is None:
            rv = self.reference_view()
            got = reference_from_floor(rv, rel[rv.name], keep[rv.name], self.floor_z)
            if got is None:
                return (
                    {},
                    keep,
                    vimg,
                    {"error": f"{rv.name}: too little floor for the reference fit"},
                )
            z, ab, frac = got
            reference = {rv.name: z}
            info["reference"] = (rv.name, ab, frac)
        t3 = time.perf_counter()
        if self.align_mode == "background":
            depth, links = self._background_align(rel, vimg, keep, reference)
        else:
            depth, params, links = self.aligner.align(rel, vimg, keep, reference)
        info["links"] = links
        t4 = time.perf_counter()
        info["timing"] = {
            "views": t1 - t0,
            "network": t2 - t1,
            "reference": t3 - t2,
            "align": t4 - t3,
        }
        return depth, keep, vimg, info

    def measure(self, images, reference=None):
        """Everything a frame needs from the cameras: depth, points in base_link, the floor image. The floor
        image is blended in a second thread while depth runs (its OpenCV work releases the GIL)."""
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(1)
        import time

        if self.device and all(c in images for c in self.floor.cams):
            t = time.perf_counter()
            x = self.floor.upload(images)
            t_up = time.perf_counter() - t
            alpha = surround_alpha(self.grid, self.floor.wsum, self.outline)
            depth, keep, vimg, info = self.depth(images, reference, uploaded=x)
            t0 = time.perf_counter()
            pts = [
                points_base(v, depth[v.name], keep[v.name], floor_z=self.floor_z)
                for v in self.views
                if v.name in depth
            ]
            t1 = time.perf_counter()
            floor, wsum = self.floor.render_tensor(x, alpha)
            info.setdefault("timing", {}).update(
                points=t1 - t0, surround=time.perf_counter() - t1
            )
            info["timing"]["upload"] = t_up
            return {
                "depth": depth,
                "keep": keep,
                "views": vimg,
                "info": info,
                "floor": floor,
                "wsum": wsum,
                "points": np.concatenate(pts) if pts else np.zeros((0, 3)),
                "seen_points": self._seen_points(depth, keep),
            }
        floor_job = self._pool.submit(self.floor.render, images)
        depth, keep, vimg, info = self.depth(images, reference)
        t0 = time.perf_counter()
        pts = [
            points_base(v, depth[v.name], keep[v.name], floor_z=self.floor_z)
            for v in self.views
            if v.name in depth
        ]
        t1 = time.perf_counter()
        floor, wsum = floor_job.result()
        info.setdefault("timing", {}).update(
            points=t1 - t0, surround_wait=time.perf_counter() - t1
        )
        return {
            "depth": depth,
            "keep": keep,
            "views": vimg,
            "info": info,
            "floor": floor,
            "wsum": wsum,
            "points": np.concatenate(pts) if pts else np.zeros((0, 3)),
            "seen_points": self._seen_points(depth, keep),
        }

    def _seen_points(self, depth, keep, step=8):
        """A sparse sample of every aligned view's depth, the floor included: which sectors are seen."""
        pts = [
            points_base(v, depth[v.name], keep[v.name], step=step)
            for v in self.views
            if v.name in depth
        ]
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    def finish(self, measured, self_map=None):
        """Clearance and the surround view from a measured frame; self_map leaves the robot's own parts out."""
        import time

        t0 = time.perf_counter()
        clearance = self.zones.update(
            measured["points"], self_map, measured.get("seen_points")
        )
        t1 = time.perf_counter()
        view = compose(
            measured["floor"],
            measured["wsum"],
            self.grid,
            self.boxes,
            self.outline,
            self.zones,
            nominal=self.nominal,
        )
        measured["info"].setdefault("timing", {}).update(
            zones=t1 - t0, compose=time.perf_counter() - t1
        )
        return dict(measured, clearance=clearance.copy(), bev=view)

    def frame(self, images, reference=None, self_map=None):
        """The full frame: depth, clearance, surround view."""
        return self.finish(self.measure(images, reference), self_map)
