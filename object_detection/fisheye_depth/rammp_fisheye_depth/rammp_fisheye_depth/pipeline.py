"""One frame of the six fisheyes -> metric depth per view, obstacle clearance around the robot, and the surround
view. The depth network, the reference and the robot are passed in, so the same pipeline runs offline on a
bag and on the robot (reference: the scene camera's stereo depth)."""

import numpy as np

from .align import Aligner, reference_from_floor
from .bev import FloorProjector, Grid, compose
from .camera import make_views, sample
from .obstacles import Zones, points_base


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
    ):
        """masks: robot masks for depth (white = keep); bev_masks: for the surround view (default: masks).
        ignore: m around the outline where nothing counts as an obstacle (the robot's own frame, feet)."""
        self.cams, self.net, self.masks = cams, depth_net, masks or {}
        self.views = [
            v for c in cams.values() for v in make_views(c, yaws, hfov, view_size)
        ]
        self.aligner = Aligner(self.views, floor_z=floor_z, sweeps=sweeps)
        self.ref_cam, self.floor_z, self.nominal = reference_camera, floor_z, nominal
        self.outline, self.boxes = np.asarray(outline, float), list(boxes)
        self.zones = Zones(
            self.outline,
            floor_z=floor_z,
            max_range=max(2.0, nominal * 2),
            ignore=ignore,
        )
        self.grid = Grid(half, res)
        self._pool = None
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

    def depth(self, images, reference=None):
        """images {camera: BGR fisheye} -> ({view: metric depth}, {view: keep}, {view: BGR view}, info).
        reference {view name: metric depth map}; None = the reference camera's central view fitted to the
        floor (a stand-in until a metric sensor is wired in)."""
        import time

        t0 = time.perf_counter()
        vimg, keep, rel = {}, {}, {}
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
        info = {}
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
        }

    def finish(self, measured, self_map=None):
        """Clearance and the surround view from a measured frame; self_map leaves the robot's own parts out."""
        clearance = self.zones.update(measured["points"], self_map)
        view = compose(
            measured["floor"],
            measured["wsum"],
            self.grid,
            self.boxes,
            self.outline,
            self.zones,
            nominal=self.nominal,
        )
        return dict(measured, clearance=clearance.copy(), bev=view)

    def frame(self, images, reference=None, self_map=None):
        """The full frame: depth, clearance, surround view."""
        return self.finish(self.measure(images, reference), self_map)
