"""Fisheye cameras and the pinhole views cut from them.

A fisheye is the Kannala-Brandt / OpenCV fisheye model (ROS `equidistant`, k1..k4) with its mount in
base_link (base_from_optical, 4x4; optical axes: x right, y down, z forward). Depth networks are trained on
upright perspective images, so each fisheye is resampled into a few pinhole views that are upright in
base_link (image down = towards the floor), whatever the camera's own roll: the chair's cameras are mounted
upside down. Everything here is numpy; images are sampled with OpenCV's remap.
"""

import json
import math
from dataclasses import dataclass, field

import numpy as np

# base_link -> <camera> (link axes: x forward, y left, z up) times this = base_link -> <camera>_optical_frame
OPTICAL_FROM_LINK = np.array(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]
)  # link axes in optical


@dataclass
class Fisheye:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: np.ndarray  # k1..k4
    base_from_optical: np.ndarray  # 4x4

    def project(self, p):
        """(N, 3) points in the optical frame -> (N, 2) pixels and (N,) theta (angle off the axis)."""
        p = np.asarray(p, float)
        r = np.hypot(p[:, 0], p[:, 1])
        th = np.arctan2(r, p[:, 2])
        t2 = th * th
        td = th * (
            1
            + self.k[0] * t2
            + self.k[1] * t2**2
            + self.k[2] * t2**3
            + self.k[3] * t2**4
        )
        s = np.where(
            r > 1e-12, td / np.maximum(r, 1e-12), 1.0 / np.maximum(p[:, 2], 1e-12)
        )
        return np.stack(
            [self.fx * p[:, 0] * s + self.cx, self.fy * p[:, 1] * s + self.cy], 1
        ), th

    def unproject(self, uv):
        """(N, 2) pixels -> (N, 3) unit rays in the optical frame (Newton on theta_d = f(theta))."""
        uv = np.asarray(uv, float)
        mx, my = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        td = np.hypot(mx, my)
        th = td.copy()
        for _ in range(10):
            t2 = th * th
            f = (
                th
                * (
                    1
                    + self.k[0] * t2
                    + self.k[1] * t2**2
                    + self.k[2] * t2**3
                    + self.k[3] * t2**4
                )
                - td
            )
            df = (
                1
                + 3 * self.k[0] * t2
                + 5 * self.k[1] * t2**2
                + 7 * self.k[2] * t2**3
                + 9 * self.k[3] * t2**4
            )
            th = th - f / df
        s = np.where(td > 1e-12, np.sin(th) / np.maximum(td, 1e-12), 1.0)
        return np.stack([mx * s, my * s, np.cos(th)], 1)


@dataclass
class View:
    """A virtual pinhole camera sharing a fisheye's centre: upright in base_link, looking `yaw` degrees
    beside the fisheye's own axis. map_x / map_y resample the fisheye into it (cv2.remap)."""

    camera: str
    index: int
    width: int
    height: int
    f: float
    base_from_view: np.ndarray  # 4x4, optical axes
    map_x: np.ndarray = field(repr=False)
    map_y: np.ndarray = field(repr=False)
    valid: np.ndarray = field(
        repr=False
    )  # pixels inside the fisheye image and its max_theta

    @property
    def name(self):
        return f"{self.camera}/{self.index}"

    @property
    def K(self):
        return np.array(
            [
                [self.f, 0, (self.width - 1) / 2],
                [0, self.f, (self.height - 1) / 2],
                [0, 0, 1.0],
            ]
        )

    def rays(self, uv):
        """(N, 2) view pixels -> (N, 3) rays in the view frame with z = 1 (depth = z distance)."""
        uv = np.asarray(uv, float)
        return np.stack(
            [
                (uv[:, 0] - (self.width - 1) / 2) / self.f,
                (uv[:, 1] - (self.height - 1) / 2) / self.f,
                np.ones(len(uv)),
            ],
            1,
        )

    def project(self, p_view):
        """(N, 3) points in the view frame -> (N, 2) pixels, (N,) in-front-and-inside mask."""
        z = p_view[:, 2]
        uv = np.stack(
            [
                self.f * p_view[:, 0] / np.maximum(z, 1e-9) + (self.width - 1) / 2,
                self.f * p_view[:, 1] / np.maximum(z, 1e-9) + (self.height - 1) / 2,
            ],
            1,
        )
        ok = (
            (z > 1e-3)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] <= self.width - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] <= self.height - 1)
        )
        return uv, ok


def upright_frame(forward, up=(0.0, 0.0, 1.0)):
    """3x3 base_from_view, optical axes, for a camera looking along `forward` with image down = -up."""
    z = np.asarray(forward, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:  # looking straight up or down: any right
        x = np.cross(z, (1.0, 0.0, 0.0))
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def make_views(
    cam, yaws=(-50.0, 0.0, 50.0), hfov=100.0, size=(416, 256), max_theta=88.0
):
    """Upright pinhole views around a fisheye's axis, each `hfov` wide and turned `yaw` degrees about
    base_link z, keeping the camera's own tilt."""
    w, h = size
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    axis = cam.base_from_optical[:3, 2]
    out = []
    for i, yaw in enumerate(yaws):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        fwd = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ axis
        T = np.eye(4)
        T[:3, :3] = upright_frame(fwd)
        T[:3, 3] = cam.base_from_optical[:3, 3]
        v = View(cam.name, i, w, h, f, T, None, None, None)
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        rays_view = v.rays(np.stack([uu.ravel(), vv.ravel()], 1))
        rays_cam = rays_view @ (cam.base_from_optical[:3, :3].T @ T[:3, :3]).T
        uv, th = cam.project(rays_cam)
        v.map_x = uv[:, 0].reshape(h, w).astype(np.float32)
        v.map_y = uv[:, 1].reshape(h, w).astype(np.float32)
        v.valid = (
            (th < math.radians(max_theta))
            & (uv[:, 0] >= 0)
            & (uv[:, 0] <= cam.width - 1)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] <= cam.height - 1)
        ).reshape(h, w)
        out.append(v)
    return out


def sample(img, view, mask=None):
    """The view's image (and robot mask: True = keep) from its fisheye image."""
    import cv2

    im = cv2.remap(img, view.map_x, view.map_y, cv2.INTER_LINEAR, borderValue=0)
    keep = view.valid.copy()
    if mask is not None:
        keep &= (
            cv2.remap(mask, view.map_x, view.map_y, cv2.INTER_NEAREST, borderValue=0)
            > 127
        )
    return im, keep


def load_calibration(path, size=None):
    """{name: Fisheye} from a fisheye calibration.json (rammp-suite-software calibration/fisheye: per
    camera width, height, fx, fy, cx, cy, D, base_from_optical). `size` (w, h) rescales the intrinsics to
    the images actually streamed, e.g. 1920x1200 when the calibration was solved at 1280x800."""
    d = json.load(open(path))["cameras"]
    out = {}
    for name, e in d.items():
        if "base_from_optical" not in e:
            continue
        w, h = int(e["width"]), int(e["height"])
        fx, fy, cx, cy = e["fx"], e["fy"], e["cx"], e["cy"]
        if size and (size[0], size[1]) != (w, h):
            sx, sy = size[0] / w, size[1] / h
            fx, fy, cx, cy = (
                fx * sx,
                fy * sy,
                (cx + 0.5) * sx - 0.5,
                (cy + 0.5) * sy - 0.5,
            )
            w, h = size
        out[name] = Fisheye(
            name,
            w,
            h,
            fx,
            fy,
            cx,
            cy,
            np.array(e["D"][:4], float),
            np.array(e["base_from_optical"], float),
        )
    return out


def base_from_link(base_from_optical):
    """The mount as published on TF (base_link -> <camera>, link axes) from base_link -> optical."""
    T = np.array(base_from_optical, float).copy()
    T[:3, :3] = T[:3, :3] @ OPTICAL_FROM_LINK
    return T
