"""The scene camera's depth as the metric reference: points, the floor's height, and views fitted to points
seen from another camera (synthetic scenes with known answers; no network, camera or ROS)."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rammp_fisheye_depth import camera, scene  # noqa: E402
from test_core import floor_depth, upside_down_front_camera  # noqa: E402

K = np.array([[284.0, 0, 319.5], [0, 284.0, 199.5], [0, 0, 1]])


def scene_camera(z=0.9, pitch_deg=35.0):
    """A pinhole depth camera z m up, 0.6 m ahead of the fisheye, looking forward and pitch_deg down."""
    fwd = np.array(
        [math.cos(math.radians(pitch_deg)), 0, -math.sin(math.radians(pitch_deg))]
    )
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = camera.upright_frame(fwd), [0.7, 0.2, z]
    return T


def render(T, floor_z, box=None, w=640, h=400):
    """Depth image (uint16 mm) of the floor, and optionally an axis-aligned box ((lo xyz), (hi xyz))."""
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack(
        [(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu, float)],
        -1,
    ).reshape(-1, 3)
    d = rays @ T[:3, :3].T  # per unit optical z
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (floor_z - T[2, 3]) / d[:, 2]
    s[(s <= 0) | ~np.isfinite(s)] = np.inf
    if box is not None:
        lo, hi = map(np.asarray, box)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - T[:3, 3]) / d, (hi - T[:3, 3]) / d
        tn, tf = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
        hit = (tn <= tf) & (tn > 0)
        s = np.where(hit & (tn < s), tn, s)
    z = np.where(np.isfinite(s), s * 1000, 0).round()
    return np.clip(z, 0, 65535).astype(np.uint16).reshape(h, w)


def test_points_and_floor_height():
    T = scene_camera()
    for floor_z in (-0.055, 0.0, 0.03):
        depth = render(
            T, floor_z, box=((1.5, -0.2, floor_z), (1.8, 0.3, floor_z + 0.6))
        )
        cam = scene.SceneDepth(K, 640, 400, T)
        pts = cam.points(depth)
        assert len(pts) > 2000
        on_floor = np.abs(pts[:, 2] - floor_z) < 0.01
        assert on_floor.mean() > 0.5  # the rest: the box
        assert abs(scene.floor_height(pts, guess=0.0) - floor_z) < 0.005


def test_no_floor_in_view_gives_no_height():
    T = scene_camera(
        pitch_deg=-30.0
    )  # looking up: only the far wall's absence (no depth)
    pts = scene.SceneDepth(K, 640, 400, T).points(render(T, 0.0))
    assert scene.floor_height(pts) is None


def test_view_fitted_to_another_cameras_points():
    """The fisheye's central view, scaled by the scene camera's points of the same floor and box: its map
    is recovered although part of what the scene camera sees is hidden from the fisheye."""
    floor_z = 0.0
    cam = upside_down_front_camera(z=0.47)
    v = camera.make_views(cam, yaws=(0.0,), hfov=120.0)[0]
    truth = np.minimum(floor_depth(v, floor_z), 20.0)
    rel = (1.0 / truth - 0.02) / 0.5  # the network: affine in inverse depth
    T = scene_camera()
    box = ((1.5, -0.2, floor_z), (1.8, 0.3, floor_z + 0.6))
    pts = scene.SceneDepth(K, 640, 400, T).points(render(T, floor_z, box=box))
    # the fisheye's own view of the floor has the box too: its rel is the floor's, so the box's points are
    # the disagreement a parallax-hidden surface makes; the robust fit must leave them out
    got = scene.fit_to_points(v, rel, v.valid, pts)
    assert got is not None
    z, ab, n, frac = got
    assert abs(ab[0] - 0.5) < 0.01 and abs(ab[1] - 0.02) < 0.005, (ab, n, frac)
    ok = np.isfinite(z) & (truth < 4)
    assert np.median(np.abs(z[ok] - truth[ok]) / truth[ok]) < 0.01
    # restricted to the floor, the box's points are not used at all, and the map is the same
    on_floor = scene.fit_to_points(v, rel, v.valid, pts, floor_z=floor_z)
    assert on_floor is not None and on_floor[2] < n and on_floor[3] > 0.95
    assert abs(on_floor[1][0] - 0.5) < 0.01 and abs(on_floor[1][1] - 0.02) < 0.005


def test_references_skip_views_the_points_miss():
    cam = upside_down_front_camera(z=0.47)
    views = camera.make_views(cam, yaws=(-50.0, 0.0, 50.0), hfov=100.0)
    rel = {
        v.name: (1.0 / np.minimum(floor_depth(v, 0.0), 20.0) - 0.02) / 0.5
        for v in views
    }
    keep = {v.name: v.valid for v in views}
    T = scene_camera()
    pts = scene.SceneDepth(K, 640, 400, T).points(render(T, 0.0))
    behind = pts.copy()
    behind[:, 0] = -5.0 - behind[:, 0]  # all behind the fisheye: no view sees them
    refs, info = scene.references(views, rel, keep, behind)
    assert refs == {} and info == {}
    refs, info = scene.references(views, rel, keep, pts)
    assert views[1].name in refs  # the central view looks where the scene camera does
