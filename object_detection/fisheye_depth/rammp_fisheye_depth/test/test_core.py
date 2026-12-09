"""Geometry, alignment and zones on synthetic scenes with known answers (no network, camera or ROS)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rammp_fisheye_depth import align, camera, footprint, mounts_node, obstacles  # noqa: E402

S191 = dict(
    width=1280,
    height=800,
    fx=484.7,
    fy=484.7,
    cx=639.5,
    cy=399.5,
    k=np.array([0.031329, -0.027551, 0.0027694, 0.0]),
)


def upside_down_front_camera(z=0.41):
    """Optical axis +x (forward, 10 deg down), mounted upside down: image down = up in base_link."""
    fwd = np.array([math.cos(math.radians(10)), 0, -math.sin(math.radians(10))])
    R = camera.upright_frame(fwd)
    R = R @ np.diag([-1.0, -1.0, 1.0])  # 180 deg about the optical axis
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.1, 0.25, z]
    return camera.Fisheye("fisheye_front_left", base_from_optical=T, **S191)


def test_fisheye_round_trip():
    cam = upside_down_front_camera()
    rays = np.random.default_rng(0).normal(size=(200, 3))
    rays[:, 2] = np.abs(rays[:, 2]) + 0.2
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    uv, th = cam.project(rays)
    assert np.allclose(cam.unproject(uv), rays, atol=1e-6)


def test_views_are_upright_on_an_upside_down_camera():
    cam = upside_down_front_camera()
    assert cam.base_from_optical[2, 1] > 0.9  # the camera's own image down points up
    for v in camera.make_views(cam):
        assert (
            v.base_from_view[:3, 1] @ np.array([0, 0, -1.0]) > 0.95
        )  # the view's image down points down
        assert v.valid.mean() > (
            0.95 if v.index == 1 else 0.6
        )  # side views reach past the lens's 88 deg


def test_fit_affine_recovers_a_b():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 2.0, 500)
    inv_z = 0.7 * p + 0.05
    inv_z[:20] *= 3  # outliers
    a, b = align.fit_affine(p, inv_z)
    assert abs(a - 0.7) < 1e-3 and abs(b - 0.05) < 1e-3


def floor_depth(view, floor_z):
    """True z-depth of the floor in a view (inf above the horizon)."""
    h, w = view.height, view.width
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    rays = (
        view.rays(np.stack([uu.ravel(), vv.ravel()], 1)) @ view.base_from_view[:3, :3].T
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (floor_z - view.base_from_view[2, 3]) / rays[:, 2]
    s[(s <= 0) | ~np.isfinite(s)] = np.inf
    return s.reshape(h, w)


def test_floor_reference_and_shared_ray_alignment():
    cam = upside_down_front_camera()
    views = camera.make_views(cam)
    floor_z = -0.055
    truth = {
        v.name: np.minimum(floor_depth(v, floor_z), 20.0) for v in views
    }  # a far wall caps the depth
    rel = {
        n: (1.0 / z - 0.02) / 0.5 for n, z in truth.items()
    }  # the network: affine in inverse depth
    keep = {v.name: v.valid for v in views}
    mid = views[1]
    z, ab, frac = align.reference_from_floor(
        mid, rel[mid.name], keep[mid.name], floor_z
    )
    assert abs(ab[0] - 0.5) < 0.02 and frac > 0.5
    good = np.isfinite(truth[mid.name]) & (truth[mid.name] < 4)
    assert (
        np.nanmedian(np.abs(z[good] - truth[mid.name][good]) / truth[mid.name][good])
        < 0.01
    )
    pytest.importorskip("cv2")
    al = align.Aligner(views)
    imgs = {v.name: np.zeros((v.height, v.width, 3), np.uint8) for v in views}
    depth, params, info = al.align(rel, imgs, keep, {mid.name: z})
    for v in views:
        assert v.name in depth, info
        ok = np.isfinite(depth[v.name]) & (truth[v.name] < 4)
        err = np.abs(depth[v.name][ok] - truth[v.name][ok]) / truth[v.name][ok]
        assert np.median(err) < 0.02, (v.name, info[v.name])


def test_zones_clearance():
    poly = footprint.rectangle(-0.4, -0.35, 0.8, 0.35)
    z = obstacles.Zones(poly, sectors=36, max_range=2.0, smooth=0.0)
    wall = np.stack(
        [np.full(200, 1.3), np.linspace(-0.2, 0.2, 200), np.full(200, 0.5)], 1
    )  # 0.5 m ahead
    floor = np.stack(
        [np.full(200, 1.0), np.linspace(-1, 1, 200), np.full(200, -0.05)], 1
    )  # floor: ignored
    c = z.update(np.vstack([wall, floor]))
    ahead = z.sector_of(np.array([[1.3, 0.0]]))[0]
    assert abs(c[ahead] - 0.5) < 0.02
    behind = z.sector_of(np.array([[-1.5, 0.0]]))[0]
    assert c[behind] == pytest.approx(2.0)


def test_unseen_directions_are_unknown_not_clear():
    """Clear is a seen floor with nothing on it; a direction no depth reaches is NaN, and with no depth at all
    the nearest clearance is NaN, never the 2 m that means "nothing near"."""
    poly = footprint.rectangle(-0.4, -0.35, 0.8, 0.35)
    z = obstacles.Zones(poly, sectors=36, max_range=2.0, smooth=0.0)
    z.update(
        np.zeros((0, 3)), seen_points=np.zeros((0, 3))
    )  # blind: no reference, no depth
    assert np.isnan(z.published()).all() and np.isnan(z.nearest())
    floor_ahead = np.stack(
        [np.full(200, 1.5), np.linspace(-0.3, 0.3, 200), np.full(200, -0.05)], 1
    )
    wall = np.stack(
        [np.full(200, 1.3), np.linspace(-0.2, 0.2, 200), np.full(200, 0.5)], 1
    )
    z.update(
        np.zeros((0, 3)), seen_points=floor_ahead
    )  # the floor ahead seen, nothing on it
    ahead = z.sector_of(np.array([[1.5, 0.0]]))[0]
    behind = z.sector_of(np.array([[-1.5, 0.0]]))[0]
    assert z.published()[ahead] == pytest.approx(2.0) and np.isnan(
        z.published()[behind]
    )
    assert z.nearest() == pytest.approx(2.0)
    z.update(
        wall, seen_points=np.vstack([floor_ahead, wall])
    )  # then a wall 0.5 m ahead
    assert abs(z.nearest() - 0.5) < 0.02


def test_outline_is_the_hull():
    boxes = [
        ("seat", (0.0, -0.3), (0.6, 0.3), 0.5),
        ("platform", (-0.4, -0.2), (0.2, 0.2), 0.4),
    ]
    hull = footprint.outline(boxes)
    assert obstacles.inside(hull, np.array([[0.3, 0.0], [-0.3, 0.1]])).all()
    assert not obstacles.inside(hull, np.array([[0.7, 0.0]])).any()


def test_mount_quaternions_round_trip():
    cam = upside_down_front_camera()
    T = camera.base_from_link(cam.base_from_optical)
    q = mounts_node.quat_xyzw(T[:3, :3])
    x, y, zq, w = q
    R = np.array(
        [
            [1 - 2 * (y * y + zq * zq), 2 * (x * y - zq * w), 2 * (x * zq + y * w)],
            [2 * (x * y + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (y * zq - x * w)],
            [2 * (x * zq - y * w), 2 * (y * zq + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert np.allclose(R, T[:3, :3], atol=1e-9)
    assert T[:3, 0] @ np.array([1, 0, 0]) > 0.98  # link x = forward


def test_self_map_learns_the_robot_not_obstacles():
    """A blob that stays put in base_link while driving is the robot; a wall that moves past is not."""
    rng = np.random.default_rng(2)
    poly = footprint.rectangle(-0.4, -0.35, 0.8, 0.35)
    sm = obstacles.SelfMap(half=2.0, res=0.05, outline=poly)
    feet = np.c_[
        rng.uniform(0.95, 1.05, (60, 1)),
        rng.uniform(-0.1, 0.1, (60, 1)),
        np.full((60, 1), 0.2),
    ]
    for k in range(30):
        wall = np.c_[
            np.full((80, 1), -1.5 + 0.1 * k),
            rng.uniform(-1, 1, (80, 1)),
            np.full((80, 1), 0.5),
        ]
        sm.update(np.vstack([feet, wall]))
    assert sm.is_self(np.array([[1.0, 0.0, 0.2]]))[0]
    assert not sm.is_self(np.array([[-1.0, 0.5, 0.5]]))[0]
    sm.hits[:] = sm.frames  # even a cell hit in every frame is not the robot 1.5 m out
    assert (
        not sm.is_self(np.array([[2.3 - 0.05, 0.0, 0.5]]))[0]
        and sm.is_self(np.array([[1.0, 0.0, 0.2]]))[0]
    )
    z = obstacles.Zones(poly, sectors=36, ignore=0.05, smooth=0.0)
    ahead = z.sector_of(np.array([[1.0, 0.0]]))[0]
    assert z.update(feet)[ahead] < 0.3  # without the self-map the feet are an obstacle
    z = obstacles.Zones(poly, sectors=36, ignore=0.05, smooth=0.0)
    assert z.update(feet, sm)[ahead] == pytest.approx(z.max_range)


def test_floor_seen_too_near_is_not_an_obstacle():
    """Floor depth 20% short lifts every floor point by 20% of the lens height (0.465 m): 9.3 cm, which a plain
    height test takes for an obstacle. The floor-relative test drops them; a box on the floor stays."""
    cam = upside_down_front_camera()
    v = camera.make_views(cam)[1]
    floor = floor_depth(v, -0.055)
    near_floor = np.where(np.isfinite(floor) & (floor < 4), floor * 0.80, np.nan)
    keep = np.ones_like(near_floor, bool)
    assert len(obstacles.points_base(v, near_floor, keep, floor_z=-0.055)) == 0
    pts = obstacles.points_base(
        v, near_floor, keep
    )  # without the test: many "obstacles" above 8 cm
    assert (pts[:, 2] > -0.055 + 0.08).sum() > 50
    box = near_floor.copy()
    box[100:160, 180:240] = (
        0.9  # something 0.9 m ahead, well short of the floor behind it
    )
    got = obstacles.points_base(v, box, keep, floor_z=-0.055)
    assert len(got) > 50 and np.all(
        np.linalg.norm(got[:, :2] - v.base_from_view[:2, 3], axis=1) < 1.5
    )
