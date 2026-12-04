"""The robot's top-down footprint in base_link, from a rammp-deployments robot config: the planner's curobo
collision layers (drive base, seat, occupant; in arm_mount) placed by transforms/world.yaml's
base_link -> arm_mount."""

import os

import numpy as np
import yaml


def chair_boxes(robot_dir, layers=("platform", "seat", "person")):
    """[(layer, (x0, y0), (x1, y1), z_top)] in base_link."""
    mounts = yaml.safe_load(open(os.path.join(robot_dir, "transforms", "world.yaml")))[
        "mounts"
    ]["ros__parameters"]
    am = mounts["arm_mount"]
    if am["parent"] != "base_link" or any(abs(v) > 1e-6 for v in am["quat_xyzw"][:3]):
        raise ValueError("expected base_link -> arm_mount as a pure translation")
    off = np.array(am["xyz"], float)
    out = []
    for layer in layers:
        path = os.path.join(robot_dir, "curobo", f"layer_mebot_{layer}.yaml")
        if not os.path.exists(path):
            continue
        for o in yaml.safe_load(open(path)).get("obstacles", []):
            p, d = off + np.array(o["position"], float), np.array(o["dims"], float)
            out.append(
                (
                    layer,
                    (p[0] - d[0] / 2, p[1] - d[1] / 2),
                    (p[0] + d[0] / 2, p[1] + d[1] / 2),
                    p[2] + d[2] / 2,
                )
            )
    return out


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def outline(boxes):
    """Convex hull (K, 2) of the boxes' corners, counter-clockwise."""
    pts = np.array(
        [
            c
            for _, (x0, y0), (x1, y1), _ in boxes
            for c in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        ],
        float,
    )
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(ps):
        h = []
        for p in ps:
            while len(h) >= 2 and _cross(h[-1] - h[-2], p - h[-2]) <= 0:
                h.pop()
            h.append(p)
        return h

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def rectangle(x0, y0, x1, y1):
    """A box outline, for robots without a config."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
