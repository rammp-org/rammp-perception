#!/usr/bin/env python3
"""The surround view with the parking zone, rendered offline from a recorded bag (no ROS needed).

  python3 -m rammp_fisheye_depth.offline --bag <bag> --calib <calibration.json> --zipdepth <zipdepth_base.pth>
      --robot <rammp-deployments>/<deployment>/config/robots/<robot> [--masks <dir>] [--fps 5] [--out <dir>]

Per frame: the six fisheyes -> upright pinhole views -> ZipDepth -> metric depth aligned to the reference
camera (fisheye_front_left fitted to the floor, standing in for the scene camera) -> obstacle clearance ->
surround view. Writes <out>/frame_<n>.png and surround.mp4. Needs the rosbags package, OpenCV, PyTorch and
ZipDepth installed.
"""

import argparse
import os
import shutil
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

CAMERAS = [
    "fisheye_front_left",
    "fisheye_front_right",
    "fisheye_side_left",
    "fisheye_side_right",
    "fisheye_rear_left",
    "fisheye_rear_right",
]


def frames(bag, cams, ref, fps, tol=0.025, topic="/{name}/image_raw/compressed"):
    """(stamp, {camera: BGR}) every 1/fps s: each camera's image nearest the reference camera's, within tol."""
    import cv2
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    topics = {topic.format(name=c): c for c in cams}
    buf = {c: deque(maxlen=6) for c in cams}
    pending, last = deque(), None
    with AnyReader(
        [Path(bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)
    ) as r:
        for c, _, raw in r.messages(
            connections=[c for c in r.connections if c.topic in topics]
        ):
            m = r.deserialize(raw, c.msgtype)
            cam, st = (
                topics[c.topic],
                m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
            )
            buf[cam].append((st, m.data))
            if cam == ref and (last is None or st - last >= 1.0 / fps):
                pending.append(st)
                last = st
            while pending and all(buf[k] and buf[k][-1][0] >= pending[0] for k in cams):
                t0 = pending.popleft()
                pick = {
                    k: min(buf[k], key=lambda e, t0=t0: abs(e[0] - t0)) for k in cams
                }
                if all(abs(e[0] - t0) <= tol for e in pick.values()):
                    yield (
                        t0,
                        {
                            k: cv2.imdecode(
                                np.frombuffer(bytes(e[1]), np.uint8), cv2.IMREAD_COLOR
                            )
                            for k, e in pick.items()
                        },
                    )


def odometry(bag, topic="/base/odom"):
    """(stamps, speed m/s, turn rate rad/s) of the bag's odometry."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    out = []
    with AnyReader(
        [Path(bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)
    ) as r:
        for c, _, raw in r.messages(
            connections=[c for c in r.connections if c.topic == topic]
        ):
            m = r.deserialize(raw, c.msgtype)
            tw = m.twist.twist
            out.append(
                (
                    m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                    abs(tw.linear.x),
                    abs(tw.angular.z),
                )
            )
    return np.array(out).reshape(-1, 3)


def depth_colour(result, v, size=(208, 128), max_depth=6.0):
    """A view's aligned depth as a turbo image (near = red, max_depth and beyond = blue; black = unknown)."""
    import cv2

    z = result["depth"].get(v.name)
    if z is None:
        d = np.zeros((size[1], size[0], 3), np.uint8)
        cv2.putText(
            d,
            "not aligned",
            (10, size[1] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
        return d
    zz = cv2.resize(
        np.nan_to_num(z, nan=0.0, posinf=0.0), size, interpolation=cv2.INTER_NEAREST
    )
    d = cv2.applyColorMap(
        np.clip(255 * (1 - np.clip(zz, 0, max_depth) / max_depth), 0, 255).astype(
            np.uint8
        ),
        cv2.COLORMAP_TURBO,
    )
    d[zz <= 0] = 0
    return d


def view_tile(result, v, size=(208, 128)):
    """One view and its aligned depth (turbo, 0-6 m), side by side."""
    import cv2

    im = cv2.resize(result["views"][v.name], size)
    cv2.putText(
        im,
        v.camera.removeprefix("fisheye_"),
        (4, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 0),
        1,
    )
    return np.hstack([im, depth_colour(result, v, size)])


def depth_strip(result, views, size=(208, 128)):
    """The central views and their aligned depth, side by side, one row per camera pair."""
    tiles = [view_tile(result, v, size) for v in views if v.index == 1]
    rows = [
        np.hstack(tiles[i : i + 2])
        if i + 1 < len(tiles)
        else np.hstack([tiles[i], np.zeros_like(tiles[i])])
        for i in range(0, len(tiles), 2)
    ]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bag", required=True)
    ap.add_argument("--calib", required=True, help="fisheye calibration.json")
    ap.add_argument(
        "--zipdepth", required=True, help="ZipDepth checkpoint (zipdepth_base.pth)"
    )
    ap.add_argument(
        "--robot",
        help="rammp-deployments robot config dir (footprint); default: a 1.2 x 0.7 m box",
    )
    ap.add_argument(
        "--masks", help="folder of <camera>.png robot masks for depth (white = keep)"
    )
    ap.add_argument(
        "--bev-masks", help="robot masks for the surround view (default: --masks)"
    )
    ap.add_argument("--reference", default="fisheye_front_left")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument(
        "--half",
        type=float,
        default=3.0,
        help="m from the robot to each edge of the view",
    )
    ap.add_argument(
        "--nominal",
        type=float,
        default=1.0,
        help="m: the zone's size with nothing near",
    )
    ap.add_argument(
        "--self-map",
        help="robot self-map (.npz) to use; without it one is learned from this bag "
        "(frames where odometry shows the robot moving) and saved to <out>/self_map.npz",
    )
    ap.add_argument("--out", default="surround_out")
    a = ap.parse_args()

    import cv2

    from .camera import load_calibration
    from .footprint import chair_boxes, outline, rectangle
    from .obstacles import SelfMap
    from .pipeline import Pipeline
    from .zipdepth import ZipDepth

    os.makedirs(a.out, exist_ok=True)
    cams = None
    boxes = chair_boxes(a.robot) if a.robot else []
    poly = outline(boxes) if boxes else rectangle(-0.4, -0.35, 0.8, 0.35)

    def read_masks(d):
        return {
            c: cv2.imread(os.path.join(d, f"{c}.png"), cv2.IMREAD_GRAYSCALE)
            for c in CAMERAS
            if d and os.path.exists(os.path.join(d, f"{c}.png"))
        }

    masks, bev_masks = (
        read_masks(a.masks),
        read_masks(a.bev_masks) if a.bev_masks else None,
    )
    net = ZipDepth(a.zipdepth)
    pipe, measured = None, []
    for k, (st, images) in enumerate(frames(a.bag, CAMERAS, a.reference, a.fps)):
        if a.max_frames and k >= a.max_frames:
            break
        if pipe is None:
            h, w = next(iter(images.values())).shape[:2]
            cams = load_calibration(a.calib, size=(w, h))
            masks = {
                c: cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                for c, m in masks.items()
            }
            if bev_masks is not None:
                bev_masks = {
                    c: cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    for c, m in bev_masks.items()
                }
            pipe = Pipeline(
                cams,
                net,
                poly,
                boxes,
                masks,
                a.reference,
                half=a.half,
                nominal=a.nominal,
                bev_masks=bev_masks,
            )
        m = pipe.measure(images)
        strip = depth_strip(m, pipe.views)
        measured.append(
            (
                st,
                m["points"],
                np.clip(m["floor"], 0, 255).astype(np.uint8),
                m["wsum"],
                strip,
                len(m["depth"]),
            )
        )
        print(
            f"measured frame {k}  aligned {len(m['depth'])}/{len(pipe.views)}",
            flush=True,
        )
    if pipe is None:
        raise SystemExit("no frame with every camera in the bag")

    # the robot's own parts: obstacle points that stay put in base_link while it drives
    if a.self_map:
        self_map = SelfMap.load(a.self_map)
    else:
        odo = odometry(a.bag)
        self_map = SelfMap(outline=pipe.outline)
        for st, pts, *_ in measured:
            if len(odo):
                i = int(np.argmin(np.abs(odo[:, 0] - st)))
                if odo[i, 1] > 0.05 or odo[i, 2] > 0.1:
                    self_map.update(pipe.zones.obstacle_points(pts))
        self_map.save(os.path.join(a.out, "self_map.npz"))
        print(
            f"self-map from {self_map.frames} moving frames: {int(self_map.mask().sum())} robot cells"
        )

    paths = []
    for k, (st, pts, floor, wsum, strip, linked) in enumerate(measured):
        res = pipe.finish(
            {"points": pts, "floor": floor.astype(np.float32), "wsum": wsum}, self_map
        )
        bev = res["bev"]
        scale = bev.shape[0] / strip.shape[0]
        strip_r = cv2.resize(strip, (int(strip.shape[1] * scale), bev.shape[0]))
        frame = np.hstack([bev, strip_r])
        cv2.putText(
            frame,
            f"t {st:.1f}  aligned views {linked}/{len(pipe.views)}  nearest {res['clearance'].min():.2f} m",
            (8, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        p = os.path.join(a.out, f"frame_{k:04d}.png")
        cv2.imwrite(p, frame)
        paths.append(p)
        print(f"frame {k}  nearest {res['clearance'].min():.2f} m", flush=True)
    if shutil.which("ffmpeg") and len(paths) > 1:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                f"{a.fps:g}",
                "-i",
                os.path.join(a.out, "frame_%04d.png"),
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                os.path.join(a.out, "surround.mp4"),
            ],
            check=False,
        )
    print(f"{len(paths)} frames -> {a.out}")


if __name__ == "__main__":
    main()
