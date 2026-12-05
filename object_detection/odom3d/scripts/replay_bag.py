#!/usr/bin/env python3
"""Replay odom3d's tracker on a recorded bag, without ROS, the way the node runs it: update() per raw detection
message (its depth frame, the camera pose odom <- optical from TF at its stamp), render() per colour frame. Writes a
3-panel video (raw detections | odom3d live, as recorded in the bag | this replay) and summary.json (ids per label,
boxes per frame), so a change to core.py can be checked against the live run on the same data.

  uv run --with rosbags --with numpy --with scipy --with opencv-python-headless --with pyyaml \
      python object_detection/odom3d/scripts/replay_bag.py <bag> object_detection/odom3d/rammp_odom3d/rammp_odom3d <out>
      [--params "{table_source: detector}"] [--msgs <rammp-interfaces-ros2 checkout>]

<src> is a directory with core.py and node.py (node.py only for its LABEL_KINDS), e.g. this package or an older
version from `git show <commit>:.../core.py`. The bag needs what scripts/record_bag.sh records (feature/24-odom3d-record-bag).
--msgs registers the .msg files under a directory (<pkg>/msg/<Name>.msg), for sqlite3 (.db3) bags, which carry no
message definitions (the feeding engine's bags, /srv/rammp_feeding/runs/bags); an MCAP bag carries its own.
"""

import argparse
import ast
import collections
import importlib.util
import json
import os
import sys
from pathlib import Path
import cv2
import yaml
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.spatial.transform import Rotation as Rot, Slerp

ap = argparse.ArgumentParser()
ap.add_argument("bag")
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--params", default="")
ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument(
    "--msgs",
    default="",
    help="directory of <pkg>/msg/*.msg to register (for .db3 bags)",
)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
src = os.path.abspath(a.src)
sys.path.insert(0, os.path.dirname(src))
core = importlib.import_module(
    os.path.basename(src) + ".core"
)  # as a package: the core may import its siblings
tree = ast.parse(open(f"{a.src}/node.py").read())
LABEL_KINDS = next(
    ast.literal_eval(n.value)
    for n in tree.body
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LABEL_KINDS"
)
params = yaml.safe_load(a.params) if a.params else {}
DEPTH_SLOP = 0.005


def st(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def mat(tr):
    M = np.eye(4)
    q = tr.rotation
    M[:3, :3] = Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    M[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
    return M


def typestore():
    """Humble's types, plus every <pkg>/msg/<Name>.msg under --msgs."""
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    ts = get_typestore(Stores.ROS2_HUMBLE)
    if a.msgs:
        types = {}
        for f in sorted(Path(a.msgs).rglob("msg/*.msg")):
            types.update(
                get_types_from_msg(
                    f.read_text(), f"{f.parent.parent.name}/msg/{f.stem}"
                )
            )
        ts.register(types)
    return ts


with AnyReader([Path(a.bag)], default_typestore=typestore()) as r:
    C = {c.topic: c for c in r.connections}
    # TF: static tree + odom <- base_link over time
    static, odom = {}, []
    for c, _, b in r.messages(connections=[C["/tf_static"], C["/tf"]]):
        for tr in r.deserialize(b, c.msgtype).transforms:
            if c.topic == "/tf_static":
                static[tr.child_frame_id] = (tr.header.frame_id, mat(tr.transform))
            elif tr.child_frame_id == "base_link" and tr.header.frame_id == "odom":
                odom.append((st(tr.header), mat(tr.transform)))
    odom.sort(key=lambda x: x[0])
    ot = np.array([o[0] for o in odom])
    slerp = Slerp(ot, Rot.from_matrix([o[1][:3, :3] for o in odom]))
    op = np.array([o[1][:3, 3] for o in odom])

    def chain(frame):
        M, c = np.eye(4), frame
        while c != "base_link":
            p, E = static[c]
            M = E @ M
            c = p
        return M

    def T_odom_cam(t, frame):
        tt = float(np.clip(t, ot[0], ot[-1]))
        M = np.eye(4)
        M[:3, :3] = slerp([tt]).as_matrix()[0]
        M[:3, 3] = [np.interp(tt, ot, op[:, k]) for k in range(3)]
        return M @ chain(frame)

    # everything else, in stamp order
    topics = [
        "/perception/object_detections_raw",
        "/perception/object_detections",
        "/scene_camera/color/camera_info",
        "/scene_camera/color/image_raw",
        "/scene_camera/depth/image_rect_raw",
    ]
    ev = []
    for c, t, b in r.messages(connections=[C[x] for x in topics]):
        m = r.deserialize(b, c.msgtype)
        ev.append((st(m.header), topics.index(c.topic), c.topic, m))
ev.sort(
    key=lambda e: (e[0], -e[1])
)  # same stamp: depth/image before detections and camera_info
depths, images, live = collections.OrderedDict(), {}, {}
for t, _, topic, m in ev:
    if topic.endswith("image_raw") and "color" in topic:
        images[t] = m
    elif topic == "/perception/object_detections":
        live[t] = m


def depth_mm(m):
    return np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width]


def bgr(m):
    im = (
        np.frombuffer(m.data, np.uint8)
        .reshape(m.height, m.step)[:, : m.width * 3]
        .reshape(m.height, m.width, 3)
    )
    return im[..., ::-1].copy() if m.encoding.lower() == "rgb8" else im.copy()


tracker, last_raw, frames = None, None, []
W = H = None


def palette(k):
    return tuple(
        int(v)
        for v in (
            np.array(cv2.applyColorMap(np.uint8([[(k * 47) % 255]]), cv2.COLORMAP_HSV))[
                0, 0
            ]
        )
    )


def draw(im, objs, title, raw=False):
    im = im.copy()
    for o in objs:
        b = [int(v) for v in o["box"]]
        if not any(b):
            continue
        col = (200, 200, 200) if raw else palette(hash(o["id"]) % 997)
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), col, 1 if raw else 2)
        txt = f"{o['label']} {o['score']:.2f}" if raw else o["id"]
        cv2.putText(
            im,
            txt,
            (b[0] + 2, max(12, b[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            im,
            txt,
            (b[0] + 2, max(12, b[1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            col,
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(
        im,
        title,
        (5, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return im


vw, ids_replay, ids_live, vis_replay, vis_live, n = (
    None,
    collections.Counter(),
    collections.Counter(),
    [],
    [],
    0,
)
for t, _, topic, m in ev:
    if topic.endswith("depth/image_rect_raw"):
        depths[t] = m
        while len(depths) > 30:
            depths.popitem(last=False)
        continue
    if topic == "/perception/object_detections_raw":
        last_raw = (t, m)
        if tracker is None:
            continue
        k = min(depths, key=lambda s: abs(s - t), default=None)
        D = depth_mm(depths[k]) if k is not None and abs(k - t) <= DEPTH_SLOP else None
        li = (
            np.frombuffer(m.label_image.data, np.uint16).reshape(
                m.label_image.height, m.label_image.step // 2
            )[:, : m.label_image.width]
            if m.label_image.height
            else None
        )
        dets = []
        for o in m.objects:
            kind = LABEL_KINDS.get(o.perception_class)
            if kind is None or o.state != 0 or not any(o.box):
                continue
            box = np.array(o.box, float)
            mask = (
                (lambda li=li, i=o.mask_id: li == i)
                if (li is not None and o.mask_id)
                else None
            )
            if mask is None:

                def mask(b=box):
                    mm = np.zeros((H, W), bool)
                    w, h = b[2] - b[0], b[3] - b[1]
                    mm[
                        int(b[1] + 0.2 * h) : int(b[3] - 0.2 * h) + 1,
                        int(b[0] + 0.2 * w) : int(b[2] - 0.2 * w) + 1,
                    ] = True
                    return mm

            dets.append(dict(kind=kind, score=float(o.score), box=box, mask=mask))
        tracker.update(t, T_odom_cam(t, m.header.frame_id), D, dets)
    elif topic == "/scene_camera/color/camera_info":
        if tracker is None:
            W, H = m.width, m.height
            tracker = core.Odom3DTracker(np.array(m.k).reshape(3, 3), W, H, params)
        k = min(depths, key=lambda s: abs(s - t), default=None)
        D = depth_mm(depths[k]) if k is not None and abs(k - t) <= DEPTH_SLOP else None
        objs = tracker.render(t, T_odom_cam(t, m.header.frame_id), D, False)
        rep = [
            dict(
                id=f"{o['label'].replace(' ', '_')}_{o['tid']}",
                box=o["box"] if o["state"] == "visible" else np.zeros(4),
                label=o["label"],
                score=o["score"],
            )
            for o in objs
        ]
        lv = live.get(t)
        lvo = [
            dict(id=o.instance_id, box=o.box, label=o.perception_class, score=o.score)
            for o in (lv.objects if lv else [])
        ]
        for o in rep:
            ids_replay[o["id"]] += 1
        for o in lvo:
            ids_live[o["id"]] += 1
        vis_replay.append(sum(any(o["box"]) for o in rep))
        vis_live.append(sum(any(o["box"]) for o in lvo))
        img = images.get(t)
        if img is None:
            continue
        im = bgr(img)
        raw = (
            []
            if last_raw is None or t - last_raw[0] > 0.3
            else [
                dict(id="", box=o.box, label=o.perception_class, score=o.score)
                for o in last_raw[1].objects
            ]
        )
        panel = np.hstack(
            [
                draw(im, raw, f"raw detections ({len(raw)})", raw=True),
                draw(im, lvo, f"odom3d live ({len(lvo)})"),
                draw(im, rep, f"odom3d replay ({len(rep)})"),
            ]
        )
        if vw is None:
            vw = cv2.VideoWriter(
                f"{a.out}/replay.mp4",
                cv2.VideoWriter_fourcc(*"mp4v"),
                15,
                (panel.shape[1], panel.shape[0]),
            )
        vw.write(panel)
        n += 1
        if n in (100, 400, 800, 1200):
            cv2.imwrite(f"{a.out}/frame_{n:04d}.jpg", panel)
        if a.max_frames and n >= a.max_frames:
            break
vw.release()
summ = {
    "frames": n,
    "ids_live": dict(ids_live.most_common()),
    "ids_replay": dict(ids_replay.most_common()),
    "mean_visible_live": float(np.mean(vis_live)),
    "mean_visible_replay": float(np.mean(vis_replay)),
}
json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1)
print(f"{n} frames -> {a.out}/replay.mp4")
print(
    f"live:   {len(ids_live)} ids, {summ['mean_visible_live']:.2f} boxes/frame  {dict(ids_live.most_common(12))}"
)
print(
    f"replay: {len(ids_replay)} ids, {summ['mean_visible_replay']:.2f} boxes/frame  {dict(ids_replay.most_common(12))}"
)
