#!/usr/bin/env python3
"""The fisheye depth pipeline live: the six fisheyes' compressed images in; metric depth, obstacle clearance
and the surround view out, at `rate` Hz (frames are dropped when processing is slower).

Publishes, all in base_link:
  /fisheye_depth/surround/compressed      sensor_msgs/CompressedImage: the surround view with the zone
  /fisheye_depth/zone                     visualization_msgs/MarkerArray: the zone edge, coloured by distance
  /fisheye_depth/obstacles                sensor_msgs/PointCloud2: the obstacle points the zones come from
  /fisheye_depth/<camera>/depth/compressed  the central view's depth (turbo: red near, blue 6 m+, black unknown)
  /fisheye_depth/<camera>/view/compressed   the upright pinhole view it came from
  /fisheye_depth/nearest                  std_msgs/Float32: the nearest clearance, m
  /fisheye_depth/clearance                std_msgs/Float32MultiArray: clearance per sector (sectors about the
                                          outline centre, from -pi, counter-clockwise)

Parameters: calibration (calibration.json), zipdepth (checkpoint), masks / bev_masks (folders of <camera>.png),
robot (rammp-deployments robot config: the outline), self_map (.npz; empty = learn it while /base/odom shows
the robot moving), rate, views (per camera: 1, 2 or 3; fewer is faster), sweeps, reference_camera,
image_topic (with {name}), publish_views (every views_every-th frame), decode_scale (1, 2, 4), gpu_surround,
align ("background": the full alignment in a worker thread every align_period s, frames use its latest
result; or "every_frame").
pipelined (zones, drawing and publishing of one frame run in a second thread while the next frame's depth
runs: a higher rate for the same delay). Every 20 frames it logs the rate, ms per stage, and the delay from
capture to published (since_capture).
The reference is the floor fit of reference_camera's central view until the scene camera's depth is wired in.
"""

import os
import threading
import time

import numpy as np

# views per camera -> (yaws about the fisheye's axis, deg; horizontal field of view, deg). Fewer views is
# faster: the alignment and most of the frame scale with the view count. With one view per camera the views
# barely overlap, so each is scaled by its own floor where nothing links it.
VIEWS = {1: ((0.0,), 120.0), 2: ((-40.0, 40.0), 110.0), 3: ((-50.0, 0.0, 50.0), 100.0)}

# decode_scale -> OpenCV flag: JPEGs decoded straight at 1/2 or 1/4 size, far cheaper than full size and
# still finer than the views need (a 416 px, 120 deg view from a 640 px wide fisheye).
DECODE = {
    1: 1,
    2: 17,
    4: 33,
}  # cv2.IMREAD_COLOR, IMREAD_REDUCED_COLOR_2, IMREAD_REDUCED_COLOR_4

CAMERAS = [
    "fisheye_front_left",
    "fisheye_front_right",
    "fisheye_side_left",
    "fisheye_side_right",
    "fisheye_rear_left",
    "fisheye_rear_right",
]


def main():  # noqa: C901 - one node, laid out in order
    import cv2
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, PointCloud2
    from std_msgs.msg import Float32, Float32MultiArray, Header
    from visualization_msgs.msg import Marker, MarkerArray

    from builtin_interfaces.msg import Time

    from . import cdr
    from .bev import zone_colour, zone_edge
    from .camera import load_calibration
    from .footprint import chair_boxes, outline, rectangle
    from .obstacles import SelfMap
    from .offline import depth_colour
    from .pipeline import Pipeline
    from .zipdepth import TrtZipDepth, ZipDepth

    rclpy.init()
    node = rclpy.create_node("fisheye_depth")
    p = {
        k: node.declare_parameter(k, v).value
        for k, v in {
            "calibration": "",
            "zipdepth": "",
            "engine": "",
            "masks": "",
            "bev_masks": "",
            "robot": "",
            "self_map": "",
            "rate": 5.0,
            "sweeps": 0,
            "views": 1,
            "decode_scale": 2,
            "gpu_surround": True,
            "views_every": 5,
            "align": "background",
            "align_period": 1.0,
            "pipelined": False,
            "reference_camera": "fisheye_front_left",
            "fp16": True,
            "image_topic": "/{name}/image_raw/compressed",
            "odom_topic": "/base/odom",
            "publish_views": True,
            "nominal": 1.0,
            "half": 3.0,
            "res": 0.01,
            "max_skew": 0.1,
            "base_frame": "base_link",
        }.items()
    }
    log = node.get_logger()
    if not p["calibration"] or not (p["zipdepth"] or p["engine"]):
        raise SystemExit(
            "set the calibration parameter, and zipdepth (checkpoint) or engine (TensorRT)"
        )

    def read_masks(d):
        return {
            c: cv2.imread(os.path.join(d, f"{c}.png"), cv2.IMREAD_GRAYSCALE)
            for c in CAMERAS
            if d and os.path.exists(os.path.join(d, f"{c}.png"))
        }

    boxes = chair_boxes(p["robot"]) if p["robot"] else []
    poly = outline(boxes) if boxes else rectangle(-0.4, -0.35, 0.8, 0.35)
    masks_raw, bev_masks_raw = (
        read_masks(p["masks"]),
        read_masks(p["bev_masks"]) if p["bev_masks"] else None,
    )
    net = None
    if p["engine"]:
        try:
            net = TrtZipDepth(p["engine"])
            log.info(f"ZipDepth on TensorRT: {p['engine']}, input {net.shape}")
        except (
            Exception
        ) as e:  # no tensorrt in the image, or an engine from another TensorRT
            if not p["zipdepth"]:
                raise
            log.warn(
                f"TensorRT engine unusable ({type(e).__name__}: {e}); using PyTorch"
            )
    if net is None:
        net = ZipDepth(p["zipdepth"], fp16=p["fp16"])
    self_map = SelfMap.load(p["self_map"]) if p["self_map"] else SelfMap(outline=poly)
    learn_self = not p["self_map"]
    log.info(
        f"ZipDepth ready; outline {len(poly)} corners; self-map {'from ' + p['self_map'] if p['self_map'] else 'learned while moving'}"
    )

    latest, lock = {}, threading.Lock()
    moving = {"until": 0.0}

    def on_image(cam):
        # raw: the serialized message; only its stamp is read here (see cdr.py), the JPEG when it is used
        def f(buf):
            sec, nsec = cdr.stamp(buf)
            with lock:
                latest[cam] = (sec + nsec * 1e-9, buf)

        return f

    for c in CAMERAS:
        node.create_subscription(
            CompressedImage,
            p["image_topic"].format(name=c),
            on_image(c),
            qos_profile_sensor_data,
            raw=True,
        )

    def on_odom(msg):
        tw = msg.twist.twist
        if abs(tw.linear.x) > 0.05 or abs(tw.angular.z) > 0.1:
            moving["until"] = time.monotonic() + 0.5

    node.create_subscription(Odometry, p["odom_topic"], on_odom, 20)
    pub_view = node.create_publisher(
        CompressedImage, "/fisheye_depth/surround/compressed", 2
    )
    pub_zone = node.create_publisher(MarkerArray, "/fisheye_depth/zone", 2)
    pub_pts = node.create_publisher(PointCloud2, "/fisheye_depth/obstacles", 2)
    pub_near = node.create_publisher(Float32, "/fisheye_depth/nearest", 2)
    pub_clear = node.create_publisher(Float32MultiArray, "/fisheye_depth/clearance", 2)
    pub_cam = {
        c: node.create_publisher(
            CompressedImage, f"/fisheye_depth/{c}/depth/compressed", 2
        )
        for c in CAMERAS
    }
    pub_vw = {
        c: node.create_publisher(
            CompressedImage, f"/fisheye_depth/{c}/view/compressed", 2
        )
        for c in CAMERAS
    }

    state = {"pipe": None, "n": 0, "t": [], "last_warn": 0.0}

    def zone_markers(header, pipe):
        edge, _, c, _, _ = zone_edge(pipe.outline, pipe.zones, p["nominal"])
        m = Marker(
            header=header, ns="zone", id=0, type=Marker.LINE_STRIP, action=Marker.ADD
        )
        m.scale.x = 0.04
        m.pose.orientation.w = 1.0
        z = pipe.floor_z + 0.02
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA

        for k in list(range(len(edge))) + [0]:
            m.points.append(Point(x=float(edge[k, 0]), y=float(edge[k, 1]), z=z))
            b, g, r = (
                zone_colour(pipe.zones.clearance[k])
                if pipe.zones.clearance[k] < p["nominal"]
                else (200, 200, 200)
            )
            m.colors.append(ColorRGBA(r=r / 255, g=g / 255, b=b / 255, a=1.0))
        o = Marker(
            header=header, ns="outline", id=1, type=Marker.LINE_STRIP, action=Marker.ADD
        )
        o.scale.x = 0.02
        o.pose.orientation.w = 1.0
        o.color.r, o.color.g, o.color.b, o.color.a = 0.6, 0.6, 0.65, 1.0
        for x, y in list(pipe.outline) + [pipe.outline[0]]:
            o.points.append(Point(x=float(x), y=float(y), z=z))
        return MarkerArray(markers=[m, o])

    from sensor_msgs.msg import PointField

    def cloud_xyz(header, pts):
        """PointCloud2 (x, y, z float32) straight from the array's bytes: sensor_msgs_py packs point by point
        in Python, far too slow on the Jetson for tens of thousands of points."""
        pts = np.ascontiguousarray(pts, np.float32).reshape(-1, 3)
        fields = [
            PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1)
            for k, n in enumerate("xyz")
        ]
        return PointCloud2(
            header=header,
            height=1,
            width=len(pts),
            fields=fields,
            is_bigendian=False,
            point_step=12,
            row_step=12 * len(pts),
            data=pts.tobytes(),
            is_dense=True,
        )

    def jpeg(header, img, q=85):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        return (
            CompressedImage(header=header, format="jpeg", data=buf.tobytes())
            if ok
            else None
        )

    from concurrent.futures import ThreadPoolExecutor

    decoder = ThreadPoolExecutor(len(CAMERAS), thread_name_prefix="decode")

    def step():
        with lock:
            got = dict(latest)
        if len(got) < len(CAMERAS):
            if time.monotonic() - state["last_warn"] > 5:
                log.warn(f"waiting for {', '.join(c for c in CAMERAS if c not in got)}")
                state["last_warn"] = time.monotonic()
            return
        stamps = [v[0] for v in got.values()]
        if max(stamps) - min(stamps) > p["max_skew"]:
            return  # a camera is behind; the next tick has a matching set
        t0 = time.monotonic()
        t_dec0 = time.monotonic()
        # one thread per camera: cv2.imdecode releases the GIL, so six decodes take about one's time
        names = list(got)
        images = dict(
            zip(
                names,
                decoder.map(
                    lambda buf: cv2.imdecode(
                        np.frombuffer(cdr.compressed_image(buf)[4], np.uint8),
                        DECODE[p["decode_scale"]],
                    ),
                    [got[c][1] for c in names],
                ),
                strict=True,
            )
        )
        t_dec = time.monotonic() - t_dec0
        if state["pipe"] is None:
            h, w = images[CAMERAS[0]].shape[:2]
            cams = load_calibration(p["calibration"], size=(w, h))
            masks = {
                c: cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                for c, m in masks_raw.items()
            }
            bevm = (
                None
                if bev_masks_raw is None
                else {
                    c: cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    for c, m in bev_masks_raw.items()
                }
            )
            state["pipe"] = Pipeline(
                cams,
                net,
                poly,
                boxes,
                masks,
                p["reference_camera"],
                nominal=p["nominal"],
                half=p["half"],
                res=p["res"],
                bev_masks=bevm,
                sweeps=p["sweeps"],
                device="cuda" if p["gpu_surround"] else None,
                align=p["align"],
                align_period=p["align_period"],
                yaws=VIEWS[p["views"]][0],
                hfov=VIEWS[p["views"]][1],
            )
            log.info(f"pipeline for {w}x{h} images, {len(state['pipe'].views)} views")
        pipe = state["pipe"]
        meas = pipe.measure(images)
        meas["info"].setdefault("timing", {})["decode"] = t_dec
        job = (pipe, meas, got, t0, time.monotonic() < moving["until"])
        if p["pipelined"]:
            handoff.put(job)  # waits while the previous frame is still being finished
        else:
            finish(*job)

    def finish(pipe, meas, got, t0, moving_now):
        """The second half of a frame: zones, the surround view, publishing. With pipelined, it runs in its
        own thread while the next frame's decode and depth run."""
        if learn_self and moving_now:
            self_map.update(pipe.zones.obstacle_points(meas["points"]))
        use = self_map if (not learn_self or self_map.frames >= 30) else None
        res = pipe.finish(meas, use)
        t_pub = time.monotonic()
        sec, nsec = cdr.stamp(
            max(got.values(), key=lambda v: v[0])[1]
        )  # the newest image's
        header = Header(stamp=Time(sec=sec, nanosec=nsec), frame_id=p["base_frame"])
        tm = meas["info"].setdefault("timing", {})
        msg = jpeg(header, res["bev"])
        if msg:
            pub_view.publish(msg)
        t_a = time.monotonic()
        tm["pub_surround"] = t_a - t_pub
        pub_zone.publish(zone_markers(header, pipe))
        pub_pts.publish(cloud_xyz(header, pipe.zones.points))
        t_b = time.monotonic()
        tm["pub_zone+cloud"] = t_b - t_a
        pub_near.publish(Float32(data=float(res["clearance"].min())))
        pub_clear.publish(Float32MultiArray(data=[float(x) for x in res["clearance"]]))
        if p["publish_views"]:
            # each camera's central view (its depth, and the upright image it came from) every views_every
            # frames, the cameras staggered so no one frame encodes them all
            every = max(1, p["views_every"])
            for k, v in enumerate(pipe.central_views().values()):
                if v.camera in pub_cam and (state["n"] + k) % every == 0:
                    m = jpeg(header, depth_colour(meas, v, (v.width, v.height)), 85)
                    if m:
                        pub_cam[v.camera].publish(m)
                    m = jpeg(header, meas["views"][v.name], 80)
                    if m:
                        pub_vw[v.camera].publish(m)
        now = time.monotonic()
        tm["pub_views"] = now - t_b
        state["t"].append(now)  # finish times: the frame rate
        stages = state.setdefault("stages", {})
        for k, v in meas["info"].get("timing", {}).items():
            stages.setdefault(k, []).append(v)
        stages.setdefault("frame", []).append(now - t0)  # decode to published
        stages.setdefault("since_capture", []).append(time.time() - (sec + nsec * 1e-9))
        state["n"] += 1
        if state["n"] % 20 == 0:
            t = np.diff(state["t"][-21:]).mean() if len(state["t"]) > 20 else now - t0
            log.info(
                f"{state['n']} frames: {1 / t:.1f} Hz, aligned "
                f"{len(meas['depth'])}/{len(pipe.views)}, nearest {res['clearance'].min():.2f} m"
                + (f", self-map {self_map.frames} moving frames" if learn_self else "")
            )
            log.info(
                "stages (ms, last 20): "
                + ", ".join(
                    f"{k} {1000 * np.mean(v[-20:]):.0f}" for k, v in stages.items()
                )
            )

    stop = threading.Event()

    def worker():
        period = 1.0 / max(p["rate"], 0.1)
        while not stop.is_set() and rclpy.ok():
            t = time.monotonic()
            try:
                step()
            except Exception as e:  # keep the node up; the next frame may work
                if stop.is_set() or not rclpy.ok():
                    break  # shutting down: the publishers' context is gone
                log.error(f"frame failed: {type(e).__name__}: {e}")
            stop.wait(max(0.0, period - (time.monotonic() - t)))

    import queue

    handoff = queue.Queue(maxsize=1)

    def finisher():
        while not stop.is_set() and rclpy.ok():
            try:
                job = handoff.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                finish(*job)
            except Exception as e:
                if stop.is_set() or not rclpy.ok():
                    break
                log.error(f"frame failed: {type(e).__name__}: {e}")

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    th2 = threading.Thread(target=finisher, daemon=True)
    th2.start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        th.join(timeout=5)
        th2.join(timeout=5)
        if learn_self and self_map.frames:
            path = os.path.join(os.environ.get("HOME", "/tmp"), "fisheye_self_map.npz")
            self_map.save(path)
            log.info(f"self-map from {self_map.frames} moving frames saved to {path}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
