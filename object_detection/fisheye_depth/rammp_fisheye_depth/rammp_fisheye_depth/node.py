#!/usr/bin/env python3
"""The fisheye depth pipeline live: the six fisheyes' compressed images in; metric depth, obstacle clearance
and the surround view out, at `rate` Hz (frames are dropped when processing is slower).

Publishes, all in base_link:
  /fisheye_depth/surround/compressed      sensor_msgs/CompressedImage: the surround view with the zone
  /fisheye_depth/zone                     visualization_msgs/MarkerArray: the zone edge, coloured by distance
  /fisheye_depth/obstacles                sensor_msgs/PointCloud2: the obstacle points the zones come from
  /fisheye_depth/<camera>/depth/compressed  the central view's depth (turbo: red near, blue 6 m+, black unknown)
  /fisheye_depth/<camera>/view/compressed   the upright pinhole view it came from
  /fisheye_depth/<camera>/depth/image     sensor_msgs/Image 16UC1: the central view's metric depth, mm (0 =
                                          unknown), every frame (publish_depth), in frame <camera>_depth_view
  /fisheye_depth/<camera>/depth/camera_info  its pinhole intrinsics (no distortion); <camera>_depth_view (an
                                          upright view at the fisheye's centre) is on /tf_static
  /fisheye_depth/nearest                  std_msgs/Float32: the nearest clearance, m; NaN = nothing seen: unknown,
                                          treat as blocked (a check like nearest < limit is false for NaN)
  /fisheye_depth/clearance                std_msgs/Float32MultiArray: clearance per sector (sectors about the
                                          outline centre, from -pi, counter-clockwise); NaN = unknown, as above

Parameters: calibration (calibration.json; the node exits at start without it), zipdepth (checkpoint), masks /
bev_masks (folders of <camera>.png), robot (rammp-deployments robot config: the outline), self_map (.npz: the
robot's own parts, learned offline), learn_self_map (learn the self-map while /base/odom shows the robot moving
and save it to $HOME on exit, for committing as the robot's self_map: driving in the open, never in normal use,
where a wall that stays beside the moving chair would be learned as robot), engine_cache (TensorRT engines: one
built there in a background thread on first start while PyTorch runs, then switched to), rate, views (per camera: 1, 2 or 3; fewer is faster), sweeps, reference_camera,
image_topic (with {name}), publish_views (every views_every-th frame), decode_scale (1, 2, 4), gpu_surround,
align ("background": the full alignment in a worker thread every align_period s, frames use its latest
result; or "every_frame").
pipelined (zones, drawing and publishing of one frame run in a second thread while the next frame's depth
runs: a higher rate for the same delay). Every 20 frames it logs the rate, ms per stage, and the delay from
capture to published (since_capture).

Metric scale: the scene camera's stereo depth (scene_depth_topic, its camera_info, and its mount from TF:
base_frame <- the depth image's frame_id). Its points, taken within scene_max_skew s of the fisheyes and
moved by the chair's motion between the two stamps (odom_frame on TF), give the floor's height and scale
every view whose floor they reach (scene_points "floor"; "all" uses every point, scene.py); the other views
are linked to those, or scaled by their own floor. The OAK stamps its depth ~0.1 s before it arrives, so
the depth matching the newest fisheye set has not arrived yet; the newest one before it is used.
floor_auto (default): the floor's height in base_frame measured by the scene camera at start-up (the median
over floor_frames depth frames, searched within 0.3 m of floor_z); floor_z (m) itself if it sees no floor
within floor_wait s, or with floor_auto false. Without scene
depth (scene_depth_topic "", or none arriving) the reference is the floor fit of reference_camera's central
view, as before.
"""

import array
import collections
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


def quat_matrix(x, y, z, w):
    """Unit quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def where(e):
    """The innermost file:line of an exception, for a one-line log."""
    import traceback

    f = traceback.extract_tb(e.__traceback__)[-1]
    return f"{os.path.basename(f.filename)}:{f.lineno} ({f.name})"


def main():  # noqa: C901 - one node, laid out in order
    import cv2
    import rclpy
    import rclpy.time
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
    from .scene import SceneDepth, floor_height
    from .zipdepth import TrtZipDepth, ZipDepth

    rclpy.init()
    node = rclpy.create_node("fisheye_depth")
    p = {
        k: node.declare_parameter(k, v).value
        for k, v in {
            "calibration": "",
            # the image bakes the checkpoint in and names it in ZIPDEPTH_CHECKPOINT
            "zipdepth": os.environ.get("ZIPDEPTH_CHECKPOINT", ""),
            "engine": "",
            "engine_cache": "",
            "masks": "",
            "bev_masks": "",
            "robot": "",
            "self_map": "",
            "learn_self_map": False,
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
            "publish_depth": True,
            "nominal": 1.0,
            "half": 3.0,
            "res": 0.01,
            "max_skew": 0.1,
            "base_frame": "base_link",
            "scene_depth_topic": "/scene_camera/depth/image_rect_raw",
            "scene_info_topic": "/scene_camera/color/camera_info",
            "scene_max_skew": 0.25,
            "scene_stride": 2,
            "scene_points": "floor",
            "odom_frame": "odom",
            "floor_auto": True,
            "floor_z": 0.0,
            "floor_frames": 10,
            "floor_wait": 10.0,
        }.items()
    }
    log = node.get_logger()
    if not p["calibration"] or not (p["zipdepth"] or p["engine"]):
        raise SystemExit(
            "set the calibration parameter, and zipdepth (checkpoint) or engine (TensorRT)"
        )
    # fail at start, loudly, rather than run and never publish: a deployment without the robot's fisheye files
    if not os.path.isfile(p["calibration"]):
        raise SystemExit(
            f"no fisheye calibration at {p['calibration']}: the robot's config needs fisheye/calibration.json "
            "(rammp-suite-software calibration/fisheye)"
        )
    for key in ("masks", "bev_masks"):
        if p[key] and not os.path.isdir(p[key]):
            log.warn(f"{key}: no folder {p[key]}; the robot's own parts are not masked")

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
    engine = p["engine"]
    # a TensorRT net built in the background, for the frame worker to switch to, and its build thread
    upgrade = {"net": None, "thread": None}
    build_in_background = False
    if not engine and p["engine_cache"] and p["zipdepth"]:
        # the engine for this checkpoint, TensorRT and batch from the cache volume: loaded now if it is there;
        # built otherwise (once, a few minutes) in a daemon thread while PyTorch runs, so frames are published
        # meanwhile and a stop during the build is not held up by it
        try:
            from .engine import engine_path

            batch = len(CAMERAS) * len(VIEWS[p["views"]][0])
            cached = engine_path(p["engine_cache"], p["zipdepth"], batch, 256, 416)
            if os.path.exists(cached):
                engine = cached
            else:
                build_in_background = True
        except Exception as e:  # no TensorRT in the image: PyTorch
            log.warn(
                f"no TensorRT engine ({type(e).__name__}: {e} at {where(e)}); using PyTorch"
            )
    if engine:
        try:
            net = TrtZipDepth(engine)
            log.info(f"ZipDepth on TensorRT: {engine}, input {net.shape}")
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
    if build_in_background:

        def build():
            try:
                from .engine import ensure_engine

                path = ensure_engine(
                    p["zipdepth"], p["engine_cache"], batch=batch, log=log.info
                )
                upgrade["net"] = TrtZipDepth(path)
                log.info(f"ZipDepth on TensorRT from the next frame: {path}")
            except Exception as e:  # the build failed: stay on PyTorch
                log.warn(
                    f"TensorRT engine build failed ({type(e).__name__}: {e} at {where(e)}); staying on PyTorch"
                )

        upgrade["thread"] = threading.Thread(
            target=build, daemon=True, name="engine-build"
        )
        upgrade["thread"].start()
    # the robot's own parts: a self-map learned offline (learn_self_map while driving in the open) and loaded;
    # never learned in normal use, where a wall that stays beside the moving chair would be learned as robot
    learn_self = bool(p["learn_self_map"])
    self_map = None
    if p["self_map"] and os.path.isfile(p["self_map"]):
        self_map = SelfMap.load(p["self_map"])
    elif p["self_map"]:
        log.error(
            f"no self-map at {p['self_map']}: robot parts beyond the outline margin may read as obstacles"
        )
    if self_map is None and learn_self:
        self_map = SelfMap(outline=poly)
    log.info(
        f"ZipDepth ready; outline {len(poly)} corners; self-map "
        + (
            f"from {p['self_map']}"
            if self_map is not None and not learn_self
            else "learned while moving (learn_self_map), saved on exit"
            if learn_self
            else "none"
        )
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

    # the scene camera's depth: raw like the fisheyes (a 640x400 uint16 image at 15 Hz), only the stamp read
    # on arrival; its camera_info once; its mount from TF once (static)
    scene = {"info": None, "cam": None, "depth": collections.deque(maxlen=10)}
    floor = {"values": [], "since": None, "z": None}
    if p["scene_depth_topic"]:
        from sensor_msgs.msg import CameraInfo, Image
        from tf2_ros import Buffer, TransformListener

        tf_buffer = Buffer()
        tf_listener = TransformListener(tf_buffer, node)  # noqa: F841 - fills tf_buffer while alive

        def on_scene_depth(buf):
            sec, nsec = cdr.stamp(buf)
            with lock:
                scene["depth"].append((sec + nsec * 1e-9, buf))

        def on_scene_info(msg):
            if scene["info"] is None:
                scene["info"] = msg

        node.create_subscription(
            Image,
            p["scene_depth_topic"],
            on_scene_depth,
            qos_profile_sensor_data,
            raw=True,
        )
        node.create_subscription(
            CameraInfo, p["scene_info_topic"], on_scene_info, qos_profile_sensor_data
        )

    def scene_points(t):
        """The scene camera's depth nearest time t (within scene_max_skew) as (N, 3) points in base_frame,
        or None (no depth yet, too old, no camera_info or no mount on TF yet)."""
        if not p["scene_depth_topic"] or scene["info"] is None:
            return None
        with lock:
            cand = list(scene["depth"])
        if not cand:
            return None
        ts, buf = min(cand, key=lambda d: abs(d[0] - t))
        if abs(ts - t) > p["scene_max_skew"]:
            return None
        # the chair's motion between the depth's stamp and the fisheyes' (base_frame at t <- at ts, through
        # odom_frame); without it, the depth as it is (fine while still)
        motion = None
        try:
            tr = tf_buffer.lookup_transform_full(
                p["base_frame"],
                rclpy.time.Time(seconds=t),
                p["base_frame"],
                rclpy.time.Time(seconds=ts),
                p["odom_frame"],
            ).transform
            motion = np.eye(4)
            motion[:3, :3] = quat_matrix(
                tr.rotation.x, tr.rotation.y, tr.rotation.z, tr.rotation.w
            )
            motion[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
        except Exception:
            pass
        _, _, frame, h, w, enc, step, data = cdr.image(buf)
        if scene["cam"] is None:
            try:
                tr = tf_buffer.lookup_transform(
                    p["base_frame"], frame, rclpy.time.Time()
                ).transform
            except Exception as e:  # TF not there yet: try again next frame
                if time.monotonic() - state["last_warn"] > 5:
                    log.warn(
                        f"scene camera: no TF {p['base_frame']} <- {frame} yet ({e})"
                    )
                    state["last_warn"] = time.monotonic()
                return None
            q, x = tr.rotation, tr.translation
            T = np.eye(4)
            T[:3, :3] = quat_matrix(q.x, q.y, q.z, q.w)
            T[:3, 3] = [x.x, x.y, x.z]
            info = scene["info"]
            scene["cam"] = SceneDepth(
                np.array(info.k).reshape(3, 3), w, h, T, stride=p["scene_stride"]
            )
            log.info(
                f"scene camera depth: {w}x{h} {enc} in {frame}, mount in {p['base_frame']} "
                f"xyz {np.round(T[:3, 3], 3).tolist()}"
            )
        if enc == "16UC1":
            d, scale = np.frombuffer(data, np.uint16).reshape(h, step // 2)[:, :w], 1e-3
        elif enc == "32FC1":
            d, scale = np.frombuffer(data, np.float32).reshape(h, step // 4)[:, :w], 1.0
        else:
            raise ValueError(f"scene depth encoding {enc}: expected 16UC1 or 32FC1")
        pts = scene["cam"].points(d, scale)
        if motion is not None:
            pts = pts @ motion[:3, :3].T + motion[:3, 3]
        return pts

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
    from sensor_msgs.msg import CameraInfo as CameraInfoMsg
    from sensor_msgs.msg import Image as ImageMsg

    pub_dimg = {
        c: node.create_publisher(ImageMsg, f"/fisheye_depth/{c}/depth/image", 2)
        for c in CAMERAS
    }
    pub_dinfo = {
        c: node.create_publisher(
            CameraInfoMsg, f"/fisheye_depth/{c}/depth/camera_info", 2
        )
        for c in CAMERAS
    }
    static_tf = {"sent": False}

    def send_view_frames(pipe):
        """base_frame -> <camera>_depth_view (the central view's optical frame) on /tf_static, once."""
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster

        from .mounts_node import quat_xyzw

        static_tf["broadcaster"] = StaticTransformBroadcaster(node)
        out = []
        for v in pipe.central_views().values():
            T = v.base_from_view
            m = TransformStamped()
            m.header.stamp = node.get_clock().now().to_msg()
            m.header.frame_id, m.child_frame_id = (
                p["base_frame"],
                f"{v.camera}_depth_view",
            )
            (
                m.transform.translation.x,
                m.transform.translation.y,
                m.transform.translation.z,
            ) = (float(x) for x in T[:3, 3])
            q = quat_xyzw(T[:3, :3])
            r = m.transform.rotation
            r.x, r.y, r.z, r.w = (float(x) for x in q)
            out.append(m)
        static_tf["broadcaster"].sendTransform(out)
        static_tf["sent"] = True

    def depth_msgs(stamp, v, z):
        """The view's metric depth (m, nan/inf unknown) as a 16UC1 Image in mm and its CameraInfo."""
        mm = np.nan_to_num(z * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        mm = np.clip(mm, 0, 65535).astype(np.uint16)
        frame = f"{v.camera}_depth_view"
        img = ImageMsg(
            header=Header(stamp=stamp, frame_id=frame),
            height=v.height,
            width=v.width,
            encoding="16UC1",
            is_bigendian=0,
            step=2 * v.width,
            # array('B'): rclpy keeps it as is; bytes or a list it checks element by element (~4 ms an image)
            data=array.array("B", mm.tobytes()),
        )
        K = v.K
        info = CameraInfoMsg(
            header=Header(stamp=stamp, frame_id=frame),
            height=v.height,
            width=v.width,
            distortion_model="plumb_bob",
            d=[0.0] * 5,
            k=K.ravel().tolist(),
            r=np.eye(3).ravel().tolist(),
            p=np.c_[K, np.zeros(3)].ravel().tolist(),
        )
        return img, info

    pub_vw = {
        c: node.create_publisher(
            CompressedImage, f"/fisheye_depth/{c}/view/compressed", 2
        )
        for c in CAMERAS
    }

    state = {
        "pipe": None,
        "n": 0,
        "t": collections.deque(maxlen=21),  # the last finish times: the rate
        "last_warn": 0.0,
        "last_error": ("", 0.0),
        "done": None,  # the newest image stamp of the last set processed
    }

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
            if not pipe.zones.seen[k]:
                b, g, r = (70, 70, 70)  # unknown: no depth reaches this direction
            elif pipe.zones.clearance[k] < p["nominal"]:
                b, g, r = zone_colour(pipe.zones.clearance[k])
            else:
                b, g, r = (200, 200, 200)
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
            # a camera is behind; the next tick usually has a matching set. One that stays behind stops every
            # frame, so say which
            state["skew_since"] = state.get("skew_since") or time.monotonic()
            if (
                time.monotonic() - state["skew_since"] > 1.0
                and time.monotonic() - state["last_warn"] > 5
            ):
                newest = max(stamps)
                late = ", ".join(
                    f"{c} {newest - got[c][0]:.2f} s"
                    for c in CAMERAS
                    if newest - got[c][0] > p["max_skew"]
                )
                log.warn(
                    f"no matching image set: behind the newest by more than max_skew: {late}"
                )
                state["last_warn"] = time.monotonic()
            return
        state["skew_since"] = None
        if state["done"] is not None and max(stamps) <= state["done"]:
            # nothing new since the last set: publish nothing rather than the same clearance again
            if time.monotonic() - state["last_warn"] > 5:
                age = time.time() - max(stamps)
                if age > 1.0:
                    log.warn(
                        f"no new fisheye images for {age:.1f} s: publishing nothing"
                    )
                    state["last_warn"] = time.monotonic()
            return
        state["done"] = max(stamps)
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
        t_scene0 = time.monotonic()
        pts = scene_points(max(stamps))
        t_scene = time.monotonic() - t_scene0
        if state["pipe"] is None and p["floor_auto"] and floor["z"] is None:
            # the floor's height from the scene camera before anything rests on it
            floor["since"] = floor["since"] or time.monotonic()
            fz = None if pts is None else floor_height(pts, p["floor_z"])
            if fz is not None:
                floor["values"].append(fz)
            if len(floor["values"]) >= p["floor_frames"]:
                floor["z"] = float(np.median(floor["values"]))
                log.info(
                    f"floor at z = {floor['z']:+.3f} m in {p['base_frame']}, measured by the scene camera "
                    f"(spread {np.ptp(floor['values']) * 100:.1f} cm over {len(floor['values'])} frames)"
                )
            elif time.monotonic() - floor["since"] > p["floor_wait"]:
                floor["z"] = float(p["floor_z"])
                log.warn(
                    f"the scene camera saw no floor in {p['floor_wait']:.0f} s ({len(floor['values'])} "
                    f"frames): floor_z {floor['z']:+.3f} m"
                )
            else:
                return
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
            floor_z = floor["z"] if p["floor_auto"] else float(p["floor_z"])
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
                floor_z=floor_z,
                scene_points=p["scene_points"],
            )
            log.info(
                f"pipeline for {w}x{h} images, {len(state['pipe'].views)} views, floor z {floor_z:+.3f} m"
            )
        pipe = state["pipe"]
        if upgrade["net"] is not None and pipe.net is not upgrade["net"]:
            old, pipe.net = (
                pipe.net,
                upgrade["net"],
            )  # between frames: no frame sees half a switch
            del old
            import torch

            torch.cuda.empty_cache()
        meas = pipe.measure(images, pts)
        meas["info"].setdefault("timing", {}).update(decode=t_dec, scene=t_scene)
        job = (pipe, meas, got, t0, time.monotonic() < moving["until"])
        if p["pipelined"]:
            # waits while the previous frame is still being finished, but never past a stop
            while not stop.is_set():
                try:
                    handoff.put(job, timeout=0.5)
                    break
                except queue.Full:
                    continue
        else:
            finish(*job)

    def finish(pipe, meas, got, t0, moving_now):
        """The second half of a frame: zones, the surround view, publishing. With pipelined, it runs in its
        own thread while the next frame's decode and depth run."""
        if learn_self and moving_now:
            self_map.update(pipe.zones.obstacle_points(meas["points"]))
        use = (
            self_map
            if self_map is not None and (not learn_self or self_map.frames >= 30)
            else None
        )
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
        # unknown (no depth reaches a sector) is NaN, never clear
        pub_near.publish(Float32(data=pipe.zones.nearest()))
        pub_clear.publish(
            Float32MultiArray(data=[float(x) for x in pipe.zones.published()])
        )
        if p["publish_depth"]:
            if not static_tf["sent"]:
                send_view_frames(pipe)
            for v in pipe.central_views().values():
                z = meas["depth"].get(v.name)
                if z is not None and v.camera in pub_dimg:
                    img, info = depth_msgs(header.stamp, v, z)
                    pub_dimg[v.camera].publish(img)
                    pub_dinfo[v.camera].publish(info)
        t_c = time.monotonic()
        tm["pub_depth"] = t_c - t_b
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
        tm["pub_views"] = now - t_c
        state["t"].append(now)  # finish times: the frame rate
        stages = state.setdefault("stages", {})
        for k, v in meas["info"].get("timing", {}).items():
            stages.setdefault(k, collections.deque(maxlen=20)).append(v)
        stages.setdefault("frame", collections.deque(maxlen=20)).append(
            now - t0
        )  # decode to published
        stages.setdefault("since_capture", collections.deque(maxlen=20)).append(
            time.time() - (sec + nsec * 1e-9)
        )
        state["n"] += 1
        if state["n"] % 20 == 0:
            t = np.diff(state["t"]).mean() if len(state["t"]) > 20 else now - t0
            log.info(
                f"{state['n']} frames: {1 / t:.1f} Hz, aligned "
                f"{len(meas['depth'])}/{len(pipe.views)}, nearest {pipe.zones.nearest():.2f} m, {int(pipe.zones.seen.sum())}/{pipe.zones.n} sectors seen"
                + (f", self-map {self_map.frames} moving frames" if learn_self else "")
            )
            sc = meas["info"].get("scene")
            log.info(
                "scale: "
                + (
                    "scene camera -> "
                    + ", ".join(
                        f"{n} ({k} pts, {100 * fr:.0f}% agree)"
                        for n, (k, fr, _) in sc.items()
                    )
                    if sc
                    else "floor fit of "
                    + p["reference_camera"]
                    + (
                        " (scene camera depth: none in time or no view sees it)"
                        if p["scene_depth_topic"]
                        else ""
                    )
                )
                + "; links "
                + ", ".join(
                    f"{n}: {src}"
                    for n, (_, src) in meas["info"].get("links", {}).items()
                    if src != "reference"
                )
            )
            log.info(
                "stages (ms, last 20): "
                + ", ".join(f"{k} {1000 * np.mean(v):.0f}" for k, v in stages.items())
            )

    stop = threading.Event()

    def frame_failed(e):
        """A failed frame's error, logged when it changes or every 10 s: a lasting fault is not a log line
        a frame."""
        msg = f"frame failed: {type(e).__name__}: {e} at {where(e)}"
        last, t = state["last_error"]
        if msg != last or time.monotonic() - t > 10.0:
            log.error(msg)
            state["last_error"] = (msg, time.monotonic())

    def worker():
        period = 1.0 / max(p["rate"], 0.1)
        while not stop.is_set() and rclpy.ok():
            t = time.monotonic()
            try:
                step()
            except Exception as e:  # keep the node up; the next frame may work
                if stop.is_set() or not rclpy.ok():
                    break  # shutting down: the publishers' context is gone
                frame_failed(e)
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
                frame_failed(e)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    th2 = threading.Thread(target=finisher, daemon=True)
    th2.start()
    from rclpy.executors import ExternalShutdownException

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # Ctrl+C, or docker stop's SIGTERM (rclpy shuts the context down)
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
        if upgrade["thread"] is not None and upgrade["thread"].is_alive():
            # stopped during the engine build: everything is closed, and Python's own shutdown would fail on the
            # build still running in its thread (exit 1). Its half-built work is cleared on a later start.
            os._exit(0)


if __name__ == "__main__":
    main()
