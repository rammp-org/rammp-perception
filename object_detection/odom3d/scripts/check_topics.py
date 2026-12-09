#!/usr/bin/env python3
"""Listen to topics for a few seconds; print each one's rate and size, and fail if a required one is silent.
  python3 -s check_topics.py --seconds 5 --required T ... [--optional T ...] [--out DIR --duration S]
Prints the topics to record (required + optional ones that are publishing) on the last line, after '=='."""

import argparse
import shutil
import sys
import threading
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosidl_runtime_py.utilities import get_message

ap = argparse.ArgumentParser()
ap.add_argument("--required", nargs="*", default=[])
ap.add_argument("--optional", nargs="*", default=[])
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--out", default=".")
ap.add_argument("--duration", type=float, default=300.0)
a = ap.parse_args()
LATCHED = {"/tf_static", "/arm/robot_description"}
rclpy.init()
node = rclpy.create_node("odom3d_bag_check")
time.sleep(2.0)  # discovery
types = dict((n, t[0]) for n, t in node.get_topic_names_and_types())
count, size, lock = {}, {}, threading.Lock()
untyped = set()
for topic in a.required + a.optional:
    if topic not in types:
        continue
    try:
        cls = get_message(types[topic])
    except (ModuleNotFoundError, AttributeError, ValueError):
        untyped.add(
            topic
        )  # its package isn't sourced: rosbag2 couldn't record it either
        continue
    latched = topic in LATCHED
    qos = QoSProfile(
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE
        if latched
        else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.TRANSIENT_LOCAL
        if latched
        else DurabilityPolicy.VOLATILE,
    )

    def cb(msg, topic=topic):
        with lock:
            count[topic] = count.get(topic, 0) + 1
            size[topic] = size.get(topic, 0) + len(msg)

    node.create_subscription(cls, topic, cb, qos, raw=True)
t0 = time.monotonic()
while time.monotonic() - t0 < a.seconds:
    rclpy.spin_once(node, timeout_sec=0.1)
dt = time.monotonic() - t0
bad, record, rate = [], [], 0.0
for topic in a.required + a.optional:
    n = count.get(topic, 0)
    req = topic in a.required
    if topic not in types:
        state = "MISSING (not advertised)"
    elif topic in untyped:
        state = f"type {types[topic]} not installed here (source its workspace: ROS_OVERLAY)"
    elif n == 0 and topic not in LATCHED:
        state = "SILENT"
    else:
        state = "ok"
        record.append(topic)
        rate += size.get(topic, 0) / dt
    if state != "ok" and req:
        bad.append(topic)
    print(
        f"   {'FAIL' if state != 'ok' and req else ('warn' if state != 'ok' else '  ok')} {topic:52s} "
        f"{n / dt:6.1f} Hz {size.get(topic, 0) / dt / 1e6:6.2f} MB/s {'' if state == 'ok' else state}"
        f"{'' if req else ' (optional)'}",
        file=sys.stderr,
    )
need, free = rate * a.duration, shutil.disk_usage(a.out).free
print(
    f"   total {rate / 1e6:.1f} MB/s: {need / 1e9:.1f} GB for {a.duration:g} s, {free / 1e9:.0f} GB free",
    file=sys.stderr,
)
if need > free:
    bad.append("disk")
node.destroy_node()
rclpy.shutdown()
if bad:
    print(f"FAIL: {', '.join(bad)}", file=sys.stderr)
    sys.exit(1)
print("== " + " ".join(record))
