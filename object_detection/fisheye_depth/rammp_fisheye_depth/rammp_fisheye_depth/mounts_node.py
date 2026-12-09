#!/usr/bin/env python3
"""Publish a fisheye calibration's mounts on /tf_static: base_link -> fisheye_<pos>_<side> (link axes; the gmsl
camera node publishes <camera> -> <camera>_optical_frame under it).

For trying a calibration before it is installed as the deployment's transforms/cameras.yaml (static_tf),
which is what a deployment runs. Parameter: calibration (path to calibration.json), base_frame.
"""

import numpy as np


def quat_xyzw(R):
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = [
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
            s / 4,
        ]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q * (1 if q[3] >= 0 else -1) / np.linalg.norm(q)


def transforms(calibration, base_frame="base_link"):
    """[(parent, child, xyz, quat_xyzw)] for every camera of a calibration.json."""
    from .camera import base_from_link, load_calibration

    out = []
    for name, cam in load_calibration(calibration).items():
        T = base_from_link(cam.base_from_optical)
        out.append((base_frame, name, T[:3, 3].tolist(), quat_xyzw(T[:3, :3]).tolist()))
    return out


def main():
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster

    rclpy.init()
    node = rclpy.create_node("fisheye_mounts")
    path = node.declare_parameter("calibration", "").value
    base = node.declare_parameter("base_frame", "base_link").value
    if not path:
        raise SystemExit("set the calibration parameter to a fisheye calibration.json")
    msgs = []
    for parent, child, xyz, q in transforms(path, base):
        t = TransformStamped()
        t.header.stamp = node.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = parent, child
        (
            t.transform.translation.x,
            t.transform.translation.y,
            t.transform.translation.z,
        ) = xyz
        (
            t.transform.rotation.x,
            t.transform.rotation.y,
            t.transform.rotation.z,
            t.transform.rotation.w,
        ) = q
        msgs.append(t)
    StaticTransformBroadcaster(node).sendTransform(msgs)
    node.get_logger().info(f"published {len(msgs)} mounts from {path}")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
