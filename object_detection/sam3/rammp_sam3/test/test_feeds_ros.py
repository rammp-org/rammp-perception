"""Feeds over real rclpy subscriptions, destroyed while a MultiThreadedExecutor spins. Needs ROS 2 (skipped by
`make test`); run in a ROS image:  python3 -m pytest test/test_feeds_ros.py -q -s"""

import random
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")

from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

from rammp_sam3.feeds import Feeds  # noqa: E402
from rammp_sam3.gated import GatedSubscription  # noqa: E402

TOPIC = "/test_feeds_ros/image"


class Received:
    __slots__ = ("msg", "received")

    def __init__(self, msg):
        self.msg, self.received = msg, time.monotonic()


@pytest.fixture
def ros():
    rclpy.init()
    pub_node = rclpy.create_node("camera")
    node = rclpy.create_node("sam3_feeds")
    pub = pub_node.create_publisher(Image, TOPIC, qos_profile_sensor_data)
    img = Image(
        height=48, width=64, encoding="rgb8", step=64 * 3, data=bytes(48 * 64 * 3)
    )
    # A fast camera makes "ready but not yet taken" at destroy time likely.
    pub_node.create_timer(0.0005, lambda: pub.publish(img))
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(pub_node)
    ex.add_node(node)
    errors = []

    def spin():
        try:
            ex.spin()
        except Exception as e:  # noqa: BLE001 -- what the test is looking for (InvalidHandle)
            errors.append(e)

    th = threading.Thread(target=spin, daemon=True)
    th.start()
    yield node, pub, errors
    ex.shutdown()
    th.join(5)
    rclpy.shutdown()


def subscribers(pub, n, timeout=3.0):
    """Wait until the publisher sees n subscribers (the graph updates asynchronously)."""
    deadline = time.monotonic() + timeout
    while pub.get_subscription_count() != n and time.monotonic() < deadline:
        time.sleep(0.01)
    return pub.get_subscription_count()


def test_subscribe_drop_resubscribe_cycles_while_spinning(ros):
    node, pub, errors = ros

    class Log:
        def __init__(self):
            self.errors = []

        def info(self, msg):
            pass

        def error(self, msg):
            self.errors.append(msg)

    log = Log()
    feeds = Feeds(
        lambda topic, put: GatedSubscription(
            node, Image, topic, lambda m: put(Received(m)), qos_profile_sensor_data
        ),
        idle_s=0.0,
        logger=log,
    )
    assert subscribers(pub, 0) == 0  # nothing until first use
    latencies = []
    for _ in range(50):
        t = time.monotonic()
        f = feeds.wait(TOPIC, newer_than=t, timeout=2.0)
        assert f is not None and f.received > t
        latencies.append(time.monotonic() - t)
        assert subscribers(pub, 1) == 1
        assert feeds.reap() == [TOPIC]
        assert subscribers(pub, 0) == 0
    assert not errors, errors
    assert not log.errors, log.errors
    latencies.sort()
    print(
        f"\nsubscribe + first frame over {len(latencies)} cycles: median {latencies[25] * 1e3:.1f} ms, "
        f"max {latencies[-1] * 1e3:.1f} ms"
    )


def test_destroying_while_messages_arrive_never_breaks_the_executor(ros):
    """Without the gate, Humble raises InvalidHandle out of spin() within ~30 such cycles."""
    node, _, errors = ros
    got = []
    for _ in range(1000):
        sub = GatedSubscription(node, Image, TOPIC, got.append, qos_profile_sensor_data)
        time.sleep(random.uniform(0, 0.003))
        sub.destroy()
        assert not errors, errors
    assert got  # messages did arrive between the destroys
