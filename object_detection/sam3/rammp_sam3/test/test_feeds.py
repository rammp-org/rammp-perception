import threading
import time

from rammp_sam3.feeds import Feeds


class FakeFrame:
    def __init__(self, n):
        self.n, self.received = n, time.monotonic()


class FakeSub:
    def __init__(self, topic, put, fail=False):
        self.topic, self.put, self.fail, self.destroyed = topic, put, fail, False

    def destroy(self):
        if (
            self.fail
        ):  # fails before anything is torn down: the subscription stays alive
            raise RuntimeError("teardown failed")
        self.destroyed = True


class Camera:
    """Fake subscribe(): records every subscription made; publish() delivers to the live ones."""

    def __init__(self, fail_on=()):
        self.subs, self.fail_on, self.n = [], set(fail_on), 0

    def subscribe(self, topic, put):
        s = FakeSub(topic, put, topic in self.fail_on)
        self.subs.append(s)
        return s

    def live(self, topic=None):
        return [s for s in self.subs if not s.destroyed and topic in (None, s.topic)]

    def publish(self, topic):
        self.n += 1
        for s in self.live(topic):
            s.put(FakeFrame(self.n))


class Log:
    def __init__(self):
        self.errors = []

    def info(self, msg):
        pass

    def error(self, msg):
        self.errors.append(msg)


def feeds(cam, idle_s=0.2):
    return Feeds(cam.subscribe, idle_s, Log())


def wait_with_frame(f, cam, topic, delay=0.02):
    """f.wait() for a frame newer than now, with the camera publishing once `delay` s later."""
    t = threading.Timer(delay, cam.publish, (topic,))
    t.start()
    try:
        return f.wait(topic, newer_than=time.monotonic(), timeout=1.0)
    finally:
        t.join()


def test_nothing_is_subscribed_until_first_use():
    cam = Camera()
    feeds(cam)
    assert cam.subs == []


def test_first_use_subscribes_and_returns_a_fresh_frame():
    cam = Camera()
    f = feeds(cam)
    frame = wait_with_frame(f, cam, "/a")
    assert frame is not None and frame.n == 1
    assert [s.topic for s in cam.live()] == ["/a"]


def test_idle_feed_is_dropped_after_the_grace_period_only():
    cam = Camera()
    f = feeds(cam, idle_s=0.2)
    wait_with_frame(f, cam, "/a")
    assert f.reap() == []  # just used
    time.sleep(0.25)
    assert f.reap() == ["/a"]
    assert cam.live() == []


def test_burst_keeps_one_subscription():
    """Calls closer together than the grace period never unsubscribe and resubscribe."""
    cam = Camera()
    f = feeds(cam, idle_s=0.2)
    for _ in range(8):
        assert wait_with_frame(f, cam, "/a") is not None
        time.sleep(0.1)
        assert f.reap() == []
    assert len(cam.subs) == 1


def test_resubscribe_after_drop_never_returns_a_frame_from_before_the_drop():
    cam = Camera()
    f = feeds(cam, idle_s=0.0)
    wait_with_frame(f, cam, "/a")
    old = cam.subs[0]
    assert f.reap() == ["/a"]
    # A callback already running on the old subscription when it was dropped delivers late: ignored.
    old.put(FakeFrame(99))
    # Even asked for any frame at all (newer_than=0), the new feed has none until the camera publishes again.
    assert f.wait("/a", newer_than=0.0, timeout=0.1) is None
    assert len(cam.live("/a")) == 1 and cam.live("/a")[0] is not old
    frame = wait_with_frame(f, cam, "/a")
    assert frame.n == 2


def test_waiting_request_holds_its_feed():
    cam = Camera()
    f = feeds(cam, idle_s=0.0)
    got = []
    th = threading.Thread(
        target=lambda: got.append(f.wait("/a", time.monotonic(), 0.5))
    )
    th.start()
    time.sleep(0.1)
    assert f.reap() == []  # mid-wait: not dropped
    cam.publish("/a")
    th.join()
    assert got[0] is not None


def test_tracking_session_holds_its_feed():
    cam = Camera()
    f = feeds(cam, idle_s=0.0)
    wait_with_frame(f, cam, "/a")
    wait_with_frame(f, cam, "/b")
    assert f.reap(keep={"/a"}) == ["/b"]
    assert [s.topic for s in cam.live()] == ["/a"]
    assert f.reap() == ["/a"]  # the session ended


def test_a_teardown_error_does_not_leave_the_other_subscriptions_alive():
    cam = Camera(fail_on={"/b"})
    f = feeds(cam, idle_s=0.0)
    for t in ("/a", "/b", "/c"):
        wait_with_frame(f, cam, t)
    assert sorted(f.reap()) == ["/a", "/b", "/c"]
    assert [s.topic for s in cam.live()] == ["/b"]  # only the one that failed
    assert len(f._logger.errors) == 1 and "/b" in f._logger.errors[0]
    # The failed feed is forgotten: the next use makes a new subscription.
    wait_with_frame(f, cam, "/b")
    assert len(cam.subs) == 4
