"""Image subscriptions held only while a request needs them.

Every received camera frame costs the node CPU and the network bandwidth, used or not, so a topic is
subscribed when a request first waits on it and dropped once no request has used it for `idle_s` (and no
tracking session holds it: see reap()). The grace period keeps a burst of detections on one subscription.
No ROS here, so the life cycle is unit-tested without it.
"""

from __future__ import annotations

import threading
import time


class _Feed:
    __slots__ = ("topic", "sub", "frame", "users", "last_used")

    def __init__(self, topic: str):
        self.topic = topic
        self.sub = None
        self.frame = None
        self.users = 0
        self.last_used = 0.0


class Feeds:
    """Latest frame per topic. `subscribe(topic, put)` subscribes and returns an object with destroy(); its
    callback hands each frame (anything with a monotonic `received`) to put()."""

    def __init__(self, subscribe, idle_s: float, logger):
        self._subscribe, self.idle_s, self._logger = subscribe, idle_s, logger
        self._feeds: dict[str, _Feed] = {}
        self._cv = threading.Condition()

    def _put(self, feed: _Feed, frame) -> None:
        with self._cv:
            # A callback still running when its feed was dropped.
            if self._feeds.get(feed.topic) is not feed:
                return
            feed.frame = frame
            self._cv.notify_all()

    def wait(self, topic: str, newer_than: float, timeout: float):
        """The first frame on `topic` received after `newer_than` (monotonic seconds), or None on timeout.
        Subscribes to `topic` if nothing does yet."""
        deadline = time.monotonic() + timeout
        with self._cv:
            feed = self._feeds.get(topic)
            if feed is None:
                feed = _Feed(topic)
                feed.sub = self._subscribe(topic, lambda frame: self._put(feed, frame))
                self._feeds[topic] = feed
            feed.users += 1
            try:
                while True:
                    f = feed.frame
                    if f is not None and f.received > newer_than:
                        return f
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return None
                    self._cv.wait(left)
            finally:
                feed.users -= 1
                feed.last_used = time.monotonic()

    def reap(self, keep=()) -> list[str]:
        """Drop every feed not in `keep` that no request has used for idle_s; returns their topics."""
        now = time.monotonic()
        with self._cv:
            idle = [
                t
                for t, f in self._feeds.items()
                if t not in keep and f.users == 0 and now - f.last_used >= self.idle_s
            ]
            dropped = [self._feeds.pop(t) for t in idle]
        self._destroy(dropped, f"unused for {self.idle_s:.0f} s")
        return idle

    def _destroy(self, feeds: list[_Feed], why: str) -> None:
        # Outside the lock: destroy() waits for running callbacks, which take the lock in _put().
        for f in feeds:
            try:
                f.sub.destroy()
                self._logger.info(f"unsubscribed from {f.topic}: {why}")
            except Exception as e:  # noqa: BLE001 -- one failed teardown must not keep the others alive
                self._logger.error(f"unsubscribing from {f.topic} failed: {e!r}")
