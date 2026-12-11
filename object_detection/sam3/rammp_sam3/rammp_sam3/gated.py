"""A subscription that can be destroyed while a rclpy executor spins.

rclpy (Humble) raises InvalidHandle out of the executor's spin() when a subscription is destroyed after the
executor found it ready but before it took the message. Each subscription here gets its own closable callback
group: destroy() first lets no new callback start and waits for the running ones, then destroys it. Same
pattern as _Gate in rammp-kitchen-capability-engines capability_engine/action_scope.py.
"""

from __future__ import annotations

import threading

from rclpy.callback_groups import CallbackGroup, ReentrantCallbackGroup


class _Gate(CallbackGroup):
    """A callback group that can be closed. close() waits for running callbacks with no timeout, so a callback
    in the gate must never block."""

    def __init__(self, group: CallbackGroup):
        super().__init__()
        self._group = group
        self._cond = threading.Condition()
        self._running = 0
        self._closed = False

    def can_execute(self, entity):
        return not self._closed and self._group.can_execute(entity)

    def beginning_execution(self, entity):
        with self._cond:
            if self._closed or not self._group.beginning_execution(entity):
                return False
            self._running += 1
            return True

    def ending_execution(self, entity):
        self._group.ending_execution(entity)
        with self._cond:
            self._running -= 1
            self._cond.notify_all()

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.wait_for(lambda: self._running == 0)


class GatedSubscription:
    def __init__(self, node, msg_type, topic: str, callback, qos):
        self._node = node
        self._gate = _Gate(ReentrantCallbackGroup())
        self._sub = node.create_subscription(
            msg_type, topic, callback, qos, callback_group=self._gate
        )

    def destroy(self) -> None:
        self._gate.close()
        if not self._node.destroy_subscription(self._sub):
            raise RuntimeError("rclpy did not destroy the subscription")
