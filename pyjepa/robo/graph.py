"""Deterministic, process-local ROS-style topics on a simulation clock."""

from __future__ import annotations

import re
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass


def _name(value):
    if not re.fullmatch(r"/?[A-Za-z_]\w*(?:/[A-Za-z_]\w*)*", value, re.ASCII):
        raise ValueError(f"Invalid graph name: {value!r}")
    return "/" + value.lstrip("/")


class Graph:
    """Single-threaded topic graph. No sockets, wall-clock sleeps or device drivers."""

    def __init__(self):
        self.time_ns = 0
        self._nodes = {}
        self._types = {}
        self._subscriptions = []
        self._timers = []
        self._sequence = 0
        self._writer = None

    def create_node(self, name, *, namespace="/"):
        if "/" in name:
            raise ValueError("Use namespace for nested names")
        path = _name(namespace.rstrip("/") + "/" + name)
        if path in self._nodes:
            raise ValueError(f"Duplicate node {path}")
        node = Node(self, path)
        self._nodes[path] = node
        return node

    def get_topic_names_and_types(self):
        return [(name, [kind]) for name, kind in sorted(self._types.items())]

    def spin_once(self):
        """Dispatch the oldest pending message. Return False when idle."""
        ready = [s for s in self._subscriptions if s.queue]
        if not ready:
            return False
        sub = min(ready, key=lambda s: s.queue[0][0])
        sub.callback(sub.queue.popleft()[1])
        return True

    def advance(self, seconds, *, max_callbacks=10000):
        """Deliver queued messages and run timers through the given time, inclusive."""
        if not 0 <= seconds < float("inf"):
            raise ValueError("Use a finite nonnegative duration")
        end = self.time_ns + round(seconds * 1e9)
        count = 0
        while True:
            timer = min(self._timers, key=lambda t: t.due, default=None)
            queued = any(s.queue for s in self._subscriptions)
            if not queued and (timer is None or timer.due > end):
                self.time_ns = end
                return count
            if count >= max_callbacks:
                raise RuntimeError("Callback budget reached. Check feedback loops or advance less time.")
            count += 1
            if queued:
                self.spin_once()
            else:
                self.time_ns = timer.due
                timer.due += timer.period
                timer.callback()

    @contextmanager
    def record(self, path):
        """Record all published messages to a new ROS 2 SQLite bag."""
        from rosbags.rosbag2 import Writer

        if self._writer is not None:
            raise RuntimeError("A recording is already active")
        with Writer(path, version=9) as writer:
            self._writer = writer
            self._connections = {}
            try:
                yield self
            finally:
                self._writer = None

    def _publish(self, topic, message):
        kind = self._types[topic]
        if getattr(message, "__msgtype__", None) != kind:
            raise TypeError(f"{topic} expects {kind}")
        if self._writer:
            if topic not in self._connections:
                self._connections[topic] = self._writer.add_connection(topic, kind, typestore=self.store)
            raw = self.store.serialize_cdr(message, kind)
            self._writer.write(self._connections[topic], self.time_ns, raw)
        self._sequence += 1
        for sub in self._subscriptions:
            if sub.topic == topic:
                if len(sub.queue) == sub.queue.maxlen:
                    sub.dropped += 1
                sub.queue.append((self._sequence, deepcopy(message)))

    @property
    def store(self):
        if not hasattr(self, "_store"):
            try:
                from rosbags.typesys import Stores, get_typestore
            except ImportError as exc:
                raise ImportError("Use Python 3.10+ with pyjepa[robo] for ROS message types") from exc
            self._store = get_typestore(Stores.ROS2_JAZZY)
        return self._store

    def message_type(self, name):
        return self.store.types[name]


@dataclass
class _Timer:
    period: int
    due: int
    callback: object


@dataclass
class _Subscription:
    topic: str
    callback: object
    queue: deque
    dropped: int = 0


@dataclass
class _Publisher:
    graph: Graph
    topic: str

    def publish(self, message):
        self.graph._publish(self.topic, message)


class Node:
    def __init__(self, graph, path):
        self.graph = graph
        self.path = path

    def _topic(self, msg_type, topic, depth):
        if type(depth) is not int or depth < 1:
            raise ValueError("Use a positive integer history depth")
        name = _name(topic if topic.startswith("/") else self.path.rsplit("/", 1)[0] + "/" + topic)
        kind = getattr(msg_type, "__msgtype__", None)
        if not kind or self.graph.message_type(kind) is not msg_type:
            raise TypeError("Use graph.message_type to select a ROS 2 type")
        if self.graph._types.setdefault(name, kind) != kind:
            raise TypeError(f"Conflicting types on {name}")
        return name

    def create_publisher(self, msg_type, topic, qos_profile=10):
        return _Publisher(self.graph, self._topic(msg_type, topic, qos_profile))

    def create_subscription(self, msg_type, topic, callback, qos_profile=10):
        sub = _Subscription(self._topic(msg_type, topic, qos_profile), callback, deque(maxlen=qos_profile))
        self.graph._subscriptions.append(sub)
        return sub

    def create_timer(self, timer_period_sec, callback):
        period = round(timer_period_sec * 1e9)
        if period < 1:
            raise ValueError("Timer period must be at least 1 ns")
        timer = _Timer(period, self.graph.time_ns + period, callback)
        self.graph._timers.append(timer)
        return timer
