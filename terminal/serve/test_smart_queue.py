"""Unit tests for SmartRequestQueue (KV-prefix affinity, short fast-lane, starvation guard, fast cancel, fifo safety)."""
import threading
import time
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, QueueCancelled, QueueWaitExpired, Service, SmartRequestQueue

ROOT = Path(__file__).resolve().parents[1]


def _wait_admit(q: SmartRequestQueue, ids, cancel, deadline=None, beat_s=0.1, pings_out=None):
    for kind, val in q.wait_turn(ids=ids, cancel=cancel, deadline=deadline, beat_s=beat_s):
        if kind == "ping":
            if pings_out is not None:
                pings_out.append(time.monotonic())
        elif kind == "admitted":
            return val
    raise AssertionError("wait_turn ended without admitted or exception")


class SmartRequestQueueTest(unittest.TestCase):
    def _wait_for_waiting(self, q: SmartRequestQueue, target: int, timeout: float = 2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if q.snapshot()["waiting"] == target:
                return
            time.sleep(0.005)
        self.fail(f"expected waiting={target}, got {q.snapshot()}")

    def test_kv_prefix_affinity_beats_unrelated_long(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo, short_tokens=2048, max_wait_s=20.0, affinity_min_tokens=2048, block_size=256)
        prefix_a = list(range(100, 3172))  # 3072 tok -> 12 blocks
        rel_a = _wait_admit(q, prefix_a, threading.Event())
        rel_a()

        # Hold fifo via SmartRequestQueue blocker so subsequent waiters queue up deterministically
        order = []
        hold_ev = threading.Event()
        blocker_started = threading.Event()

        def blocker():
            rel = _wait_admit(q, list(range(9000, 9100)), threading.Event())
            blocker_started.set()
            hold_ev.wait(5.0)
            rel()

        tb = threading.Thread(target=blocker, daemon=True)
        tb.start()
        self.assertTrue(blocker_started.wait(2.0))

        unrelated = list(range(50000, 54096))  # 4096 tok, no affinity
        aff_a2 = prefix_a[:2560] + [77777] * 600  # shares 10 blocks = 2560 tok >= 2048

        def worker(tag, ids):
            rel = _wait_admit(q, ids, threading.Event())
            order.append(tag)
            time.sleep(0.01)
            rel()

        t_unrel = threading.Thread(target=worker, args=("unrelated_long", unrelated), daemon=True)
        t_unrel.start()
        self._wait_for_waiting(q, 1)

        t_aff = threading.Thread(target=worker, args=("affinity_a2", aff_a2), daemon=True)
        t_aff.start()
        self._wait_for_waiting(q, 2)

        hold_ev.set()
        tb.join(2.0)
        t_unrel.join(2.0)
        t_aff.join(2.0)

        self.assertEqual(order, ["affinity_a2", "unrelated_long"])
        snap = q.snapshot()
        self.assertGreaterEqual(snap["affinity_hits"], 1)

    def test_short_fast_lane_beats_unrelated_long_and_preserves_recent_prefix(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo, short_tokens=2048, max_wait_s=20.0, affinity_min_tokens=2048, block_size=256)
        prefix_a = list(range(1000, 4072))  # 3072 tok -> recorded in recent prefixes
        rel0 = _wait_admit(q, prefix_a, threading.Event())
        rel0()

        order = []
        hold_ev = threading.Event()
        blocker_started = threading.Event()

        def blocker():
            rel = _wait_admit(q, [1, 2, 3], threading.Event())
            blocker_started.set()
            hold_ev.wait(5.0)
            rel()

        tb = threading.Thread(target=blocker, daemon=True)
        tb.start()
        self.assertTrue(blocker_started.wait(2.0))

        def worker(tag, ids):
            rel = _wait_admit(q, ids, threading.Event())
            order.append(tag)
            rel()

        t_long = threading.Thread(target=worker, args=("long", list(range(80000, 84096))), daemon=True)
        t_long.start()
        self._wait_for_waiting(q, 1)

        t_short = threading.Thread(target=worker, args=("short", list(range(10, 510))), daemon=True)
        t_short.start()
        self._wait_for_waiting(q, 2)

        hold_ev.set()
        tb.join(2.0)
        t_long.join(2.0)
        t_short.join(2.0)
        self.assertEqual(order, ["short", "long"])
        self.assertGreaterEqual(q.snapshot()["fast_lane_hits"], 1)

        # Now hold again and verify prefix_a wasn't evicted by the short request
        order.clear()
        hold_ev2 = threading.Event()
        b2_started = threading.Event()

        def blocker2():
            rel = _wait_admit(q, [4, 5, 6], threading.Event())
            b2_started.set()
            hold_ev2.wait(5.0)
            rel()

        tb2 = threading.Thread(target=blocker2, daemon=True)
        tb2.start()
        self.assertTrue(b2_started.wait(2.0))

        t_long2 = threading.Thread(target=worker, args=("long2", list(range(90000, 94096))), daemon=True)
        t_long2.start()
        self._wait_for_waiting(q, 1)
        t_a2 = threading.Thread(target=worker, args=("aff_after_short", prefix_a[:2560] + [999] * 512), daemon=True)
        t_a2.start()
        self._wait_for_waiting(q, 2)

        hold_ev2.set()
        tb2.join(2.0)
        t_long2.join(2.0)
        t_a2.join(2.0)
        self.assertEqual(order, ["aff_after_short", "long2"])

    def test_starvation_promotion_beats_newer_short_and_affinity(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo, short_tokens=2048, max_wait_s=0.12, affinity_min_tokens=2048, block_size=256)
        prefix_a = list(range(200, 3272))
        rel0 = _wait_admit(q, prefix_a, threading.Event())
        rel0()

        order = []
        hold_ev = threading.Event()
        b_started = threading.Event()

        def blocker():
            rel = _wait_admit(q, [1, 2], threading.Event())
            b_started.set()
            hold_ev.wait(5.0)
            rel()

        tb = threading.Thread(target=blocker, daemon=True)
        tb.start()
        self.assertTrue(b_started.wait(2.0))

        def worker(tag, ids):
            rel = _wait_admit(q, ids, threading.Event())
            order.append(tag)
            rel()

        t_old = threading.Thread(target=worker, args=("aged_long", list(range(30000, 34096))), daemon=True)
        t_old.start()
        self._wait_for_waiting(q, 1)
        time.sleep(0.18)  # cross max_wait_s=0.12 -> tier 0

        t_short = threading.Thread(target=worker, args=("new_short", [7] * 300), daemon=True)
        t_aff = threading.Thread(target=worker, args=("new_aff", prefix_a + [8] * 64), daemon=True)
        t_short.start()
        t_aff.start()
        self._wait_for_waiting(q, 3)

        hold_ev.set()
        tb.join(2.0)
        t_old.join(2.0)
        t_short.join(2.0)
        t_aff.join(2.0)

        self.assertEqual(order[0], "aged_long")
        self.assertGreaterEqual(q.snapshot()["starvation_promotions"], 1)

    def test_fast_cancel_pruning_within_half_second(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo)
        fifo.acquire()
        self.addCleanup(lambda: fifo.locked() and fifo.release())

        cancel = threading.Event()
        err_box = []

        def run_cancelled():
            try:
                _wait_admit(q, [1, 2, 3, 4], cancel, beat_s=10.0)
            except QueueCancelled as e:
                err_box.append(e)

        t = threading.Thread(target=run_cancelled, daemon=True)
        t.start()
        self._wait_for_waiting(q, 1)

        t0 = time.monotonic()
        cancel.set()
        t.join(0.45)
        elapsed = time.monotonic() - t0
        self.assertFalse(t.is_alive(), "cancelled waiter did not prune within 0.45s")
        self.assertLess(elapsed, 0.45)
        self.assertEqual(len(err_box), 1)
        snap = q.snapshot()
        self.assertEqual(snap["waiting"], 0)
        self.assertEqual(snap["pruned_cancelled"], 1)
        self.assertTrue(fifo.locked())

    def test_fifo_safety_with_external_holder_and_deadline_expiry(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo)
        fifo.acquire()
        try:
            admitted = threading.Event()
            pings = []

            def run_waiter():
                rel = _wait_admit(q, [1, 2, 3], threading.Event(), beat_s=0.06, pings_out=pings)
                admitted.set()
                rel()

            t = threading.Thread(target=run_waiter, daemon=True)
            t.start()
            time.sleep(0.18)
            self.assertFalse(admitted.is_set(), "SmartRequestQueue ran concurrently while external holder held fifo!")
            self.assertGreaterEqual(len(pings), 2)

            fifo.release()
            self.assertTrue(admitted.wait(0.5))
            t.join(1.0)
        finally:
            if fifo.locked():
                fifo.release()

        # Deadline expiration while external holder holds fifo
        fifo.acquire()
        self.addCleanup(lambda: fifo.locked() and fifo.release())
        with self.assertRaises(QueueWaitExpired):
            _wait_admit(q, [1, 2], threading.Event(), deadline=time.monotonic() + 0.08, beat_s=0.05)
        self.assertGreaterEqual(q.snapshot()["pruned_expired"], 1)

    def test_disabled_fallback_plain_fifo(self):
        fifo = threading.Lock()
        q = SmartRequestQueue(fifo, enabled=False)
        self.assertFalse(q.snapshot()["enabled"])
        rel = _wait_admit(q, [1, 2], threading.Event())
        self.assertTrue(fifo.locked())
        rel()
        self.assertFalse(fifo.locked())

    def test_service_metrics_exposes_queue_scheduler_and_runs_request(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cancel = threading.Event()
        events = list(svc.run(tok.encode("hello"), False, None, 8, {}, cancel))
        self.assertTrue(any(k == "done" for k, _ in events))
        qs = svc.metrics().get("queue_scheduler")
        self.assertIsInstance(qs, dict)
        self.assertTrue(qs["enabled"])
        self.assertGreaterEqual(qs["admitted_total"], 1)
        self.assertEqual(qs["waiting"], 0)


if __name__ == "__main__":
    unittest.main()
