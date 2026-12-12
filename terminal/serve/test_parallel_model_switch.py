"""Tests for parallel_optimized-gated main model switching in serve.server."""

from __future__ import annotations

import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SERVE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVE_ROOT))

from serve import server as srv


class FakeTokenizer:
    def __init__(self) -> None:
        self.control_tokens = ()
        self.eos_id = 2

    def encode(self, text: str, **kwargs) -> list[int]:
        return [1, 2, 3]


class FakeTemplate:
    allow_images = False


class FakeEngine:
    def __init__(self, args: list[str] | None = None, env: dict | None = None, max_context: int = 262144) -> None:
        self.args = list(args or [])
        self.env = dict(env or {})
        self.max_context = max_context
        self.batch = 0
        if "--batch" in self.args:
            idx = self.args.index("--batch")
            if idx + 1 < len(self.args):
                self.batch = int(self.args[idx + 1])
        if "--context" in self.args:
            idx = self.args.index("--context")
            if idx + 1 < len(self.args):
                self.max_context = int(self.args[idx + 1])
        self.closed = False
        self.last = {}
        self.info = {"batch_slots": self.batch}

    def alive(self) -> bool:
        return not self.closed

    def close(self) -> None:
        self.closed = True


def _sample_models() -> list[dict]:
    return [
        {
            "id": "qwen4-35b-a3b",
            "label": "Qwen4-35B-A3B",
            "model_name": "Qwen4-35B-A3B",
            "backend": "strata_qwen4",
            "arch": "qwen4exp",
            "context": 262144,
            "parallel": 1,
            "parallel_optimized": True,
            "parallel_options": [1, 2, 3, 4, 5],
            "args": [
                "--serve",
                "--context",
                "262144",
                "--kv",
                "int8",
                "--kv-grow",
                "--conversation-cache-mib",
                "2048",
                "--vram-reserve-mib",
                "512",
                "--draft",
                "dflash2",
            ],
            "env": {
                "STRATA_VERIFY_DEVICE_HITS": "1",
                "STRATA_ROUTE_PRIOR": "1.2",
            },
        },
        {
            "id": "nvidia-nemotron-3.5-bolt-e4b",
            "label": "Bolt E4B",
            "model_name": "NVIDIA-Nemotron-3.5-Bolt-E4B",
            "backend": "strata_dense",
            "arch": "gemma4",
            "context": 65536,
            "parallel": 2,
            "parallel_optimized": False,
        },
    ]


class ParallelModelSwitchTests(unittest.TestCase):
    def _make_service(self, tmp_dir: Path, fail_on_parallel: int | None = None):
        cfg_path = tmp_dir / "run.json"
        models = _sample_models()
        cfg = {
            "active_model": "qwen4-35b-a3b",
            "models": models,
        }
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        launched: list[dict] = []

        def factory(profile: dict) -> FakeEngine:
            launched.append(profile)
            if fail_on_parallel is not None and int(profile.get("parallel") or 1) == fail_on_parallel:
                raise RuntimeError("simulated OOM on slot alloc")
            return FakeEngine(
                args=profile.get("args"),
                env=profile.get("env"),
                max_context=int(profile.get("context") or 262144),
            )

        svc = srv.Service(factory(srv._resolve_parallel_profile(models[0])), FakeTokenizer(), FakeTemplate(), model_name="Qwen4-35B-A3B")
        svc.main_models = models
        svc.active_model_id = "qwen4-35b-a3b"
        svc.config_path = str(cfg_path)
        svc._engine_factory_fn = factory
        svc._primary_state = {
            "tok": svc.tok,
            "template": svc.template,
            "stop_ids": set(),
            "model_arch": "qwen4exp",
            "family": None,
            "gemma_vision": None,
            "vision": None,
            "allow_images": False,
            "sampling_defaults": {},
        }
        svc._apply_model_profile_metadata(models[0])
        return svc, cfg_path, launched

    def test_main_models_view_exposes_parallel_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc, _, _ = self._make_service(Path(td))
            view = svc.main_models_view()
            self.assertEqual(view["active_model"], "qwen4-35b-a3b")
            self.assertEqual(view["active_parallel"], 1)
            self.assertTrue(view["can_switch"])
            qwen = next(m for m in view["models"] if m["id"] == "qwen4-35b-a3b")
            bolt = next(m for m in view["models"] if m["id"] == "nvidia-nemotron-3.5-bolt-e4b")
            self.assertTrue(qwen["parallel_optimized"])
            self.assertEqual(qwen["parallel_options"], [1, 2, 3, 4, 5])
            self.assertEqual(qwen["parallel"], 1)
            self.assertFalse(bolt["parallel_optimized"])
            self.assertEqual(bolt["parallel_options"], [2])

    def test_benchmark_accepts_explicit_parallel_slots(self) -> None:
        for requested, initial_batch, model_id, expected_batch, launches in (
            (1, 1, "qwen4-35b-a3b", 1, 1),
            (2, 2, "qwen4-35b-a3b", 2, 1),
            (2, 1, "qwen4-35b-a3b", 2, 2),
            (2, 1, "unconfigured", 1, 1),
        ):
            with self.subTest(requested=requested, initial_batch=initial_batch, model_id=model_id):
                with tempfile.TemporaryDirectory() as td:
                    svc, _, launched = self._make_service(Path(td))
                    svc.active_model_id = model_id
                    svc.engine.batch = initial_batch
                    manager = mock.Mock()
                    manager.start.return_value = (True, "Started 1 questions")
                    with mock.patch.object(svc, "start_telemetry"):
                        httpd = srv.serve(svc, port=0)
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=5)
                    try:
                        with mock.patch.object(svc, "eval_manager", return_value=manager):
                            conn.request("POST", "/api/eval/run",
                                         body=json.dumps({"question_ids": ["math_01"], "parallel_slots": requested}),
                                         headers={"Content-Type": "application/json"})
                            res = conn.getresponse()
                            body = json.loads(res.read())
                        self.assertEqual(res.status, 200, body)
                        self.assertTrue(body["ok"])
                        self.assertEqual(len(launched), launches)
                        manager.start.assert_called_once()
                        self.assertEqual(manager.start.call_args.kwargs["parallel_slots"], requested)
                        self.assertEqual(manager.start.call_args.kwargs["max_slots"], expected_batch)
                    finally:
                        conn.close()
                        httpd.shutdown()
                        httpd.server_close()

    def test_same_model_parallel_switch_reconfigures_engine_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc, cfg_path, launched = self._make_service(Path(td))
            with mock.patch("serve.server.time.sleep"):
                v4 = svc.switch_main_model("qwen4-35b-a3b", parallel=4)
            self.assertEqual(v4["active_parallel"], 4)
            self.assertEqual(svc.requested_slots, 4)
            p4 = launched[-1]
            self.assertIn("--batch", p4["args"])
            self.assertEqual(p4["args"][p4["args"].index("--batch") + 1], "4")
            self.assertIn("--kv-grow", p4["args"])
            self.assertEqual(p4["args"][p4["args"].index("--context") + 1], "262144")
            self.assertEqual(p4["args"][p4["args"].index("--conversation-cache-mib") + 1], "512")
            self.assertEqual(p4["args"][p4["args"].index("--adapt-every") + 1], "8")
            self.assertEqual(p4["args"][p4["args"].index("--vram-reserve-mib") + 1], "256")
            self.assertEqual(p4["args"][p4["args"].index("--adapt-async") + 1], "1")
            self.assertEqual(p4["env"]["STRATA_KV_GROW_INIT_BATCH"], "0")
            self.assertEqual(p4["env"]["STRATA_KV_GROW_INIT"], "0")
            self.assertEqual(p4["env"]["STRATA_KV_GROW_STEP"], "8192")
            self.assertEqual(p4["env"]["STRATA_KV_GROW_DEMOTE_RAM"], "1")
            self.assertEqual(p4["env"]["STRATA_PREFILL_LM_TOKENS"], "24576")
            self.assertEqual(p4["env"]["STRATA_PREFILL_CPU_SHARE_BATCH"], "1")
            self.assertEqual(p4["env"]["STRATA_COOP_ROUTE"], "1")
            self.assertEqual(p4["env"]["STRATA_COOP_ALPHA_RES"], "1.25")
            self.assertEqual(p4["env"]["STRATA_COOP_P_CORE"], "0.0")
            self.assertEqual(p4["env"]["STRATA_WATERFILL_MISS"], "1")
            self.assertEqual(p4["env"]["STRATA_WATERFILL_SOLVE"], "0")
            self.assertEqual(p4["env"]["STRATA_VERIFY_DEVICE_HITS"], "0")
            self.assertEqual(p4["env"]["STRATA_VERIFY_DEVICE_PLAN"], "1")
            self.assertEqual(p4["env"]["STRATA_BATCH_WIDE_DF2"], "0")
            self.assertEqual(p4["env"]["STRATA_BATCH_TOKEN_BUDGET"], "8")
            self.assertEqual(p4["env"]["STRATA_BATCH_MAX_GRAPHS"], "20")
            self.assertEqual(p4["env"]["STRATA_GRAPH_VRAM_FLOOR_MIB"], "256")
            self.assertEqual(p4["env"]["STRATA_SLOT_COPY_DIRECT"], "1")

            with mock.patch("serve.server.time.sleep"):
                v2 = svc.switch_main_model("qwen4-35b-a3b", parallel=2)
            self.assertEqual(v2["active_parallel"], 2)
            p2 = launched[-1]
            self.assertEqual(p2["args"][p2["args"].index("--vram-reserve-mib") + 1], "256")
            self.assertEqual(p2["args"][p2["args"].index("--adapt-async") + 1], "1")
            self.assertEqual(p2["env"]["STRATA_BATCH_WIDE_DF2"], "0")
            self.assertEqual(p2["env"]["STRATA_BATCH_TOKEN_BUDGET"], "8")
            self.assertEqual(p2["env"]["STRATA_BATCH_MAX_GRAPHS"], "20")
            self.assertEqual(p2["env"]["STRATA_GRAPH_VRAM_FLOOR_MIB"], "256")

            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["models"][0]["parallel"], 2)

            with mock.patch("serve.server.time.sleep"):
                v1 = svc.switch_main_model("qwen4-35b-a3b", parallel=1)
            self.assertEqual(v1["active_parallel"], 1)
            self.assertEqual(svc.requested_slots, 1)
            p1 = launched[-1]
            self.assertNotIn("--batch", p1["args"])
            self.assertIn("--kv-grow", p1["args"])
            self.assertEqual(p1["env"]["STRATA_COOP_ROUTE"], "0")
            self.assertEqual(p1["env"]["STRATA_WATERFILL_MISS"], "0")
            self.assertEqual(p1["env"]["STRATA_VERIFY_DEVICE_HITS"], "1")
            self.assertEqual(p1["env"]["STRATA_BATCH_MAX_GRAPHS"], "0")
            self.assertEqual(p1["env"]["STRATA_GRAPH_VRAM_FLOOR_MIB"], "0")

            saved2 = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved2["models"][0]["parallel"], 1)

    def test_validation_rejects_unoptimized_and_out_of_range_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc, _, _ = self._make_service(Path(td))
            with self.assertRaises(ValueError):
                svc.switch_main_model("nvidia-nemotron-3.5-bolt-e4b", parallel=4)
            with self.assertRaises(ValueError):
                svc.switch_main_model("qwen4-35b-a3b", parallel=0)
            with self.assertRaises(ValueError):
                svc.switch_main_model("qwen4-35b-a3b", parallel=6)
            with self.assertRaises(ValueError):
                svc.switch_main_model("qwen4-35b-a3b", parallel=True)  # type: ignore[arg-type]

    def test_rollback_restores_previous_model_and_parallel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            svc, _, _ = self._make_service(Path(td), fail_on_parallel=5)
            with mock.patch("serve.server.time.sleep"):
                svc.switch_main_model("qwen4-35b-a3b", parallel=3)
            self.assertEqual(svc.requested_slots, 3)
            with mock.patch("serve.server.time.sleep"):
                with self.assertRaises(RuntimeError):
                    svc.switch_main_model("qwen4-35b-a3b", parallel=5)
            self.assertEqual(svc.active_model_id, "qwen4-35b-a3b")
            self.assertEqual(svc.requested_slots, 3)
            self.assertEqual(svc.main_models_view()["active_parallel"], 3)

    def test_thread_local_last_prevents_parallel_decode_tok_s_clobber(self) -> None:
        import threading

        eng = object.__new__(srv.StrataEngine)
        eng._tls = threading.local()
        eng.last = {}
        results: dict[int, dict] = {}
        barrier = threading.Barrier(2)

        def worker(idx: int, tok_s: float) -> None:
            eng._set_last({"decode_tok_s": tok_s, "output_tokens": 100 + idx})
            barrier.wait()
            results[idx] = eng.thread_last()

        t1 = threading.Thread(target=worker, args=(1, 35.5))
        t2 = threading.Thread(target=worker, args=(2, 42.2))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(results[1]["decode_tok_s"], 35.5)
        self.assertEqual(results[2]["decode_tok_s"], 42.2)


if __name__ == "__main__":
    unittest.main()
