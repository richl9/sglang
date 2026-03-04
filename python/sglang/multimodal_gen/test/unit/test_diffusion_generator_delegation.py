"""
Regression tests for DiffGenerator delegation to GenerationService.
"""

from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.sample.sampling_params import DataType
from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


def _make_server_args(**overrides):
    base = dict(
        model_path="dummy-model",
        scheduler_port=30001,
        nccl_port=30002,
        master_port=30003,
        scheduler_endpoint="tcp://127.0.0.1:30001",
        prompt_file_path=None,
        warmup=False,
        lora_nickname="default",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_send_to_scheduler_uses_generation_service():
    server_args = _make_server_args()
    generator = DiffGenerator(server_args)
    called = {}
    expected = OutputBatch(output_file_paths=["/tmp/x.png"])

    class FakeService:
        def forward_sync(self, payload):
            called["payload"] = payload
            return expected

    generator.generation_service = FakeService()
    req_batch = [SimpleNamespace(prompt="hello")]
    got = generator._send_to_scheduler_and_wait_for_response(req_batch)

    assert called["payload"] == req_batch
    assert got is expected


def test_send_lora_request_delegates_to_control_sync():
    server_args = _make_server_args()
    generator = DiffGenerator(server_args)
    called = {}
    expected = SimpleNamespace(error=None, output={"status": "ok"})

    class FakeService:
        def control_sync(self, req, failure_msg):
            called["req"] = req
            called["failure_msg"] = failure_msg
            return expected

    generator.generation_service = FakeService()
    req = {"method": "set_lora"}
    got = generator._send_lora_request(req, "ok", "failed")

    assert called["req"] is req
    assert called["failure_msg"] == "failed"
    assert got is expected


def test_check_remote_scheduler_raises_when_ping_fails():
    server_args = _make_server_args()
    generator = DiffGenerator(server_args)

    class FakeService:
        def ping_sync(self):
            return False

    generator.generation_service = FakeService()
    with pytest.raises(ConnectionError, match="Could not connect to remote scheduler"):
        generator._check_remote_scheduler()


def test_generate_delegates_request_build_and_forward(monkeypatch):
    server_args = _make_server_args()
    generator = DiffGenerator(server_args)
    called = {"build": 0, "forward": 0}

    sampling_params = SimpleNamespace(prompt=None)
    target = (
        "sglang.multimodal_gen.runtime.entrypoints.diffusion_generator."
        "SamplingParams.from_user_sampling_params_args"
    )
    monkeypatch.setattr(
        target,
        lambda *args, **kwargs: sampling_params,
    )

    class FakeReq:
        prompt = "hello"
        width = 64
        height = 64
        num_frames = 1
        save_output = True
        return_file_paths_only = True
        data_type = DataType.IMAGE
        fps = 24

        @staticmethod
        def output_file_path(_num_outputs, _idx):
            return "/tmp/result.png"

    class FakeService:
        def build_request(self, passed_server_args, passed_sampling_params):
            called["build"] += 1
            assert passed_server_args is server_args
            assert passed_sampling_params is sampling_params
            return FakeReq()

        def forward_sync(self, payload):
            called["forward"] += 1
            assert len(payload) == 1
            assert payload[0].prompt == "hello"
            return OutputBatch(
                output=None,
                output_file_paths=["/tmp/result.png"],
                peak_memory_mb=1.23,
            )

    generator.generation_service = FakeService()
    output = generator.generate({"prompt": "hello"})

    assert called["build"] == 1
    assert called["forward"] == 1
    assert output is not None
    assert output.output_file_path == "/tmp/result.png"


def test_shutdown_uses_generation_service_lifecycle():
    server_args = _make_server_args()
    generator = DiffGenerator(server_args)
    called = {"shutdown_sent": 0, "closed": 0}

    class FakeService:
        def forward_sync(self, req):
            called["shutdown_sent"] += 1
            assert req.__class__.__name__ == "ShutdownReq"
            return SimpleNamespace(error=None)

        def close_sync(self):
            called["closed"] += 1

    class FakeProcess:
        name = "fake-worker"

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

        def terminate(self):
            raise AssertionError("terminate should not be called for non-alive process")

    generator.generation_service = FakeService()
    generator.local_scheduler_process = [FakeProcess()]
    generator.owns_scheduler_client = True
    generator.shutdown()

    assert called["shutdown_sent"] == 1
    assert called["closed"] == 1
    assert generator.local_scheduler_process is None
    assert generator.owns_scheduler_client is False
