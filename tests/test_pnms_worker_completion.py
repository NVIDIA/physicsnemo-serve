# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from scripts import inference_worker


@pytest.mark.parametrize("transport", ["sync", "async"])
@pytest.mark.parametrize("batched", [False, True], ids=["single", "batch"])
def test_only_the_gpu_stage_releases_the_allocation(monkeypatch, transport, batched):
    monkeypatch.setattr(inference_worker, "REDIS_STREAM_PREFIX", "test:")
    monkeypatch.setattr(
        inference_worker,
        "Output",
        lambda stream, payload, **fields: SimpleNamespace(
            stream=stream, payload=payload, **fields
        ),
    )
    streams = {
        "gpu": "test:execute.python.gpu:gpu:local:0",
        "cpu": "test:execute.python.cpu",
    }
    reservation = {"resource_id": 0, "memory_mb": 8192, "parent_run_id": "parent-a"}
    payload = {
        **reservation,
        "workflow_id": "mixed-workflow",
        "stage_context": {
            "current_stage_id": "gpu",
            "current_phase": "execute",
            "pipeline": [
                {"id": "gpu", "phase": "execute", "next": "cpu"},
                {
                    "id": "cpu",
                    "phase": "execute",
                    "queue": "execute.python.cpu",
                    "next": "results",
                },
                {"id": "results", "phase": "results"},
            ],
        },
    }
    output = {"run_id": "batch-a" if batched else "run-a", "status": "succeeded"}
    if batched:
        output["batch_results"] = [
            {
                "run_id": "run-a",
                "payload": {**reservation, "workflow_id": payload["workflow_id"]},
                "result": {"status": "succeeded"},
            }
        ]

    def complete(device_kind, payload, result):
        monkeypatch.setenv("GPU_DEVICE_KIND", device_kind)
        stream = streams[device_kind]
        if transport == "async":
            message = SimpleNamespace(stream=stream, payload=json.dumps(payload))
            forward_many = AsyncMock(return_value=[])
            asyncio.run(
                inference_worker.complete_job_async(
                    SimpleNamespace(forward_many=forward_many), message, result
                )
            )
            targets = forward_many.await_args.args[1]
            return [(target.stream, json.loads(target.payload)) for target in targets]

        client = Mock()
        inference_worker.complete_job(
            client, stream, {"payload": json.dumps(payload), "msg_id": "1-0"}, result
        )
        client.xack.assert_called_once_with(stream, "workers", "1-0")
        return [
            (stream, json.loads(fields["payload"]))
            for stream, fields in (call.args for call in client.xadd.call_args_list)
        ]

    (cpu_stream, cpu_payload), (release_stream, release) = complete(
        "gpu", payload, output
    )
    assert cpu_stream == streams["cpu"]
    assert {key: cpu_payload[key] for key in reservation} == reservation
    assert cpu_payload["stage_context"]["current_stage_id"] == "cpu"
    assert release_stream == "test:release"
    assert release["run_id"] == output["run_id"]
    assert {key: release[key] for key in reservation} == reservation

    cpu_outputs = complete(
        "cpu", cpu_payload, {"run_id": "run-a", "status": "succeeded"}
    )
    assert [stream for stream, _ in cpu_outputs] == ["test:results"]
    assert cpu_outputs[0][1]["run_id"] == "run-a"


def test_async_cpu_batch_without_item_outputs_acknowledges_source(monkeypatch):
    monkeypatch.setenv("GPU_DEVICE_KIND", "cpu")
    monkeypatch.setattr(inference_worker, "Output", Mock())
    message = SimpleNamespace(stream="execute.python.cpu", payload="{}")
    queue = SimpleNamespace(ack_message=AsyncMock(), forward_many=AsyncMock())

    asyncio.run(
        inference_worker.complete_job_async(
            queue,
            message,
            {"run_id": "batch-a", "status": "failed", "batch_results": []},
        )
    )

    queue.ack_message.assert_awaited_once_with(message)
    queue.forward_many.assert_not_called()
