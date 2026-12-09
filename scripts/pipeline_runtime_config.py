# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build worker stream and role configuration for a plugin pipeline."""

from __future__ import annotations

import copy
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
import re
from typing import Any


def direct_execute_stages(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    direct_stages = [
        copy.deepcopy(stage)
        for stage in stages
        if not (
            str(stage.get("phase") or "").strip() == "schedule"
            and str(stage.get("handler") or "").strip() == "schedule"
        )
    ]
    for index, stage in enumerate(direct_stages):
        stage["next"] = (
            str(direct_stages[index + 1]["id"])
            if index + 1 < len(direct_stages)
            else None
        )
    return direct_stages


def restore_timestamp_queues(
    stages: list[dict[str, Any]], manifest_path: Path
) -> list[dict[str, Any]]:
    if not any(isinstance(stage.get("queue"), datetime) for stage in stages):
        return stages

    import yaml

    # HTTP uses the authored timestamp as a stream name. A parsed datetime
    # cannot recover the original separator, fraction, or time zone spelling.
    class TimestampTextLoader(yaml.SafeLoader):
        pass

    TimestampTextLoader.add_constructor(
        "tag:yaml.org,2002:timestamp", yaml.SafeLoader.construct_scalar
    )
    authored = yaml.load(manifest_path.read_text(encoding="utf-8"), TimestampTextLoader)
    raw_stages = authored.get("pipeline", {}).get("stages", [])
    if len(raw_stages) != len(stages):
        return stages
    return [
        {**stage, "queue": raw["queue"]}
        if isinstance(stage.get("queue"), datetime)
        and isinstance(raw.get("queue"), str)
        else stage
        for stage, raw in zip(stages, raw_stages, strict=True)
    ]


def apply_hook_timeouts(
    roles: dict[str, Any], hook_timeouts: dict[str, Any] | None
) -> None:
    if hook_timeouts is None:
        return
    if not isinstance(hook_timeouts, dict):
        raise ValueError("runtime.hook_timeout_seconds must be an object")
    for role in ("prepare", "postprocess"):
        timeout = hook_timeouts.get(role)
        if timeout is None or role not in roles:
            continue
        if type(timeout) is not int or not 0 < timeout < 2**64:
            raise ValueError(
                f"runtime.hook_timeout_seconds.{role} must be a positive 64-bit unsigned integer"
            )
        role_settings = roles[role]
        role_settings["config"] = {
            **(role_settings.get("config") or {}),
            "hook_timeout_secs": timeout,
        }


def build_runtime_config(
    stages: list[dict[str, Any]],
    *,
    python_runtime_envs: dict[str, Any] | None = None,
    include_publish: bool = False,
    output_publication: dict[str, Any] | None = None,
    publish_role_config: dict[str, Any] | None = None,
    stream_prefix: str = "",
    shared_dlq_stream: str = "dlq",
    preserve_legacy_results_queue: bool = False,
    validate_direct_cpu_execute: bool = False,
    validate_scheduler_gpu_pool: bool = False,
    gpu_executor: str | None = None,
    use_prefetch: bool = True,
) -> dict[str, Any]:
    if not isinstance(shared_dlq_stream, str) or not shared_dlq_stream.strip():
        raise ValueError("The shared dead-letter stream must be a nonempty string.")
    python_runtime_envs = python_runtime_envs or {}
    streams: list[str] = []
    roles: dict[str, Any] = {}
    publish_queues: dict[str, None] = {}
    schedule_queue: str | None = None

    def add_stream(name: str) -> None:
        if name not in streams:
            streams.append(name)

    def add_role_input(role: str, queue: str, *, max_dequeue_items: int = 4) -> None:
        add_stream(queue)
        inputs = roles.setdefault(role, {"inputs": [], "outputs": []})["inputs"]
        if all(spec["stream"] != queue for spec in inputs):
            inputs.append(
                _input_stream_spec(queue, max_dequeue_items=max_dequeue_items)
            )

    for stage in stages:
        phase = str(stage.get("phase") or "").strip()
        handler = str(stage.get("handler") or "").strip()
        queue = stage.get("queue")
        if type(queue) is date:
            queue = queue.isoformat()
        if queue is not None and not isinstance(queue, str):
            raise ValueError(
                f"Quote the queue in pipeline stage {stage.get('id')!r} to make it a string."
            )
        trimmed_queue = queue.strip() if queue is not None else ""
        if not trimmed_queue:
            raise ValueError(f"Pipeline stage is missing queue: {stage}")
        if queue != trimmed_queue:
            raise ValueError(
                f"Pipeline stage {stage.get('id')!r} has a queue with surrounding whitespace."
            )
        if stream_prefix and queue.startswith(stream_prefix):
            raise ValueError(
                f"Pipeline stage {stage.get('id')!r} queue {queue!r} starts with "
                f"the deployment's Redis stream prefix {stream_prefix!r}. "
                "Declare a logical queue name without the prefix in plugin.yaml."
            )

        if (phase, handler) in {
            ("prepare", "plugin_phase"),
            ("prefetch", "prefetch"),
            ("postprocess", "plugin_phase"),
        }:
            add_role_input(phase, queue)
        elif phase == "schedule" and handler == "schedule":
            if queue == "release":
                raise ValueError("Schedule work cannot use the reserved release queue.")
            if schedule_queue is not None:
                if queue != schedule_queue:
                    raise ValueError(
                        "All schedule stages must use the same queue because the "
                        "scheduler listens to one work queue."
                    )
                continue
            schedule_queue = queue
            add_stream(queue)
            add_stream("release")
            roles["scheduler"] = {
                "inputs": [
                    _input_stream_spec(queue),
                    _input_stream_spec("release", poll_interval_ms=250, block_ms=500),
                ],
                "outputs": [],
                "config": {
                    # Local single-plugin run should schedule against the full advertised
                    # worker capacity instead of production safety headroom.
                    "memory_utilization_percent": 100,
                    # Keep local discovery responsive so users can submit example
                    # runs immediately after the local stack reports ready.
                    "gpu_discovery_interval_secs": 1,
                    "batching_enabled": True,
                    "max_batch_size": 4,
                    "max_batch_wait_ms": 200,
                },
            }
            # The scheduler expands fanout parents; collect gathers their children.
            add_role_input("collect", "collect")
        elif phase == "results" and handler == "persist_results":
            add_role_input("results", queue, max_dequeue_items=8)
        elif phase == "publish":
            publish_queues[queue] = None

    if include_publish or publish_queues:
        queues = list(publish_queues) or ["publish"]
        try:
            results_index = streams.index("results")
        except ValueError:
            results_index = len(streams)
        for queue in queues:
            if queue not in streams:
                streams.insert(results_index, queue)
                results_index += 1
        roles["publish"] = {
            "inputs": [_input_stream_spec(queue) for queue in queues],
            "outputs": [],
        }
        if publish_role_config is not None:
            roles["publish"]["config"] = copy.deepcopy(publish_role_config)

    if "results" not in roles and "publish" not in roles:
        raise ValueError("Plugin pipeline must include a results stage for local runs")
    effective = stages_before_publication(
        stages, include_publish=include_publish, use_prefetch=use_prefetch
    )
    # Publication moves publish/results to the tail, appending them if absent.
    tail_phase = "publish" if include_publish or publish_queues else None
    for before, after in pairwise([*effective, None]):
        if before["phase"] == "results":
            break
        if before["phase"] == "postprocess":
            next_phase = after["phase"] if after is not None else tail_phase
            if next_phase not in {"publish", "results"}:
                raise ValueError(
                    f"Postprocess stage {before['id']!r} must be followed by publish "
                    f"or results in the HTTP pipeline, got {next_phase!r}."
                )

    use_default_results_queue = True
    if preserve_legacy_results_queue and "results" in roles and "results" in streams:
        execute_successors = {
            after["phase"] if after is not None else None
            for before, after in pairwise([*effective, None])
            if before is not None and before["phase"] == "execute"
        }
        # Successful postprocess handoffs use the authored results queue.
        use_default_results_queue = execute_successors != {"postprocess"}
    if use_default_results_queue:
        # Python execute can publish terminal completions to the built-in queue.
        add_role_input("results", "results", max_dequeue_items=8)

    for stream in streams:
        if stream.endswith(":grp"):
            raise ValueError(
                f"Stream {stream!r} ends with ':grp', a suffix reserved for consumer group names."
            )

    # Worker roles use the same Redis consumer group for a given stream.
    input_roles: dict[str, str] = {}
    for role, role_config in roles.items():
        for spec in role_config["inputs"]:
            stream = spec["stream"]
            if stream == shared_dlq_stream:
                raise ValueError(
                    f"Queue {stream!r} is the shared dead-letter stream and cannot "
                    f"be used as input for role {role!r}."
                )
            owner = input_roles.setdefault(stream, role)
            if owner != role:
                raise ValueError(
                    f"Queue {stream!r} is shared by roles {owner!r} and {role!r}."
                )

    release_owner = input_roles.get("release")
    if release_owner is not None and release_owner != "scheduler":
        raise ValueError(
            f"Role {release_owner!r} cannot use the reserved release queue."
        )

    # The launcher creates execute streams from enabled pools. GPU workers
    # append their namespace, pod and device to the executor's stream prefix.
    cpu_execute_streams: set[str] = set()
    has_gpu_pool = False
    for executor, runtime in python_runtime_envs.items():
        if not isinstance(executor, str) or not executor.strip():
            raise ValueError(
                "python_runtime_envs keys must be nonempty executor classes."
            )
        executable = runtime.get("python_executable")
        if not isinstance(executable, str) or not executable.strip():
            raise ValueError(
                f"python_runtime_envs[{executor!r}].python_executable must be a nonempty string."
            )
        launch = runtime.get("launch") or {}
        if not launch.get("enabled"):
            continue
        device_kind = str(launch.get("device_kind") or "cpu").strip().lower()
        execute_stream = f"execute.{executor}"
        if device_kind == "cpu":
            cpu_execute_streams.add(execute_stream)
        elif device_kind == "gpu":
            has_gpu_pool = True
        gpu_prefix = f"{execute_stream}:gpu:"
        for stream in (*input_roles, shared_dlq_stream):
            if (device_kind == "cpu" and stream == execute_stream) or (
                device_kind == "gpu" and _is_gpu_execute_stream(stream, gpu_prefix)
            ):
                use = (
                    "as the shared dead-letter stream"
                    if stream == shared_dlq_stream
                    else f"as input for role {input_roles[stream]!r}"
                )
                raise ValueError(
                    f"Queue {stream!r} is reserved for execute workers for executor "
                    f"{executor!r} and cannot be used {use}."
                )

    if validate_direct_cpu_execute or gpu_executor is not None:
        _validate_scheduler_routes(effective, gpu_executor)

    if validate_direct_cpu_execute:
        scheduled = False
        for stage in effective:
            phase_handler = (stage["phase"], stage["handler"])
            if phase_handler == ("results", "persist_results"):
                break
            if phase_handler == ("execute", "plugin_phase") and not scheduled:
                queue = str(stage["queue"])
                if queue not in cpu_execute_streams:
                    raise ValueError(
                        f"Execute stage {stage['id']!r} routes directly to queue {queue!r} "
                        f"without an enabled CPU execute worker. Available queues are "
                        f"{sorted(cpu_execute_streams)}."
                    )
            scheduled = phase_handler == ("schedule", "schedule")

    if validate_scheduler_gpu_pool and schedule_queue is not None and not has_gpu_pool:
        raise ValueError(
            "The Python pipeline scheduler requires an enabled GPU executor. "
            "Use a GPU resource profile or route execute directly to a CPU worker."
        )

    config = {
        "stream_prefix": stream_prefix,
        "max_retries": 5,
        "shared_dlq_stream": shared_dlq_stream,
        "python_runtime_envs": python_runtime_envs,
        "streams": streams,
        "roles": roles,
    }
    if output_publication is not None:
        config["output_publication"] = output_publication
    return config


def _validate_scheduler_routes(
    stages: list[dict[str, Any]], gpu_executor: str | None
) -> None:
    for before, after in pairwise([None, *stages, None]):
        before_phase = before["phase"] if before else None
        after_phase = after["phase"] if after else None
        if before_phase == "results" and gpu_executor is None:
            break
        if before_phase == "schedule" and after_phase != "execute":
            raise ValueError(
                f"Pipeline schedule stage {before['id']!r} must be immediately followed by execute."
            )
        if (
            gpu_executor is not None
            and after_phase == "execute"
            and before_phase != "schedule"
        ):
            raise ValueError(
                f"Python GPU executor {gpu_executor!r} requires a schedule stage "
                f"immediately before execute stage {after['id']!r} to route to a device worker. "
                "Use a scheduled pipeline.profile such as 'batch', or add a stage with "
                "phase and handler 'schedule' before execute in pipeline.stages."
            )


def stages_before_publication(
    stages: list[dict[str, Any]], *, include_publish: bool, use_prefetch: bool
) -> list[dict[str, Any]]:
    # The HTTP server links enabled stages in array order and moves the first
    # publish and results stages to the tail when publishing.
    publish = next((stage for stage in stages if stage["phase"] == "publish"), None)
    results = None
    if publish is not None or include_publish:
        results = next((stage for stage in stages if stage["phase"] == "results"), None)
    return [
        stage
        for stage in stages
        if stage is not publish
        and stage is not results
        and (use_prefetch or stage["phase"] != "prefetch")
    ]


def _is_gpu_execute_stream(stream: str, gpu_prefix: str) -> bool:
    if not stream.startswith(gpu_prefix):
        return False
    namespace_and_pod, _, device_index = stream[len(gpu_prefix) :].rpartition(":")
    # An interior colon leaves a nonempty namespace and pod name.
    return (
        ":" in namespace_and_pod[1:-1]
        and re.fullmatch(r"0|[1-9][0-9]*", device_index) is not None
    )


def _input_stream_spec(
    stream: str,
    *,
    max_dequeue_items: int = 4,
    poll_interval_ms: int = 100,
    block_ms: int = 1000,
    reclaim_idle_ms: int = 60_000,
) -> dict[str, Any]:
    return {
        "stream": stream,
        "max_dequeue_items": max_dequeue_items,
        "poll_interval_ms": poll_interval_ms,
        "block_ms": block_ms,
        "reclaim_idle_ms": reclaim_idle_ms,
    }
