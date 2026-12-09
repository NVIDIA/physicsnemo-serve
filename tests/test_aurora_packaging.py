# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Check Aurora image qualification and the shared Earth2 runtime wiring."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from runtime_env_launcher import (
    _validate_one_gpu_executor_class_per_device,
    build_worker_launch_specs,
)


ROOT = Path(__file__).resolve().parents[1]
EARTH2_PYTHON = "/opt/physicsnemo-serve-venv/bin/python"
GPU = {
    "device_index": 0,
    "device_name": "test-gpu",
    "device_uuid": "GPU-test",
    "memory_mb": 81920,
}


def _registry():
    return json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())[
        "python_runtime_envs"
    ]


def _launch_specs(enabled_executor_classes):
    return build_worker_launch_specs(
        _registry(),
        namespace="test",
        pod_name="aurora-test",
        enabled_executor_classes=enabled_executor_classes,
        gpu_inventory=[GPU],
        worker_script="/app/scripts/inference_worker.py",
    )


def test_aurora_phases_use_same_runtime_as_existing_ensemble_plugin():
    manifest = yaml.safe_load(
        (ROOT / "plugins/e2s-aurora1p5-ensemble/plugin.yaml").read_text()
    )
    registry = _registry()
    runtime = manifest["runtime"]
    existing = yaml.safe_load((ROOT / "plugins/e2s-ensemble/plugin.yaml").read_text())[
        "runtime"
    ]
    assert runtime["executor_class"] == existing["executor_class"] == "earth2-gpu"
    for phase in ("prepare_executor_class", "readiness_executor_class"):
        assert runtime[phase] == existing[phase] == "earth2-cpu"
    for executor_class in ("earth2-cpu", "earth2-gpu"):
        assert registry[executor_class]["python_executable"] == EARTH2_PYTHON
        assert registry[executor_class]["launch"]["enabled"]


def test_default_workers_can_execute_aurora_without_an_additional_gpu_runtime():
    default_specs = _launch_specs(None)
    assert {"earth2-cpu", "earth2-gpu"} <= {
        spec["executor_class"] for spec in default_specs
    }
    _validate_one_gpu_executor_class_per_device(default_specs)

    selected_specs = _launch_specs({"earth2-cpu", "earth2-gpu"})
    assert {spec["executor_class"] for spec in selected_specs} == {
        "earth2-cpu",
        "earth2-gpu",
    }
    _validate_one_gpu_executor_class_per_device(selected_specs)
    gpu_spec = next(
        spec for spec in selected_specs if spec["executor_class"] == "earth2-gpu"
    )
    assert gpu_spec["argv"][0] == EARTH2_PYTHON
    assert gpu_spec["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert "earth2-gpu" in gpu_spec["env"]["GPU_STREAM_NAME"]


def test_production_image_packages_aurora_with_existing_model_extras():
    dockerfile = (ROOT / "Dockerfile.physicsnemo-serve.scicomp-rust-slim").read_text()
    # A plugin directory without its newer interpreter/dependencies is unusable
    # in production even though local contract tests can import stand-ins.
    requirements = re.findall(r'"earth2studio\[([^\]]+)\]==([^"\s]+)"', dockerfile)
    assert len(requirements) == 1
    extras, earth2studio_version = requirements[0]
    assert earth2studio_version == "0.20.0"
    assert set(extras.split(",")) == {
        "dlwp",
        "fcn",
        "fcn3",
        "stormcast",
        "stormscope",
        "perturbation",
        "data",
        "aurora",
    }
    assert (
        "COPY plugins/e2s-aurora1p5-ensemble /app/plugins/e2s-aurora1p5-ensemble"
        in dockerfile
    )
    assert '"microsoft-aurora==2.0.1"' in dockerfile
    assert "from aurora import AuroraV1p5Ensemble" in dockerfile
    assert "from earth2studio.models.px import Aurora1p5Ensemble" in dockerfile


def test_runtime_base_builds_torch_harmonics_after_installing_stable_torch():
    dockerfile = (ROOT / "Dockerfile.physicsnemo-serve.runtime-base").read_text()
    assert "torch==2.10.0+cu130" in dockerfile
    torch_install = dockerfile.index(
        '-r "$PHYSICSNEMO_SERVE_VENV/torch-constraints.txt"'
    )
    harmonics_install = dockerfile.index('"torch-harmonics==0.8.1"')
    assert torch_install < harmonics_install


def test_external_runtime_lock_supports_aurora_and_preserves_qualified_math_stack():
    runtime_dir = ROOT / "packaging/physicsnemo-serve-cmd/external-runtime"
    requirements = (runtime_dir / "requirements-earth2studio.txt").read_text()
    lock = (runtime_dir / "requirements-e2s.lock").read_text()
    assert "earth2studio[dlwp,fcn,fcn3,data,aurora]==0.20.0" in requirements
    versions = dict(re.findall(r"^([\w.-]+)==([^\s;\\]+)", lock, re.MULTILINE))
    for package, expected in {
        "earth2studio": "0.20.0",
        "microsoft-aurora": "2.0.1",
        "nvidia-physicsnemo": "2.1.1",
        "warp-lang": "1.15.0",
        "torch": "2.10.0+cu130",
        "torchvision": "0.25.0+cu130",
        "torch-harmonics": "0.9.1",
        "numpy": "2.2.6",
        "scipy": "1.18.0",
    }.items():
        assert versions[package] == expected
    assert "--python-version 3.12" in lock
    assert "--python-platform x86_64-manylinux_2_28" in lock
    assert "--torch-backend cu130" in lock
    # setup.sh installs with --require-hashes: every generated requirement,
    # including the source-pinned Makani archive, must retain its hashes.
    records = re.split(r"\n(?=[A-Za-z0-9])", lock)
    for record in records:
        if record.startswith("#") or not record.strip():
            continue
        assert re.search(r"--hash=sha256:[a-f0-9]{64}(?:\s|$)", record), record


@pytest.fixture
def smoke():
    source = ROOT / "qa" / "scripts" / "check_aurora_image.py"
    spec = importlib.util.spec_from_file_location("aurora_image_smoke", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_embedded_container_probe_compiles(smoke):
    compile(smoke.CONTAINER_PROBE, "<aurora-image-probe>", "exec")


@pytest.mark.parametrize(
    "plugin_id", ["e2s-deterministic-earth2", "e2s-deterministic-fcn"]
)
@pytest.mark.parametrize(
    "invalid", [None, "example", "request_schema", "result_schema"]
)
def test_offline_legacy_validation_checks_contract_without_loading_checkpoint(
    smoke, tmp_path, plugin_id, invalid
):
    function = next(
        node
        for node in ast.parse(smoke.CONTAINER_PROBE).body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_shipped_plugin"
    )

    def unexpected_full_validation(_root):
        pytest.fail(
            "offline legacy validation must not instantiate checkpoint workflows"
        )

    namespace = {"json": json, "validate_plugin": unexpected_full_validation}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), "<plugin-validation>", "exec"
        ),
        namespace,
    )
    (tmp_path / "examples").mkdir()
    (tmp_path / "workflow.py").write_text("raise RuntimeError('must never execute')\n")
    request_schema = {
        "type": "object",
        "required": ["value"],
        "properties": {"value": {"type": "integer"}},
    }
    result_schema = {"type": "object"}
    if invalid == "request_schema":
        request_schema["type"] = "invalid-json-schema-type"
    if invalid == "result_schema":
        result_schema["type"] = "invalid-json-schema-type"
    (tmp_path / "examples/default_request.json").write_text(
        json.dumps({"value": "invalid" if invalid == "example" else 1})
    )
    manifest = {
        "metadata": {"id": plugin_id},
        "ingress": {"json_schema_inline": request_schema},
        "outputs": {"result_schema_inline": result_schema},
    }
    if invalid:
        from jsonschema import SchemaError, ValidationError

        with pytest.raises((SchemaError, ValidationError)):
            namespace["validate_shipped_plugin"](tmp_path, manifest)
    else:
        result = namespace["validate_shipped_plugin"](tmp_path, manifest)
        assert result["constructor_invoked"] is False
        assert result["validation_scope"] == "inline_schemas_example_and_syntax"


@pytest.mark.parametrize("probe_fails", [False, True])
def test_smoke_pins_local_image_isolates_container_and_always_removes_it(
    smoke, monkeypatch, tmp_path, probe_fails
):
    calls = []

    def docker(command, **kwargs):
        calls.append((command, kwargs))
        assert command[0] == "docker"
        if command[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, "sha256:local-image\n", "")
        if command[1] == "exec":
            assert kwargs["input"] == smoke.CONTAINER_PROBE
            assert command[-4:] == [smoke.PYTHON, "-", "0.20.0", "2.0.1"]
            if probe_fails:
                raise subprocess.CalledProcessError(1, command, "", "failed probe")
            return subprocess.CompletedProcess(
                command,
                0,
                "package log\n"
                + smoke.RESULT_PREFIX
                + json.dumps({"scope": "cpu_image_smoke"}),
                "",
            )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(smoke.subprocess, "run", docker)
    report = tmp_path / "smoke.json"
    assert smoke.main(["candidate:local", "--report", str(report)]) == int(probe_fails)
    started = next(command for command, _ in calls if command[1] == "run")
    name = started[started.index("--name") + 1]
    assert name.startswith("aurora-image-smoke-")
    assert "--rm" in started and "--pull=never" in started
    assert "--network=none" in started
    assert not set(started) & {
        "--gpus",
        "--privileged",
        "--volume",
        "-v",
        "--publish",
        "-p",
    }
    assert "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES=earth2-cpu" in started
    assert "NVIDIA_VISIBLE_DEVICES=void" in started
    assert "REDIS_URL=redis://127.0.0.1:6379/0" in started
    assert started[-1] == "sha256:local-image"
    assert calls[-1][0] == ["docker", "rm", "--force", name]
    assert calls[-1][1]["check"] is False
    assert not any(
        command[1] in {"stop", "compose", "system", "network"} for command, _ in calls
    )
    if probe_fails:
        assert not report.exists()
        assert ["docker", "logs", "--tail", "100", name] in [
            command for command, _ in calls
        ]
    else:
        assert json.loads(report.read_text())["image_id"] == "sha256:local-image"
