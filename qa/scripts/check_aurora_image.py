#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a locally built production image using an isolated CPU-only container."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import uuid


PYTHON = "/opt/physicsnemo-serve-venv/bin/python"
RESULT_PREFIX = "AURORA_IMAGE_SMOKE_JSON="
CONTAINER_PROBE = r"""
import importlib
from importlib.metadata import version
from collections import OrderedDict
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import aurora
import earth2studio
from earth2studio.data import ARCO_ERA5, DataArrayFile
from earth2studio.io import ZarrBackend
from earth2studio.models.px import Aurora1p5Ensemble
from earth2studio.models.px import aurora1p5
from earth2studio.perturbation import Gaussian, Zero
from earth2studio.run import ensemble
import natten
import numpy as np
import physicsnemo
import redis
import torch
import torch_harmonics
import torchvision
import warp
import yaml
from torch_harmonics.attention import cuda_kernels_is_available as attention_has_cuda
from torch_harmonics.disco import cuda_kernels_is_available as disco_has_cuda

assert version("earth2studio") == sys.argv[1]
assert version("microsoft-aurora") == sys.argv[2]
expected_shared_versions = {
    "torch": "2.10.0+cu130", "torchvision": "0.25.0+cu130",
    "nvidia-physicsnemo": "2.2.2", "warp-lang": "1.15.0",
}
for name, expected in expected_shared_versions.items():
    assert version(name) == expected, (name, version(name), expected)
assert torch.version.cuda == "13.0", torch.version.cuda
assert natten.HAS_LIBNATTEN, "NATTEN compiled extension failed to load"
assert disco_has_cuda() and attention_has_cuda(), "Torch Harmonics CUDA extensions are missing"
assert Path(earth2studio.__file__).is_relative_to(sys.prefix)
assert aurora1p5.Aurora1p5Ensemble_model is aurora.AuroraV1p5Ensemble
assert not torch.cuda.is_available(), "CPU image smoke must not have GPU access"

report = {"scope": "cpu_image_smoke", "prediction_parity": "not_run",
          "versions": {name: version(name) for name in
                       ("earth2studio", "microsoft-aurora", "torch", "torchvision",
                        "nvidia-physicsnemo", "warp-lang", "torch-harmonics", "natten")},
          "interpreter": sys.executable}
report["compiled_extension_imports"] = {
    "torch_harmonics": str(torch_harmonics.__file__),
    "torch_harmonics_cuda": True,
    "natten": str(natten.__file__), "natten_has_libnatten": True,
}

# Earth2Studio 0.20 perturbations own their generator; request seeds must be
# supplied to that generator instead of relying on the process's global RNG.
first = Gaussian(noise_amplitude=0.1, seed=1000)
second = Gaussian(noise_amplitude=0.1, seed=1000)
values = torch.zeros(32, dtype=torch.float32, device="cpu")
coords = OrderedDict(sample=np.arange(32))
first_a, _ = first(values, coords)
second_a, _ = second(values, coords)
first_b, _ = first(values, coords)
second_b, _ = second(values, coords)
assert torch.equal(first_a, second_a), "same Gaussian seed produced different first draws"
assert torch.equal(first_b, second_b), "same Gaussian seed produced different second draws"
assert not torch.equal(first_a, first_b), "Gaussian RNG restarted instead of advancing"
assert torch.isfinite(first_a).all() and torch.isfinite(first_b).all()
report["gaussian_seed"] = {"same_seed_reproducible": True, "stream_advances": True}

config = json.loads(Path("/app/scripts/worker_runtime_config.json").read_text())
runtime_envs = config["python_runtime_envs"]
for name, kind in (("earth2-cpu", "cpu"), ("earth2-gpu", "gpu")):
    assert runtime_envs[name]["python_executable"] == sys.executable, name
    assert runtime_envs[name]["launch"]["device_kind"] == kind, name

workflow_id = "e2s-aurora1p5-ensemble"
root = Path("/app/plugins") / workflow_id
manifest = yaml.safe_load((root / "plugin.yaml").read_text())
assert manifest["metadata"]["id"] == workflow_id
assert manifest["runtime"]["executor_class"] == "earth2-gpu"
assert manifest["runtime"]["prepare_executor_class"] == "earth2-cpu"
assert manifest["runtime"]["readiness_executor_class"] == "earth2-cpu"
for fixture in ("workflow.py", "examples/default_request.json"):
    assert (root / fixture).is_file(), fixture

sys.path[:0] = ["/app/scripts", "/app/python"]
from plugin_dev import check_plugin, validate_plugin

def validate_shipped_plugin(plugin_root, plugin_manifest):
    plugin_id = plugin_manifest["metadata"]["id"]
    if plugin_id not in {"e2s-deterministic-earth2", "e2s-deterministic-fcn"}:
        result = validate_plugin(plugin_root)
        result["validation_scope"] = "full_plugin_contract"
        return result

    # These legacy constructors resolve checkpoints. Check their declared
    # contracts without instantiation in this deliberately offline CPU probe.
    from jsonschema import validators
    request_schema = plugin_manifest["ingress"]["json_schema_inline"]
    result_schema = plugin_manifest["outputs"]["result_schema_inline"]
    for schema in (request_schema, result_schema):
        validators.validator_for(schema).check_schema(schema)
    validator = validators.validator_for(request_schema)(request_schema)
    validator.validate(json.loads((plugin_root / "examples/default_request.json").read_text()))
    compile((plugin_root / "workflow.py").read_text(), str(plugin_root / "workflow.py"), "exec")
    return {"workflow_id": plugin_id, "status": "valid",
            "validation_scope": "inline_schemas_example_and_syntax",
            "constructor_invoked": False}

# This changes only this probe process, allowing checks of other shipped plugins.
os.environ.pop("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", None)
validated = []
legacy_offline_validation = {}
modules = set()
failures = {}
for plugin_root in sorted(Path("/app/plugins").iterdir()):
    manifest_path = plugin_root / "plugin.yaml"
    if not manifest_path.is_file():
        continue
    plugin_manifest = yaml.safe_load(manifest_path.read_text())
    if plugin_manifest.get("runtime", {}).get("executor_class") not in {
        "earth2-cpu", "earth2-gpu"
    }:
        continue
    try:
        validation = validate_shipped_plugin(plugin_root, plugin_manifest)
        if validation["validation_scope"] == "full_plugin_contract":
            validated.append(validation["workflow_id"])
        else:
            legacy_offline_validation[validation["workflow_id"]] = validation
        modules.update(plugin_manifest.get("developer", {}).get("readiness", {})
                       .get("python_modules", []))
    except Exception as exc:
        failures[plugin_root.name] = f"{type(exc).__name__}: {exc}"
for name in sorted(modules):
    try:
        importlib.import_module(name)
    except Exception as exc:
        failures[name] = f"{type(exc).__name__}: {exc}"
assert not failures, failures
assert workflow_id in validated
report["validated_earth2_plugins"] = validated
report["legacy_offline_validation"] = legacy_offline_validation
report["imported_readiness_modules"] = sorted(modules)
prepared = check_plugin(root, through_phase="prepare")
assert prepared["status"] == "ready", prepared
assert prepared["environment"]["status"] == "ready", prepared
report["aurora_prepare"] = prepared

base = "http://127.0.0.1:8080"
deadline = time.monotonic() + 180
while True:
    try:
        with urlopen(base + "/health", timeout=5) as response:
            assert response.status == 200
            assert response.read().decode().strip() == "ok"
        break
    except (OSError, URLError):
        if time.monotonic() >= deadline:
            raise
        time.sleep(1)

def get_json(path):
    with urlopen(base + path, timeout=180) as response:
        assert response.status == 200
        return json.load(response)

workflows = get_json("/v1/infer/workflows")
assert any(item["name"] == workflow_id for item in workflows["workflows"]), workflows
schema = get_json(f"/v1/infer/{workflow_id}/schema")
request_schema = schema["request_schemas"]["application/json"]
assert request_schema["required"] == ["forecast_times"], schema
assert request_schema["properties"]["nsteps"]["maximum"] == 336, schema
readiness = get_json(f"/v1/infer/{workflow_id}/readiness")
assert readiness["readiness"]["ready"] is True, readiness
report["http"] = {"health": "ok", "workflows": workflows,
                  "schema": schema, "readiness": readiness}

# Deliberately invalid ingress: never enqueue a valid forecast on this CPU host.
request = Request(base + f"/v1/infer/{workflow_id}/run", method="POST",
                  data=json.dumps({"parameters": {"forecast_times": [], "nsteps": 0}}).encode(),
                  headers={"Content-Type": "application/json"})
try:
    with urlopen(request, timeout=30) as response:
        raise AssertionError(f"invalid forecast unexpectedly accepted: {response.status}")
except HTTPError as exc:
    assert exc.code == 422, exc.read().decode()
    report["http"]["invalid_request_status"] = exc.code

client = redis.Redis.from_url("redis://127.0.0.1:6379", decode_responses=True)
deadline = time.monotonic() + 120
while True:
    workers = [json.loads(value) for value in client.hgetall("gpu:registry").values()]
    if workers:
        assert all(worker["device_kind"] == "cpu" for worker in workers), workers
        assert {worker["executor_class"] for worker in workers} == {"earth2-cpu"}, workers
        if all(worker["status"] == "available" for worker in workers):
            break
    if time.monotonic() >= deadline:
        raise AssertionError(f"CPU worker did not become available: {workers}")
    time.sleep(1)
report["cpu_workers"] = workers
print("AURORA_IMAGE_SMOKE_JSON=" + json.dumps(report, sort_keys=True))
"""


def _run(*arguments: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *arguments], check=True, text=True, capture_output=True, **kwargs
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Existing local production image tag or ID")
    parser.add_argument("--earth2studio-version", default="0.20.0")
    parser.add_argument("--aurora-version", default="2.0.1")
    parser.add_argument("--report", type=Path)
    arguments = parser.parse_args(argv)
    image_id = _run(
        "image", "inspect", "--format", "{{.Id}}", arguments.image, timeout=30
    ).stdout.strip()
    container = "aurora-image-smoke-" + uuid.uuid4().hex[:12]
    try:
        _run(
            "run",
            "--detach",
            "--rm",
            "--pull=never",
            "--name",
            container,
            "--network=none",
            "--env",
            "WORKERS=server,prepare,execute",
            "--env",
            "REDIS_URL=redis://127.0.0.1:6379/0",
            "--env",
            "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES=earth2-cpu",
            "--env",
            "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID=e2s-aurora1p5-ensemble",
            "--env",
            "PLUGIN_DIR=/app/plugins",
            "--env",
            "PORT=8080",
            "--env",
            "SERVER_PORT=8080",
            "--env",
            "HEALTH_STUB_ENABLED=false",
            "--env",
            "NVIDIA_VISIBLE_DEVICES=void",
            "--env",
            "CUDA_VISIBLE_DEVICES=",
            "--env",
            "HF_HUB_OFFLINE=1",
            "--env",
            "TRANSFORMERS_OFFLINE=1",
            image_id,
            timeout=30,
        )
        result = _run(
            "exec",
            "-i",
            container,
            PYTHON,
            "-",
            arguments.earth2studio_version,
            arguments.aurora_version,
            input=CONTAINER_PROBE,
            timeout=900,
        )
        payload = next(
            line[len(RESULT_PREFIX) :]
            for line in reversed(result.stdout.splitlines())
            if line.startswith(RESULT_PREFIX)
        )
        report = {"image": arguments.image, "image_id": image_id, **json.loads(payload)}
        if arguments.report:
            arguments.report.parent.mkdir(parents=True, exist_ok=True)
            arguments.report.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            print(exc.stdout or "", file=sys.stderr)
            print(exc.stderr or "", file=sys.stderr)
        print(f"Aurora CPU image smoke failed: {exc}", file=sys.stderr)
        logs = subprocess.run(
            ["docker", "logs", "--tail", "100", container],
            text=True,
            capture_output=True,
            timeout=30,
        )
        print(logs.stdout + logs.stderr, file=sys.stderr)
        return 1
    finally:
        subprocess.run(
            ["docker", "rm", "--force", container],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )


if __name__ == "__main__":
    raise SystemExit(main())
