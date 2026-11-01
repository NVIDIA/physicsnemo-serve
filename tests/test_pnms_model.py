from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import shutil
from textwrap import dedent
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import compatibility, model, native  # noqa: E402
from test_pnms_python_cli import executable as python_executable  # noqa: E402
from test_pnms_workflow_cache import COMPILER_TEST_ENV_VARS  # noqa: E402
from test_pnms_workflow_cache import cmake_workflow  # noqa: E402,F401


pytestmark = pytest.mark.usefixtures("fixture_nvidia_smi")

FIXTURE_NVIDIA_SMI = "fixture-nvidia-smi"


@pytest.fixture
def fixture_nvidia_smi(monkeypatch):
    original = shutil.which
    monkeypatch.setattr(
        model.shutil,
        "which",
        lambda command, **kwargs: (
            FIXTURE_NVIDIA_SMI
            if command == "nvidia-smi"
            else original(command, **kwargs)
        ),
    )


def project(tmp_path, backend="aoti"):
    root = tmp_path / "app"
    source = root / "model"
    source.mkdir(parents=True)
    weights = tmp_path / "trained" / "weights.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"model weights")
    (source / "build_adapter.py").write_text("def create_model(config): pass\n")
    (source / "model-build.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "name": "affine",
                "version": "1",
                "adapter": "build_adapter.py",
                "source": [],
                "checkpoint": str(weights),
                "config": {"scale": 2},
                "backends": [backend],
                "executor": "container",
                "device": "cuda",
            }
        )
    )
    (source / "model-build.lock.json").write_text('{"original": true}')
    return {
        "root": root,
        "name": "app",
        "backend": backend,
        "models": {"primary": {"project": source / "model-build.json"}},
        "build": {},
    }


def recipe_project(tmp_path):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "recipe": "recipe/recipe.json",
                "backends": ["aoti"],
            }
        )
    )
    recipe_root = path.parent / "recipe"
    recipe_root.mkdir()
    recipe_path = recipe_root / "recipe.json"
    recipe_path.write_text(
        json.dumps(
            {
                "format_version": 2,
                "name": "affine",
                "version": "1",
                "adapter": "export.py",
                "factory": "create_one",
                "cases": "create_cases",
                "input_names": ["input"],
                "output_names": ["output"],
                "dtype": "float32",
                "shape": [4],
                "supported_backends": ["aoti"],
                "default_backend": "aoti",
                "checkpoint": {"path": "weights.pt", "format": "torch-state-dict"},
            },
            indent=4,
        )
        + "\n"
    )
    (recipe_root / "export.py").write_text(
        "def create_one(): pass\ndef create_two(): pass\ndef create_cases(): pass\n"
    )
    (recipe_root / "weights.pt").write_bytes(b"recipe weights")
    return app, recipe_path


def fake_runtime(tmp_path):
    prefix = tmp_path / "sdk"
    executable = prefix / "bin/physicsnemo-infer"
    executable.parent.mkdir(parents=True)
    executable = python_executable(executable, "raise SystemExit(0)\n")
    config = prefix / "lib/cmake/PhysicsNeMoInference/PhysicsNeMoInferenceConfig.cmake"
    config.parent.mkdir(parents=True)
    config.write_text("# installed SDK\n")
    header = prefix / "include/physicsnemo/inference/runtime.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("// installed SDK header\n")
    (prefix / "lib/libphysicsnemo_inference.a").write_bytes(b"SDK library")
    for backend in ("aoti", "tensorrt"):
        (prefix / f"lib/libphysicsnemo_inference_{backend}.a").write_bytes(
            b"backend SDK library"
        )
    return executable, prefix


class Runner:
    def __init__(self, *, failure=None, gpus=None):
        self.calls = []
        self.failure = failure
        self.gpus = gpus or [
            {
                "name": "NVIDIA H100",
                "uuid": "GPU-abcd",
                "major": 9,
                "minor": 0,
                "total_memory": 85899345920,
            }
        ]

    def __call__(self, command, **kwargs):
        command = [str(part) for part in command]
        self.calls.append((command, kwargs))
        if any(part.startswith("--query-gpu=") for part in command):
            return subprocess.CompletedProcess(command, 0, "570.195.03, Disabled\n", "")
        if command == [kwargs.get("env", {}).get("CUDACXX"), "--version"]:
            return subprocess.CompletedProcess(command, 0, "CUDA compiler\n", "")
        if model._AOTI_COMPILER_PROBE in command:
            return subprocess.CompletedProcess(
                command,
                0,
                json.dumps({"command": "fixture-cxx", "version": "compiler version"}),
                "",
            )
        if "-c" in command and command[command.index("-c") + 1] == compatibility.PROBE:
            return subprocess.CompletedProcess(
                command,
                0,
                json.dumps({"schema_version": 1, "system_libraries": {}}),
                "",
            )
        if "-c" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                json.dumps(
                    {
                        "python": "3.12.0",
                        "torch": "2.8.0+cu128",
                        "cuda": "12.8",
                        "tensorrt": "10.14.1",
                        "torch_root": "/torch",
                        "libc": ["glibc", "2.35"],
                        "cxx11_abi": True,
                        "gpus": self.gpus,
                    }
                ),
                "",
            )
        operation = "check" if "check" in command else "build"
        if self.failure:
            return subprocess.CompletedProcess(
                command,
                1,
                json.dumps(
                    {
                        "schema_version": 1,
                        "status": "failed",
                        "stage": "export",
                        "diagnostics": [
                            {"code": "TEST_FAILURE", "message": self.failure}
                        ],
                    }
                ),
                "original compiler diagnostic\n",
            )
        if "--output" in command:
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir(parents=True)
            package = destination / "model"
            package.mkdir()
            backend = (
                command[command.index("--backend") + 1]
                if "--backend" in command
                else "aoti"
            )
            variant = package / "backends" / backend
            variant.mkdir(parents=True)
            (variant / "model.json").write_text("{}")
            (package / "model-release.json").write_text(
                json.dumps(
                    {
                        "format_version": 1,
                        "variants": {backend: {"package": f"backends/{backend}"}},
                    }
                )
            )
        else:
            package = None
        status = (
            ("configuration-ok" if "--config-only" in command else "checked")
            if operation == "check"
            else "complete"
        )
        return subprocess.CompletedProcess(
            command,
            0,
            json.dumps(
                {
                    "schema_version": 1,
                    "status": status,
                    "artifacts": {"package": str(package)} if package else {},
                }
            ),
            "builder diagnostics\n",
        )


def test_build_captures_model_inputs_preserves_original_and_returns_package(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    source = app["models"]["primary"]["project"]
    original = {p: p.read_bytes() for p in source.parent.iterdir()}
    runtime, prefix = fake_runtime(tmp_path)
    runner = Runner()
    result = model.build_models(
        app,
        tmp_path / "attempt",
        repository=ROOT,
        python=Path(sys.executable),
        runtime=runtime,
        sdk_prefix=prefix,
        runner=runner,
    )
    assert "primary" in result["models"]
    built = result["models"]["primary"]
    assert Path(built["package"]).is_dir()
    assert (
        Path(built["package"])
        .relative_to(Path(built["output_root"]) / "model")
        .as_posix()
        == "backends/aoti"
    )
    assert built["backend"] == "aoti"
    calls = [(cmd, kw) for cmd, kw in runner.calls if "build" in cmd]
    assert len(calls) == 1
    cmd, kw = calls[0]
    captured = Path(cmd[cmd.index("build") + 1])
    assert captured != source
    captured_config = json.loads(captured.read_text())
    copied_weights = Path(captured_config["checkpoint"])
    assert copied_weights.is_relative_to(tmp_path / "attempt")
    assert copied_weights.read_bytes() == b"model weights"
    assert cmd[cmd.index("--executor") + 1] == "local"
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert result["environment"]["gpu"]["driver_version"] == "570.195.03"
    assert result["environment"]["gpu"]["mig_mode"] == "Disabled"
    assert all("docker" not in cmd for cmd, _ in runner.calls)
    assert original == {p: p.read_bytes() for p in source.parent.iterdir()}


def test_missing_nvidia_smi_stops_before_native_sdk_and_model_build(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    which = model.shutil.which
    monkeypatch.setattr(
        model.shutil,
        "which",
        lambda name, **kwargs: None if name == "nvidia-smi" else which(name, **kwargs),
    )
    runner = Runner()
    cache = tmp_path / "cache"

    with pytest.raises(model.ModelError, match=r"nvidia-smi.*PATH"):
        model.build_models(
            project(tmp_path),
            tmp_path / "attempt",
            repository=ROOT,
            cache_dir=cache,
            runner=runner,
        )

    assert len(runner.calls) == 1
    assert model._PROBE in runner.calls[0][0]
    assert not cache.exists()


def test_build_failure_retains_original_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("CUDACXX", sys.executable)
    runtime, prefix = fake_runtime(tmp_path)
    with pytest.raises(model.ModelError, match="unsupported operator"):
        model.build_models(
            project(tmp_path),
            tmp_path / "attempt",
            repository=ROOT,
            runtime=runtime,
            sdk_prefix=prefix,
            runner=Runner(failure="unsupported operator"),
        )
    assert any(
        "original compiler diagnostic" in path.read_text()
        for path in (tmp_path / "attempt").rglob("stderr.log")
    )


def test_config_only_does_not_probe_cuda_or_require_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runner = Runner()
    result = model.check_models(
        project(tmp_path),
        tmp_path / "checks",
        repository=ROOT,
        config_only=True,
        runner=runner,
    )
    assert result["models"]["primary"]["result"]["status"] == "configuration-ok"
    assert not any(
        "-c" in command or "docker" in command for command, _ in runner.calls
    )


@pytest.mark.parametrize(
    ("adapter", "recipe_name"),
    [
        ("export.py", "recipe.json"),
        ("_inputs/config/data.py", "recipe.json"),
        ("export.py", "_inputs"),
    ],
    ids=["basic", "adapter-dir-conflict", "recipe-name-conflict"],
)
def test_public_config_check_captures_relative_recipe_inputs(
    tmp_path, adapter, recipe_name
):
    app, recipe_path = recipe_project(tmp_path)
    project_path = app["models"]["primary"]["project"]
    if recipe_name != recipe_path.name:
        recipe_path = recipe_path.rename(recipe_path.with_name(recipe_name))
        project_data = json.loads(project_path.read_text())
        project_data["recipe"] = f"recipe/{recipe_name}"
        project_path.write_text(json.dumps(project_data))
    (project_path.parent / "model-build.lock.json").write_text(
        '{"format_version": 1, "entries": {}}'
    )
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )
    recipe = json.loads(recipe_path.read_text())
    adapter_path = recipe_path.parent / adapter
    if adapter != recipe["adapter"]:
        adapter_path.parent.mkdir(parents=True)
        (recipe_path.parent / recipe["adapter"]).rename(adapter_path)
        recipe["adapter"] = adapter
    config = recipe_path.parent / "settings/data.py"
    asset = recipe_path.parent / "assets/data.py"
    config.parent.mkdir()
    asset.parent.mkdir()
    config.write_bytes(b'{"scale": 2}\n')
    asset.write_bytes(b"model asset")
    recipe["config"] = {
        "path": "settings/data.py",
        "sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }
    recipe["assets"] = {"auxiliary": {"path": "assets/data.py"}}
    recipe_path.write_text(json.dumps(recipe))
    original = {p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()}
    options = [
        "--config-only",
        "--runtime",
        str(Path(sys.executable).resolve()),
        "--json",
    ]
    builder = subprocess.run(
        [
            sys.executable,
            str(ROOT / "native-inference/pnms-model-builder"),
            "check",
            str(project_path),
            "--executor",
            "local",
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert builder.returncode == 0, builder.stderr or builder.stdout
    assert json.loads(builder.stdout)["status"] == "configuration-ok"

    checked = subprocess.run(
        [sys.executable, str(ROOT / "pnms"), "check", str(app["root"]), *options],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert original == {p: p.read_bytes() for p in original}
    assert checked.returncode == 0, checked.stderr or checked.stdout
    record = json.loads(checked.stdout)["models"]["primary"]
    assert record["result"]["status"] == "configuration-ok"
    captured_project = Path(record["project_capture"])
    recipe_link = Path(json.loads(captured_project.read_text())["recipe"])
    assert not recipe_link.is_absolute()
    captured_recipe = captured_project.parent / recipe_link
    staged = json.loads(captured_recipe.read_text())
    assert (captured_recipe.parent / staged["adapter"]).read_bytes() == original[
        adapter_path
    ]
    identities = json.loads((captured_project.parent / "capture.json").read_text())[
        "inputs"
    ]
    assert identities[str(recipe_path)] == {
        "sha256": hashlib.sha256(original[recipe_path]).hexdigest(),
        "size_bytes": len(original[recipe_path]),
    }
    for authored, captured in (
        (recipe["config"], staged["config"]),
        (recipe["checkpoint"], staged["checkpoint"]),
        (recipe["assets"]["auxiliary"], staged["assets"]["auxiliary"]),
    ):
        relative = Path(captured["path"])
        assert not relative.is_absolute()
        assert ".." not in relative.parts
        source = recipe_path.parent / authored["path"]
        assert (captured_recipe.parent / relative).read_bytes() == original[source]
        assert identities[str(source)] == {
            "sha256": hashlib.sha256(original[source]).hexdigest(),
            "size_bytes": len(original[source]),
        }


@pytest.mark.parametrize("path_kind", ["absolute", "parent", "symlink"])
def test_capture_rejects_noncontained_recipe_input(tmp_path, path_kind):
    app, recipe_path = recipe_project(tmp_path)
    outside = recipe_path.parent.parent / "weights.pt"
    outside.write_bytes(b"outside recipe")
    if path_kind == "absolute":
        path = outside.as_posix()
    elif path_kind == "parent":
        path = "../weights.pt"
    else:
        try:
            (recipe_path.parent / "linked").symlink_to(
                outside.parent, target_is_directory=True
            )
        except OSError:
            pytest.skip("directory symlinks are unavailable")
        path = "linked/weights.pt"
    recipe = json.loads(recipe_path.read_text())
    recipe["checkpoint"]["path"] = path
    recipe_path.write_text(json.dumps(recipe))

    destination = tmp_path / "capture"
    with pytest.raises(model.ModelError, match="recipe directory|contains a symlink"):
        model._capture(app["models"]["primary"]["project"], destination, "aoti")

    assert not list(destination.rglob("weights.pt"))


@pytest.mark.parametrize("operation", ["build", "check"])
@pytest.mark.parametrize("profile", [None, "selected"])
def test_model_architecture_conflict_stops_before_sdk_or_builder(
    tmp_path, monkeypatch, operation, profile
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    selection = app["models"]["primary"]
    source = selection["project"]
    document = json.loads(source.read_text())
    if profile:
        document["profiles"] = {profile: {"required_gpu_arch": "sm90"}}
        selection["profile"] = profile
    else:
        document["required_gpu_arch"] = "sm90"
    source.write_text(json.dumps(document))
    runtime, prefix = fake_runtime(tmp_path)
    runner = Runner(
        gpus=[{"name": "Blackwell", "uuid": "GPU-abcd", "major": 10, "minor": 0}]
    )

    with pytest.raises(model.ModelError, match="requires GPU architecture sm90.*sm100"):
        getattr(model, f"{operation}_models")(
            app,
            tmp_path / "attempt",
            repository=ROOT,
            runtime=runtime,
            sdk_prefix=prefix,
            runner=runner,
        )
    assert not any(
        "check" in command or "build" in command or command[0] == "cmake"
        for command, _ in runner.calls
    )


def test_model_capture_preserves_large_authored_integers(tmp_path):
    app = project(tmp_path)
    source = app["models"]["primary"]["project"]
    document = json.loads(source.read_text())
    seed = 2**64 + 1
    document["config"]["seed"] = seed
    source.write_text(json.dumps(document))

    captured, _, _ = model._capture(source, tmp_path / "capture", "aoti")
    value = json.loads(captured.read_text())["config"]["seed"]

    assert type(value) is int
    assert value == seed


@pytest.mark.parametrize("value", [None, [], "invalid", 1, False])
@pytest.mark.parametrize("input_kind", ["project", "recipe"])
def test_config_check_rejects_non_object_model_json(tmp_path, input_kind, value):
    app, recipe = recipe_project(tmp_path)
    path = recipe if input_kind == "recipe" else app["models"]["primary"]["project"]
    path.write_text(json.dumps(value))
    output = tmp_path / "attempt"

    with pytest.raises(
        model.ModelError, match=f"Cannot read model {input_kind}.*JSON object"
    ):
        model.check_models(
            app, output, repository=ROOT, config_only=True, runner=Runner()
        )

    assert not (output / "captures").exists()


@pytest.mark.parametrize(
    ("format_version", "invalid_input"),
    [(1, "project"), (2, "project"), (1, "recipe")],
    ids=["format-1-project", "format-2-project", "format-1-recipe"],
)
@pytest.mark.parametrize(
    "invalid_json",
    ["top-duplicate", "nested-duplicate", "NaN", "Infinity", "-Infinity"],
)
def test_public_config_check_rejects_invalid_model_json_before_capture(
    tmp_path, format_version, invalid_input, invalid_json
):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    document = json.loads(path.read_text())
    document.update(
        format_version=format_version,
        executor="local",
        device="cpu",
        config="config.json",
        assets={"auxiliary": "asset.dat"},
    )
    (path.parent / "config.json").write_text('{"scale": 2}')
    (path.parent / "asset.dat").write_bytes(b"project asset")
    (path.parent / "build_adapter.py").write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    if format_version == 1:
        for field in ("name", "version", "adapter", "source"):
            document.pop(field)
        document["recipe"] = "recipe/recipe.json"
        recipe_root = path.parent / "recipe"
        recipe_root.mkdir()
        recipe = {
            "format_version": 2,
            "name": "configured",
            "version": "0.1.0",
            "adapter": "export.py",
            "factory": "create_model",
            "cases": "create_cases",
            "input_names": ["input"],
            "output_names": ["output"],
            "dtype": "float32",
            "shape": [4],
            "supported_backends": ["aoti"],
            "default_backend": "aoti",
            "config": {"path": "config.json"},
            "checkpoint": {"path": "weights.pt", "format": "torch-state-dict"},
            "assets": {"auxiliary": {"path": "asset.dat"}},
        }
        (recipe_root / "recipe.json").write_text(json.dumps(recipe))
        (recipe_root / "export.py").write_text(
            "raise AssertionError('configuration checks must not import model code')\n"
        )
        (recipe_root / "config.json").write_text("{}")
        (recipe_root / "weights.pt").write_bytes(b"recipe weights")
        (recipe_root / "asset.dat").write_bytes(b"recipe asset")
    path.write_text(json.dumps(document))
    invalid_path = path if invalid_input == "project" else recipe_root / "recipe.json"
    invalid_document = json.loads(invalid_path.read_text())
    if invalid_json == "top-duplicate":
        fragment = (
            '"config": {"path": "config.json"}'
            if invalid_input == "recipe"
            else '"config": "config.json"'
        )
        diagnostic = "duplicate JSON field: config"
    elif invalid_json == "nested-duplicate":
        if invalid_input == "recipe":
            invalid_document.pop("config")
            fragment = '"config": {"path": "config.json", "path": "config.json"}'
            diagnostic = "duplicate JSON field: path"
        else:
            fragment = '"profiles": {"unused": {"device": "cpu", "device": "cpu"}}'
            diagnostic = "duplicate JSON field: device"
    else:
        if invalid_input == "recipe":
            invalid_document.pop("shape")
            fragment = f'"shape": [{invalid_json}]'
        else:
            fragment = f'"profiles": {{"unused": {{"device": {invalid_json}}}}}'
        diagnostic = f"nonfinite JSON value: {invalid_json}"
    invalid_path.write_text(json.dumps(invalid_document)[:-1] + ", " + fragment + "}\n")
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )
    original = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if invalid_input == "project":
        builder = subprocess.run(
            [
                sys.executable,
                str(ROOT / "native-inference/pnms-model-builder"),
                "check",
                str(path),
                "--executor",
                "local",
                "--config-only",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert builder.returncode == 2, builder.stderr or builder.stdout
        assert (diagnostic if "duplicate" in invalid_json else "non-finite") in (
            builder.stderr + builder.stdout
        )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "pnms"),
            "check",
            str(app["root"]),
            "--config-only",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert original == {p: p.read_bytes() for p in original}
    assert completed.returncode == 2, completed.stderr or completed.stdout
    assert diagnostic in completed.stderr
    assert not any(p.is_file() for p in (app["root"] / ".pnms/checks").rglob("*"))


@pytest.mark.parametrize(
    "asset_name",
    ["../" * 9 + "victim", "..\\" * 9 + "victim", "/victim", "C:\\victim"],
    ids=["posix-traversal", "windows-traversal", "posix-absolute", "windows-absolute"],
)
def test_public_config_check_rejects_recipe_asset_names_before_copy(
    tmp_path, asset_name
):
    app = tmp_path / "app"
    recipe_root = app / "model/recipe"
    recipe_root.mkdir(parents=True)
    (app / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )
    (recipe_root.parent / "model-build.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "recipe": "recipe/recipe.json",
                "backends": ["aoti"],
                "executor": "local",
                "device": "cpu",
            }
        )
    )
    recipe = {
        "format_version": 2,
        "name": "configured",
        "version": "0.1.0",
        "adapter": "export.py",
        "factory": "create_model",
        "cases": "create_cases",
        "input_names": ["input"],
        "output_names": ["output"],
        "dtype": "float32",
        "shape": [4],
        "supported_backends": ["aoti"],
        "default_backend": "aoti",
        "config": {"path": "config.json"},
        "checkpoint": {"path": "weights.pt", "format": "torch-state-dict"},
        "assets": {asset_name: {"path": "value.dat"}},
    }
    (recipe_root / "recipe.json").write_text(json.dumps(recipe))
    (recipe_root / "export.py").write_text(
        "raise AssertionError('configuration checks must not import model code')\n"
    )
    (recipe_root / "config.json").write_text("{}")
    (recipe_root / "weights.pt").write_bytes(b"opaque weights")
    (recipe_root / "value.dat").write_bytes(b"REPLACED")
    victim = app / "victim/value.dat"
    victim.parent.mkdir()
    victim.write_bytes(b"ORIGINAL")

    completed = subprocess.run(
        [sys.executable, str(ROOT / "pnms"), "check", str(app), "--config-only"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert victim.read_bytes() == b"ORIGINAL"
    assert completed.returncode == 2, completed.stderr or completed.stdout
    assert "Invalid model recipe asset name" in completed.stderr
    assert not list((app / ".pnms/checks").rglob("export.py"))


@pytest.mark.parametrize("backend", ["aoti", "tensorrt"])
@pytest.mark.parametrize("default_profile", [False, True], ids=["explicit", "default"])
def test_public_config_check_selects_backend_from_multi_backend_profile(
    tmp_path, backend, default_profile
):
    app = project(tmp_path, backend)
    path = app["models"]["primary"]["project"]
    (path.parent / "build_adapter.py").write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    document = json.loads(path.read_text())
    dual = {
        "backends": ["aoti", "tensorrt"],
        "aoti_profile": "aten-boundary-exact-v3",
        "aoti_options": {"shape_padding": False},
        "tensorrt_profile": (
            "baseline" if backend == "aoti" else "provider-default-exact-v1"
        ),
        "required_gpu_arch": "sm90",
    }
    document["profiles"] = {"dual": dual, "other": {"backends": ["aoti"]}}
    document["default_profile"] = "dual" if default_profile else "other"
    path.write_text(json.dumps(document, indent=2) + "\n")
    original = {p: p.read_bytes() for p in path.parent.iterdir()}
    profile_setting = "" if default_profile else "    profile: dual\n"
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
        f"{profile_setting}build:\n  backend: {backend}\n"
    )
    builder = subprocess.run(
        [
            sys.executable,
            str(ROOT / "native-inference/pnms-model-builder"),
            "check",
            str(path),
            "--profile",
            "dual",
            "--backend",
            backend,
            "--executor",
            "local",
            "--config-only",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert builder.returncode == 0, builder.stderr or builder.stdout
    expected = json.loads(builder.stdout)["effective_config"]
    assert expected["backends"] == [backend]

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "pnms"),
            "check",
            str(app["root"]),
            "--config-only",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert original == {p: p.read_bytes() for p in path.parent.iterdir()}
    assert completed.returncode == 0, completed.stderr or completed.stdout
    record = json.loads(completed.stdout)["models"]["primary"]
    captured = Path(record["project_capture"])
    staged = json.loads(captured.read_text())
    assert staged["profiles"] == {
        "dual": {**dual, "backends": [backend]},
        "other": document["profiles"]["other"],
    }
    assert (
        json.loads((captured.parent / "original-model-build.json").read_text())
        == document
    )
    assert (
        captured.parent / "original-model-build.lock.json"
    ).read_bytes() == original[path.parent / "model-build.lock.json"]
    assert record["result"]["status"] == "configuration-ok"
    assert record["result"]["profile"] == "dual"
    for field in (
        "backends",
        "aoti_profile",
        "aoti_options",
        "tensorrt_profile",
        "required_gpu_arch",
    ):
        assert record["result"]["effective_config"][field] == expected[field]


@pytest.mark.parametrize("backend_setting", ["implicit", "base", "profile"])
def test_public_config_check_uses_legacy_recipe_backend(tmp_path, backend_setting):
    path = tmp_path / "model-build.json"
    document = {
        "format_version": 1,
        "model": "affine",
        "executor": "local",
        "runtime": sys.executable,
    }
    if backend_setting == "base":
        document["backends"] = ["aoti"]
    elif backend_setting == "profile":
        document.update(
            profiles={"local": {"backends": ["aoti"]}}, default_profile="local"
        )
    path.write_text(json.dumps(document))
    app = tmp_path / "app"
    cli = [sys.executable, str(ROOT / "pnms")]
    initialized = subprocess.run(
        [
            *cli,
            "init",
            str(app),
            "--runtime",
            "cpp",
            "--backend",
            "tensorrt",
            "--model-project",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert initialized.returncode == 0, initialized.stderr or initialized.stdout

    checked = subprocess.run(
        [*cli, "check", str(app), "--config-only"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if backend_setting == "implicit":
        assert checked.returncode == 0, checked.stderr or checked.stdout
        result = json.loads(checked.stdout)["models"]["primary"]["result"]
        assert result["status"] == "configuration-ok"
        assert result["backends"] == ["tensorrt"]
    else:
        assert checked.returncode == 2, checked.stderr or checked.stdout
        assert "Application backend tensorrt" in checked.stderr
    assert json.loads(path.read_text()) == document


@pytest.mark.parametrize("profile", [False, True], ids=["base", "profile"])
def test_public_config_check_excludes_effective_model_output(tmp_path, profile):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    adapter = path.with_name("build_adapter.py")
    adapter.write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    outputs = path.parent / "exported-models"
    outputs.mkdir()
    (outputs / "old.py").write_text("stale = True\n")
    link = outputs / "adapter.py"
    try:
        link.symlink_to("../build_adapter.py")
    except OSError:
        pytest.skip("file symlinks are unavailable")
    document = json.loads(path.read_text())
    document.update(source=["."], output_root=outputs.name)
    if profile:
        inactive = path.parent / "auxiliary"
        inactive.mkdir()
        (inactive / "helper.py").write_text("active = True\n")
        document.update(
            output_root=inactive.name,
            profiles={"local": {"output_root": str(inactive / ".." / outputs.name)}},
            default_profile="local",
        )
    path.write_text(json.dumps(document))
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )
    command = [
        sys.executable,
        str(ROOT / "pnms"),
        "check",
        str(app["root"]),
        "--config-only",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert result.returncode == 0, result.stderr or result.stdout
    record = json.loads(result.stdout)["models"]["primary"]
    assert record["result"]["status"] == "configuration-ok"
    captured = Path(record["project_capture"])
    assert not (captured.parent / outputs.name).exists()
    assert Path(record["result"]["effective_config"]["output_root"]) == (
        captured.parent / outputs.name
    )
    if profile:
        assert (captured.parent / "auxiliary/helper.py").is_file()
    assert json.loads(path.read_text()) == document

    # The exclusion only applies to recursive discovery of generated outputs.
    document["source"] = [outputs.name]
    path.write_text(json.dumps(document))
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 2, result.stderr or result.stdout
    assert "excluded output directory" in result.stderr


@pytest.mark.parametrize("format_version", [1, 2])
@pytest.mark.parametrize("profile_source", ["explicit", "default", "unprofiled"])
def test_public_config_check_captures_only_effective_profile_inputs(
    tmp_path, format_version, profile_source
):
    if format_version == 1:
        app, recipe_path = recipe_project(tmp_path)
        recipe = json.loads(recipe_path.read_text())
        recipe["config"] = {"path": "config.json"}
        recipe_path.with_name("config.json").write_text("{}\n")
        recipe_path.write_text(json.dumps(recipe))
    else:
        app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    document = json.loads(path.read_text())
    (path.parent / "build_adapter.py").write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    (path.parent / "model-build.lock.json").write_text(
        '{"format_version": 1, "entries": {}}'
    )
    active_lock = path.parent / "toolchain.json"
    active_lock.write_text('{"format_version": 1}\n')
    inactive_lock = tmp_path / "cluster" / "toolchain.json"
    document["toolchain_lock"] = active_lock.name
    document["profiles"] = {"cluster": {"toolchain_lock": str(inactive_lock)}}
    profile_setting = ""
    builder_profile = []
    if profile_source == "explicit":
        document["profiles"]["local"] = {"toolchain_lock": active_lock.name}
        document["toolchain_lock"] = str(tmp_path / "base" / "toolchain.json")
        document["default_profile"] = "cluster"
        builder_profile = ["--profile", "local"]
        profile_setting = "    profile: local\n"
    elif profile_source == "default":
        document["profiles"]["local"] = {"executor": "local"}
        document["default_profile"] = "local"
    path.write_text(json.dumps(document, indent=2) + "\n")
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n" + profile_setting
    )
    authored = {
        file: file.read_bytes() for file in path.parent.rglob("*") if file.is_file()
    }
    options = ["--config-only", "--runtime", sys.executable, "--json"]
    builder = subprocess.run(
        [
            sys.executable,
            str(ROOT / "native-inference/pnms-model-builder"),
            "check",
            str(path),
            "--executor",
            "local",
            *builder_profile,
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert builder.returncode == 0, builder.stderr or builder.stdout
    assert json.loads(builder.stdout)["status"] == "configuration-ok"

    completed = subprocess.run(
        [sys.executable, str(ROOT / "pnms"), "check", str(app["root"]), *options],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert authored == {file: file.read_bytes() for file in authored}
    record = json.loads(completed.stdout)["models"]["primary"]
    assert record["result"]["status"] == "configuration-ok"
    captured = Path(record["project_capture"])
    staged = json.loads(captured.read_text())
    assert staged["profiles"]["cluster"] == document["profiles"]["cluster"]
    effective = staged["profiles"]["local"] if profile_source == "explicit" else staged
    assert Path(effective["toolchain_lock"]).read_bytes() == authored[active_lock]
    receipt = json.loads((captured.parent / "capture.json").read_text())
    assert receipt["profile"] == (None if profile_source == "unprofiled" else "local")
    assert receipt["inputs"][str(active_lock)] == {
        "sha256": hashlib.sha256(authored[active_lock]).hexdigest(),
        "size_bytes": len(authored[active_lock]),
    }
    assert str(inactive_lock) not in receipt["inputs"]
    assert (
        receipt["inputs"][str(path)]["sha256"]
        == hashlib.sha256(authored[path]).hexdigest()
    )


@pytest.mark.parametrize(
    "backends",
    ["aoti", None, ["aoti", "aoti"], ["aoti", "unknown"]],
    ids=["string", "null", "duplicate", "unknown"],
)
def test_public_config_check_rejects_malformed_profile_backends(tmp_path, backends):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    (path.parent / "build_adapter.py").write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    document = json.loads(path.read_text())
    document.update(
        profiles={"invalid": {"backends": backends}}, default_profile="invalid"
    )
    path.write_text(json.dumps(document))
    original = {p: p.read_bytes() for p in path.parent.iterdir()}
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "pnms"),
            "check",
            str(app["root"]),
            "--config-only",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert original == {p: p.read_bytes() for p in path.parent.iterdir()}
    assert completed.returncode == 2, completed.stderr or completed.stdout
    assert "backend" in completed.stderr and "profile" in completed.stderr
    assert not list((app["root"] / ".pnms/checks").rglob("build_adapter.py"))


def test_selected_profile_conflicting_backend_fails_before_execution(tmp_path):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    document = json.loads(path.read_text())
    document["profiles"] = {"trt": {"backends": ["tensorrt"]}}
    path.write_text(json.dumps(document))
    app["models"]["primary"]["profile"] = "trt"
    runner = Runner()
    with pytest.raises(model.ModelError, match="backend.*profile"):
        model.check_models(
            app, tmp_path / "checks", repository=ROOT, config_only=True, runner=runner
        )
    assert not runner.calls


def test_gpu_selection_respects_allocated_logical_index(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    runtime, prefix = fake_runtime(tmp_path)
    gpus = [
        {
            "name": "H100",
            "uuid": f"GPU-{i}",
            "major": 9,
            "minor": 0,
            "total_memory": 80_000_000_000,
        }
        for i in range(2)
    ]
    runner = Runner(gpus=gpus)
    result = model.build_models(
        project(tmp_path),
        tmp_path / "attempt",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        gpu="1",
        runner=runner,
    )
    assert result["environment"]["gpu"]["binding"] == "7"
    assert result["environment"]["gpu"]["uuid"] == "GPU-1"
    command, options = next((c, o) for c, o in runner.calls if "build" in c)
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == "7"
    assert command[command.index("--device") + 1] == "cuda:0"


def test_multiple_visible_gpus_require_explicit_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    runtime, prefix = fake_runtime(tmp_path)
    gpu = {"name": "H100", "uuid": "GPU-a", "major": 9, "minor": 0, "total_memory": 80}
    runner = Runner(gpus=[gpu, dict(gpu, uuid="GPU-b")])
    with pytest.raises(model.ModelError, match="Several GPUs"):
        model.build_models(
            project(tmp_path),
            tmp_path / "attempt",
            repository=ROOT,
            runtime=runtime,
            sdk_prefix=prefix,
            runner=runner,
        )
    assert not any("build" in command for command, _ in runner.calls)


def test_cache_verifies_outputs_and_model_changes_recompile(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    cache = tmp_path / "cache"
    runner = Runner()
    first = model.build_models(
        app,
        tmp_path / "first",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    second = model.build_models(
        app,
        tmp_path / "second",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    assert second["models"]["primary"]["reused"] is True
    assert len([c for c, _ in runner.calls if "build" in c]) == 1
    compiled = next(cache.glob("*/output/model/model-release.json"))
    compiled.write_text("corrupted")
    third = model.build_models(
        app,
        tmp_path / "third",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    assert third["models"]["primary"]["reused"] is False
    weights = tmp_path / "trained/weights.pt"
    weights.write_bytes(b"updated weights")
    fourth = model.build_models(
        app,
        tmp_path / "fourth",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    assert (
        fourth["models"]["primary"]["identity"]
        != first["models"]["primary"]["identity"]
    )


def test_model_cache_tracks_effective_export_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PNMS_MODEL_SCALE", "2")
    token = "private-builder-test-value"
    monkeypatch.setenv("PNMS_MODEL_TEST_TOKEN", token)
    app = project(tmp_path)
    adapter = app["models"]["primary"]["project"].with_name("build_adapter.py")
    adapter.write_text(
        "import os\n"
        "def create_model(config):\n"
        "    return {'scale': int(os.environ['PNMS_MODEL_SCALE'])}\n"
    )
    runtime, prefix = fake_runtime(tmp_path)
    cache = tmp_path / "cache"

    class ExportRunner(Runner):
        def __call__(self, command, **kwargs):
            completed = super().__call__(command, **kwargs)
            if "build" in command:
                captured = Path(command[command.index("build") + 1])
                document = json.loads(captured.read_text())
                package = Path(json.loads(completed.stdout)["artifacts"]["package"])
                exported = subprocess.check_output(
                    [
                        sys.executable,
                        "-c",
                        "import json, runpy, sys; "
                        "print(json.dumps(runpy.run_path(sys.argv[1])['create_model']({})))",
                        str(captured.parent / document["adapter"]),
                    ],
                    cwd=kwargs["cwd"],
                    env=kwargs["env"],
                    text=True,
                )
                (package / "backends/aoti/model.json").write_text(exported)
            return completed

    runner = ExportRunner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )

    def build(name, *, scale, reused):
        built = model.build_models(app, tmp_path / name, **options)["models"]["primary"]
        assert json.loads((Path(built["package"]) / "model.json").read_text()) == {
            "scale": scale
        }
        assert built["reused"] is reused
        return built["identity"]

    first = build("first", scale=2, reused=False)
    assert build("same", scale=2, reused=True) == first
    monkeypatch.setenv("PNMS_MODEL_SCALE", "3")
    changed = build("changed", scale=3, reused=False)
    assert changed != first
    assert build("same-changed", scale=3, reused=True) == changed
    assert len([cmd for cmd, _ in runner.calls if "build" in cmd]) == 2
    for seal in cache.glob("*/seal.json"):
        assert token not in seal.read_text()
        assert "PNMS_MODEL_TEST_TOKEN" not in seal.read_text()


def test_aoti_model_cache_tracks_compiler_replacement_with_installed_sdk(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.delenv("TORCH_INDUCTOR_INSTALL_GXX", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))

    def compiler_wrapper(name, flag):
        return python_executable(
            tmp_path / name,
            f"import sys\nprint('compiler 1' if '--version' in sys.argv else {flag!r})\n",
        )

    compiler = compiler_wrapper("compiler", "-DSETTING=1")
    monkeypatch.setenv("CXX", str(compiler))
    inductor = fake_torch(tmp_path) / "_inductor"
    inductor.mkdir()
    (inductor / "cpp_builder.py").write_text(
        "import os, subprocess\n"
        "def get_cpp_compiler():\n"
        "    return os.environ['CXX']\n"
        "def get_compiler_version_info(compiler):\n"
        "    return subprocess.check_output([compiler, '--version'], text=True).strip()\n"
    )
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    app["build"]["sdk_prefix"] = str(prefix)

    class ExportRunner(Runner):
        def __call__(self, command, **kwargs):
            if model._AOTI_COMPILER_PROBE in command:
                self.calls.append((command, kwargs))
                return subprocess.run(command, **kwargs)
            completed = super().__call__(command, **kwargs)
            if "build" in command:
                flag = subprocess.check_output(
                    [kwargs["env"]["CXX"]],
                    cwd=kwargs["cwd"],
                    env=kwargs["env"],
                    text=True,
                ).strip()
                package = Path(json.loads(completed.stdout)["artifacts"]["package"])
                (package / "backends/aoti/model.json").write_text(
                    json.dumps({"flag": flag})
                )
            return completed

    runner = ExportRunner()
    options = dict(
        repository=ROOT, runtime=runtime, cache_dir=tmp_path / "cache", runner=runner
    )

    def build(name, *, flag, reused):
        result = model.build_models(app, tmp_path / name, **options)
        assert result["environment"]["sdk_prefix"] == str(prefix)
        built = result["models"]["primary"]
        assert built["reused"] is reused
        assert json.loads((Path(built["package"]) / "model.json").read_text()) == {
            "flag": flag
        }
        return built["identity"]

    first = build("first", flag="-DSETTING=1", reused=False)
    assert build("same", flag="-DSETTING=1", reused=True) == first
    compiler_wrapper("replacement", "-DSETTING=2").replace(compiler)
    changed = build("changed", flag="-DSETTING=2", reused=False)
    assert changed != first
    assert build("same-changed", flag="-DSETTING=2", reused=True) == changed
    assert len([command for command, _ in runner.calls if "build" in command]) == 2
    assert all(command[0] != "cmake" for command, _ in runner.calls)


@pytest.mark.parametrize("failure", ["partial", "changed"])
def test_partial_model_cache_copy_allows_fresh_build(tmp_path, monkeypatch, failure):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    runtime, prefix = fake_runtime(tmp_path)
    cache = tmp_path / "cache"
    runner = Runner()
    options = {
        "repository": ROOT,
        "runtime": runtime,
        "sdk_prefix": prefix,
        "cache_dir": cache,
        "runner": runner,
    }
    model.build_models(app, tmp_path / "first", **options)
    cached_output = next(cache.glob("*/output"))
    original_copytree = shutil.copytree

    def partial_cache_copy(source, destination, *args, **kwargs):
        if source != cached_output:
            return original_copytree(source, destination, *args, **kwargs)
        if failure == "partial":
            destination.mkdir()
            (destination / "partial").write_bytes(b"incomplete model bytes")
            raise OSError(errno.EIO, "injected cache copy failure")
        copied = original_copytree(source, destination, *args, **kwargs)
        (destination / "model/backends/aoti/model.json").write_text('{"changed":true}')
        return copied

    monkeypatch.setattr(model.shutil, "copytree", partial_cache_copy)

    result = model.build_models(app, tmp_path / "second", **options)
    rebuilt = result["models"]["primary"]

    assert rebuilt["reused"] is False
    assert (Path(rebuilt["package"]) / "model.json").is_file()
    destination = Path(rebuilt["output_root"])
    assert not (destination / "partial").exists()
    assert list(destination.parent.iterdir()) == [destination]
    assert len([command for command, _ in runner.calls if "build" in command]) == 2


def test_model_cache_recompiles_with_editable_python_dependencies(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    runtime, prefix = fake_runtime(tmp_path)
    cache = tmp_path / "cache"
    helper = tmp_path / "editable_helper.py"
    helper.write_text("value = 1")
    fake_torch(tmp_path)
    dependencies = selected_probe(tmp_path, editable=True)["dependencies"]

    class EditableRunner(Runner):
        def __call__(self, command, **options):
            result = super().__call__(command, **options)
            if model._PROBE in command:
                stack = json.loads(result.stdout)
                stack["dependencies"] = dependencies
                return subprocess.CompletedProcess(command, 0, json.dumps(stack), "")
            if "build" in command:
                package = Path(json.loads(result.stdout)["artifacts"]["package"])
                (package / "backends/aoti/model.json").write_text(
                    json.dumps({"helper": helper.read_text()})
                )
            return result

    runner = EditableRunner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    model.build_models(app, tmp_path / "first", **options)
    helper.write_text("value = 2")
    built = model.build_models(app, tmp_path / "second", **options)["models"]["primary"]

    assert built["reused"] is False
    assert json.loads((Path(built["package"]) / "model.json").read_text()) == {
        "helper": "value = 2"
    }
    assert not cache.exists()


def test_recipe_only_factory_change_invalidates_model_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app, recipe_path = recipe_project(tmp_path)
    original = {p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()}
    runtime, prefix = fake_runtime(tmp_path)
    runner = Runner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=tmp_path / "cache",
        runner=runner,
    )
    first = model.build_models(app, tmp_path / "first", **options)["models"]["primary"]
    same = model.build_models(app, tmp_path / "same", **options)["models"]["primary"]
    assert first["reused"] is False
    assert same["reused"] is True
    assert same["identity"] == first["identity"]
    assert len([command for command, _ in runner.calls if "build" in command]) == 1
    assert original == {
        p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()
    }

    recipe = json.loads(recipe_path.read_text())
    recipe["factory"] = "create_two"
    recipe_path.write_text(json.dumps(recipe, indent=4) + "\n")
    original[recipe_path] = recipe_path.read_bytes()
    changed = model.build_models(app, tmp_path / "changed", **options)["models"][
        "primary"
    ]
    assert changed["identity"] != first["identity"]
    assert changed["reused"] is False
    assert len([command for command, _ in runner.calls if "build" in command]) == 2
    capture = json.loads(
        (Path(changed["project_capture"]).parent / "capture.json").read_text()
    )
    assert capture["inputs"][str(recipe_path)] == {
        "sha256": hashlib.sha256(original[recipe_path]).hexdigest(),
        "size_bytes": len(original[recipe_path]),
    }
    assert original == {
        p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()
    }


def test_recipe_changed_during_capture_preserves_existing_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app, recipe_path = recipe_project(tmp_path)
    original = {p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()}
    runtime, prefix = fake_runtime(tmp_path)
    runner = Runner()
    cache = tmp_path / "cache"
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    model.build_models(app, tmp_path / "first", **options)
    published = {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()}
    copyfile = model.shutil.copyfile

    def change_recipe(source, target, **kwargs):
        result = copyfile(source, target, **kwargs)
        if Path(source) == recipe_path.parent / "export.py":
            recipe = json.loads(recipe_path.read_text())
            recipe["factory"] = "create_two"
            recipe_path.write_text(json.dumps(recipe, indent=4) + "\n")
        return result

    monkeypatch.setattr(model.shutil, "copyfile", change_recipe)
    with pytest.raises(model.ModelError, match="recipe.*changed during capture"):
        model.build_models(app, tmp_path / "changed", **options)
    assert len([command for command, _ in runner.calls if "build" in command]) == 1
    assert published == {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()}
    original[recipe_path] = recipe_path.read_bytes()
    assert json.loads(recipe_path.read_text())["factory"] == "create_two"
    assert original == {
        p: p.read_bytes() for p in app["root"].rglob("*") if p.is_file()
    }


def test_model_cache_preserves_compilation_source_across_service_revisions(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "a" * 40)
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    cache = tmp_path / "cache"
    runner = Runner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    first = model.build_models(app, tmp_path / "first", **options)["models"]["primary"]
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    second = model.build_models(app, tmp_path / "second", **options)["models"][
        "primary"
    ]
    assert second["reused"] is True
    assert first["identity"] == second["identity"]
    assert len([command for command, _ in runner.calls if "build" in command]) == 1
    for _, kwargs in runner.calls:
        assert "PNMS_SOURCE_SHA" not in kwargs["env"]
    assert first.get("compilation_source_sha") == "a" * 40
    assert second.get("compilation_source_sha") == "a" * 40
    for built in (first, second):
        provenance = json.loads(
            (Path(built["output_root"]) / "compilation-source.json").read_text()
        )
        assert provenance == {"schema_version": 1, "source_sha": "a" * 40}


@pytest.mark.parametrize("provenance", ["missing", "invalid", "unbound"])
def test_unproven_model_cache_rebuilds_instead_of_inventing_compilation_source(
    tmp_path, monkeypatch, provenance
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "a" * 40)
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    runner = Runner()
    cache = tmp_path / "cache"
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=cache,
        runner=runner,
    )
    model.build_models(app, tmp_path / "first", **options)
    seal_path = next(cache.glob("*/seal.json"))
    seal = json.loads(seal_path.read_text())
    if provenance == "missing":
        seal.pop("compilation_source_sha", None)
    else:
        seal["compilation_source_sha"] = (
            "short" if provenance == "invalid" else "c" * 40
        )
    seal_path.write_text(json.dumps(seal))
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    rebuilt = model.build_models(app, tmp_path / "second", **options)["models"][
        "primary"
    ]
    assert rebuilt["reused"] is False
    assert len([command for command, _ in runner.calls if "build" in command]) == 2
    assert rebuilt.get("compilation_source_sha") == "b" * 40
    reused = model.build_models(app, tmp_path / "third", **options)["models"]["primary"]
    assert reused["reused"] is True
    assert reused.get("compilation_source_sha") == "b" * 40


@pytest.mark.parametrize(
    ("sdk_prefix", "runtime", "expected"),
    [
        (None, None, "/opt/physicsnemo-inference/bin/physicsnemo-infer"),
        (
            "/vendor/physicsnemo-sdk",
            None,
            "/vendor/physicsnemo-sdk/bin/physicsnemo-infer",
        ),
        (
            "/vendor/physicsnemo-sdk",
            "/tools/native-runtime",
            "/tools/native-runtime",
        ),
    ],
)
def test_container_check_auto_selects_the_only_gpu(
    tmp_path, monkeypatch, sdk_prefix, runtime, expected
):
    from pnms_app import cli

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(model.os, "getuid", lambda: 1234, raising=False)
    monkeypatch.setattr(model.os, "getgid", lambda: 5678, raising=False)

    uuid = "GPU-12345678-1234-5678-9abc-123456789abc"
    monkeypatch.setattr("pnms_app.gpu.physical_uuids", lambda _environment: [uuid])
    app = project(tmp_path)
    app["runtime"] = "cpp"
    app["build"].update(
        builder_image="builder@example@sha256:" + "a" * 64,
        container_sdk_prefix=sdk_prefix,
    )
    runner = Runner()
    check_models = model.check_models
    monkeypatch.setattr(cli, "load_project", lambda *args, **kwargs: app)
    monkeypatch.setattr(
        model,
        "check_models",
        lambda *args, **kwargs: check_models(*args, runner=runner, **kwargs),
    )

    args = [
        "check",
        str(app["root"]),
        "--repository",
        str(ROOT),
        "--environment",
        "container",
    ]
    if runtime is not None:
        args += ["--runtime", runtime]
    result = cli.execute(cli.parser().parse_args(args))
    command, _ = runner.calls[0]
    assert command[:2] == ["docker", "run"]
    assert command[command.index("--gpus") + 1] == "device=" + uuid
    assert command[command.index("--runtime") + 1] == expected
    assert result["environment"]["runtime"] == expected
    assert result["environment"]["sdk_prefix"] == (
        sdk_prefix or "/opt/physicsnemo-inference"
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX process and signal ownership")
def test_interrupted_public_container_check_removes_only_its_container(
    tmp_path, monkeypatch
):
    app = project(tmp_path)
    (app["root"] / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
        "build:\n  environment: container\n"
        f"  builder_image: builder@sha256:{'a' * 64}\n"
    )
    owner, unrelated = "b" * 64, "c" * 64
    active = tmp_path / "containers"
    active.mkdir()
    (active / unrelated).touch()
    calls = tmp_path / "docker.jsonl"
    python_executable(
        tmp_path / "docker",
        dedent(
            f"""\
            import json
            import os
            from pathlib import Path
            import signal
            import sys

            args = sys.argv[1:]
            active = Path({str(active)!r})
            with Path({str(calls)!r}).open("a") as log:
                log.write(json.dumps(args) + "\\n")
            if args[0] == "run":
                (active / {owner!r}).touch()
                if "--cidfile" in args:
                    Path(args[args.index("--cidfile") + 1]).write_text({owner!r})
                signal.alarm(15)
                os.kill(os.getppid(), signal.SIGTERM)
                signal.pause()
            elif args[:2] == ["rm", "--force"]:
                (active / args[2]).unlink()
            else:
                raise SystemExit(f"Unexpected Docker command: {{args}}")
            """
        ),
    )
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", "GPU-12345678-1234-5678-9abc-123456789abc"
    )

    result = subprocess.run(
        [sys.executable, str(ROOT / "pnms"), "check", str(app["root"])],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 130, result.stderr
    assert {path.name for path in active.iterdir()} == {unrelated}
    launch, removal = map(json.loads, calls.read_text().splitlines())
    assert launch[:2] == ["run", "--rm"]
    assert removal == ["rm", "--force", owner]
    assert not Path(launch[launch.index("--cidfile") + 1]).exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process and signal ownership")
def test_sigterm_cancels_model_builder_launcher_and_executor(tmp_path):
    app = project(tmp_path)["root"]
    (app / "pnms.yaml").write_text(
        "schema_version: 1\nname: app\nruntime: cpp\n"
        "models:\n  primary:\n    project: model/model-build.json\n"
    )
    repository = tmp_path / "repository"
    (repository / "scripts").mkdir(parents=True)
    (repository / "scripts/plugin_dev.py").touch()
    launcher = repository / "native-inference/pnms-model-builder"
    launcher.parent.mkdir()
    pids = tmp_path / "builder-pids"
    launcher.write_text(
        dedent(
            f"""\
            import os
            from pathlib import Path
            import subprocess
            import sys

            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            marker = Path({str(pids)!r})
            temporary = marker.with_suffix(".tmp")
            temporary.write_text(f"{{os.getpid()}} {{child.pid}}")
            temporary.replace(marker)
            child.wait()
            """
        )
    )

    def running(pid):
        # A killed orphan can remain a zombie until its new parent reaps it.
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        return bool(state) and not state.startswith("Z")

    command = [
        sys.executable,
        str(ROOT / "pnms"),
        "check",
        str(app),
        "--config-only",
        "--repository",
        str(repository),
    ]
    with subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    ) as pnms:
        builder_pids = []
        try:
            deadline = time.monotonic() + 15
            while (
                not pids.is_file()
                and pnms.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            if not pids.is_file():
                pnms.kill()
                _, stderr = pnms.communicate(timeout=5)
                pytest.fail(f"Model Builder did not start: {stderr.decode()}")
            builder_pids = list(map(int, pids.read_text().split()))
            assert len(builder_pids) == 2 and all(map(running, builder_pids))

            pnms.send_signal(signal.SIGTERM)
            assert pnms.wait(timeout=10) == 130
            deadline = time.monotonic() + 5
            while any(map(running, builder_pids)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not any(map(running, builder_pids)), builder_pids
        finally:
            for pid in reversed(builder_pids):
                if running(pid):
                    os.kill(pid, signal.SIGKILL)
            if pnms.poll() is None:
                pnms.kill()


@pytest.mark.parametrize("allocation", ["2,5", "2,5,-1,7", None])
def test_container_limits_gpu_and_uses_unchanged_process_executor(
    tmp_path, monkeypatch, allocation
):
    physical_uuid = "GPU-12345678-1234-5678-9abc-123456789abc"
    binding = physical_uuid if allocation else "1"
    if allocation is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    original_run = subprocess.run

    def run(command, **kwargs):
        if command[0] == sys.executable:
            assert command[-1] == "1"
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == allocation
            return subprocess.CompletedProcess(command, 0, physical_uuid + "\n", "")
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, physical_uuid + "\n", "")
        return original_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(model.os, "getuid", lambda: 1234, raising=False)
    monkeypatch.setattr(model.os, "getgid", lambda: 5678, raising=False)
    app = project(tmp_path)
    app["build"]["builder_image"] = "registry.example/builder@sha256:" + "a" * 64
    runner = Runner()
    result = model.build_models(
        app,
        tmp_path / "attempt",
        repository=ROOT,
        environment="container",
        gpu="1",
        runner=runner,
    )
    command = next(command for command, _ in runner.calls if "docker" in command)
    assert command[command.index("--gpus") + 1] == "device=" + binding
    assert command[command.index("--user") + 1] == "1234:5678"
    assert command[command.index("--executor") + 1] == "local"
    assert "CUDA_VISIBLE_DEVICES=0" in command
    assert "all" not in command
    assert result["environment"]["kind"] == "container"


@pytest.mark.parametrize("containerized", [False, True])
def test_model_check_handles_a_forwarding_container_banner_only(
    tmp_path, monkeypatch, capsys, containerized
):
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES", "GPU-12345678-1234-5678-9abc-123456789abc"
    )
    app = project(tmp_path)
    app["build"]["builder_image"] = "registry.example/builder@sha256:" + "a" * 64
    banner = "============\n== CUDA ==\n============\n"
    output = tmp_path / "attempt"
    fake_runner = Runner()

    def run(command, **kwargs):
        completed = fake_runner(command, **kwargs)
        completed.stdout = banner + completed.stdout
        return completed

    options = {
        "repository": ROOT,
        "environment": "container" if containerized else "local",
        "config_only": not containerized,
        "runner": run,
    }
    if containerized:
        result = model.check_models(app, output, **options)
        assert result["models"]["primary"]["result"]["status"] == "checked"
        assert capsys.readouterr().err == banner
    else:
        with pytest.raises(model.ModelError, match="invalid JSON"):
            model.check_models(app, output, **options)
    evidence = output / "logs" / "primary"
    assert (evidence / "stdout.log").read_text().startswith(banner)
    assert (evidence / "stderr.log").read_text() == "builder diagnostics\n"


@pytest.mark.parametrize(
    ("allocation", "gpu", "diagnostic"),
    [
        ("", "0", "CUDA GPU allocation is disabled"),
        (" ", "0", "CUDA GPU allocation is disabled"),
        (" , ", "0", "CUDA GPU allocation is disabled"),
        ("-1", "0", "CUDA GPU allocation is disabled"),
        ("0, ,1", "2", "CUDA GPU allocation is disabled"),
        ("0,-1,1", "2", "GPU index is outside current allocation"),
        (
            "0,-1,GPU-allocated",
            "GPU-allocated",
            "GPU selector is outside current allocation",
        ),
    ],
)
def test_container_rejects_gpu_outside_usable_allocation(
    tmp_path, monkeypatch, allocation, gpu, diagnostic
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    app = project(tmp_path)
    app["build"]["builder_image"] = "registry.example/builder@sha256:" + "a" * 64
    runner = Runner()

    with pytest.raises(model.ModelError, match=diagnostic):
        model.build_models(
            app,
            tmp_path / "attempt",
            repository=ROOT,
            environment="container",
            gpu=gpu,
            runner=runner,
        )
    assert runner.calls == []


def test_original_relative_external_inputs_are_resolved_from_project_file(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    document = json.loads(path.read_text())
    document["checkpoint"] = "../../trained/weights.pt"
    path.write_text(json.dumps(document))
    runtime, prefix = fake_runtime(tmp_path)
    result = model.build_models(
        app,
        tmp_path / "attempt",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )
    capture = Path(result["models"]["primary"]["project_capture"])
    assert (
        Path(json.loads(capture.read_text())["checkpoint"]).read_bytes()
        == b"model weights"
    )


def test_snapshot_keeps_external_project_layout_and_freezes_referenced_app_inputs(
    tmp_path,
):
    from pnms_app.common import snapshot

    app = project(tmp_path)
    authored = app["root"]
    original = app["models"]["primary"]["project"]
    sibling = original.parent.rename(tmp_path / "sibling")
    model_file = sibling / original.name
    app_weights = authored / "weights.pt"
    app_weights.write_bytes(b"unrelated app weights")
    lookup = authored / "lookup.dat"
    lookup.write_bytes(b"snapshot lookup")
    linked = tmp_path / "elsewhere/nested"
    linked.mkdir(parents=True)
    elsewhere = linked.parent / "app"
    elsewhere.mkdir()
    (elsewhere / "weights.pt").write_bytes(b"external weights")
    try:
        (tmp_path / "alias").symlink_to(linked, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    document = json.loads(model_file.read_text())
    document.update(
        checkpoint="../alias/../app/weights.pt",
        assets={"lookup": "../app/lookup.dat"},
    )
    model_file.write_text(json.dumps(document))
    expected_weights = (sibling / document["checkpoint"]).read_bytes()
    captured_app = tmp_path / "frozen"
    snapshot(authored, captured_app)
    lookup.write_bytes(b"live lookup")

    result = model.check_models(
        {
            **app,
            "root": captured_app,
            "_state_root": authored,
            "models": {"primary": {"project": model_file}},
        },
        tmp_path / "attempt",
        repository=ROOT,
        config_only=True,
        runner=Runner(),
    )

    path = Path(result["models"]["primary"]["project_capture"])
    captured = json.loads(path.read_text())
    assert Path(captured["checkpoint"]).read_bytes() == expected_weights
    assert Path(captured["assets"]["lookup"]).read_bytes() == b"snapshot lookup"
    assert model_file.read_text() == json.dumps(document)


def test_sdk_prefix_requires_headers_and_libraries_not_just_cmake_file(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    (prefix / "include/physicsnemo/inference/runtime.hpp").unlink()
    app = project(tmp_path)
    destination = tmp_path / "managed"
    app["build"]["venv"] = str(destination)
    runner = Runner()
    with pytest.raises(model.ModelError, match="headers|libraries"):
        model.build_models(
            app,
            tmp_path / "attempt",
            repository=ROOT,
            runtime=runtime,
            sdk_prefix=prefix,
            runner=runner,
        )
    assert not runner.calls
    assert not destination.exists()


def test_source_symlink_parent_cannot_escape_capture(tmp_path):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    external = tmp_path / "outside"
    external.mkdir()
    (external / "adapter.py").write_text("untrusted outside source")
    (path.parent / "linked").symlink_to(external, target_is_directory=True)
    document = json.loads(path.read_text())
    document["adapter"] = "linked/adapter.py"
    path.write_text(json.dumps(document))
    with pytest.raises(model.ModelError, match="symlink"):
        model.check_models(
            app, tmp_path / "checks", repository=ROOT, config_only=True, runner=Runner()
        )


def test_inactive_profile_inputs_do_not_change_model_identity(tmp_path):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    default_lock = tmp_path / "default/toolchain.json"
    profile_lock = tmp_path / "profile/toolchain.json"
    for lock, value in [
        (default_lock, "base lock"),
        (profile_lock, "other profile lock"),
    ]:
        lock.parent.mkdir()
        lock.write_text(value)
    document = json.loads(path.read_text())
    document["toolchain_lock"] = str(default_lock)
    document["profiles"] = {"other": {"toolchain_lock": str(profile_lock)}}
    path.write_text(json.dumps(document))

    def check(attempt):
        return model.check_models(
            app, tmp_path / attempt, repository=ROOT, config_only=True, runner=Runner()
        )["models"]["primary"]

    result = check("checks")
    captured = json.loads(Path(result["project_capture"]).read_text())
    assert Path(captured["toolchain_lock"]).read_text() == "base lock"
    assert captured["profiles"]["other"] == document["profiles"]["other"]

    profile_lock.write_text("updated inactive lock")
    assert check("inactive-change")["identity"] == result["identity"]

    default_lock.write_text("updated active lock")
    assert check("active-change")["identity"] != result["identity"]


def test_invalid_asset_name_cannot_write_outside_attempt(tmp_path):
    app = project(tmp_path)
    path = app["models"]["primary"]["project"]
    document = json.loads(path.read_text())
    document["assets"] = {"../../../../escape": document["checkpoint"]}
    path.write_text(json.dumps(document))
    with pytest.raises(model.ModelError, match="asset name"):
        model.check_models(
            app, tmp_path / "checks", repository=ROOT, config_only=True, runner=Runner()
        )


def test_installed_sdk_relative_library_symlinks_are_fingerprinted(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    library = prefix / "lib/libphysicsnemo_inference.so.1"
    library.write_bytes(b"shared SDK")
    (prefix / "lib/libphysicsnemo_inference.so").symlink_to(library.name)
    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )
    inventory = result["stack"]["sdk_inventory"]
    assert inventory["lib/libphysicsnemo_inference.so"]["symlink"] == library.name


@pytest.mark.skipif(sys.platform == "win32", reason="Requires directory symlinks")
@pytest.mark.parametrize("physical_libdir", ["lib", "lib64"])
def test_installed_sdk_directory_alias_is_fingerprinted(
    tmp_path, monkeypatch, physical_libdir
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    alias = "lib64" if physical_libdir == "lib" else "lib"
    if physical_libdir == "lib64":
        (prefix / "lib").rename(prefix / physical_libdir)
    (prefix / alias).symlink_to(physical_libdir, target_is_directory=True)

    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )

    inventory = result["stack"]["sdk_inventory"]
    assert inventory[alias] == {"symlink": physical_libdir}
    library = f"{physical_libdir}/libphysicsnemo_inference.a"
    assert inventory[library]["sha256"] == hashlib.sha256(b"SDK library").hexdigest()
    assert not any(name.startswith(f"{alias}/") for name in inventory)
    assert result["native_environment"]["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(
        prefix / "lib"
    )
    with pytest.raises(model.ModelError, match="Unexpected symlink"):
        model._inventory(prefix)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires directory symlinks")
@pytest.mark.parametrize("target", ["../outside", "missing", "lib64", "."])
def test_installed_sdk_rejects_unsafe_directory_alias(tmp_path, target):
    _, prefix = fake_runtime(tmp_path)
    (tmp_path / "outside").mkdir()
    (prefix / "lib64").symlink_to(target, target_is_directory=True)

    with pytest.raises(model.ModelError, match="Unexpected symlink"):
        model._inventory(prefix, sdk=True)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires directory symlinks")
def test_installed_sdk_rejects_external_config_before_reading_it(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    external = tmp_path / "outside"
    (prefix / "lib").rename(external)
    (prefix / "lib").symlink_to(external, target_is_directory=True)
    original_hash = model._hash

    def checked_hash(path):
        assert not path.resolve().is_relative_to(external), "read external SDK bytes"
        return original_hash(path)

    monkeypatch.setattr(model, "_hash", checked_hash)
    with pytest.raises(model.ModelError, match="Unexpected symlink"):
        model.prepare_environment(
            project(tmp_path),
            tmp_path / "environment",
            repository=ROOT,
            runtime=runtime,
            sdk_prefix=prefix,
            runner=Runner(),
        )


@pytest.fixture
def cpu_sdk(tmp_path, monkeypatch):
    if not shutil.which("cmake"):
        pytest.skip("CMake is required for native CPU SDK checks")
    compilers = (
        ("cl", "c++", "clang++", "g++")
        if sys.platform == "win32"
        else (
            "c++",
            "clang++",
            "g++",
        )
    )
    compiler = next(
        (name for name in compilers if shutil.which(name)),
        None,
    )
    if not compiler:
        pytest.skip("A C++ compiler is required for native CPU SDK checks")
    if sys.platform == "win32" and not shutil.which("ninja"):
        pytest.skip("Ninja is required to select the C++ compiler on Windows")
    for name in (*COMPILER_TEST_ENV_VARS, "MAKEFILES", "MAKEFLAGS", "GNUMAKEFLAGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CMAKE_GENERATOR_INSTANCE", raising=False)
    monkeypatch.setenv("CXX", compiler)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv(
        "CMAKE_GENERATOR", "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    )
    repository = tmp_path / "repository"
    source = repository / "native-inference/cpp-runtime"
    for directory in ("src", "app", "include/physicsnemo/inference"):
        (source / directory).mkdir(parents=True)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(CpuSdk LANGUAGES CXX)\n"
        "include(GNUInstallDirs)\n"
        "add_library(physicsnemo_inference STATIC src/runtime.cpp)\n"
        "target_include_directories(physicsnemo_inference PUBLIC\n"
        "  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>\n"
        "  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)\n"
        'if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")\n'
        "  target_compile_options(physicsnemo_inference PRIVATE\n"
        "    -Wall -Wextra -Wpedantic -Werror)\n"
        "endif()\n"
        "add_executable(physicsnemo-infer app/main.cpp)\n"
        "target_link_libraries(physicsnemo-infer PRIVATE physicsnemo_inference)\n"
        "install(TARGETS physicsnemo_inference EXPORT CpuSdk\n"
        "  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})\n"
        "install(TARGETS physicsnemo-infer RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})\n"
        "install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})\n"
        "install(EXPORT CpuSdk FILE PhysicsNeMoInferenceConfig.cmake\n"
        "  NAMESPACE PhysicsNeMoInference::\n"
        "  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PhysicsNeMoInference)\n"
        "install(FILES LICENSE DESTINATION share/licenses/physicsnemo-inference)\n"
    )
    (source / "include/physicsnemo/inference/runtime.hpp").write_text(
        "int sdk_setting();\n"
    )
    (source / "src/runtime.cpp").write_text(
        "int sdk_setting() { return PNMS_SDK_SETTING; }\n"
    )
    (source / "app/main.cpp").write_text(
        '#include "physicsnemo/inference/runtime.hpp"\n'
        "#include <cstdio>\n"
        'int main() { std::printf("%d\\n", sdk_setting()); }\n'
    )
    (source / "LICENSE").write_text("CPU SDK license\n")
    probes = Runner()

    def run(command, **kwargs):
        command = [str(part) for part in command]
        if command[0] == FIXTURE_NVIDIA_SMI or (
            "-c" in command
            and command[command.index("-c") + 1] in (model._PROBE, compatibility.PROBE)
        ):
            return probes(command, **kwargs)
        return subprocess.run(command, **kwargs)

    return SimpleNamespace(
        repository=repository,
        project=project(tmp_path),
        runner=run,
    )


def test_cpu_sdk_fixture_selects_msvc_and_forwards_cmake_argv(tmp_path, monkeypatch):
    monkeypatch.setenv("CMAKE_GENERATOR_INSTANCE", r"C:\BuildTools2022")
    monkeypatch.setenv("CMAKE_GENERATOR_PLATFORM", "x64")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: {"cmake": "cmake.exe", "ninja": "ninja.exe", "cl": "cl.exe"}.get(
            name
        ),
    )
    try:
        configured = cpu_sdk.__wrapped__(tmp_path, monkeypatch)
    except pytest.skip.Exception as exc:
        pytest.fail(f"The CPU SDK regressions must run with MSVC and Ninja: {exc}")
    assert os.environ["CXX"] == "cl"
    assert os.environ["CMAKE_GENERATOR"] == "Ninja"
    assert "CMAKE_GENERATOR_INSTANCE" not in os.environ
    assert "CMAKE_GENERATOR_PLATFORM" not in os.environ
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    command = ["cmake", "-S", str(tmp_path / "source tree"), "-B", "build tree"]
    env = {"CXX": "cl", "CMAKE_GENERATOR": "Ninja"}
    assert configured.runner(command, env=env).returncode == 0
    assert calls == [(command, {"env": env})]


def test_implicit_sdk_forwards_quoted_cxx_and_fixed_arguments(
    tmp_path, monkeypatch, cpu_sdk
):
    compiler = Path(shutil.which(os.environ["CXX"])).absolute()
    define = "/D" if os.name == "nt" else "-D"
    configured = f'"{compiler.as_posix()}" {define}PNMS_SDK_SETTING=7'
    monkeypatch.setenv("CXX", configured)
    output = tmp_path / "attempt with spaces"
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs["env"]["CXX"]))
        return cpu_sdk.runner(command, **kwargs)

    result = model.prepare_environment(
        cpu_sdk.project, output, repository=cpu_sdk.repository, runner=run
    )

    configure = json.loads((output / "configure/command.json").read_text())["command"]
    assert configure[:5] == [
        "cmake",
        "-S",
        str(cpu_sdk.repository / "native-inference/cpp-runtime"),
        "-B",
        str(output / "sdk-build"),
    ]
    assert (configure, configured) in calls
    version_probes = [command for command, _ in calls if command[-1] == "--version"]
    assert ["cmake", "--version"] in version_probes
    assert {Path(command[0]).stem for command in version_probes} <= {"cmake", "nvcc"}
    assert subprocess.check_output([result["runtime"]], text=True).strip() == "7"


@pytest.mark.parametrize(
    "cxx", ["unavailable-compiler", ""], ids=["unavailable", "empty"]
)
def test_implicit_sdk_uses_toolchain_with_unavailable_or_empty_cxx(
    tmp_path, monkeypatch, cpu_sdk, cxx
):
    compiler_name = os.environ["CXX"]
    if sys.platform != "win32" and shutil.which("clang++"):
        compiler_name = "clang++"
    compiler = Path(shutil.which(compiler_name)).absolute()
    toolchain = tmp_path / "toolchain.cmake"
    toolchain.write_text(f'set(CMAKE_CXX_COMPILER "{compiler.as_posix()}")\n')
    monkeypatch.setenv("CMAKE_TOOLCHAIN_FILE", str(toolchain))
    configured = str(tmp_path / cxx) if cxx else ""
    monkeypatch.setenv("CXX", configured)
    cmake = cpu_sdk.repository / "native-inference/cpp-runtime/CMakeLists.txt"
    with cmake.open("a") as source:
        source.write(
            "target_compile_definitions(physicsnemo_inference PRIVATE PNMS_SDK_SETTING=7)\n"
            'file(WRITE "${CMAKE_BINARY_DIR}/configured-cxx.txt"\n'
            '  "${CMAKE_CXX_COMPILER}\\n${CMAKE_CXX_COMPILER_ID}\\n${CMAKE_CXX_COMPILER_VERSION}\\n")\n'
        )
    output = tmp_path / "attempt"

    result = model.prepare_environment(
        cpu_sdk.project, output, repository=cpu_sdk.repository, runner=cpu_sdk.runner
    )

    path, compiler_id, version = (
        (output / "sdk-build/configured-cxx.txt").read_text().splitlines()
    )
    assert Path(path) == compiler
    assert compiler_id and version
    assert result["stack"]["sdk_cxx_compiler"] == {
        "path": path,
        "id": compiler_id,
        "version": version,
    }
    assert result["stack"]["compiler"] == {
        "cmake": (output / "tools/cmake/stdout.log").read_text().strip(),
        "cxx": f"{compiler_id} {version}",
    }
    assert result["process_env"]["CXX"] == configured
    assert result["process_env"]["CMAKE_TOOLCHAIN_FILE"] == str(toolchain)
    assert subprocess.check_output([result["runtime"]], text=True).strip() == "7"


def test_implicit_sdk_requires_cmake_compiler_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    output = tmp_path / "attempt"
    runner = Runner()

    with pytest.raises(model.ModelError, match="CMake toolchains-v1 reply") as error:
        model.prepare_environment(
            project(tmp_path), output, repository=ROOT, runner=runner
        )

    assert str(output / "configure") in str(error.value)
    assert (output / "configure/command.json").is_file()
    assert not (output / "compile").exists()
    assert not (output / "install").exists()


def test_implicit_sdk_builds_each_attempt_and_compiles_current_header(
    tmp_path, cpu_sdk
):
    source = cpu_sdk.repository / "native-inference/cpp-runtime"
    external = tmp_path / "external"
    external.mkdir()
    header = external / "sdk_setting.hpp"
    (source / "src/runtime.cpp").write_text(
        '#include "sdk_setting.hpp"\nint sdk_setting() { return PNMS_SDK_SETTING; }\n'
    )
    cmake = source / "CMakeLists.txt"
    cmake.write_text(
        cmake.read_text()
        + f'target_include_directories(physicsnemo_inference PRIVATE "{external.as_posix()}")\n'
    )
    previous_cache = cpu_sdk.project["root"] / ".pnms/cache/environments"
    previous_cache.mkdir(parents=True)
    (previous_cache / "previous-sdk").write_bytes(b"previous installation")

    def prepare(name, setting):
        header.write_text(f"#define PNMS_SDK_SETTING {setting}\n")
        output = tmp_path / name
        result = model.prepare_environment(
            cpu_sdk.project,
            output,
            repository=cpu_sdk.repository,
            runner=cpu_sdk.runner,
        )
        assert Path(result["sdk_prefix"]) == output / "sdk"
        assert subprocess.check_output([result["runtime"]], text=True).strip() == str(
            setting
        )
        for stage, option in (
            ("configure", "-S"),
            ("compile", "--build"),
            ("install", "--install"),
        ):
            receipt = json.loads((output / stage / "command.json").read_text())
            assert option in receipt["command"]
            assert str(output / "sdk-build") in receipt["command"]
            if stage != "configure":
                config = receipt["command"].index("--config")
                assert receipt["command"][config + 1] == "Release"
            assert not any(part.startswith("--trace") for part in receipt["command"])
        return result

    first = prepare("first", 1)
    same = prepare("same", 1)
    changed = prepare("changed", 2)
    assert changed["stack"]["runtime_sha256"] != first["stack"]["runtime_sha256"]
    for result in (first, same):
        assert subprocess.check_output([result["runtime"]], text=True).strip() == "1"
    assert list(previous_cache.iterdir()) == [previous_cache / "previous-sdk"]
    assert (previous_cache / "previous-sdk").read_bytes() == b"previous installation"


@pytest.mark.skipif(sys.platform == "win32", reason="GNU multiarch is a Unix layout")
@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_installed_gnu_multiarch_sdk_is_used_by_model_and_workflow(
    tmp_path, monkeypatch, cpu_sdk, machine
):
    monkeypatch.setattr(native, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(native, "platform", SimpleNamespace(machine=lambda: machine))
    triplet = f"{machine}-linux-gnu"
    libdir = f"lib/{triplet}"
    prefix = tmp_path / "installed-sdk"
    source = cpu_sdk.repository / "native-inference/cpp-runtime"
    sdk_build = tmp_path / "sdk-build"
    flags = ["-DCMAKE_CXX_FLAGS=-DPNMS_SDK_SETTING=7"]
    subprocess.run(
        [
            "cmake",
            "-S",
            source,
            "-B",
            sdk_build,
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DCMAKE_INSTALL_LIBDIR={libdir}",
            *flags,
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", sdk_build], check=True)
    subprocess.run(["cmake", "--install", sdk_build], check=True)
    consumer = tmp_path / "consumer"
    consumer.mkdir()
    (consumer / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(CpuConsumer LANGUAGES CXX)\n"
        f"set(CMAKE_LIBRARY_ARCHITECTURE {triplet})\n"
        "find_package(PhysicsNeMoInference CONFIG REQUIRED)\n"
        "add_executable(consume main.cpp)\n"
        "target_link_libraries(consume PRIVATE PhysicsNeMoInference::physicsnemo_inference)\n"
    )
    shutil.copyfile(source / "app/main.cpp", consumer / "main.cpp")
    consumer_build = tmp_path / "consumer-build"
    subprocess.run(
        [
            "cmake",
            "-S",
            consumer,
            "-B",
            consumer_build,
            f"-DCMAKE_PREFIX_PATH={prefix}",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", consumer_build], check=True)
    assert (
        subprocess.check_output([consumer_build / "consume"], text=True).strip() == "7"
    )

    observed_probes = []

    def run(command, **kwargs):
        if compatibility.PROBE in command:
            observed_probes.append(kwargs["env"]["LD_LIBRARY_PATH"].split(os.pathsep))
        return cpu_sdk.runner(command, **kwargs)

    prepared = model.prepare_environment(
        cpu_sdk.project,
        tmp_path / "environment",
        repository=cpu_sdk.repository,
        sdk_prefix=prefix,
        runner=run,
    )
    assert prepared["sdk_prefix"] == str(prefix)
    inventory = prepared["stack"]["sdk_inventory"]
    assert f"{libdir}/libphysicsnemo_inference.a" in inventory
    config = "cmake/PhysicsNeMoInference/PhysicsNeMoInferenceConfig.cmake"
    assert f"{libdir}/{config}" in inventory
    assert subprocess.check_output([prepared["runtime"]], text=True).strip() == "7"
    assert observed_probes[0][0] == str(prefix / libdir)
    workflow_loader = native.loader_environment(sdk_prefix=prefix)
    assert workflow_loader["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(
        (prefix / libdir).resolve()
    )

    second_config = prefix / "lib64" / config
    second_config.parent.mkdir(parents=True)
    shutil.copyfile(prefix / libdir / config, second_config)
    with pytest.raises(model.ModelError, match="Multiple PhysicsNeMoInference SDK"):
        model.prepare_environment(
            cpu_sdk.project,
            tmp_path / "ambiguous",
            repository=cpu_sdk.repository,
            sdk_prefix=prefix,
            runner=run,
        )


@pytest.mark.parametrize("build_relative", [False, True])
def test_same_attempt_sdk_retry_configures_again(
    tmp_path, monkeypatch, cpu_sdk, build_relative
):
    toolchain = tmp_path / "toolchain.cmake"
    if build_relative:
        toolchain = tmp_path / "attempt/sdk-build/toolchain.cmake"
        toolchain.parent.mkdir(parents=True)
    monkeypatch.setenv(
        "CMAKE_TOOLCHAIN_FILE", toolchain.name if build_relative else str(toolchain)
    )

    define_flag = "/D" if os.name == "nt" else "-D"

    def prepare(setting):
        toolchain.write_text(
            f'set(CMAKE_CXX_FLAGS_INIT "{define_flag}PNMS_SDK_SETTING={setting}")\n'
        )
        return model.prepare_environment(
            cpu_sdk.project,
            tmp_path / "attempt",
            repository=cpu_sdk.repository,
            runner=cpu_sdk.runner,
        )

    first = prepare(1)
    first_prefix = Path(first["sdk_prefix"])
    first_configure = (first_prefix.parent / "configure/command.json").read_bytes()
    retried = prepare(2)
    retry_prefix = Path(retried["sdk_prefix"])
    assert retry_prefix != first_prefix
    assert retry_prefix.is_relative_to(tmp_path / "attempt")
    assert (
        first_prefix.parent / "configure/command.json"
    ).read_bytes() == first_configure
    assert (retry_prefix.parent / "configure/command.json").is_file()
    assert subprocess.check_output([first["runtime"]], text=True).strip() == "1"
    assert subprocess.check_output([retried["runtime"]], text=True).strip() == "2"


def test_implicit_sdk_configure_failure_retains_diagnostics(tmp_path, cpu_sdk):
    cmake = cpu_sdk.repository / "native-inference/cpp-runtime/CMakeLists.txt"
    diagnostic = (
        '{"cmd":"set","args":["bad dependency metadata"],"file":"CMakeLists.txt"}'
    )
    cmake.write_text(
        cmake.read_text()
        + f"message([[{diagnostic}]])\n"
        + 'message(FATAL_ERROR [[{"version":"bad dependency metadata"}]])\n'
    )
    output = tmp_path / "failed"

    with pytest.raises(model.ModelError, match="Native SDK configure failed") as error:
        model.prepare_environment(
            cpu_sdk.project,
            output,
            repository=cpu_sdk.repository,
            runner=cpu_sdk.runner,
        )

    assert str(output / "configure") in str(error.value)
    assert diagnostic in (output / "configure/stderr.log").read_text().splitlines()
    assert not (output / "compile").exists()
    assert not (output / "sdk").exists()


@pytest.mark.parametrize("selection", ["argument", "project"])
def test_explicit_sdk_prefix_survives_compiler_setting_changes(
    tmp_path, monkeypatch, selection
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    options = {"runtime": runtime, "repository": ROOT, "runner": Runner()}
    if selection == "argument":
        options["sdk_prefix"] = prefix
    else:
        app["build"]["sdk_prefix"] = str(prefix)
    toolchain = tmp_path / "toolchain.cmake"
    monkeypatch.setenv("CMAKE_TOOLCHAIN_FILE", str(toolchain))
    monkeypatch.setenv("CXX", str(tmp_path / "unused-compiler-wrapper"))
    for name, value in (("first", 1), ("changed", 2)):
        monkeypatch.setenv("CXXFLAGS", f"-DPNMS_SDK_SETTING={value}")
        toolchain.write_text(f"# selected toolchain {value}\n")
        prepared = model.prepare_environment(app, tmp_path / name, **options)
        assert prepared["sdk_prefix"] == str(prefix)
    assert all(command[0] != "cmake" for command, _ in options["runner"].calls)


@pytest.mark.parametrize(
    ("operation", "runtime_setting"),
    [
        (model.build_models, "sdk"),
        (model.check_models, "sdk"),
        (model.check_models, "project"),
        (model.check_models, "argument"),
    ],
)
def test_fresh_managed_venv_reuses_selected_sdk_runtime(
    tmp_path, monkeypatch, operation, runtime_setting
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    destination = tmp_path / "managed"
    interpreter = destination / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    app["build"].update(sdk_prefix=str(prefix), venv=str(destination))
    options = {}
    if runtime_setting == "project":
        runtime.unlink()
        runtime = Path(sys.executable)
        app["build"]["runtime"] = str(runtime)
    if runtime_setting == "argument":
        app["build"]["runtime"] = str(tmp_path / "unused-runtime")
        options["runtime"] = runtime = Path(sys.executable)

    class EnvironmentRunner(Runner):
        def __call__(self, command, **kwargs):
            if "setup-env" in command:
                interpreter.parent.mkdir(parents=True)
                interpreter.write_bytes(b"selected managed interpreter")
                interpreter.chmod(0o755)
            return super().__call__(command, **kwargs)

    runner = EnvironmentRunner()
    result = operation(
        app, tmp_path / "attempt", repository=ROOT, runner=runner, **options
    )

    (setup,) = [command for command, _ in runner.calls if "setup-env" in command]
    assert setup[setup.index("--runtime") + 1] == str(runtime)
    assert result["environment"]["runtime"] == str(runtime)
    assert result["environment"]["sdk_prefix"] == str(prefix)
    assert all(command[0] != "cmake" for command, _ in runner.calls)


@pytest.mark.parametrize("existing", [False, True])
def test_managed_windows_venv_uses_selected_scripts_interpreter(
    tmp_path, monkeypatch, existing
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(
        model, "sys", SimpleNamespace(platform="win32", executable=sys.executable)
    )
    app = project(tmp_path)
    destination = tmp_path / "managed"
    interpreter = destination / "Scripts/python.exe"
    app["build"]["venv"] = str(destination)

    def create_interpreter():
        interpreter.parent.mkdir(parents=True)
        interpreter.write_bytes(b"selected Windows interpreter")
        interpreter.chmod(0o755)

    if existing:
        create_interpreter()

    class EnvironmentRunner(Runner):
        def __call__(self, command, **kwargs):
            if "setup-env" in command:
                create_interpreter()
            return super().__call__(command, **kwargs)

    runtime, prefix = fake_runtime(tmp_path)
    runner = EnvironmentRunner()
    prepared = model.prepare_environment(
        app,
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=runner,
    )
    assert prepared["python"] == str(interpreter)
    probes = [command for command, _ in runner.calls if "-c" in command]
    assert len(probes) == 2
    assert all(command[0] == str(interpreter) for command in probes)
    assert any("setup-env" in command for command, _ in runner.calls) is not existing


@pytest.mark.parametrize("explicit_runtime", [False, True])
def test_windows_environment_preserves_selected_dll_paths(
    tmp_path, monkeypatch, explicit_runtime
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PATH", "selected-tools;system")
    monkeypatch.setattr(
        model, "sys", SimpleNamespace(platform="win32", executable=sys.executable)
    )
    monkeypatch.setattr(model, "os", SimpleNamespace(**{**vars(os), "pathsep": ";"}))
    runtime, prefix = fake_runtime(tmp_path)
    import_library = prefix / "lib/physicsnemo_inference.lib"
    (prefix / "lib/libphysicsnemo_inference.a").rename(import_library)
    executable = runtime.with_suffix(".exe")
    if runtime != executable:
        runtime.rename(executable)
    runner = Runner()
    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=executable if explicit_runtime else None,
        sdk_prefix=prefix,
        runner=runner,
    )
    assert result["runtime"] == str(executable)
    assert (
        import_library.relative_to(prefix).as_posix()
        in result["stack"]["sdk_inventory"]
    )
    selected = result["native_environment"]
    assert selected["PATH"] == result["process_env"]["PATH"]
    assert selected["PATH"].split(";") == [
        str(prefix / "bin"),
        str(prefix / "lib"),
        str(prefix / "lib64"),
        str(Path("/torch") / "lib"),
        "selected-tools",
        "system",
    ]
    assert runner.calls[-1][1]["env"]["PATH"] == selected["PATH"]


def test_config_only_container_project_remains_a_host_static_check(tmp_path):
    app = project(tmp_path)
    runner = Runner()
    result = model.check_models(
        app,
        tmp_path / "checks",
        repository=ROOT,
        config_only=True,
        environment="container",
        runner=runner,
    )
    assert result["models"]["primary"]["result"]["status"] == "configuration-ok"
    assert not any("docker" in cmd or "-c" in cmd for cmd, _ in runner.calls)


@pytest.mark.parametrize(
    ("seal_field", "seal_value"),
    [
        pytest.param(None, None, id="output"),
        pytest.param(("result",), [], id="result-array"),
        pytest.param(("result",), None, id="result-null"),
        pytest.param(("result", "schema_version"), 2, id="result-schema"),
        pytest.param(("result", "status"), "failed", id="result-status"),
        pytest.param(("result", "artifacts"), [], id="artifacts-array"),
        pytest.param(("result", "artifacts", "package"), None, id="package-null"),
    ],
)
def test_corrupt_model_cache_is_replaced_after_successful_rebuild(
    tmp_path, monkeypatch, seal_field, seal_value
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("CUDACXX", sys.executable)
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    cache = tmp_path / "cache"
    runner = Runner()
    kwargs = {
        "repository": ROOT,
        "runtime": runtime,
        "sdk_prefix": prefix,
        "cache_dir": cache,
        "runner": runner,
    }
    model.build_models(app, tmp_path / "first", **kwargs)
    entry = next(cache.glob("*/output")).parent
    if seal_field is None:
        (entry / "output/model/model-release.json").write_text("corrupt")
    else:
        seal_path = entry / "seal.json"
        seal = json.loads(seal_path.read_text())
        parent = seal
        for key in seal_field[:-1]:
            parent = parent[key]
        parent[seal_field[-1]] = seal_value
        seal_path.write_text(json.dumps(seal))
    corrupted = model._inventory(entry)
    with pytest.raises(model.ModelError, match="rebuild failed"):
        model.build_models(
            app,
            tmp_path / "failed",
            **{**kwargs, "runner": Runner(failure="rebuild failed")},
        )
    assert model._inventory(entry) == corrupted
    assert not list(cache.glob("*.invalid.*"))
    second = model.build_models(app, tmp_path / "second", **kwargs)
    third = model.build_models(app, tmp_path / "third", **kwargs)
    assert second["models"]["primary"]["reused"] is False
    assert third["models"]["primary"]["reused"] is True
    quarantined = list(cache.glob(entry.name + ".invalid.*"))
    assert len(quarantined) == 1
    assert model._inventory(quarantined[0]) == corrupted


@pytest.fixture
def model_cache_build(tmp_path, monkeypatch):
    app = project(tmp_path)
    context = {
        "kind": "local",
        "python": sys.executable,
        "gpu": {"architecture": "sm90"},
        "stack": {},
        "process_env": dict(os.environ),
    }
    monkeypatch.setattr(model, "prepare_environment", lambda *args, **kwargs: context)
    options = {"repository": ROOT, "cache_dir": tmp_path / "cache"}
    return app, options


@pytest.mark.parametrize("has_output", [True, False])
def test_model_cache_result_paths_survive_original_attempt_removal(
    tmp_path, model_cache_build, has_output
):
    app, options = model_cache_build
    authored = {"project": str(app["models"]["primary"]["project"])}
    reports = {
        "execution": "execution.json",
        "check": "check.json",
        "build": "build.json",
    }

    class DetailedRunner(Runner):
        def __call__(self, command, **kwargs):
            completed = super().__call__(command, **kwargs)
            if "build" not in command:
                return completed
            result = json.loads(completed.stdout)
            destination = Path(result["artifacts"]["package"]).parent
            if has_output:
                result["output"] = str(destination)
            result["effective_config"] = authored
            result["artifacts"]["graphs"] = str(destination / "exported")
            (destination / "exported").mkdir()
            result["reports"] = {}
            for key, relative in reports.items():
                report = destination / relative
                report.write_text(json.dumps({"compilation_output": str(destination)}))
                result["reports"][key] = str(report)
            completed.stdout = json.dumps(result)
            return completed

    runner = DetailedRunner()
    first_root = tmp_path / "first"
    first = model.build_models(
        app, first_root, **options, runner=runner, source_sha="1" * 40
    )["models"]["primary"]
    seal = options["cache_dir"] / first["identity"] / "seal.json"
    original_seal = seal.read_bytes()
    assert json.loads(original_seal)["schema_version"] == 2
    shutil.rmtree(first_root)

    hit = model.build_models(
        app, tmp_path / "hit", **options, runner=runner, source_sha="2" * 40
    )["models"]["primary"]
    assert hit["reused"] is True
    assert len([command for command, _ in runner.calls if "build" in command]) == 1
    assert hit["identity"] == first["identity"]
    assert hit["compilation_source_sha"] == "1" * 40
    destination = Path(hit["output_root"])
    assert model._compilation_source(destination) == "1" * 40
    result = hit["result"]
    if has_output:
        assert result["output"] == str(destination)
    assert result["effective_config"] == authored
    assert result["artifacts"]["package"] == hit["release_root"]
    assert Path(result["artifacts"]["package"]).is_dir()
    assert Path(result["artifacts"]["graphs"]) == destination / "exported"
    assert Path(result["artifacts"]["graphs"]).is_dir()
    for key, relative in reports.items():
        report = Path(result["reports"][key])
        assert report == destination / relative
        assert (
            json.loads(report.read_text())["compilation_output"] == first["output_root"]
        )
    assert seal.read_bytes() == original_seal


def test_model_cache_preserves_valid_winner_published_during_compilation(
    tmp_path, model_cache_build
):
    app, options = model_cache_build
    winner = {}

    class CompetingRunner(Runner):
        def __call__(self, command, **kwargs):
            if "build" in command:
                built = model.build_models(
                    app,
                    tmp_path / "winner",
                    **options,
                    runner=Runner(),
                    source_sha="1" * 40,
                )["models"]["primary"]
                cache = options["cache_dir"] / built["identity"]
                winner.update(
                    cache=cache,
                    inventory=model._inventory(cache),
                    inode=cache.stat().st_ino,
                )
            return super().__call__(command, **kwargs)

    own = model.build_models(
        app,
        tmp_path / "own",
        **options,
        runner=CompetingRunner(),
        source_sha="2" * 40,
    )["models"]["primary"]

    assert own["reused"] is False
    assert own["compilation_source_sha"] == "2" * 40
    assert Path(own["package"]).is_dir()
    assert model._compilation_source(Path(own["output_root"])) == "2" * 40
    assert own["result"]["artifacts"]["package"] == str(
        Path(own["output_root"]) / "model"
    )
    assert winner["cache"].stat().st_ino == winner["inode"]
    assert model._inventory(winner["cache"]) == winner["inventory"]
    assert not list(options["cache_dir"].glob("*.invalid.*"))
    hit = model.build_models(
        app, tmp_path / "hit", **options, runner=Runner(), source_sha="3" * 40
    )["models"]["primary"]
    assert hit["reused"] is True
    assert hit["compilation_source_sha"] == "1" * 40


@pytest.mark.parametrize("rename_error", [None, errno.EACCES])
def test_model_cache_accepts_verified_winner_after_rename_collision(
    tmp_path, monkeypatch, model_cache_build, rename_error
):
    app, options = model_cache_build
    rename = Path.rename
    winner = {}

    def publish_winner(staging, target):
        if (staging / "seal.json").is_file() and (staging / "output").is_dir():
            target = Path(target)
            assert not target.exists()
            shutil.copytree(staging, target)
            winner.update(cache=target, inventory=model._inventory(target))
            if rename_error is not None:
                raise PermissionError(rename_error, "competing directory publisher")
        return rename(staging, target)

    monkeypatch.setattr(Path, "rename", publish_winner)
    own = model.build_models(app, tmp_path / "own", **options, runner=Runner())[
        "models"
    ]["primary"]

    assert Path(own["package"]).is_dir()
    assert own["reused"] is False
    assert model._inventory(winner["cache"]) == winner["inventory"]
    assert list(options["cache_dir"].glob(winner["cache"].name + ".*")) == []


@pytest.mark.parametrize(
    ("winner_state", "error_number"),
    [
        ("absent", errno.EACCES),
        ("corrupt", errno.EACCES),
        ("mismatched", errno.EACCES),
        ("valid", errno.EIO),
    ],
)
def test_model_cache_does_not_hide_unrelated_or_unverified_rename_errors(
    tmp_path, monkeypatch, model_cache_build, winner_state, error_number
):
    app, options = model_cache_build
    rename = Path.rename
    denied = OSError(error_number, "permanent publication failure")
    targets = []

    def deny_publication(staging, target):
        if (staging / "seal.json").is_file() and (staging / "output").is_dir():
            target = Path(target)
            targets.append(target)
            assert not target.exists()
            if winner_state != "absent":
                shutil.copytree(staging, target)
            if winner_state == "corrupt":
                (target / "output/model/model-release.json").write_text("corrupt")
            elif winner_state == "mismatched":
                seal_path = target / "seal.json"
                seal = json.loads(seal_path.read_text())
                seal["identity"]["profile"] = "other"
                seal_path.write_text(json.dumps(seal))
            raise denied
        return rename(staging, target)

    monkeypatch.setattr(Path, "rename", deny_publication)
    with pytest.raises(OSError) as failure:
        model.build_models(app, tmp_path / "own", **options, runner=Runner())
    assert failure.value is denied
    assert len(targets) == 1
    assert targets[0].exists() == (winner_state != "absent")


def test_real_builder_static_check_uses_captured_project_without_ml_imports(tmp_path):
    app = project(tmp_path)
    source = app["models"]["primary"]["project"]
    (source.parent / "build_adapter.py").write_text(
        "def create_model(config, assets): pass\ndef create_cases(config, assets): pass\n"
    )
    result = model.check_models(
        app,
        tmp_path / "checks",
        repository=ROOT,
        config_only=True,
        python=Path(sys.executable),
    )
    record = result["models"]["primary"]
    assert record["result"]["status"] == "configuration-ok"
    assert record["result"]["effective_config"]["executor"] == "local"
    assert (source.parent / "model-build.lock.json").read_text() == '{"original": true}'
    assert (tmp_path / "checks/logs/primary/result.json").is_file()


def test_bare_torch_gpu_uuid_is_normalized_for_cuda_binding_and_nvidia_smi():
    bare = "52091b7d-860a-28ea-7bdc-f929e5f2d532"
    result = model._selected_gpu(
        [{"uuid": bare, "name": "H100", "major": 9, "minor": 0, "total_memory": 80}],
        None,
        {},
    )
    assert result["uuid"] == "GPU-" + bare
    assert result["binding"] == "GPU-" + bare


def test_cudacxx_fixed_arguments_reach_the_probe_and_cmake(tmp_path, monkeypatch):
    compiler = tmp_path / "cuda toolkit/bin/nvcc"
    if os.name == "nt":
        compiler = compiler.with_suffix(".exe")
    compiler.parent.mkdir(parents=True)
    compiler.write_bytes(b"fixture compiler")
    compiler.chmod(0o755)
    fixed_arguments = ["--compiler-bindir", "required host compiler"]
    configured = f'"{compiler}" --compiler-bindir "required host compiler"'
    monkeypatch.setenv("CUDACXX", configured)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runner = Runner()

    class ConfigureReached(Exception):
        pass

    def run(command, **options):
        if command[0] == "cmake" and "-S" in command:
            assert options["env"]["CUDACXX"] == configured
            raise ConfigureReached
        return runner(command, **options)

    with pytest.raises(ConfigureReached):
        model.prepare_environment(
            project(tmp_path), tmp_path / "attempt", repository=ROOT, runner=run
        )
    assert [str(compiler.resolve()), *fixed_arguments, "--version"] in [
        command for command, _ in runner.calls
    ]


def test_cuda_home_exposes_nvcc_even_when_not_on_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    toolkit = tmp_path / "cuda"
    compiler = toolkit / "bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    monkeypatch.setenv("CUDA_HOME", str(toolkit))
    monkeypatch.delenv("CUDACXX", raising=False)
    runtime, prefix = fake_runtime(tmp_path)
    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )
    assert result["native_environment"]["CUDACXX"] == str(compiler)
    assert result["native_environment"]["CUDA_HOME"] == str(toolkit)


@pytest.mark.parametrize("environment_kind", ["process_env", "native_environment"])
@pytest.mark.parametrize("override", [None, "CUDA_HOME", "CUDAToolkit_ROOT"])
def test_symlinked_path_nvcc_is_discovered_by_legacy_cmake(
    tmp_path, monkeypatch, environment_kind, override
):
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake is required for legacy CUDA discovery checks")
    toolkit = tmp_path / "cuda-13.1"
    compiler = toolkit / "bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler = python_executable(
        compiler,
        "print('nvcc: NVIDIA (R) Cuda compiler driver')\n"
        "print('Cuda compilation tools, release 13.1, V13.1.80')\n",
    )
    (toolkit / "include").mkdir()
    (toolkit / "include/device_functions.h").write_text("// CUDA toolkit header\n")
    (toolkit / "lib").mkdir()
    runtime_library = toolkit / "lib/libcudart.a"
    runtime_library.write_bytes(b"CUDA runtime discovery fixture")
    tools = tmp_path / "host-tools"
    tools.mkdir()
    (tools / compiler.name).symlink_to(compiler)
    monkeypatch.setenv("PATH", str(tools))
    for name in (
        "CUDACXX",
        "CUDA_HOME",
        "CUDAToolkit_ROOT",
        "CUDA_PATH",
        "CUDA_TOOLKIT_ROOT",
        "CUDA_BIN_PATH",
        "CUDA_NVCC_EXECUTABLE",
        "CUDA_INC_PATH",
        "CUDA_LIB_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    if override:
        monkeypatch.setenv(override, str(toolkit))
    runtime, prefix = fake_runtime(tmp_path)
    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )
    selected = result["native_environment"]
    assert selected["CUDA_HOME"] == str(toolkit)
    assert selected["CUDAToolkit_ROOT"] == str(toolkit)
    assert selected["CUDACXX"] == str(compiler)
    script = tmp_path / "discover.cmake"
    discovery = tmp_path / "discovery.txt"
    script.write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "if(POLICY CMP0146)\n"
        "  cmake_policy(SET CMP0146 OLD)\n"
        "endif()\n"
        "include(CMakeInitializeConfigs)\n"
        # Run only discovery: no CUDA compilation, linking, or GPU is needed.
        "set(CMAKE_FIND_LIBRARY_PREFIXES lib)\n"
        "set(CMAKE_FIND_LIBRARY_SUFFIXES .a)\n"
        "set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH FALSE)\n"
        "set(CMAKE_FIND_USE_CMAKE_ENVIRONMENT_PATH FALSE)\n"
        "find_package(CUDA REQUIRED)\n"
        f'file(WRITE "{discovery.as_posix()}"\n'
        '  "${CUDA_TOOLKIT_ROOT_DIR}\\n${CUDA_NVCC_EXECUTABLE}\\n"\n'
        '  "${CUDA_INCLUDE_DIRS}\\n${CUDA_CUDART_LIBRARY}\\n${CUDA_VERSION}\\n")\n'
    )
    completed = subprocess.run(
        [cmake, "-P", str(script)],
        env={**os.environ, **result[environment_kind]},
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    discovered = discovery.read_text().splitlines()
    assert [Path(value).resolve() for value in discovered[:4]] == [
        toolkit,
        compiler,
        toolkit / "include",
        runtime_library,
    ]
    assert discovered[4] == "13.1"


@pytest.mark.parametrize("name", ["nvcc", "selected-nvcc"])
def test_cuda_environment_resolves_bare_cudacxx_on_effective_path(
    tmp_path, monkeypatch, name
):
    toolkit = tmp_path / "cuda"
    binaries = toolkit / "bin"
    binaries.mkdir(parents=True)
    compiler = python_executable(binaries / name, "raise SystemExit(0)\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    environment = {"CUDACXX": name, "PATH": str(binaries)}

    model._cuda_environment(environment, {})

    assert environment["CUDACXX"] == str(compiler.resolve())
    assert environment["CUDA_HOME"] == str(toolkit.resolve())


@pytest.mark.parametrize("selection", ["./nvcc", "missing-nvcc"])
def test_cuda_environment_rejects_missing_explicit_compiler(
    tmp_path, monkeypatch, selection
):
    binaries = tmp_path / "cuda/bin"
    binaries.mkdir(parents=True)
    python_executable(binaries / "nvcc", "raise SystemExit(0)\n")
    monkeypatch.chdir(tmp_path)
    environment = {"CUDACXX": selection, "PATH": str(binaries)}

    with pytest.raises(model.ModelError, match="Configured CUDACXX is not executable"):
        model._cuda_environment(environment, {})


@pytest.mark.parametrize("override", ["CUDA_HOME", "CUDAToolkit_ROOT", "CUDA_PATH"])
def test_symlinked_nvcc_preserves_explicit_toolkit_override(
    tmp_path, monkeypatch, override
):
    compiler = tmp_path / "cuda/bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    link = tmp_path / "host-tools/nvcc"
    link.parent.mkdir()
    link.symlink_to(compiler)
    selected_root = str(tmp_path / "selected-toolkit")
    environment = {"CUDACXX": str(link), override: selected_root}

    model._cuda_environment(environment, {})

    assert environment[override] == selected_root
    assert environment["CUDA_HOME"] == selected_root
    assert environment["CUDAToolkit_ROOT"] == selected_root
    assert environment["CUDA_BIN_PATH"] == selected_root


def test_cuda_environment_matches_workflow_toolkit_precedence(tmp_path):
    compiler = tmp_path / "cuda/bin/nvcc"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    selected_root = str(tmp_path / "selected-toolkit")
    other_root = str(tmp_path / "other-toolkit")
    environment = {
        "CUDACXX": str(compiler),
        "CUDA_HOME": other_root,
        "CUDAToolkit_ROOT": selected_root,
    }

    model._cuda_environment(environment, {})

    assert environment["CUDA_HOME"] == other_root
    assert environment["CUDAToolkit_ROOT"] == selected_root
    assert environment["CUDA_BIN_PATH"] == selected_root


def fake_torch(tmp_path):
    root = tmp_path / "torch"
    root.mkdir()
    (root / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        "__version__ = '2.8.0+cu128'\n"
        "version = SimpleNamespace(cuda='12.8')\n"
        "_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)\n"
        "cuda = SimpleNamespace(device_count=lambda: 1, get_device_properties=lambda i: "
        "SimpleNamespace(name='H100', uuid='GPU-abcd', major=9, minor=0, total_memory=80))\n"
    )
    for relative in ("lib/libtorch.so", "include/torch.h"):
        path = root / relative
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"original provider")
    return root


def selected_probe(tmp_path, *, trt_root=None, version="1.0", editable=False):
    # Run the real probe in an isolated stub environment, without importing ML
    # libraries or requiring any GPU on the test host.
    setup = (
        "import importlib.metadata as metadata\n"
        "from types import SimpleNamespace\n"
        f"metadata.distributions = lambda: [SimpleNamespace(metadata={{'Name': 'numpy'}}, version={version!r}, "
        f"read_text=lambda name: {json.dumps({'dir_info': {'editable': editable}})!r})]\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", setup + model._PROBE, "aoti", str(trt_root or "")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout)


@pytest.mark.parametrize("relative", ["lib/libtorch.so", "include/torch.h"])
def test_same_version_torch_native_or_header_change_changes_probe(tmp_path, relative):
    root = fake_torch(tmp_path)
    before = selected_probe(tmp_path)
    (root / relative).write_bytes(b"replaced provider with same reported version")
    after = selected_probe(tmp_path)
    assert before != after
    assert before["torch"] == after["torch"]


@pytest.mark.parametrize("relative", ["lib/libnvinfer.so.10", "include/NvInfer.h"])
def test_explicit_tensorrt_native_or_header_change_changes_probe(tmp_path, relative):
    fake_torch(tmp_path)
    root = tmp_path / "tensorrt"
    path = root / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"original TensorRT provider")
    before = selected_probe(tmp_path, trt_root=root)
    path.write_bytes(b"replaced TensorRT provider")
    assert selected_probe(tmp_path, trt_root=root) != before


def test_selected_python_distribution_version_changes_probe(tmp_path):
    fake_torch(tmp_path)
    assert selected_probe(tmp_path, version="1.0") != selected_probe(
        tmp_path, version="2.0"
    )


def test_native_provider_replacement_invalidates_verified_model_cache(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)

    class ProviderRunner(Runner):
        provider = "old-libstdc++"
        fail = False

        def __call__(self, command, **kwargs):
            if (
                "-c" in command
                and command[command.index("-c") + 1] == compatibility.PROBE
            ):
                self.calls.append((command, kwargs))
                return subprocess.CompletedProcess(
                    command,
                    1 if self.fail else 0,
                    json.dumps(
                        {
                            "schema_version": 1,
                            "system_libraries": {
                                "libstdc++.so.6": {
                                    "sha256": self.provider,
                                    "size_bytes": 10,
                                }
                            },
                        }
                    ),
                    "native provider is unavailable" if self.fail else "",
                )
            return super().__call__(command, **kwargs)

    runner = ProviderRunner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=tmp_path / "cache",
        runner=runner,
    )
    first = model.build_models(app, tmp_path / "first", **options)
    same = model.build_models(app, tmp_path / "same", **options)
    assert same["models"]["primary"]["reused"] is True
    runner.provider = "new-libstdc++"
    changed = model.build_models(app, tmp_path / "changed", **options)
    assert changed["models"]["primary"]["reused"] is False
    assert (
        changed["models"]["primary"]["identity"]
        != first["models"]["primary"]["identity"]
    )
    runner.fail = True
    calls = len([cmd for cmd, _ in runner.calls if "build" in cmd])
    with pytest.raises(model.ModelError, match="provider"):
        model.build_models(app, tmp_path / "failed", **options)
    assert len([cmd for cmd, _ in runner.calls if "build" in cmd]) == calls


@pytest.mark.parametrize("relative", ["lib/libtorch.so", "include/torch.h"])
def test_same_version_framework_bytes_invalidate_model_cache(
    tmp_path, monkeypatch, relative
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    torch_root = fake_torch(tmp_path)
    app = project(tmp_path)
    runtime, prefix = fake_runtime(tmp_path)

    class FrameworkRunner(Runner):
        def __call__(self, command, **kwargs):
            if model._PROBE in command:
                self.calls.append((command, kwargs))
                return subprocess.CompletedProcess(
                    command, 0, json.dumps(selected_probe(tmp_path)), ""
                )
            return super().__call__(command, **kwargs)

    runner = FrameworkRunner()
    options = dict(
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=tmp_path / "cache",
        runner=runner,
    )

    def build(name):
        return model.build_models(app, tmp_path / name, **options)["models"]["primary"]

    first = build("first")
    same = build("same")
    assert same["reused"] is True
    assert same["identity"] == first["identity"]
    (torch_root / relative).write_bytes(b"replaced framework file")
    changed = build("changed")
    assert changed["reused"] is False
    assert changed["identity"] != first["identity"]
    assert len([cmd for cmd, _ in runner.calls if "build" in cmd]) == 2


def test_builder_implementation_change_invalidates_model_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "a" * 40)
    repository = tmp_path / "repository"
    builder = repository / "native-inference/model-builder"
    source = builder / "src/model_builder/build/export.py"
    source.parent.mkdir(parents=True)
    source.write_text("# original exporter\n")
    (repository / "native-inference/pnms-model-builder").write_text("# launcher\n")
    (builder / "toolchain.lock.json").write_text("{}")
    runtime, prefix = fake_runtime(tmp_path)
    app = project(tmp_path)
    options = dict(
        repository=repository,
        runtime=runtime,
        sdk_prefix=prefix,
        cache_dir=tmp_path / "cache",
        runner=Runner(),
    )
    first = model.build_models(app, tmp_path / "first", **options)
    (builder / "README.md").write_text("Documentation-only update\n")
    same = model.build_models(app, tmp_path / "same", **options)
    assert same["models"]["primary"]["reused"] is True
    source.write_text("# changed exporter\n")
    changed = model.build_models(app, tmp_path / "changed", **options)
    assert changed["models"]["primary"]["reused"] is False
    assert (
        changed["models"]["primary"]["identity"]
        != first["models"]["primary"]["identity"]
    )


@pytest.mark.parametrize("changed_file", ["recipe.json", "export.py"])
@pytest.mark.parametrize("during_build", [False, True], ids=["between", "during"])
def test_bundled_recipe_changes_invalidate_model_cache(
    tmp_path, monkeypatch, changed_file, during_build
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    app = project(tmp_path)
    app["models"]["primary"]["project"].write_text(
        '{"format_version": 1, "model": "affine"}\n'
    )
    repository = tmp_path / "repository"
    launcher = repository / "native-inference/pnms-model-builder"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("# launcher\n")
    recipe = Path("model-builder/models/affine")
    shutil.copytree(ROOT / "native-inference" / recipe, launcher.parent / recipe)
    relative = recipe / changed_file
    source = launcher.parent / relative
    original = source.read_bytes()
    changed = original + b"\n"
    runtime, prefix = fake_runtime(tmp_path)
    cache = tmp_path / "cache"

    class RecipeRunner(Runner):
        def __call__(self, command, **kwargs):
            if "build" in command and during_build:
                source.write_bytes(changed)
            return super().__call__(command, **kwargs)

    runner = RecipeRunner()

    def build(name):
        return model.build_models(
            app,
            tmp_path / name,
            repository=repository,
            runtime=runtime,
            sdk_prefix=prefix,
            cache_dir=cache,
            runner=runner,
            source_sha="a" * 40,
        )["models"]["primary"]

    if during_build:
        with pytest.raises(model.ModelError, match="Model Builder source changed"):
            build("drifted")
        assert not list(cache.glob("*/seal.json"))
        assert len([command for command, _ in runner.calls if "build" in command]) == 1
    else:
        first = build("first")
        assert build("same")["reused"] is True
        source.write_bytes(changed)
        second = build("changed")
        assert second["reused"] is False
        assert second["identity"] != first["identity"]
        assert len([command for command, _ in runner.calls if "build" in command]) == 2
        for record, data in [(first, original), (second, changed)]:
            seal = json.loads((cache / record["identity"] / "seal.json").read_text())
            assert seal["identity"]["builder"][relative.as_posix()] == (
                hashlib.sha256(data).hexdigest()
            )
            assert model._digest(seal["identity"]) == record["identity"]


def test_native_environment_preserves_exact_selected_builder_loader_paths(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    compatibility_libraries = str(tmp_path / "cuda-compat")
    loader = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
    monkeypatch.setenv(loader, compatibility_libraries)
    runtime, prefix = fake_runtime(tmp_path)
    result = model.prepare_environment(
        project(tmp_path),
        tmp_path / "environment",
        repository=ROOT,
        runtime=runtime,
        sdk_prefix=prefix,
        runner=Runner(),
    )
    selected = result["native_environment"]
    assert selected[loader] == result["process_env"][loader]
    assert selected[loader].split(os.pathsep) == (
        [str(prefix / "bin")] if sys.platform == "win32" else []
    ) + [
        str(prefix / "lib"),
        str(prefix / "lib64"),
        str(Path("/torch") / "lib"),
        compatibility_libraries,
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="Linux-style loader layout")
@pytest.mark.parametrize("root_source", ["descriptor", "environment"])
def test_native_build_selects_tensorrt_multiarch_root(
    cmake_workflow,  # noqa: F811
    tmp_path,
    monkeypatch,
    root_source,
):
    from pnms_app import build, native

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "a" * 40)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    monkeypatch.delenv("DYLD_LIBRARY_PATH", raising=False)
    tensorrt = tmp_path.resolve() / "tensorrt"
    libraries = tensorrt / "lib/x86_64-linux-gnu"
    libraries.mkdir(parents=True)
    (libraries / "libnvinfer.so").touch()
    app = project(tmp_path, backend="tensorrt")
    app["runtime"] = "cpp"
    if root_source == "descriptor":
        app["build"]["tensorrt_root"] = str(tensorrt)
        monkeypatch.setenv("TENSORRT_ROOT", str(tmp_path / "unselected"))
    else:
        monkeypatch.setenv("TENSORRT_ROOT", str(tensorrt))

    runtime, prefix = fake_runtime(tmp_path)
    app["build"].update(runtime=str(runtime), sdk_prefix=str(prefix))
    source, configure, _ = cmake_workflow
    repository = source.parents[2]
    (repository / "native-inference/pnms-model-builder").touch()
    configure(
        "find_file(TENSORRT_LIBRARY libnvinfer.so REQUIRED NO_DEFAULT_PATH\n"
        '  HINTS "${PNMIR_TENSORRT_ROOT}/lib/x86_64-linux-gnu")\n'
        'get_filename_component(provider_dir "${TENSORRT_LIBRARY}" DIRECTORY)\n'
        'file(REAL_PATH "${provider_dir}" provider_dir)\n'
        'file(TO_CMAKE_PATH "$ENV{LD_LIBRARY_PATH}" loader_paths)\n'
        "if(NOT provider_dir IN_LIST loader_paths)\n"
        '  message(FATAL_ERROR "TensorRT directory missing from loader paths")\n'
        "endif()\n"
        "add_library(physicsnemo_workflow SHARED workflow.cpp)\n"
    )
    (source / "workflow.cpp").write_text(
        '#include <cstdio>\nvoid emit_marker() { std::puts("marker"); }\n'
    )

    class ObservedRunner(Runner):
        def __call__(self, command, *, env, **kwargs):
            return super().__call__(command, env=dict(env), **kwargs)

    runner = ObservedRunner()
    build_models = model.build_models
    monkeypatch.setattr(
        model, "build_models", lambda *a, **kw: build_models(*a, runner=runner, **kw)
    )

    class WorkflowInstalled(Exception):
        pass

    installed = []
    build_workflow = native.build_workflow

    def workflow_stage(*args, **kwargs):
        installed.append(build_workflow(*args, **kwargs))
        # Stop the CPU fixture before executing the CUDA bundle.
        raise WorkflowInstalled

    monkeypatch.setattr(native, "build_workflow", workflow_stage)
    with pytest.raises(WorkflowInstalled):
        build.build_application(app, repository=repository)

    assert str(libraries) in installed[0]["loader_environment"][
        "LD_LIBRARY_PATH"
    ].split(os.pathsep)
    model_processes = [
        (command, kwargs["env"])
        for command, kwargs in runner.calls
        if "-c" in command or "--executor" in command
    ]
    setup_probe, provider_probe, delegated_build = model_processes
    assert setup_probe[0][-1] == str(tensorrt)
    assert provider_probe[0][2] == compatibility.PROBE
    assert "--backend" in delegated_build[0]
    for _, process in model_processes:
        assert process["TENSORRT_ROOT"] == str(tensorrt)
        assert str(libraries) in process["LD_LIBRARY_PATH"].split(os.pathsep)
