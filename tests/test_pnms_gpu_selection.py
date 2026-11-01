"""CPU regressions for GPU selection across build and launch allocations."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import admission, build, cli, container, gpu, service  # noqa: E402

PHYSICAL_GPU = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
OTHER_GPU = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


def test_launch_reuses_a_build_binding_within_the_current_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    built = {"environment": {"gpu": {"binding": "3", "uuid": "GPU-old"}}}

    def resolve(ordinal, environment):
        assert ordinal == 1
        assert environment["CUDA_VISIBLE_DEVICES"] == "1,3"
        return PHYSICAL_GPU

    monkeypatch.setattr(gpu, "_physical_cuda_uuid", resolve)
    assert service._gpu_binding({"build": {}}, built) == PHYSICAL_GPU


def test_launch_does_not_reuse_a_build_binding_outside_the_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    built = {"environment": {"gpu": {"binding": "7", "uuid": "GPU-old"}}}
    with pytest.raises(ValueError, match="--gpu|allocat"):
        service._gpu_binding({"build": {}}, built)


def test_unallocated_launch_selects_the_current_single_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    built = {"environment": {"gpu": {"binding": "7", "uuid": "GPU-producer"}}}
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, PHYSICAL_GPU + "\n", "")

    monkeypatch.setattr(service.subprocess, "run", run)
    assert service._gpu_binding({"build": {}}, built) == PHYSICAL_GPU
    assert commands == [["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]]


def test_unallocated_launch_requires_selection_when_current_node_has_many_gpus(
    monkeypatch,
):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(
        service.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, "GPU-first\nGPU-second\n", ""
        ),
    )
    built = {"environment": {"gpu": {"uuid": "GPU-producer"}}}
    with pytest.raises(ValueError, match="--gpu|one|select"):
        service._gpu_binding({"build": {}}, built)


@pytest.mark.parametrize(
    ("allocation", "selector", "ordinal", "error"),
    [
        ("0", "0", 0, "libcuda.so.1 is unavailable"),
        (f"999,{PHYSICAL_GPU}", PHYSICAL_GPU, None, "CUDA status 100"),
    ],
)
def test_container_cuda_probe_failure_does_not_fall_back_to_a_docker_index(
    monkeypatch, allocation, selector, ordinal, error
):
    environment = {
        "CUDA_VISIBLE_DEVICES": allocation,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }

    def run(command, **kwargs):
        assert command[0] == sys.executable
        assert command[4:] == ([str(ordinal)] if ordinal is not None else [])
        assert kwargs["env"] == environment
        return subprocess.CompletedProcess(command, 1, "", error)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match=error):
        gpu.launch_binding(selector, environment, docker=True)


@pytest.mark.parametrize(
    ("requested", "environment", "expected"),
    [
        ("1", {}, "1"),
        (PHYSICAL_GPU, {}, PHYSICAL_GPU),
        (PHYSICAL_GPU, {"CUDA_VISIBLE_DEVICES": PHYSICAL_GPU}, PHYSICAL_GPU),
        ("0", {"CUDA_VISIBLE_DEVICES": PHYSICAL_GPU}, PHYSICAL_GPU),
        (None, {"CUDA_VISIBLE_DEVICES": PHYSICAL_GPU}, PHYSICAL_GPU),
        (None, {"CUDA_VISIBLE_DEVICES": "MIG-1234"}, "MIG-1234"),
    ],
)
def test_unambiguous_docker_devices_work_without_local_gpu_tools(
    monkeypatch, requested, environment, expected
):
    def unexpected(*args, **kwargs):
        pytest.fail("A remote Docker selector must not need the local CUDA driver")

    monkeypatch.setattr(subprocess, "run", unexpected)
    assert gpu.launch_binding(requested, environment, docker=True) == expected


@pytest.mark.parametrize(
    ("allocation", "docker", "visible", "physical", "error"),
    [
        ("1,3", False, [OTHER_GPU, PHYSICAL_GPU], [OTHER_GPU, PHYSICAL_GPU], None),
        (
            f"{OTHER_GPU},3",
            True,
            [OTHER_GPU, PHYSICAL_GPU],
            [OTHER_GPU, PHYSICAL_GPU],
            None,
        ),
        (f"1,{PHYSICAL_GPU}", True, [PHYSICAL_GPU], [PHYSICAL_GPU], None),
        (
            f"1,999,{PHYSICAL_GPU}",
            True,
            [OTHER_GPU],
            [OTHER_GPU, PHYSICAL_GPU],
            "outside current allocation",
        ),
        ("1", True, [PHYSICAL_GPU], [OTHER_GPU], "full physical GPU"),
    ],
    ids=["numeric-mask", "mixed-mask", "alias", "unallocated-uuid", "nonphysical-uuid"],
)
def test_explicit_gpu_uuid_requires_cuda_visibility_and_a_physical_gpu(
    monkeypatch, allocation, docker, visible, physical, error
):
    environment = {
        "CUDA_VISIBLE_DEVICES": allocation,
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    commands = []

    def run(command, **kwargs):
        assert kwargs["env"] == environment
        commands.append(command)
        if command[0] == sys.executable:
            assert len(command) == 4
            uuids = visible
        else:
            assert command == [
                "nvidia-smi",
                "--query-gpu=uuid",
                "--format=csv,noheader",
            ]
            uuids = physical
        return subprocess.CompletedProcess(command, 0, "\n".join(uuids) + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    if error:
        with pytest.raises(ValueError, match=error):
            gpu.launch_binding(PHYSICAL_GPU, environment, docker=docker)
    else:
        assert (
            gpu.launch_binding(PHYSICAL_GPU, environment, docker=docker) == PHYSICAL_GPU
        )
    assert commands and commands[0][0] == sys.executable


def test_numeric_cuda_selection_cannot_substitute_the_parent_of_a_mig_instance(
    monkeypatch,
):
    def run(command, **kwargs):
        uuid = PHYSICAL_GPU if command[0] == sys.executable else "GPU-physical-parent"
        return subprocess.CompletedProcess(command, 0, uuid + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="full physical GPU"):
        gpu.launch_binding("0", {"CUDA_VISIBLE_DEVICES": "0"}, docker=True)


def test_direct_inference_admits_the_gpu_cuda_selected(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    project = {"build": {"gpu": "0"}}
    target = {"name": "H100", "architecture": "sm90", "driver_version": "595.71.05"}
    built = {"environment": {"gpu": target}}

    def run(command, **kwargs):
        if command[0] == sys.executable:
            assert command[-1] == "0"
            value = PHYSICAL_GPU
        elif "--query-gpu=uuid" in command:
            value = f"GPU-other\n{PHYSICAL_GPU}"
        else:
            assert "--id=" + PHYSICAL_GPU in command
            value = "H100, 9.0, 595.71.05, Disabled, " + PHYSICAL_GPU
        return subprocess.CompletedProcess(command, 0, value + "\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert admission.local_environment(project, built) == {
        "CUDA_VISIBLE_DEVICES": PHYSICAL_GPU
    }


@pytest.mark.parametrize("operation", ["run", "serve"])
def test_launch_commands_accept_an_explicit_gpu(operation):
    arguments = [operation, "--gpu", "1"]
    if operation == "run":
        arguments += ["--input", "request.json"]
    assert cli.parser().parse_args(arguments).gpu == "1"


def test_container_run_remaps_the_inner_gpu(tmp_path, monkeypatch):
    build_root = tmp_path / ".pnms/builds/new"
    (build_root / "bundle").mkdir(parents=True)
    project = {
        "root": tmp_path,
        "runtime": "cpp",
        "build": {"gpu": "1"},
    }
    built = {
        "root": str(build_root),
        "bundle": "bundle",
        "_receipt": (str(build_root / "build.json"), "a" * 64),
        "source_sha": "a" * 40,
        "environment": {
            "kind": "container",
            "builder_image": "compiler@sha256:" + "b" * 64,
        },
    }
    inner_arguments = []

    def command(project, **options):
        inner_arguments.extend(options["arguments"])
        return ["docker", "run"]

    monkeypatch.setattr(cli, "load_project", lambda *args, **kwargs: project)
    monkeypatch.setattr(build, "last_build", lambda *args, **kwargs: built)
    monkeypatch.setattr(container, "command", command)
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, json.dumps({"status": "passed"}), ""
        ),
    )
    args = cli.parser().parse_args(["run", str(tmp_path), "--input", "request.json"])
    assert cli.execute(args)["status"] == "passed"
    assert inner_arguments[inner_arguments.index("--gpu") + 1] == "0"
