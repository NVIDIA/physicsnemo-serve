from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import signal
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import container  # noqa: E402

GPU = "GPU-12345678-1234-1234-1234-123456789abc"


def _project(root, *, gpu=None):
    root.mkdir(parents=True, exist_ok=True)
    settings = {"builder_image": "builder@sha256:" + "a" * 64}
    if gpu is not None:
        settings["gpu"] = gpu
    return {"root": root, "build": settings, "models": {}}


def _completed_build(root):
    from pnms_app.common import digest, write_json

    bundle_digest = digest([])
    write_json(
        root / "bundle/inventory.json",
        {"schema_version": 1, "files": [], "bundle_digest": bundle_digest},
    )
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "build_id": root.name,
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": bundle_digest,
        "source_sha": "b" * 40,
        "environment": {"kind": "local", "gpu": {"binding": "0"}},
    }
    write_json(root / "build.json", receipt)
    return {**receipt, "root": str(root)}


def test_whole_application_container_binds_only_allocated_gpu(tmp_path):
    project = {
        "root": tmp_path,
        "build": {"builder_image": "builder@sha256:" + "a" * 64},
        "models": {},
    }
    args = ["build", str(tmp_path), "--environment", "local"]
    command = container.command(
        project,
        repository=ROOT,
        arguments=args,
        environment={"CUDA_VISIBLE_DEVICES": GPU},
        source_sha="b" * 40,
    )
    assert command[:3] == ["docker", "run", "--rm"]
    assert command[command.index("--gpus") + 1] == "device=" + GPU
    assert "CUDA_VISIBLE_DEVICES=0" in command
    assert "PNMS_SOURCE_SHA=" + "b" * 40 in command
    assert command[-4:] == args
    assert "--gpus=all" not in command
    image = command.index(project["build"]["builder_image"])
    assert command[image + 1 : image + 3] == ["python3", str(ROOT / "pnms")]
    assert "--entrypoint" not in command


@pytest.mark.parametrize(
    "devices",
    [
        pytest.param([GPU], id="one"),
        pytest.param([], id="none"),
        pytest.param([GPU, "GPU-23456789-2345-2345-2345-23456789abcd"], id="multiple"),
    ],
)
def test_container_build_selects_only_a_single_unmasked_gpu(
    tmp_path, monkeypatch, devices
):
    def run(command, **kwargs):
        assert command == ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
        assert kwargs["env"] == {}
        return subprocess.CompletedProcess(command, 0, "\n".join(devices), "")

    monkeypatch.setattr(subprocess, "run", run)
    project = _project(tmp_path)
    if len(devices) != 1:
        with pytest.raises(ValueError, match="--gpu"):
            container.command(
                project, repository=ROOT, arguments=["build"], environment={}
            )
        return
    command = container.command(
        project, repository=ROOT, arguments=["build"], environment={}
    )
    assert command[command.index("--gpus") + 1] == "device=" + GPU


def test_ambiguous_allocation_needs_explicit_selection(tmp_path):
    project = {
        "root": tmp_path,
        "build": {"builder_image": "builder@sha256:" + "a" * 64},
        "models": {},
    }
    with pytest.raises(ValueError, match="one|select|GPU"):
        container.command(
            project,
            repository=ROOT,
            arguments=[],
            environment={"CUDA_VISIBLE_DEVICES": "1,3"},
        )


@pytest.mark.parametrize(
    ("allocation", "gpu"),
    [
        ("", "0"),
        (" ", "0"),
        (" , ", "0"),
        ("-1", "0"),
        ("0, ,1", "1"),
        ("0,-1,1", "2"),
    ],
)
def test_disabled_allocation_rejects_requested_gpu(tmp_path, allocation, gpu):
    project = _project(tmp_path, gpu=gpu)
    with pytest.raises(
        ValueError, match="GPU allocation is disabled|outside current allocation"
    ):
        container.command(
            project,
            repository=ROOT,
            arguments=["build"],
            environment={"CUDA_VISIBLE_DEVICES": allocation},
        )


def test_cuda_ordinal_before_allocation_terminator_is_available(tmp_path, monkeypatch):
    project = _project(tmp_path, gpu="0")
    environment = {"CUDA_VISIBLE_DEVICES": "0,-1"}

    def run(command, **options):
        assert options["env"] == environment
        if command[0] == sys.executable:
            assert command[-1] == "0"
        else:
            assert command[0] == "nvidia-smi"
        return subprocess.CompletedProcess(command, 0, GPU + "\n", "")

    monkeypatch.setattr(container.subprocess, "run", run)
    command = container.command(
        project, repository=ROOT, arguments=["build"], environment=environment
    )
    assert command[command.index("--gpus") + 1] == "device=" + GPU
    project["build"]["gpu"] = "1"
    project["gpu"] = "1"
    with pytest.raises(
        ValueError, match="outside current allocation|allocation is disabled"
    ):
        container.command(
            project, repository=ROOT, arguments=["build"], environment=environment
        )


@pytest.mark.parametrize("mask", [None, GPU[:12]])
def test_host_launch_resolves_abbreviated_uuid_to_the_full_uuid(monkeypatch, mask):
    environment = {"CUDA_VISIBLE_DEVICES": mask} if mask else {}
    selector = None if mask else GPU[:12]
    calls = []

    def run(command, **options):
        calls.append(command)
        assert options["env"] == environment
        return subprocess.CompletedProcess(command, 0, GPU + "\n", "")

    monkeypatch.setattr(container.subprocess, "run", run)
    assert container.launch_binding(selector, environment, docker=False) == GPU
    assert calls[0][0] == sys.executable
    assert calls[1][0] == "nvidia-smi"


def test_container_build_mounts_only_the_external_application_asset(tmp_path):
    project = _project(tmp_path / "app")
    external = tmp_path / "shared"
    external.mkdir()
    asset = external / "sibling.dat"
    asset.write_bytes(b"model data")
    (external / "unrelated.dat").write_bytes(b"outside the build")
    project["assets"] = {"helper": str(asset)}

    command = container.command(
        project,
        repository=ROOT,
        arguments=["build"],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )
    resolved = asset.resolve()
    assert f"type=bind,src={resolved},dst={resolved},readonly" in _mounts(command)
    assert not any(f"src={resolved.parent},dst=" in mount for mount in _mounts(command))


def test_builder_launch_supplies_cache_user_for_an_unlisted_uid(tmp_path, monkeypatch):
    import getpass
    from types import SimpleNamespace

    uid, gid = 32123, 4567
    monkeypatch.setattr(container.os, "getuid", lambda: uid, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: gid, raising=False)

    def lookup(_uid):
        raise KeyError("uid is absent from the builder image")

    monkeypatch.setitem(sys.modules, "pwd", SimpleNamespace(getpwuid=lookup))
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.delenv(name, raising=False)
    command = container.command(
        _project(tmp_path),
        repository=ROOT,
        arguments=["build"],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )
    assert command[command.index("--user") + 1] == f"{uid}:{gid}"
    for index, option in enumerate(command):
        if option == "--env":
            name, _, value = command[index + 1].partition("=")
            monkeypatch.setenv(name, value)
    assert getpass.getuser() == f"pnms-{uid}"


def test_container_image_must_be_pinned_before_docker(tmp_path):
    project = {
        "root": tmp_path,
        "build": {"builder_image": "builder:latest"},
        "models": {},
    }
    with pytest.raises(ValueError, match="immutable|pinned"):
        container.command(
            project,
            repository=ROOT,
            arguments=[],
            environment={"CUDA_VISIBLE_DEVICES": GPU},
        )


@pytest.mark.parametrize(
    ("allocation", "binding", "observed_uuid", "recorded_device"),
    [("1,3", GPU, None, GPU), (None, "1", None, "1"), (None, "1", GPU, GPU)],
)
def test_build_remaps_configured_gpu_into_the_isolated_container(
    tmp_path, monkeypatch, allocation, binding, observed_uuid, recorded_device
):
    project = _project(tmp_path / "app", gpu="1")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    if observed_uuid:
        built["environment"]["gpu"]["uuid"] = observed_uuid
    commands = []

    run_actual = subprocess.run

    def run(command, **kwargs):
        if command[0] == "git":
            return run_actual(command, **kwargs)
        if command[0] == sys.executable:
            assert command[-1] == "1"
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == allocation
            return subprocess.CompletedProcess(command, 0, GPU + "\n", "")
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, GPU + "\n", "")
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps(built), "")

    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    if allocation is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    monkeypatch.setattr(container.subprocess, "run", run)
    result = container.build(project, repository=ROOT)
    command = commands[0]
    assert command[command.index("--gpus") + 1] == "device=" + binding
    inner = command[command.index(str(ROOT / "pnms")) + 1 :]
    assert inner[inner.index("--gpu") + 1] == "0"
    assert "--container-process" in inner
    assert "--no-publish" in inner
    assert result["environment"]["kind"] == "container"
    assert result["environment"]["docker_device"] == recorded_device


def test_cli_container_build_uses_caller_identity_and_publishes_receipt(
    tmp_path, monkeypatch
):
    from pnms_app import cli
    from pnms_app.common import file_identity

    image = "builder@sha256:" + "a" * 64
    (tmp_path / "model-build.json").write_text("{}")
    (tmp_path / "pnms.yaml").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "test-app",
                "runtime": "cpp",
                "build": {"builder_image": image},
                "models": {"primary": {"project": "model-build.json"}},
            }
        )
    )
    state = tmp_path / ".pnms"
    receipt = state / "builds/new/build.json"
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(container.os, "getuid", lambda: 1234, raising=False)
    monkeypatch.setattr(container.os, "getgid", lambda: 5678, raising=False)

    def run(command, **kwargs):
        docker_options = command[3 : command.index(image)]
        assert "--user" in docker_options
        assert docker_options[docker_options.index("--user") + 1] == "1234:5678"
        inner = command[command.index(str(ROOT / "pnms")) + 1 :]
        assert inner[:2] == ["build", str(tmp_path)]
        built = _completed_build(receipt.parent)
        return subprocess.CompletedProcess(command, 0, json.dumps(built), "")

    monkeypatch.setattr(container.subprocess, "run", run)
    args = cli.parser().parse_args(
        [
            "build",
            str(tmp_path / "pnms.yaml"),
            "--environment",
            "container",
            "--repository",
            str(ROOT),
        ]
    )
    result = cli.execute(args)

    saved = json.loads(receipt.read_text())
    assert result == {**saved, "root": str(receipt.parent)}
    assert saved["environment"] == {
        "kind": "container",
        "builder_image": image,
        "gpu": {"binding": "0"},
        "docker_device": GPU,
    }
    pointer = json.loads((state / "last-build.json").read_text())
    assert pointer["receipt"] == "builds/new/build.json"
    assert pointer["identity"] == file_identity(receipt)


@pytest.mark.parametrize(
    ("configured_runtime", "runtime_override"),
    [
        pytest.param(None, None, id="image-sdk"),
        pytest.param("tools/physicsnemo-infer", None, id="project-runtime"),
        pytest.param(
            "tools/physicsnemo-infer",
            "/opt/custom/bin/physicsnemo-infer",
            id="cli-runtime",
        ),
    ],
)
def test_container_build_and_check_use_the_same_runtime(
    tmp_path, monkeypatch, configured_runtime, runtime_override
):
    from pnms_app import build, cli

    def execute(*args):
        return cli.execute(cli.parser().parse_args([*args, "--repository", str(ROOT)]))

    app = tmp_path / "app"
    execute("init", str(app), "--runtime", "cpp")
    document = cli.load_project(app, ROOT)["document"]
    image = "builder@sha256:" + "a" * 64
    document["build"].update(
        builder_image=image,
        python="host/python",
        sdk_prefix="host/sdk",
        venv="host/venv",
    )
    if configured_runtime is not None:
        document["build"]["runtime"] = configured_runtime
    (app / "pnms.yaml").write_text(json.dumps(document))
    sdk = tmp_path / "container-sdk"
    sdk.mkdir()
    selected_runtime = runtime_override or (
        str(app / configured_runtime) if configured_runtime else None
    )
    default_runtime = str(sdk / "bin/physicsnemo-infer")
    build_application = build.build_application

    def build_inner(project, **options):
        settings = project["build"]
        if settings["environment"] == "container":
            return build_application(project, **options)
        assert settings.get("runtime") == selected_runtime
        assert settings["python"] == sys.executable
        assert settings["sdk_prefix"] == str(sdk)
        assert "venv" not in settings
        return _completed_build(app / ".pnms/builds/new")

    def run_docker(command, **_options):
        entrypoint, *inner = command[command.index(image) + 2 :]
        if entrypoint == str(ROOT / "pnms"):
            result = cli.execute(cli.parser().parse_args(inner))
        else:
            assert entrypoint == str(ROOT / "native-inference/pnms-model-builder")
            assert inner[0] == "check"
            assert inner[inner.index("--runtime") + 1] == (
                selected_runtime or default_runtime
            )
            result = {"schema_version": 1, "status": "checked"}
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(container, "native_sdk_prefix", lambda _settings: sdk)
    monkeypatch.setattr(container, "run_owned", run_docker)
    monkeypatch.setattr(build, "build_application", build_inner)
    selection = ["--runtime", runtime_override] if runtime_override else []
    checked = execute("check", str(app), "--environment", "container", *selection)
    assert checked["environment"]["runtime"] == (selected_runtime or default_runtime)
    built = execute("build", str(app), "--environment", "container", *selection)
    assert built["status"] == "complete"


@pytest.mark.parametrize("command", ["check", "build"])
@pytest.mark.parametrize("option", ["--python", "--sdk-prefix"])
def test_container_cli_rejects_local_toolchain_overrides(
    tmp_path, monkeypatch, command, option
):
    from pnms_app import cli

    def execute(*args):
        return cli.execute(cli.parser().parse_args([*args, "--repository", str(ROOT)]))

    app = tmp_path / "app"
    execute("init", str(app), "--runtime", "cpp")
    document = cli.load_project(app, ROOT)["document"]
    document["build"].update(
        environment="container", builder_image="builder@sha256:" + "a" * 64
    )
    (app / "pnms.yaml").write_text(json.dumps(document))

    def unexpected_docker(*args, **options):
        pytest.fail("Docker ran despite the unsupported override")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(container, "run_owned", unexpected_docker)
    build_options = ["--refresh-lock"] if command == "build" else []
    with pytest.raises(ValueError, match="Use --environment local"):
        execute(command, str(app), option, "/opt/custom", *build_options)


@pytest.mark.parametrize("action", ["run", "serve"])
@pytest.mark.parametrize(
    ("case", "allocation", "override"),
    [
        ("same", "3,5", []),
        ("reordered", "5,3", []),
        ("outside", "3,7", []),
        ("override", "3,5", ["--gpu", "0"]),
        ("old-receipt", "3", []),
    ],
)
def test_cli_container_launch_selects_gpu_from_the_built_receipt(
    tmp_path, monkeypatch, action, case, allocation, override
):
    from pnms_app import bundle, cli, service
    from pnms_app.build import publish, publish_image
    from pnms_app.common import read_json, write_json

    other_gpu = "GPU-23456789-2345-2345-2345-23456789abcd"
    devices = {
        "3": other_gpu,
        "5": GPU,
        "7": "GPU-34567890-3456-3456-3456-34567890abcd",
    }
    image = "builder@sha256:" + "a" * 64
    write_json(
        tmp_path / "pnms.yaml",
        {
            "schema_version": 1,
            "name": "test-app",
            "runtime": "cpp",
            "build": {"builder_image": image, "gpu": "0"},
            "models": {"primary": {"project": "model-build.json"}},
        },
    )
    write_json(tmp_path / "model-build.json", {})
    request = tmp_path / "request.json"
    write_json(request, {})
    build_root = tmp_path / ".pnms/builds/new"
    commands = []

    run_actual = subprocess.run

    def run(command, **kwargs):
        if command[0] == "git":
            return run_actual(command, **kwargs)
        if command[0] == sys.executable:
            visible = [
                devices[index]
                for index in kwargs["env"]["CUDA_VISIBLE_DEVICES"].split(",")
            ]
            if len(command) == 5:
                visible = [visible[int(command[-1])]]
            return subprocess.CompletedProcess(command, 0, "\n".join(visible), "")
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(
                command, 0, "\n".join(devices.values()), ""
            )
        commands.append(command)
        inner = command[command.index(str(ROOT / "pnms")) + 1 :]
        assert inner[inner.index("--gpu") + 1] == "0"
        if inner[0] == "build":
            built = _completed_build(build_root)
            built.update(
                name="test-app",
                application=read_json(tmp_path / "pnms.yaml"),
                image={
                    "image_id": "sha256:" + "d" * 64,
                    "image_config_digest": "sha256:" + "e" * 64,
                },
            )
            return subprocess.CompletedProcess(command, 0, json.dumps(built), "")
        return subprocess.CompletedProcess(command, 0, '{"status": "passed"}', "")

    def execute(*args):
        return cli.execute(cli.parser().parse_args([*args, "--repository", str(ROOT)]))

    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    monkeypatch.setattr(container.subprocess, "run", run)
    monkeypatch.setattr(bundle, "verify", lambda *_: None)
    monkeypatch.setattr(service, "_available", lambda _: None)
    monkeypatch.setattr(
        service, "_serve_image", lambda plan: commands.append(plan["argv"])
    )
    execute("build", str(tmp_path), "--environment", "container", "--gpu", "1")
    assert commands[0][commands[0].index("--gpus") + 1] == "device=" + GPU
    saved = read_json(build_root / "build.json")
    assert saved["environment"]["gpu"]["binding"] == "0"
    if case == "old-receipt":
        saved["environment"].pop("docker_device", None)
        write_json(build_root / "build.json", saved)
        publish({"root": tmp_path}, build_root)
        publish_image({"root": tmp_path}, build_root / "build.json", saved["image"])
    else:
        assert saved["environment"]["docker_device"] == GPU

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", allocation)
    arguments = [action, str(tmp_path), *override]
    if action == "run":
        arguments += ["--input", str(request)]
    if case == "outside":
        with pytest.raises(ValueError, match="outside current allocation"):
            execute(*arguments)
        assert len(commands) == 1
        return
    execute(*arguments)
    expected = other_gpu if override or case == "old-receipt" else GPU
    assert len(commands) == 2
    launch = commands[1]
    assert launch[launch.index("--gpus") + 1] == "device=" + expected
    assert "CUDA_VISIBLE_DEVICES=0" in launch


def test_container_command_without_posix_identity(tmp_path, monkeypatch):
    monkeypatch.delattr(container.os, "getuid", raising=False)
    monkeypatch.delattr(container.os, "getgid", raising=False)

    command = container.command(
        _project(tmp_path),
        repository=ROOT,
        arguments=["build"],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )

    assert "--user" not in command


def test_container_build_retains_nested_json_after_base_startup_banner(
    tmp_path, monkeypatch, capsys
):
    project = _project(tmp_path / "app")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    built["nested"] = {"items": [{"value": 3}]}
    banner = "======== NVIDIA runtime ========\nCUDA compatibility initialized\n"
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(
        container.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, banner + json.dumps(built, indent=2), ""
        ),
    )

    result = container.build(project, repository=ROOT)

    assert result["nested"] == {"items": [{"value": 3}]}
    assert capsys.readouterr().err == banner


@pytest.mark.parametrize(
    "output", ["multiple", "trailing", "missing", "wrong_document"]
)
def test_container_build_rejects_ambiguous_or_incomplete_results(
    tmp_path, monkeypatch, output
):
    project = _project(tmp_path / "app")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    document = json.dumps(built, indent=2)
    stdout = {
        "multiple": '{"other": 1}\n' + document,
        "trailing": document + "\nmore output",
        "missing": "base started its own server",
        "wrong_document": '{"server": "different application"}',
    }[output]
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(
        container.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout, ""),
    )

    with pytest.raises(ValueError, match="unambiguous|final.*JSON|forward"):
        container.build(project, repository=ROOT)


def test_container_inference_preserves_base_banner_and_returns_result(
    tmp_path, monkeypatch, capsys
):
    from pnms_app import build, cli
    from pnms_app.common import file_identity

    project = {**_project(tmp_path / "app"), "runtime": "cpp"}
    built = _completed_build(project["root"] / ".pnms/builds/new")
    receipt = Path(built["root"]) / "build.json"
    built["_receipt"] = (str(receipt), file_identity(receipt)["sha256"])
    built["environment"].update(
        kind="container", builder_image=project["build"]["builder_image"]
    )
    request = tmp_path / "input.json"
    request.write_text("{}")
    response = {"result": {"payload": {"values": [2, 4]}}}
    banner = "NVIDIA initialization complete\n"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(cli, "load_project", lambda *args, **kwargs: project)
    monkeypatch.setattr(build, "last_build", lambda *args, **kwargs: built)
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, banner + json.dumps(response, indent=2), ""
        ),
    )
    args = cli.parser().parse_args(
        ["run", str(project["root"]), "--input", str(request)]
    )

    result = cli.execute(args)

    assert result == response
    assert capsys.readouterr().err == banner


@pytest.mark.parametrize("action", ["build", "run"])
@pytest.mark.parametrize("launch", ["running", "empty-cidfile", "invalid-cidfile"])
def test_interrupted_native_container_cli_removes_only_its_container(
    tmp_path, monkeypatch, action, launch
):
    from pnms_app import cli
    from pnms_app.common import file_identity

    project = {**_project(tmp_path / "app"), "name": "test-app", "runtime": "cpp"}
    built = _completed_build(project["root"] / ".pnms/builds/new")
    receipt = Path(built["root"]) / "build.json"
    built["_receipt"] = (str(receipt), file_identity(receipt)["sha256"])
    built["environment"].update(
        kind="container", builder_image=project["build"]["builder_image"]
    )
    request = tmp_path / "input.json"
    request.write_text("{}")
    monkeypatch.setattr(
        cli,
        "load_project",
        lambda *args, **kwargs: {**project, "_selected_build": built},
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    options = (
        ["--environment", "container"]
        if action == "build"
        else ["--input", str(request)]
    )
    run_actual = subprocess.run
    owner, unrelated = "a" * 64, "another-client"
    active = {unrelated}
    launches, removed = [], []

    def run(command, **kwargs):
        if command[0] != "docker":
            return run_actual(command, **kwargs)
        if command[1] == "run":
            launches.append(command)
            if launch == "running":
                active.add(owner)
            if "--cidfile" in command:
                cidfile = Path(command[command.index("--cidfile") + 1])
                cidfile.write_text(
                    {
                        "running": owner,
                        "empty-cidfile": "",
                        "invalid-cidfile": unrelated,
                    }[launch]
                )
            signal.raise_signal(signal.SIGTERM)
        assert command[1:3] == ["rm", "--force"]
        identity = command[3]
        active.remove(identity)
        removed.append(identity)
        return subprocess.CompletedProcess(command, 0, identity + "\n", "")

    monkeypatch.setattr(container.subprocess, "run", run)

    assert (
        cli.main([action, str(project["root"]), *options, "--repository", str(ROOT)])
        == 130
    )
    assert len(launches) == 1
    assert removed == ([owner] if launch == "running" else [])
    assert active == {unrelated}


@pytest.mark.parametrize("environment", ["local", "container"])
@pytest.mark.parametrize(
    ("operation", "expected"),
    [(None, "predict"), ("refine", "refine"), ("unknown", None)],
)
def test_native_run_uses_the_sealed_operation_contract(
    tmp_path, monkeypatch, capsys, environment, operation, expected
):
    from pnms_app import admission, build, cli, native
    from pnms_app.common import digest, inventory, read_json, write_json

    project = _project(tmp_path / "app")
    build_root = project["root"] / ".pnms/builds/qualified"
    bundle = build_root / "bundle"
    runner = "workflow/bin/pnms-native-run"
    config = "configuration/workflow.json"
    package = "models/primary"
    write_json(bundle / runner, {})
    write_json(bundle / package / "model.json", {})
    write_json(
        bundle / config,
        {"adapter": "custom.v1", "models": {"primary": {"package_path": package}}},
    )
    write_json(
        bundle / "bundle.json",
        {
            "name": "test-app",
            "backend": "aoti",
            "models": {"primary": package},
            "workflow": {"config": config, "runner": runner},
        },
    )
    write_json(
        bundle / "configuration/plugin/test-app/plugin.yaml",
        {
            "ingress": {
                "operations": {"default": "predict", "allowed": ["predict", "refine"]}
            }
        },
    )
    files = inventory(bundle)
    bundle_digest = digest(files)
    write_json(
        bundle / "inventory.json",
        {"schema_version": 1, "files": files, "bundle_digest": bundle_digest},
    )
    write_json(
        build_root / "build.json",
        {
            "status": "complete",
            "name": "test-app",
            "runtime": "cpp",
            "bundle": "bundle",
            "bundle_digest": bundle_digest,
            "source_sha": "b" * 40,
            "environment": {
                "kind": environment,
                "builder_image": project["build"]["builder_image"],
            },
        },
    )
    build.publish(project, build_root)
    request = tmp_path / "request.json"
    write_json(request, {"operation": "parameter"})
    output = tmp_path / "attempts/run"
    launched = []
    executed = []

    def run_docker(command, **kwargs):
        launched.append(command)
        inner = command[command.index(str(ROOT / "pnms")) + 1 :]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = cli.main(inner)
        return subprocess.CompletedProcess(
            command, status, stdout.getvalue(), stderr.getvalue()
        )

    def run_native(command, **kwargs):
        envelope = read_json(command[command.index("--request") + 1])
        executed.append(envelope["operation"])
        assert envelope["parameters"] == {"operation": "parameter"}
        write_json(command[command.index("--output") + 1], {"payload": {}})

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(cli.subprocess, "run", run_docker)
    monkeypatch.setattr(admission, "local_environment", lambda *args, **kwargs: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *args, **kwargs: None)
    monkeypatch.setattr(native, "_execute", run_native)
    args = [
        "run",
        str(project["root"]),
        "--input",
        str(request),
        "--output",
        str(output),
    ]
    if operation is not None:
        args += ["--operation", operation]

    status = cli.main(args)
    result = capsys.readouterr()

    if expected is None:
        assert status == 2
        assert "unknown native operation 'unknown'" in result.err
        assert "predict" in result.err and "refine" in result.err
        assert executed == launched == []
        assert not output.parent.exists()
    else:
        assert status == 0, result.err
        assert executed == [expected]
        assert len(launched) == (environment == "container")


@pytest.mark.parametrize("authored", [True, False])
@pytest.mark.parametrize("linked_state", [False, True])
@pytest.mark.parametrize(
    ("receipt_update", "expected_error"),
    [
        ("pointer", None),
        ("contents", "successful build receipt changed"),
        ("symlink", f"bundle reference escapes root: {Path('builds/a/build.json')}"),
    ],
)
def test_container_inference_pins_selected_build_receipt(
    tmp_path,
    monkeypatch,
    capsys,
    authored,
    linked_state,
    receipt_update,
    expected_error,
):
    from pnms_app import admission, build, cli, native
    from pnms_app.common import digest, inventory, read_json, write_json

    repository = tmp_path / "repository"
    (repository / "scripts").mkdir(parents=True)
    (repository / "scripts/plugin_dev.py").touch()
    (repository / "native-inference").mkdir()
    app = tmp_path / "app"
    app.mkdir()
    project = {"root": app}
    state = app / ".pnms"
    if linked_state:
        repository_state = repository / "build-state"
        repository_state.mkdir()
        state.symlink_to(repository_state, target_is_directory=True)
    if authored:
        write_json(
            app / "pnms.yaml",
            {
                "schema_version": 1,
                "name": "test-app",
                "runtime": "cpp",
                "models": {"primary": {"project": "model-build.json"}},
            },
        )
    builds = state / "builds"
    for revision in ("a", "b"):
        location = builds / revision / "bundle"
        write_json(location / "configuration/workflow.json", {"adapter": "tensor.v1"})
        write_json(
            location / "bundle.json",
            {
                "backend": "aoti",
                "workflow": {"config": "configuration/workflow.json"},
                "models": {"primary": "model"},
                "source_sha": revision * 40,
            },
        )
        files = inventory(location)
        digest_value = digest(files)
        write_json(
            location / "inventory.json",
            {"schema_version": 1, "files": files, "bundle_digest": digest_value},
        )
        write_json(
            location.parent / "build.json",
            {
                "build_id": revision,
                "status": "complete",
                "name": "test-app",
                "runtime": "cpp",
                "bundle": "bundle",
                "bundle_digest": digest_value,
                "source_sha": revision * 40,
                "environment": {
                    "kind": "container",
                    "builder_image": "builder@sha256:" + revision * 64,
                },
            },
        )
    build.publish(project, builds / "a")
    request = tmp_path / "request.json"
    request.write_text("{}")
    processed = []

    def run_bundle(location, *args, **kwargs):
        processed.append(location.parent.name)
        return {"result": location.parent.name}

    def run_docker(command, **kwargs):
        assert command[:3] == ["docker", "run", "--rm"]
        assert "builder@sha256:" + "a" * 64 in command
        assert "PNMS_SOURCE_SHA=" + "a" * 40 in command
        assert f"type=bind,src={repository},dst={repository},readonly" in command
        receipt = builds / "a/build.json"
        if receipt_update == "contents":
            write_json(receipt, {**read_json(receipt), "source_sha": "b" * 40})
            build.publish(project, builds / "a")
        elif receipt_update == "symlink":
            escaped_receipt = app / "outside-build.json"
            receipt.rename(escaped_receipt)
            receipt.symlink_to(escaped_receipt)
        else:
            build.publish(project, builds / "b")
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = cli.main(command[command.index(str(repository / "pnms")) + 1 :])
        return subprocess.CompletedProcess(
            command, status, stdout.getvalue(), stderr.getvalue()
        )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(cli.subprocess, "run", run_docker)
    monkeypatch.setattr(admission, "local_environment", lambda *args, **kwargs: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *args, **kwargs: None)
    monkeypatch.setattr(native, "run_bundle", run_bundle)
    status = cli.main(
        ["run", str(app), "--input", str(request), "--repository", str(repository)]
    )
    output = capsys.readouterr()

    if expected_error:
        assert status == 2
        assert expected_error in output.err
        assert processed == []
    else:
        assert status == 0, output.err
        assert json.loads(output.out) == {"result": "a"}
        assert processed == ["a"]


def test_command_mounts_external_request_and_output_paths(tmp_path):
    project = _project(tmp_path / "app")
    request = tmp_path / "requests/request.json"
    request.parent.mkdir()
    request.write_text("{}")
    artifact = tmp_path / "inputs/tensor.bin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"input")
    output_parent = tmp_path / "results"
    output_parent.mkdir()
    extra_mounts = {request: True, artifact: True, output_parent: False}
    original = dict(extra_mounts)
    arguments = ["run", str(project["root"]), "--input", str(request)]
    command = container.command(
        project,
        repository=ROOT,
        arguments=arguments,
        environment={"CUDA_VISIBLE_DEVICES": GPU},
        extra_mounts=extra_mounts,
    )
    mounts = [
        command[index + 1] for index, part in enumerate(command) if part == "--mount"
    ]
    for path, readonly in extra_mounts.items():
        expected = f"type=bind,src={path.resolve()},dst={path.resolve()}"
        if readonly:
            expected += ",readonly"
        assert expected in mounts
    assert extra_mounts == original
    assert command[-len(arguments) :] == arguments


def test_failed_image_stage_preserves_a_concurrent_success(tmp_path, monkeypatch):
    from pnms_app import images, source

    project = _project(tmp_path / "app")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    pointer = project["root"] / ".pnms/last-build.json"
    pointer.write_bytes(b"previous success")
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps(built), "")

    def fail_image(*args, **kwargs):
        pointer.write_bytes(b"concurrent success")
        raise RuntimeError("image assembly failed")

    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(container.subprocess, "run", run)
    monkeypatch.setattr(
        source, "verify_producer", lambda _, sha: {"kind": "git", "source_sha": sha}
    )
    monkeypatch.setattr(images, "staged_image", fail_image)
    with pytest.raises(RuntimeError, match="image assembly failed"):
        container.build(project, repository=ROOT, image="app:1")
    assert pointer.read_bytes() == b"concurrent success"
    assert "--no-publish" in commands[0]


def test_container_build_rejects_another_source_revision(tmp_path, monkeypatch):
    project = _project(tmp_path / "app")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "c" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(
        container.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, json.dumps(built), ""
        ),
    )

    with pytest.raises(ValueError, match="container build source revision differs"):
        container.build(project, repository=ROOT)
    assert not (project["root"] / ".pnms/last-build.json").exists()


def test_unpublished_container_build_keeps_the_success_pointer(tmp_path, monkeypatch):
    project = _project(tmp_path / "app")
    built = _completed_build(project["root"] / ".pnms/builds/new")
    pointer = project["root"] / ".pnms/last-build.json"
    pointer.write_bytes(b"previous success")
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(
        container.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, json.dumps(built), ""
        ),
    )
    result = container.build(project, repository=ROOT, publish_result=False)
    assert result["status"] == "complete"
    assert pointer.read_bytes() == b"previous success"


def _mounts(command):
    return [
        command[index + 1] for index, part in enumerate(command) if part == "--mount"
    ]


def test_container_inference_does_not_read_or_mount_original_model_sources(tmp_path):
    project = _project(tmp_path / "app")
    removed = tmp_path / "removed-training-project/model-build.json"
    project["models"] = {"primary": {"project": removed}}
    source = tmp_path / "removed-native-source"
    project["workflow"] = {"template": "custom", "source_dir": str(source)}
    command = container.command(
        project,
        repository=ROOT,
        arguments=["run", str(project["root"])],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )
    assert all(str(removed.parent) not in mount for mount in _mounts(command))
    assert all(str(source) not in mount for mount in _mounts(command))


@pytest.mark.parametrize("action", ["build", "check"])
@pytest.mark.parametrize("absolute", [False, True])
def test_container_mounts_external_custom_workflow_source(tmp_path, action, absolute):
    from pnms_app.config import load_project

    repository = tmp_path / "checkout"
    repository.mkdir()
    root = tmp_path / "app"
    root.mkdir()
    source = tmp_path / "shared-native"
    source.mkdir()
    (source / "CMakeLists.txt").write_text("project(custom_workflow)\n")
    (root / "model-build.json").write_text("{}")
    (root / "pnms.yaml").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "custom-app",
                "runtime": "cpp",
                "build": {"builder_image": "builder@sha256:" + "a" * 64},
                "models": {"primary": {"project": "model-build.json"}},
                "workflow": {
                    "template": "custom",
                    "source_dir": str(source) if absolute else "../shared-native",
                    "target": "custom_workflow",
                },
            }
        )
    )
    project = load_project(root, repository)

    command = container.command(
        project,
        repository=repository,
        arguments=[action, str(root)],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )

    assert f"type=bind,src={source},dst={source},readonly" in _mounts(command)
    assert f"type=bind,src={root},dst={root}" in _mounts(command)


@pytest.mark.parametrize("field", ["model", "workflow"])
def test_container_rejects_external_source_symlink_with_resolved_path(tmp_path, field):
    from pnms_app.config import load_project

    root = tmp_path / "app"
    root.mkdir()
    storage = tmp_path / "source-storage"
    storage.mkdir()
    (storage / "model-build.json").write_text("{}")
    (storage / "CMakeLists.txt").write_text("project(custom_workflow)\n")
    link = tmp_path / "source-link"
    link.symlink_to(storage, target_is_directory=True)
    document = {
        "schema_version": 1,
        "name": "custom-app",
        "runtime": "cpp",
        "build": {"builder_image": "builder@sha256:" + "a" * 64},
        "models": {"primary": {"project": str(storage / "model-build.json")}},
        "workflow": {"template": "tensor"},
    }
    if field == "model":
        document["models"]["primary"]["project"] = "../source-link/model-build.json"
    else:
        document["workflow"] = {
            "template": "custom",
            "source_dir": "../source-link",
            "target": "custom_workflow",
        }
    (root / "pnms.yaml").write_text(json.dumps(document))
    project = load_project(root, ROOT)

    with pytest.raises(
        ValueError, match="external symlink.*select the resolved path"
    ) as error:
        container.command(
            project,
            repository=ROOT,
            arguments=["build", str(root)],
            environment={"CUDA_VISIBLE_DEVICES": GPU},
        )
    assert str(storage) in str(error.value)


@pytest.mark.parametrize(
    "field",
    [
        "adapter",
        "checkpoint",
        "config",
        "runtime",
        "toolchain_lock",
        "source",
        "assets",
        "recipe",
    ],
)
def test_container_rejects_external_model_input_symlink(tmp_path, field):
    project = _project(tmp_path / "app")
    storage = tmp_path / "input-storage"
    storage.mkdir()
    (storage / "input.json").write_text("{}")
    link = tmp_path / "input-link"
    link.symlink_to(storage, target_is_directory=True)
    value = "../input-link/input.json"
    document = {"format_version": 1 if field == "recipe" else 2}
    document[field] = (
        [value]
        if field == "source"
        else {"asset": value}
        if field == "assets"
        else value
    )
    model = project["root"] / "model-build.json"
    model.write_text(json.dumps(document))
    project["models"] = {"primary": {"project": model}}

    with pytest.raises(ValueError, match="external symlink.*select the resolved path"):
        container.command(
            project,
            repository=ROOT,
            arguments=["build", str(project["root"])],
            environment={"CUDA_VISIBLE_DEVICES": GPU},
        )


@pytest.mark.parametrize("location", ["application", "application-child", "output"])
def test_workflow_source_mount_preserves_writable_bindings(tmp_path, location):
    project = _project(tmp_path / "app")
    root = project["root"]
    source = {
        "application": root,
        "application-child": root / "native",
        "output": tmp_path / "output",
    }[location]
    source.mkdir(exist_ok=True)
    project["workflow"] = {"template": "custom", "source_dir": str(source)}
    extra_mounts = {source: False} if location == "output" else {}

    command = container.command(
        project,
        repository=ROOT,
        arguments=["build", str(root)],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
        extra_mounts=extra_mounts,
    )

    assert f"type=bind,src={root},dst={root}" in _mounts(command)
    assert f"type=bind,src={source},dst={source},readonly" not in _mounts(command)
    if location == "output":
        assert f"type=bind,src={source},dst={source}" in _mounts(command)


@pytest.mark.parametrize("field", ["checkpoint", "config", "toolchain_lock", "assets"])
def test_container_build_mounts_external_model_profile_inputs(tmp_path, field):
    project = _project(tmp_path / "app")
    adopted = tmp_path / "adopted-model/model-build.json"
    adopted.parent.mkdir()
    dependency = tmp_path / "profile-inputs" / (field + ".bin")
    dependency.parent.mkdir()
    dependency.write_bytes(b"profile input")
    inactive = tmp_path / "cluster,remote" / "toolchain.json"
    inactive.parent.mkdir()
    inactive.write_bytes(b"unused profile input")
    value = "../profile-inputs/" + dependency.name
    document = {
        "format_version": 2,
        "profiles": {"alternate": {}, "remote": {"toolchain_lock": str(inactive)}},
    }
    if field == "toolchain_lock":
        document[field] = str(inactive)
        document["profiles"]["alternate"][field] = value
    else:
        document[field] = {"asset": value} if field == "assets" else value
    adopted.write_text(json.dumps(document))
    project["models"] = {"primary": {"project": adopted, "profile": "alternate"}}
    command = container.command(
        project,
        repository=ROOT,
        arguments=["build", str(project["root"])],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )
    parent = dependency.parent.resolve()
    assert f"type=bind,src={parent},dst={parent},readonly" in _mounts(command)
    assert not any(
        str(inactive.parent.resolve()) in mount for mount in _mounts(command)
    )


def test_container_preflight_rejects_home_relative_model_inputs(tmp_path, monkeypatch):
    host_home = tmp_path / "host-home"
    host_home.mkdir()
    (host_home / "weights.pt").write_bytes(b"weights")
    monkeypatch.setenv("HOME", str(host_home))
    monkeypatch.setenv("USERPROFILE", str(host_home))
    project = _project(tmp_path / "app")
    model = tmp_path / "model-build.json"
    model.write_text(json.dumps({"format_version": 2, "checkpoint": "~/weights.pt"}))
    project["models"] = {"primary": {"project": model}}
    with pytest.raises(ValueError, match="relative to the project or absolute"):
        container.command(
            project,
            repository=ROOT,
            arguments=["build", str(project["root"])],
            environment={"CUDA_VISIBLE_DEVICES": GPU},
        )


def test_container_build_mounts_legacy_recipe_and_its_external_inputs(tmp_path):
    project = _project(tmp_path / "app")
    adopted = tmp_path / "adopted-model/model-build.json"
    adopted.parent.mkdir()
    recipe = tmp_path / "legacy-recipe/recipe.json"
    recipe.parent.mkdir()
    paths = {}
    for name in ("config", "checkpoint", "asset"):
        path = tmp_path / ("external-" + name) / "input.bin"
        path.parent.mkdir()
        path.write_bytes(b"recipe input")
        paths[name] = path
    recipe.write_text(
        json.dumps(
            {
                "config": {"path": "../external-config/input.bin"},
                "checkpoint": {"path": str(paths["checkpoint"])},
                "assets": {"weights": {"path": "../external-asset/input.bin"}},
            }
        )
    )
    adopted.write_text(
        json.dumps({"format_version": 1, "recipe": "../legacy-recipe/recipe.json"})
    )
    project["models"] = {"primary": {"project": adopted}}
    command = container.command(
        project,
        repository=ROOT,
        arguments=["build", str(project["root"])],
        environment={"CUDA_VISIBLE_DEVICES": GPU},
    )
    for path in [recipe, *paths.values()]:
        parent = path.parent.resolve()
        assert f"type=bind,src={parent},dst={parent},readonly" in _mounts(command)


@pytest.mark.parametrize("with_default", [False, True])
def test_cli_container_build_preserves_named_legacy_profile(
    tmp_path, monkeypatch, with_default
):
    import yaml

    from pnms_app import cli
    from pnms_app.common import legacy_module
    from pnms_app.config import load_project

    root = tmp_path / "legacy-app"
    legacy_module(ROOT, "native_workflow").init_native(root)
    default = root / "release.yaml"
    selected = root / "chosen-release.yaml"
    document = yaml.safe_load(default.read_text())
    document["backend"] = "tensorrt"
    document["images"] = {"builder": "builder@sha256:" + "a" * 64}
    selected.write_text(yaml.safe_dump(document))
    if not with_default:
        default.unlink()
    monkeypatch.setenv("PNMS_SOURCE_SHA", "b" * 40)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)

    def run(command):
        inner = command[command.index(str(ROOT / "pnms")) + 1 :]
        project = load_project(inner[1], ROOT)
        assert inner[0] == "build"
        assert Path(inner[1]) == selected
        assert project["backend"] == "tensorrt"
        built = _completed_build(root / ".pnms/builds/selected")
        return subprocess.CompletedProcess(command, 0, json.dumps(built), "")

    monkeypatch.setattr(container, "run_owned", run)
    result = cli.execute(
        cli.parser().parse_args(
            ["build", str(selected), "--environment", "container", "--no-publish"]
        )
    )
    assert result["environment"]["kind"] == "container"
