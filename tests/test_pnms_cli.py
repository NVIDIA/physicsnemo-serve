"""The new common CLI is additive and can initialize without ML/cloud tools."""

import json
from ntpath import relpath as windows_relpath
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, str(ROOT / "pnms"), *map(str, args)],
        cwd=cwd or ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )


@pytest.mark.parametrize(
    "backend,template", [("aoti", "tensor"), ("tensorrt", "custom")]
)
def test_native_init_is_local_and_keeps_existing_builder_names(
    tmp_path, backend, template
):
    path = tmp_path / "native-app"
    result = cli(
        "init", path, "--runtime", "cpp", "--backend", backend, "--template", template
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "initialized"
    config = yaml.safe_load((path / "pnms.yaml").read_text())
    assert config["runtime"] == "cpp"
    assert config["build"]["environment"] == "local"
    assert config["build"]["backend"] == backend
    assert not (path / "release.yaml").exists()
    assert not (path / "plugin.yaml").exists(), (
        "native serving projection is generated at build"
    )
    model = json.loads((path / "model/model-build.json").read_text())
    assert model["adapter"] == "build_adapter.py"
    assert model["device"] == "cuda"
    assert "required_gpu_arch" not in model, "probe the allocated GPU during build"
    assert (path / "model/build_adapter.py").is_file()
    assert (path / "native/workflow.cpp").exists() == (template == "custom")
    assert "lepton" not in (path / "pnms.yaml").read_text().lower()
    readme = (path / "README.md").read_text()
    assert "matching `inference_server`" in readme
    assert "`cargo build --locked -p inference_server`" in readme
    assert "By default, PNMS builds and installs a fresh C++ SDK" in readme
    assert "For repeat builds, you can set `build.sdk_prefix`" in readme
    planned = cli("build", path, "--plan")
    assert planned.returncode == 0, planned.stderr
    plan = json.loads(planned.stdout)
    assert plan["runtime"] == "cpp"
    assert plan["device_verification"] == "pending"
    assert not (path / ".pnms/builds").exists()


@pytest.mark.parametrize(
    "folder,name,image",
    [
        ("Forecast Model.v2", "Forecast-Model.v2", "forecast-model.v2"),
        ("forecast@draft!", "forecast-draft", "forecast-draft"),
        ("@@@", "app", "app"),
        ("Forecast__V2", "Forecast__V2", "forecast__v2"),
        ("forecast_-.v2", "forecast_-.v2", "forecast-v2"),
        pytest.param("a" * 121, "a" * 121, "a" * 121, id="max-native-name"),
    ],
)
def test_native_init_keeps_folder_and_generates_valid_identifiers(
    tmp_path, folder, name, image
):
    path = tmp_path / folder
    result = cli("init", path, "--runtime", "cpp")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["project"] == str(path)

    checked = cli("check", "--config-only", cwd=path)
    assert checked.returncode == 0, checked.stderr
    config = yaml.safe_load((path / "pnms.yaml").read_text())
    model = json.loads((path / "model/model-build.json").read_text())
    assert config["name"] == model["name"] == name
    assert f"pnms build --image {image}:0.1\n" in (path / "README.md").read_text()


def test_native_adopts_external_project_without_changing_its_lock(tmp_path):
    source = tmp_path / "training"
    source.mkdir()
    original = b'{"format_version":2,"name":"model","adapter":"adapter.py"}\n'
    model = source / "model-build.json"
    model.write_bytes(original)
    (source / "model-build.lock.json").write_bytes(b"author lock\n")
    path = tmp_path / "serving"
    result = cli("init", path, "--runtime", "cpp", "--model-project", model)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "initialized"
    assert model.read_bytes() == original
    assert (source / "model-build.lock.json").read_bytes() == b"author lock\n"
    doc = yaml.safe_load((path / "pnms.yaml").read_text())
    reference = Path(doc["models"]["primary"]["project"])
    assert reference == Path("../training/model-build.json")
    assert (path / reference).resolve() == model
    assert not (path / "model").exists()


def test_native_adopts_external_project_from_another_windows_drive(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import cli as app_cli
    from pnms_app.config import load_project

    project = tmp_path.resolve() / "serving"
    model = tmp_path.resolve() / "training" / "model-build.json"
    model.parent.mkdir()
    model.write_text("{}")
    relpath = os.path.relpath

    def relpath_with_windows_drives(path, start=None):
        if (path, start) == (model, project):
            return windows_relpath(r"D:\training\model-build.json", r"C:\serving")
        return relpath(path, start)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "relpath", relpath_with_windows_drives)
        status = app_cli.main(
            ["init", str(project), "--runtime", "cpp", "--model-project", str(model)]
        )

    assert status == 0, capsys.readouterr().err
    loaded = load_project(project, ROOT)
    assert loaded["document"]["models"]["primary"]["project"] == str(model)
    assert loaded["models"]["primary"]["project"] == model


def test_conflicting_python_native_settings_fail_before_work(tmp_path):
    path = tmp_path / "python-app"
    path.mkdir()
    (path / "pnms.yaml").write_text(
        "schema_version: 1\nname: example\nruntime: python\nplugin: .\nbuild:\n  backend: aoti\n"
    )
    result = cli("build", path, "--plan")
    assert result.returncode == 2
    assert "backend" in result.stderr and "python" in result.stderr
    assert not (path / ".pnms").exists()


def test_init_refuses_to_overwrite_and_missing_build_is_actionable(tmp_path):
    path = tmp_path / "existing"
    path.mkdir()
    (path / "keep").write_text("original")
    result = cli("init", path, "--runtime", "cpp")
    assert result.returncode == 2
    assert (path / "keep").read_text() == "original"
    app = tmp_path / "new-app"
    assert cli("init", app, "--runtime", "cpp").returncode == 0
    result = cli("run", app, "--input", app / "examples/request.json")
    assert result.returncode == 2
    assert "pnms build" in result.stderr


@pytest.mark.parametrize("command", ["check", "run"])
def test_native_rejects_through_phase_before_check_or_build_lookup(tmp_path, command):
    app = tmp_path / "native-app"
    initialized = cli("init", app, "--runtime", "cpp")
    assert initialized.returncode == 0, initialized.stderr
    options = (
        ["--config-only", "--through-phase", "this-is-not-a-phase"]
        if command == "check"
        else ["--input", app / "examples/request.json", "--through-phase", "prepare"]
    )

    rejected = cli(command, app, *options)

    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert "--through-phase is Python-only" in rejected.stderr
    assert "native C++" in rejected.stderr
    assert not (app / ".pnms").exists()


def test_duplicate_config_fields_are_not_silently_discarded(tmp_path):
    (tmp_path / "pnms.yaml").write_text(
        "schema_version: 1\nname: a\nruntime: python\nruntime: cpp\n"
    )
    result = cli("build", tmp_path, "--plan")
    assert result.returncode == 2
    assert "duplicate" in result.stderr.lower()


@pytest.mark.parametrize(
    "configuration,field",
    [("plugin: false", "plugin"), ("build: {python: 3}", "build.python")],
)
def test_check_reports_invalid_path_configuration(tmp_path, configuration, field):
    (tmp_path / "pnms.yaml").write_text(
        f"schema_version: 1\nname: example\nruntime: python\n{configuration}\n"
    )

    result = cli("check", tmp_path, "--config-only")

    assert result.returncode == 2, result.stderr
    assert f"pnms: {field} must be a path string" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    "runtime,filename", [("python", "plugin.yaml"), ("cpp", "pnms.yaml")]
)
def test_check_accepts_explicit_linked_descriptor(tmp_path, runtime, filename):
    app = tmp_path / "app"
    initialized = cli("init", app, "--runtime", runtime)
    assert initialized.returncode == 0, initialized.stderr
    descriptor = app / filename
    target = app / "config/authored.yaml"
    target.parent.mkdir()
    descriptor.rename(target)
    descriptor.symlink_to(target.relative_to(app))

    by_directory = cli("check", app, "--config-only")
    assert by_directory.returncode == 0, by_directory.stderr
    by_descriptor = cli("check", descriptor, "--config-only")
    assert by_descriptor.returncode == 0, by_descriptor.stderr


@pytest.mark.parametrize("filename", ["pnms.yaml", "plugin.yaml", "plugin/plugin.yaml"])
@pytest.mark.parametrize("command", ["check", "serve"])
def test_reports_malformed_yaml_with_descriptor_path(tmp_path, filename, command):
    descriptor = tmp_path / filename
    if filename == "plugin/plugin.yaml":
        descriptor.parent.mkdir()
        (tmp_path / "pnms.yaml").write_text(
            "schema_version: 1\nname: example\nruntime: python\nplugin: plugin\n"
        )
    descriptor.write_text("metadata: [\n")

    options = ("--config-only",) if command == "check" else ("--dev", "--skip-build")
    result = cli(command, tmp_path, *options)

    assert result.returncode == 2, result.stderr
    assert result.stderr.startswith("pnms: invalid YAML")
    assert str(descriptor.resolve()) in result.stderr
    assert "line 2, column 1" in result.stderr
    assert "Traceback" not in result.stderr


def test_check_reports_unhashable_yaml_key_with_descriptor_path(tmp_path):
    descriptor = tmp_path / "pnms.yaml"
    descriptor.write_text("schema_version: 1\n? [runtime]\n: python\n")

    result = cli("check", tmp_path, "--config-only")

    assert result.returncode == 2, result.stderr
    assert result.stderr.startswith("pnms: invalid YAML")
    assert "found unhashable key" in result.stderr
    assert str(descriptor.resolve()) in result.stderr
    assert "line 2, column 3" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("location", ["plugin", "nested", "symlink"])
def test_python_run_keeps_output_outside_the_selected_frozen_plugin(tmp_path, location):
    app = tmp_path / "app"
    assert cli("init", app).returncode == 0
    built = cli("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    sealed = Path(receipt["root"]) / receipt["python"]["plugin_root"]
    output = sealed if location == "plugin" else sealed / "attempt/nested/run"
    if location == "symlink":
        alias = tmp_path / "selected-plugin"
        alias.symlink_to(sealed, target_is_directory=True)
        output = alias / "attempt/nested/run"
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')

    def snapshot(root):
        return {
            str(path.relative_to(root)): None if path.is_dir() else path.read_bytes()
            for path in root.rglob("*")
        }

    original = snapshot(app)
    sealed_original = snapshot(sealed)
    rejected = cli("run", app, "--input", request, "--output", output)
    assert rejected.returncode == 2, rejected.stdout or rejected.stderr
    assert "output" in rejected.stderr and "outside" in rejected.stderr
    assert snapshot(app) == original

    # A sibling of the plugin within the build root remains a valid run directory.
    outside = Path(receipt["root"]) / "outside-plugin"
    accepted = cli("run", app, "--input", request, "--output", outside)
    assert accepted.returncode == 0, accepted.stderr
    assert json.loads(accepted.stdout)["result"]["doubled"] == 14
    assert (outside / "result.json").is_file()
    assert snapshot(sealed) == sealed_original


def test_python_dev_run_accepts_output_inside_the_source_project(tmp_path):
    app = tmp_path / "app"
    assert cli("init", app).returncode == 0
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    output = app / "development-output"
    result = cli("run", app, "--dev", "--input", request, "--output", output)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["result"]["doubled"] == 14
    assert (output / "result.json").is_file()


def test_python_run_rejects_native_operation_and_preserves_through_phase(tmp_path):
    app = tmp_path / "app"
    assert cli("init", app, "--pipeline", "ensemble").returncode == 0
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    output = tmp_path / "output"
    args = (
        "run",
        app,
        "--dev",
        "--input",
        request,
        "--output",
        output,
        "--through-phase",
        "prepare",
    )

    invalid = cli(*args, "--operation", "refine")
    assert invalid.returncode == 2
    assert "--operation is native-only" in invalid.stderr
    assert not output.exists()

    partial = cli(*args)
    assert partial.returncode == 0, partial.stderr
    assert json.loads(partial.stdout)["coverage"]["executed_phases"] == ["prepare"]

    checked = cli("check", app, "--through-phase", "prepare")
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)["coverage"]["executed_phases"] == ["prepare"]


def test_native_container_run_rejects_sealed_output_before_creating_its_parent(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import build, cli as app_cli, container

    bundle = tmp_path / ".pnms/builds/selected/bundle"
    bundle.mkdir(parents=True)
    marker = bundle / "sealed.txt"
    marker.write_bytes(b"sealed\n")
    project = {"root": tmp_path, "runtime": "cpp", "name": "test", "build": {}}
    built = {
        "root": str(bundle.parent),
        "bundle": "bundle",
        "_receipt": (str(bundle.parent / "build.json"), "a" * 64),
        "environment": {"kind": "container", "builder_image": "example:sealed"},
        "source_sha": "stub",
    }
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)
    monkeypatch.setattr(build, "last_build", lambda *a, **kw: built)
    launches = []
    monkeypatch.setattr(container, "command", lambda *a, **kw: ["stub-container"])

    def run(command):
        launches.append(command)
        return subprocess.CompletedProcess(command, 0, '{"status":"ran"}', "")

    monkeypatch.setattr(container, "run_owned", run)
    output = bundle / "attempt/nested/run"
    args = app_cli.parser().parse_args(
        [
            "run",
            str(tmp_path),
            "--input",
            str(tmp_path / "request.json"),
            "--output",
            str(output),
        ]
    )
    with pytest.raises(ValueError, match="output.*outside"):
        app_cli.execute(args)
    assert not launches
    assert list(bundle.iterdir()) == [marker]
    assert marker.read_bytes() == b"sealed\n"
    args.output = bundle.parent / "outside/attempt"
    assert app_cli.execute(args)["status"] == "ran"
    assert launches == [["stub-container"]]
    assert args.output.parent.is_dir()
    assert list(bundle.iterdir()) == [marker]


@pytest.mark.parametrize("kind", ["local", "container"])
def test_native_run_rejects_symlink_input_before_dispatch(
    tmp_path, monkeypatch, capsys, kind
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import admission, build, cli as app_cli, container, native

    bundle = tmp_path / "build/bundle"
    bundle.mkdir(parents=True)
    project = {"root": tmp_path, "runtime": "cpp", "name": "test", "build": {}}
    built = {
        "root": str(bundle.parent),
        "bundle": "bundle",
        "_receipt": (str(bundle.parent / "build.json"), "a" * 64),
        "environment": {"kind": kind, "builder_image": "example:builder"},
        "source_sha": "stub",
    }
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)
    monkeypatch.setattr(build, "last_build", lambda *a, **kw: built)
    monkeypatch.setattr(admission, "local_environment", lambda *a, **kw: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *a, **kw: None)
    dispatched = []

    def run_bundle(*args, inputs, **kwargs):
        dispatched.append(inputs["sample"])
        return {"status": "ran"}

    def command(*args, arguments, extra_mounts, **kwargs):
        forwarded = arguments[arguments.index("--input-file") + 1]
        alias, _, path = forwarded.partition("=")
        assert alias == "sample"
        assert extra_mounts[Path(path)]
        dispatched.append(path)
        return ["stub-container"]

    monkeypatch.setattr(native, "run_bundle", run_bundle)
    monkeypatch.setattr(container, "command", command)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, '{"status":"ran"}', ""
        ),
    )
    target = tmp_path / "sample.bin"
    target.write_bytes(b"sample")
    alias = tmp_path / "sample-link.bin"
    alias.symlink_to(target)
    request = tmp_path / "request.json"
    request.write_text("{}")
    args = ["run", str(tmp_path), "--input", str(request), "--input-file"]

    assert app_cli.main([*args, f"sample={alias}"]) == 2
    assert "input must be a regular non-symlink file: sample" in capsys.readouterr().err
    assert dispatched == []

    assert app_cli.main([*args, f"sample={target}"]) == 0
    assert dispatched == [str(target.resolve())]


@pytest.mark.parametrize("kind", ["local", "container"])
def test_native_run_admits_an_explicit_file_media_type(
    tmp_path, monkeypatch, capsys, kind
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import admission, build, cli as app_cli, container, native
    from pnms_app.common import write_json

    bundle = tmp_path / "build/bundle"
    write_json(
        bundle / "bundle.json",
        {
            "workflow": {"config": "workflow.json", "runner": "runner"},
            "input_files": {
                "values": {
                    "required": True,
                    "media_types": ["application/x-tensor"],
                    "max_size_bytes": 4,
                }
            },
        },
    )
    write_json(bundle / "workflow.json", {"models": {}})
    (bundle / "runner").touch()
    receipt = (str(bundle.parent / "build.json"), "a" * 64)
    project = {"root": tmp_path, "runtime": "cpp", "name": "test", "build": {}}
    built = {
        "root": str(bundle.parent),
        "bundle": "bundle",
        "_receipt": receipt,
        "environment": {"kind": kind, "builder_image": "example:builder"},
        "source_sha": "stub",
    }
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)
    monkeypatch.setattr(build, "last_build", lambda *a, **kw: built)
    monkeypatch.setattr(admission, "local_environment", lambda *a, **kw: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *a, **kw: None)

    def execute_native(arguments, **kwargs):
        request = Path(arguments[arguments.index("--request") + 1])
        envelope = json.loads(request.read_text())
        write_json(
            Path(arguments[arguments.index("--output") + 1]),
            {"payload": envelope["input_metadata"]["values"]},
        )

    def execute_container(command):
        try:
            result = app_cli.execute(app_cli.parser().parse_args(command))
        except ValueError as error:
            return subprocess.CompletedProcess(command, 2, "", str(error))
        return subprocess.CompletedProcess(command, 0, json.dumps(result), "")

    monkeypatch.setattr(native, "_execute", execute_native)
    if kind == "container":
        monkeypatch.setattr(container, "command", lambda *a, arguments, **kw: arguments)
        monkeypatch.setattr(container, "run_owned", execute_container)
    request = tmp_path / "request.json"
    request.write_text("{}")
    upload = tmp_path / "values.f32"
    upload.write_bytes(bytes(4))
    output = tmp_path / "attempt"
    args = [
        "run",
        str(tmp_path),
        "--input",
        str(request),
        "--input-file",
        f"values={upload}",
        "--output",
        str(output),
    ]

    assert app_cli.main(args) == 2
    assert "media type is not admitted" in capsys.readouterr().err
    for override, error in (
        ("values=text/plain", "media type is not admitted"),
        ("missing=application/x-tensor", "must name supplied files"),
    ):
        assert app_cli.main([*args, "--input-file-media-type", override]) == 2
        assert error in capsys.readouterr().err
        assert not output.exists()

    override = ["--input-file-media-type", "values=application/x-tensor"]
    upload.write_bytes(bytes(5))
    assert app_cli.main([*args, *override]) == 2
    assert "exceeds declared size limit" in capsys.readouterr().err
    assert not output.exists()
    upload.write_bytes(bytes(4))
    assert app_cli.main([*args, *override]) == 0
    metadata = json.loads(capsys.readouterr().out)["result"]["payload"]
    assert metadata["media_type"] == "application/x-tensor"
    assert metadata["size_bytes"] == 4


def test_native_run_keeps_the_dedicated_cfd_operation(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import admission, build, cfd, cli as app_cli
    from pnms_app.common import write_json

    project = {"root": tmp_path, "runtime": "cpp", "name": cfd.WORKFLOW}
    bundle = tmp_path / "bundle"
    built = {
        "root": str(tmp_path),
        "bundle": "bundle",
        "environment": {"kind": "local"},
    }
    write_json(
        bundle / "bundle.json", {"adapter": "transolver_surface", "name": cfd.WORKFLOW}
    )
    plugin = bundle / "configuration/plugin" / cfd.WORKFLOW / "plugin.yaml"
    plugin.parent.mkdir(parents=True)
    plugin.write_text((ROOT / "plugins" / cfd.WORKFLOW / "plugin.yaml").read_text())
    dispatched = []

    def run_cfd(
        bundle, request, output, *, inputs, environment, request_id, repository
    ):
        assert repository == ROOT
        dispatched.append(bundle)
        return {"status": "ran"}

    monkeypatch.setattr(app_cli, "load_project", lambda *args, **kwargs: project)
    monkeypatch.setattr(build, "last_build", lambda *args, **kwargs: built)
    monkeypatch.setattr(admission, "local_environment", lambda *args, **kwargs: {})
    monkeypatch.setattr(admission, "verify_providers", lambda *args, **kwargs: None)
    monkeypatch.setattr(cfd, "run_bundle", run_cfd)
    args = ["run", str(tmp_path), "--input", "request.json", "--operation"]

    assert app_cli.main([*args, "run"]) == 0
    assert app_cli.main([*args, "refine"]) == 2
    assert "Supported operations: run" in capsys.readouterr().err
    assert dispatched == [bundle]


@pytest.mark.parametrize(
    "runtime,dev", [("cpp", True), ("cpp", False), ("python", False)]
)
def test_serve_rejects_sealed_output_before_dispatch(
    tmp_path, monkeypatch, runtime, dev
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import build, cli as app_cli, service

    selected = tmp_path / "build" / ("bundle" if runtime == "cpp" else "plugin")
    selected.mkdir(parents=True)
    marker = selected / "sealed.txt"
    marker.write_bytes(b"sealed\n")
    alias = tmp_path / "selected"
    alias.symlink_to(selected, target_is_directory=True)
    project = {"root": tmp_path / "app", "runtime": runtime, "name": "test"}
    built = {
        "root": str(selected.parent),
        "bundle": "bundle",
        "python": {"plugin_root": "plugin"},
    }
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)
    monkeypatch.setattr(build, "last_build", lambda *a, **kw: built)
    launches = []

    def serve(*args, **kwargs):
        launches.append(kwargs["output"])
        return {"status": "served"}

    monkeypatch.setattr(service, "serve", serve)
    arguments = [
        "serve",
        str(project["root"]),
        "--output",
        str(alias / "new/../service"),
    ]
    if dev:
        arguments.append("--dev")
    args = app_cli.parser().parse_args(arguments)
    with pytest.raises(ValueError, match="output.*outside"):
        app_cli.execute(args)
    assert launches == []
    assert list(selected.iterdir()) == [marker]
    assert marker.read_bytes() == b"sealed\n"

    args.output = selected.parent / "outside/service"
    assert app_cli.execute(args)["status"] == "served"
    assert launches == [args.output]


def test_python_dev_serve_accepts_workspace_inside_the_source_project(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import build, cli as app_cli, python

    project = {"root": tmp_path, "runtime": "python", "name": "test"}
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)

    def unexpected_build(*args, **kwargs):
        pytest.fail("Python development serving must not select a frozen build")

    monkeypatch.setattr(build, "last_build", unexpected_build)
    launches = []

    def serve(*args, **kwargs):
        launches.append(kwargs["workspace"])
        return {"status": "served"}

    monkeypatch.setattr(python, "serve_project", serve)
    output = tmp_path / "development-output"
    args = app_cli.parser().parse_args(
        ["serve", str(tmp_path), "--dev", "--output", str(output)]
    )
    assert app_cli.execute(args)["status"] == "served"
    assert launches == [output]


def test_python_dev_serve_rejects_occupied_port_before_starting(
    tmp_path, monkeypatch, capsys
):
    app = tmp_path / "app"
    initialized = cli("init", app)
    assert initialized.returncode == 0, initialized.stderr
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import cli as app_cli

    def unexpected_process(*args, **kwargs):
        pytest.fail("An occupied port must be rejected before spawning a process")

    monkeypatch.setattr(subprocess, "Popen", unexpected_process)
    output = tmp_path / "workspace"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        status = app_cli.main(
            ["serve", str(app), "--dev", "--output", str(output), "--port", str(port)]
        )

    captured = capsys.readouterr()
    assert status == 2
    assert f"Port {port} is already in use" in captured.err
    assert "Local stack ready" not in captured.out + captured.err
    assert not output.exists()


@pytest.mark.parametrize("runtime", ["cpp", "python"])
@pytest.mark.parametrize("selected", [False, True])
def test_image_serve_dispatches_only_selected_runtime_env_names(
    tmp_path, monkeypatch, runtime, selected
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import build, cli as app_cli, service

    project = {"root": tmp_path / "app", "runtime": runtime, "name": "test"}
    built = {
        "root": str(tmp_path / "build"),
        "bundle": "bundle",
        "python": {"plugin_root": "plugin"},
    }
    monkeypatch.setenv("APP_RUNTIME_TOKEN", "credential-fixture-value")
    monkeypatch.setenv("APP_RUNTIME_ENDPOINT", "endpoint-fixture-value")
    monkeypatch.setenv("APP_UNSELECTED_TOKEN", "unselected-fixture-value")
    monkeypatch.setattr(app_cli, "load_project", lambda *a, **kw: project)
    monkeypatch.setattr(build, "last_build", lambda *a, **kw: built)
    launches = []

    def serve(*args, **kwargs):
        launches.append(kwargs)
        return {"status": "served"}

    monkeypatch.setattr(service, "serve", serve)
    arguments = ["serve", str(project["root"])]
    if selected:
        arguments += [
            "--env",
            "APP_RUNTIME_TOKEN",
            "--env",
            "APP_RUNTIME_ENDPOINT",
            "--env",
            "APP_RUNTIME_TOKEN",
        ]
    args = app_cli.parser().parse_args(arguments)
    assert app_cli.execute(args)["status"] == "served"
    assert len(launches) == 1
    assert launches[0]["env_names"] == (
        ("APP_RUNTIME_TOKEN", "APP_RUNTIME_ENDPOINT") if selected else ()
    )
    assert "fixture-value" not in repr(launches)


def test_frozen_serve_selects_last_image_receipt_without_authored_yaml(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import build, cli, service
    from pnms_app.common import inventory, write_json

    (tmp_path / "pnms.yaml").write_text("invalid: [")
    project = {"root": tmp_path}
    for build_id, port in (("imaged", 8123), ("latest", 8124)):
        root = tmp_path / ".pnms/builds" / build_id
        plugin = root / "plugin"
        write_json(plugin / "plugin.yaml", {"metadata": {"id": "app"}})
        receipt = root / "build.json"
        write_json(
            receipt,
            {
                "build_id": build_id,
                "status": "complete",
                "name": "app",
                "runtime": "python",
                "application": {"serve": {"port": port}},
                "python": {"plugin_root": "plugin", "files": inventory(plugin)},
            },
        )
        build.publish(project, root)
        if build_id == "imaged":
            build.publish_image(project, receipt, {"image_id": "sha256:" + "f" * 64})
    # Ensures serve does not verify the last-build artifact ahead of its image.
    (plugin / "plugin.yaml").write_text("edited after build")
    launches = []

    def serve(selected_project, selected_build, **kwargs):
        launches.append(
            (selected_project["name"], selected_build["build_id"], kwargs["port"])
        )
        return {"status": "served"}

    monkeypatch.setattr(service, "serve", serve)
    assert cli.main(["serve", str(tmp_path), "--repository", str(ROOT)]) == 0
    assert launches == [("app", "imaged", 8123)]
    assert cli.main(["run", str(tmp_path), "--input", "request.json"]) == 2
    assert "inventory" in capsys.readouterr().err


@pytest.mark.parametrize("runtime", ["cpp", "python"])
def test_runtime_env_with_dev_fails_before_project_loading(
    tmp_path, monkeypatch, capsys, runtime
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import cli as app_cli

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid runtime environment selection must fail before work")

    monkeypatch.setenv("APP_RUNTIME_TOKEN", "credential-fixture-value")
    monkeypatch.setattr(app_cli, "load_project", unexpected)
    output = tmp_path / runtime / "service"
    assert (
        app_cli.main(
            [
                "serve",
                str(tmp_path / runtime),
                "--dev",
                "--env",
                "APP_RUNTIME_TOKEN",
                "--output",
                str(output),
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert "--env" in error and "--dev" in error and "inherits" in error
    assert "credential-fixture-value" not in error
    assert not output.exists()


@pytest.mark.parametrize(
    "selection,expected",
    [
        ("APP_RUNTIME_TOKEN=credential-fixture-value", "names only"),
        ("INVALID-NAME", "names only"),
        ("1INVALID", "names only"),
        ("", "names only"),
        ("APP_MISSING_TOKEN", "not exported"),
        ("PORT", "launcher-owned"),
    ],
)
def test_invalid_runtime_env_fails_without_values_or_workspace_side_effects(
    tmp_path, monkeypatch, capsys, selection, expected
):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import cli as app_cli

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid runtime environment selection must fail before work")

    monkeypatch.delenv("APP_MISSING_TOKEN", raising=False)
    monkeypatch.setenv("PORT", "credential-fixture-value")
    monkeypatch.setattr(app_cli, "load_project", unexpected)
    output = tmp_path / "service"
    assert (
        app_cli.main(
            [
                "serve",
                str(tmp_path / "app"),
                "--env",
                selection,
                "--output",
                str(output),
            ]
        )
        == 2
    )
    captured = capsys.readouterr()
    assert expected in captured.err
    assert "credential-fixture-value" not in captured.out + captured.err
    assert not output.exists()


@pytest.mark.parametrize("outcome", ["success", "error", "interrupt"])
def test_main_restores_callers_sigterm_handler(monkeypatch, outcome):
    monkeypatch.syspath_prepend(str(ROOT / "application-cli/src"))
    from pnms_app import cli as app_cli

    previous = signal.getsignal(signal.SIGTERM)

    def caller_handler(*_):
        pass

    signal.signal(signal.SIGTERM, caller_handler)

    def execute(_args):
        assert signal.getsignal(signal.SIGTERM) is not caller_handler
        if outcome == "interrupt":
            signal.raise_signal(signal.SIGTERM)
        if outcome == "error":
            raise ValueError("expected failure")
        return {"status": "done"}

    monkeypatch.setattr(app_cli, "execute", execute)
    try:
        assert (
            app_cli.main(["serve"])
            == {
                "success": 0,
                "error": 2,
                "interrupt": 130,
            }[outcome]
        )
        assert signal.getsignal(signal.SIGTERM) is caller_handler
    finally:
        signal.signal(signal.SIGTERM, previous)
