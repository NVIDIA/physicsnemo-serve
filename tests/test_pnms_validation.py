"""Reject unsupported authored native inputs before any model work."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import cli  # noqa: E402


def invoke(*arguments):
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "pnms"),
            *map(str, arguments),
            "--repository",
            str(ROOT),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.fixture
def custom_app(tmp_path):
    app = tmp_path / "native-app"
    initialized = invoke("init", app, "--runtime", "cpp", "--template", "custom")
    assert initialized.returncode == 0, initialized.stderr
    return app


@pytest.fixture
def c_locale(monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONCOERCECLOCALE", "0")


def change(app, mutation):
    descriptor = app / "pnms.yaml"
    document = yaml.safe_load(descriptor.read_text())
    if mutation == "target":
        document["build"]["target"] = "another-gpu"
        diagnostic = "build.target"
    elif mutation == "cpp-template":
        document["workflow"]["template"] = "cpp"
        diagnostic = "workflow.template"
    elif mutation == "missing-source-dir":
        document["workflow"]["source_dir"] = "absent-native"
        diagnostic = "workflow.source_dir"
    elif mutation == "missing-cmake":
        (app / "native/CMakeLists.txt").unlink()
        diagnostic = "CMakeLists.txt"
    elif mutation == "missing-target":
        document["workflow"].pop("target")
        diagnostic = "workflow.target"
    elif mutation == "missing-source-setting":
        document["workflow"].pop("source_dir")
        diagnostic = "workflow.source_dir"
    elif mutation == "missing-dependency":
        document["workflow"]["dependencies"] = ["not-present.txt"]
        diagnostic = "not-present.txt"
    elif mutation == "escaping-dependency":
        (app.parent / "outside.txt").write_text("outside the project")
        document["workflow"]["dependencies"] = ["../outside.txt"]
        diagnostic = "relative and contained"
    elif mutation == "malformed-dependencies":
        document["workflow"]["dependencies"] = "native/CMakeLists.txt"
        diagnostic = "workflow.dependencies"
    elif mutation == "duplicate-asset-destination":
        document["assets"] = {
            "lookup/table.dat": "first.dat",
            "lookup/./table.dat": "second.dat",
        }
        diagnostic = "asset alias"
    elif mutation in ("asset-parent-first", "asset-child-first"):
        aliases = ["lookup", "lookup//./table.dat"]
        if mutation == "asset-child-first":
            aliases.reverse()
        (app / "asset.dat").write_bytes(b"asset bytes")
        document["assets"] = dict.fromkeys(aliases, "asset.dat")
        diagnostic = "asset alias"
    else:
        raise AssertionError(mutation)
    descriptor.write_text(yaml.safe_dump(document, sort_keys=False))
    return diagnostic


INVALID = (
    "target",
    "cpp-template",
    "missing-source-dir",
    "missing-cmake",
    "missing-target",
    "missing-source-setting",
    "missing-dependency",
    "escaping-dependency",
    "malformed-dependencies",
    "duplicate-asset-destination",
    "asset-parent-first",
    "asset-child-first",
)


@pytest.mark.parametrize("operation", ["check", "plan"])
@pytest.mark.parametrize("mutation", INVALID)
def test_public_static_commands_reject_invalid_native_inputs(
    custom_app, operation, mutation
):
    diagnostic = change(custom_app, mutation)
    arguments = (
        ("check", custom_app, "--config-only")
        if operation == "check"
        else ("build", custom_app, "--plan")
    )
    result = invoke(*arguments)
    assert result.returncode != 0, (
        f"pnms {operation} accepted invalid {mutation}: {result.stdout}"
    )
    assert diagnostic in result.stderr, result.stderr
    assert not (custom_app / ".pnms").exists(), (
        "invalid inputs must fail before attempts/probes"
    )


@pytest.mark.parametrize("mutation", INVALID)
def test_public_build_rejects_invalid_inputs_before_model_stage(
    custom_app, mutation, monkeypatch, capsys
):
    from pnms_app import model

    diagnostic = change(custom_app, mutation)
    reached = []

    def model_stage(*args, **kwargs):
        reached.append("model-stage")
        raise ValueError("model-stage trap: no compiler or framework may run")

    monkeypatch.setattr(model, "build_models", model_stage)
    code = cli.main(["build", str(custom_app), "--repository", str(ROOT)])
    output = capsys.readouterr()
    assert reached == [], f"invalid {mutation} reached the model build stage"
    assert code != 0 and diagnostic in output.err, output.err
    assert not (custom_app / ".pnms").exists()


@pytest.mark.parametrize(
    "alias",
    [
        "absolute",
        "../victim.dat",
        "nested/../../victim.dat",
        r"..\victim.dat",
        r"nested\..\victim.dat",
        r"\victim.dat",
        r"C:\victim.dat",
        r"C:victim.dat",
        r"\\server\share\victim.dat",
    ],
)
def test_unsafe_asset_alias_is_rejected_before_native_stages(
    custom_app, tmp_path, monkeypatch, capsys, alias
):
    from pnms_app import model, native

    victim = tmp_path / "victim.dat"
    victim.write_bytes(b"original outside bytes")
    descriptor = custom_app / "pnms.yaml"
    document = yaml.safe_load(descriptor.read_text())
    document["assets"] = {str(victim) if alias == "absolute" else alias: "asset.dat"}
    descriptor.write_text(yaml.safe_dump(document, sort_keys=False))
    (custom_app / "asset.dat").write_bytes(b"replacement asset bytes")
    reached = []

    def unexpected_stage(*args, **kwargs):
        reached.append("native-stage")
        raise ValueError("native stage trap")

    monkeypatch.setattr(model, "build_models", unexpected_stage)
    monkeypatch.setattr(native, "build_workflow", unexpected_stage)
    code = cli.main(["build", str(custom_app), "--repository", str(ROOT)])
    output = capsys.readouterr()

    assert reached == [], f"unsafe asset alias reached a native stage: {alias}"
    assert code != 0 and "asset alias" in output.err, output.err
    assert victim.read_bytes() == b"original outside bytes"
    assert not (custom_app / ".pnms").exists()


@pytest.mark.parametrize("selected", [None, "current-gpu"])
def test_default_and_current_gpu_target_allow_static_commands(custom_app, selected):
    path = custom_app / "pnms.yaml"
    document = yaml.safe_load(path.read_text())
    if selected is None:
        document["build"].pop("target", None)
    else:
        document["build"]["target"] = selected
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    for command in (
        ("check", custom_app, "--config-only"),
        ("build", custom_app, "--plan"),
    ):
        result = invoke(*command)
        assert result.returncode == 0, result.stderr
    assert not (custom_app / ".pnms/builds").exists()


@pytest.mark.parametrize(
    ("ingress", "diagnostic"),
    [
        (
            {"content_type": "text/plain"},
            "native ingress requires application/json or multipart/form-data",
        ),
        (
            {
                "content_types": ["application/json"],
                "default_content_type": "multipart/form-data",
            },
            "native ingress requires application/json or multipart/form-data",
        ),
        (
            {"operations": {"default": "score", "allowed": ["run"]}},
            "ingress.operations.default must be present in ingress.operations.allowed",
        ),
        (
            {
                "content_type": "application/json",
                "json_schema": "missing-request.schema.json",
            },
            "missing-request.schema.json",
        ),
        ({"files": {"input": {}}}, "ingress.files must be a bounded list"),
        (
            {"files": [{"name": "input", "required": True, "max_size_mb": 1}]},
            "ingress files require unique names, required, media_types and positive max_size_mb",
        ),
        (
            {
                "content_type": "application/json",
                "files": [
                    {
                        "name": "input",
                        "required": True,
                        "media_types": ["application/octet-stream"],
                        "max_size_mb": 1,
                    }
                ],
            },
            "request files require multipart/form-data ingress",
        ),
    ],
)
def test_config_only_check_rejects_invalid_native_ingress(
    custom_app, ingress, diagnostic
):
    path = custom_app / "pnms.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["ingress"] = ingress
    path.write_text(yaml.safe_dump(document), encoding="utf-8")

    result = invoke("check", custom_app, "--config-only")

    assert result.returncode == 2, result.stdout
    assert diagnostic in result.stderr, result.stderr
    assert not (custom_app / ".pnms").exists()


@pytest.mark.parametrize(
    "ingress",
    [
        {"content_type": "application/json"},
        {
            "content_types": ["application/json"],
            "json_schema_inline": {
                "type": "object",
                "properties": {"label": {"pattern": r"^\p{Greek}+$"}},
            },
        },
        {
            "files": [
                {
                    "name": "input",
                    "required": True,
                    "media_types": ["application/octet-stream"],
                    "max_size_mb": 1,
                }
            ],
        },
    ],
    ids=["json-alias", "unicode-request-pattern", "implicit-multipart"],
)
def test_config_only_check_accepts_valid_native_ingress(custom_app, ingress):
    path = custom_app / "pnms.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["ingress"] = ingress
    path.write_text(yaml.safe_dump(document), encoding="utf-8")

    result = invoke("check", custom_app, "--config-only")

    assert result.returncode == 0, result.stderr
    primary = json.loads(result.stdout)["models"]["primary"]
    assert primary["result"]["status"] == "configuration-ok"


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("default", ["application/json", "multipart/form-data"])
def test_native_dual_ingress_allows_only_optional_files(custom_app, required, default):
    path = custom_app / "pnms.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "default_content_type": default,
        "files": [
            {
                "name": "input",
                "required": required,
                "media_types": ["application/octet-stream"],
                "max_size_mb": 1,
            }
        ],
    }
    path.write_text(yaml.safe_dump(document), encoding="utf-8")

    result = invoke("check", custom_app, "--config-only")

    if required:
        assert result.returncode == 2, result.stdout
        assert "required" in result.stderr and "application/json" in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("json_constraint", "form_constraint", "expected_status"),
    [
        pytest.param({"const": True}, {"const": 1}, 2, id="boolean-vs-integer"),
        pytest.param(
            {"enum": [{"values": [False]}]},
            {"enum": [{"values": [0]}]},
            2,
            id="nested-boolean-vs-integer",
        ),
        pytest.param(
            {"const": {"values": [1]}},
            {"const": {"values": [1.0]}},
            2,
            id="nested-integer-vs-float",
        ),
        pytest.param(
            {"const": {"enabled": True, "values": [1, -0.0]}},
            {"const": {"values": [1, 0.0], "enabled": True}},
            0,
            id="equal-objects-and-float-zeros",
        ),
    ],
)
def test_config_only_check_requires_shared_native_transport_schema(
    custom_app, json_constraint, form_constraint, expected_status
):
    path = custom_app / "pnms.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "json_schema_inline": {
            "type": "object",
            "properties": {"payload": json_constraint},
        },
        "form_schema_inline": {
            "type": "object",
            "properties": {"payload": form_constraint},
        },
    }
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    result = invoke("check", custom_app, "--config-only")

    assert result.returncode == expected_status, result.stderr or result.stdout
    if expected_status:
        assert "must share the same request schema" in result.stderr, result.stderr
        assert not (custom_app / ".pnms").exists()


def test_source_free_packaging_does_not_require_custom_sources(
    custom_app, tmp_path, monkeypatch, capsys
):
    from pnms_app import build

    change(custom_app, "missing-dependency")
    shutil.rmtree(custom_app / "native")
    shutil.rmtree(custom_app / "model")
    receipt = tmp_path / "completed-build.json"
    receipt.write_text('{"status":"complete"}\n')
    called = []

    def package(path, **options):
        called.append((path, options))
        return {"status": "complete"}

    monkeypatch.setattr(build, "package_build", package)
    code = cli.main(
        [
            "build",
            str(custom_app),
            "--from-build",
            str(receipt),
            "--image",
            "release:test",
            "--repository",
            str(ROOT),
        ]
    )
    output = capsys.readouterr()
    assert code == 0, output.err
    assert json.loads(output.out)["status"] == "complete"
    assert called[0][0] == receipt
    assert not (custom_app / ".pnms").exists()


def test_from_build_rejects_plan_even_with_refresh_lock(custom_app, tmp_path):
    result = invoke(
        "build",
        custom_app,
        "--from-build",
        tmp_path / "missing-build.json",
        "--image",
        "release:test",
        "--plan",
        "--refresh-lock",
    )
    assert result.returncode == 2, result.stdout
    assert "--plan cannot be combined with --from-build" in result.stderr
    assert not (custom_app / ".pnms").exists()


def test_native_dev_serve_uses_selected_build_without_authored_sources(
    custom_app, tmp_path, monkeypatch
):
    from pnms_app import build, service

    change(custom_app, "missing-dependency")
    shutil.rmtree(custom_app / "native")
    shutil.rmtree(custom_app / "model")
    built = {"root": str(tmp_path / "build"), "bundle": "bundle"}

    def last_build(project, *, image):
        assert project["runtime"] == "cpp"
        assert image is False
        return built

    def serve(project, selected, *, dev, **kwargs):
        assert project["root"] == custom_app
        assert selected is built
        assert dev is True
        return {"status": "served"}

    monkeypatch.setattr(build, "last_build", last_build)
    monkeypatch.setattr(service, "serve", serve)
    args = cli.parser().parse_args(["serve", str(custom_app), "--dev"])
    assert cli.execute(args) == {"status": "served"}


def test_python_dev_serve_requires_the_live_plugin_manifest(tmp_path):
    (tmp_path / "pnms.yaml").write_text(
        "schema_version: 1\nname: example\nruntime: python\nplugin: .\n"
    )
    args = cli.parser().parse_args(["serve", str(tmp_path), "--dev"])
    with pytest.raises(FileNotFoundError, match=r"plugin\.yaml"):
        cli.execute(args)


@pytest.mark.parametrize("legacy", [False, True], ids=["pnms", "legacy-release"])
def test_project_yaml_uses_utf8_in_c_locale(tmp_path, legacy, c_locale):
    app = tmp_path / "app"
    image = "registry.example/café"
    if legacy:
        from pnms_app.common import legacy_module

        legacy_module(ROOT, "native_workflow").init_native(app)
        path = app / "release.yaml"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        document["images"]["server"] = image
    else:
        app.mkdir()
        path = app / "pnms.yaml"
        document = {
            "schema_version": 1,
            "name": "app",
            "runtime": "python",
            "serve": {"image": image},
        }
    path.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")

    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; "
            "from pnms_app.config import load_project; "
            "project = load_project(sys.argv[1], sys.argv[2], require_sources=False); "
            "print(json.dumps(project['serve']['image']))",
            str(app),
            str(ROOT),
        ],
        cwd=ROOT / "application-cli/src",
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert loaded.returncode == 0, loaded.stderr
    assert json.loads(loaded.stdout) == image


def test_model_build_json_uses_utf8_in_c_locale(custom_app, c_locale):
    path = custom_app / "model/model-build.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["config"]["label"] = "café"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")

    result = invoke("check", custom_app, "--config-only")

    assert result.returncode == 0, result.stderr
    primary = json.loads(result.stdout)["models"]["primary"]
    assert primary["result"]["status"] == "configuration-ok"
    captured = json.loads(Path(primary["project_capture"]).read_text(encoding="utf-8"))
    assert captured["config"]["label"] == "café"


def test_legacy_python_dev_serve_ignores_stale_build_pointer(tmp_path, monkeypatch):
    from pnms_app import python

    app = tmp_path / "app"
    assert invoke("init", app).returncode == 0
    state = app / ".pnms"
    state.mkdir(exist_ok=True)
    (state / "last-build.json").write_text("invalid build pointer")

    def serve(project, **kwargs):
        assert project["runtime"] == "python"
        assert project["plugin"] == app
        assert project["manifest"]["runtime"]["kind"] == "python"
        return {"status": "served"}

    monkeypatch.setattr(python, "serve_project", serve)
    args = cli.parser().parse_args(["serve", str(app), "--dev"])
    assert cli.execute(args) == {"status": "served"}


@pytest.mark.parametrize(
    "destination",
    [".env", ".pnms/target.txt", ".pnms/alias.txt", "absolute", "../source/target.txt"],
)
def test_source_snapshot_rejects_symlinks_that_will_not_be_self_contained(
    tmp_path, destination
):
    from pnms_app.common import snapshot

    source = tmp_path / "source"
    source.mkdir()
    (source / "target.txt").write_text("included")
    (source / ".env").write_text("excluded")
    (source / ".pnms").mkdir()
    (source / ".pnms/target.txt").write_text("excluded")
    (source / ".pnms/alias.txt").symlink_to("../target.txt")
    if destination == "absolute":
        destination = source / "target.txt"
    (source / "link.txt").symlink_to(destination)
    output = (
        tmp_path / "captured/source"
        if destination == "../source/target.txt"
        else tmp_path / "captured"
    )

    with pytest.raises(ValueError, match="source symlink.*snapshot"):
        snapshot(source, output)

    assert not output.exists()


def test_source_snapshot_keeps_relative_internal_symlink_chain(tmp_path):
    from pnms_app.common import snapshot, verify_inventory

    source = tmp_path / "source"
    (source / "nested").mkdir(parents=True)
    (source / "target.txt").write_text("captured")
    (source / "nested/alias.txt").symlink_to("../target.txt")
    (source / "link.txt").symlink_to("nested/alias.txt")
    output = tmp_path / "captured"

    records = snapshot(source, output)
    (source / "target.txt").write_text("edited")

    assert (output / "link.txt").read_text() == "captured"
    assert (output / "link.txt").readlink() == Path("nested/alias.txt")
    verify_inventory(output, records)
