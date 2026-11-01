# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "application-cli" / "src"))

from pnms_app import python as adapter  # noqa: E402
from test_pnms_python_cli import cli as python_cli  # noqa: E402
from test_pnms_python_cli import executable as python_executable  # noqa: E402


@pytest.fixture
def plugin(tmp_path):
    root = tmp_path / "demo"
    subprocess.run(
        [sys.executable, str(REPOSITORY / "scripts/plugin_dev.py"), "init", str(root)],
        check=True,
        capture_output=True,
        text=True,
    )
    return {"root": root, "plugin": root, "name": "demo", "runtime": "python"}


@pytest.fixture
def postprocess_plugin(tmp_path):
    root = tmp_path / "demo"
    adapter.init_project(
        root, "demo", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    return {"root": root, "plugin": root, "name": "demo", "runtime": "python"}


def test_build_captures_plugin_without_modifying_source(plugin, tmp_path):
    source = Path(plugin["plugin"])
    before = {
        str(path.relative_to(source)): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file()
    }
    (source / ".pnms/dev").mkdir(parents=True)
    (source / ".pnms/dev/generated.json").write_text("{}")
    report = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)
    snapshot = Path(report["plugin_root"])

    assert snapshot == tmp_path / "build/plugin"
    assert report["runtime"] == {"kind": "python"}
    assert not (snapshot / ".pnms").exists()
    assert all(
        (snapshot / name).read_bytes() == content for name, content in before.items()
    )
    assert all(
        (source / name).read_bytes() == content for name, content in before.items()
    )
    assert not (source / "pnms.yaml").exists()
    assert report["environment"]["python_executable"] == sys.executable


def test_build_rejects_external_symlink(plugin, tmp_path):
    secret = tmp_path / "outside.txt"
    secret.write_text("external-content")
    (Path(plugin["plugin"]) / "outside.txt").symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)


def test_build_excludes_ignored_dotenv_paths_before_validation(
    plugin, tmp_path, monkeypatch
):
    source = Path(plugin["plugin"])
    (source / ".gitignore").write_text(".env\n.env.*\n.ENV\n.Env.*\n")
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    private_paths = [
        ".env",
        ".env.local",
        "assets/.env",
        "assets/nested/.env.production",
        "assets/.env.backup/credentials.txt",
        ".ENV",
        "assets/.Env.local",
    ]
    # On case-insensitive filesystems .ENV aliases .env; either spelling must
    # be excluded without reading or copying these fake credentials.
    for relative in private_paths:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("PNMS_FAKE_CREDENTIAL=dotenv-regression-sentinel\n")
        subprocess.run(
            ["git", "-C", str(source), "check-ignore", "--quiet", relative],
            check=True,
        )
    resources = [".settings.json", ".environment", ".envrc", "assets/data.json"]
    for relative in resources:
        (source / relative).write_text("ordinary plugin resource\n")

    def validate(selected, _repository, operation):
        assert operation == "validate"
        captured = Path(selected["plugin"])
        assert not any((captured / relative).exists() for relative in private_paths)
        assert all((captured / relative).is_file() for relative in resources)
        return {"validation": {}, "environment": {}}

    monkeypatch.setattr(adapter, "_invoke", validate)
    report = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)

    assert all(
        str(Path(relative)) not in report["inventory"] for relative in private_paths
    )
    assert all(str(Path(relative)) in report["inventory"] for relative in resources)
    assert all((source / relative).is_file() for relative in private_paths)


def test_build_excludes_dotenv_symlink_without_opening_its_target(
    plugin, tmp_path, monkeypatch
):
    outside = tmp_path / "fake-private.txt"
    outside.write_text("PNMS_FAKE_CREDENTIAL=external-regression-sentinel\n")
    link = Path(plugin["plugin"]) / ".env.link"
    link.symlink_to(outside)
    monkeypatch.setattr(
        adapter,
        "_invoke",
        lambda *args: {"validation": {}, "environment": {}},
    )

    report = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)

    assert ".env.link" not in report["inventory"]
    assert not (Path(report["plugin_root"]) / ".env.link").is_symlink()
    assert link.is_symlink()


def test_build_rejects_dotenv_created_by_plugin_validation(
    plugin, tmp_path, monkeypatch
):
    def validate(selected, *_args):
        (Path(selected["plugin"]) / ".env.generated").write_text(
            "PNMS_FAKE_CREDENTIAL=validation-regression-sentinel\n"
        )
        return {"validation": {}, "environment": {}}

    monkeypatch.setattr(adapter, "_invoke", validate)

    with pytest.raises(ValueError, match=r"\.env"):
        adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)

    assert not (tmp_path / "build/plugin").exists()


def test_init_retains_existing_manifest_and_profile_options(tmp_path):
    root = tmp_path / "custom"
    adapter.init_project(
        root,
        "custom",
        repository=REPOSITORY,
        pipeline_profile="postprocess",
        runtime_profile="custom",
        executor_class="custom.execute",
        phase_executor_overrides=["prepare=custom.prepare"],
    )
    manifest = yaml.safe_load((root / "plugin.yaml").read_text())
    assert manifest["pipeline"]["profile"] == "postprocess"
    assert manifest["runtime"]["executor_class"] == "custom.execute"
    assert manifest["runtime"]["prepare_executor_class"] == "custom.prepare"
    assert not (root / "pnms.yaml").exists()


def test_run_uses_user_input_and_does_not_modify_example_fixture(plugin, tmp_path):
    source = Path(plugin["plugin"])
    fixture = source / "examples/default_request.json"
    fixture.write_text('{"value": 3}')
    request = tmp_path / "request.json"
    request.write_text('{"value": 17}')
    report = adapter.run_project(
        plugin, request, tmp_path / "run", repository=REPOSITORY, dev=True
    )

    assert report["result"]["value"] == 17
    assert report["result"]["doubled"] == 34
    assert fixture.read_text() == '{"value": 3}'
    assert report["coverage"]["executed_phases"] == ["prepare", "execute"]
    assert report["coverage"]["service_stages_not_run"] == ["results"]
    assert json.loads(Path(report["result_path"]).read_text())["value"] == 17


def test_normal_run_uses_build_snapshot_and_dev_run_sees_edit(plugin, tmp_path):
    built = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)
    source = Path(plugin["plugin"])
    workflow = source / "workflow.py"
    workflow.write_text(workflow.read_text().replace("value * 2", "value * 3"))
    request = tmp_path / "request.json"
    request.write_text('{"value": 9}')

    normal = adapter.run_project(
        {**plugin, "plugin": Path(built["plugin_root"])},
        request,
        tmp_path / "normal",
        repository=REPOSITORY,
    )
    dev = adapter.run_project(
        plugin, request, tmp_path / "dev", repository=REPOSITORY, dev=True
    )
    assert normal["result"]["doubled"] == 18
    assert dev["result"]["doubled"] == 27
    assert not (Path(built["plugin_root"]) / ".example-output").exists()


@pytest.mark.parametrize("mode", ["dev", "frozen", "check"])
@pytest.mark.parametrize("outcome", [True, False], ids=["outcome", "dictionary"])
@pytest.mark.parametrize("explicit_output", [False, True])
def test_postprocess_registered_reports_persist_with_other_artifacts(
    tmp_path, mode, outcome, explicit_output
):
    source = tmp_path / "postprocess"
    adapter.init_project(
        source, "postprocess", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        """import json
from plugin_sdk import PluginWorkflow, PostprocessOutcome


class ReportWorkflow(PluginWorkflow):
    def execute(self, ctx):
        explicit = ctx["run_dir"] / "execute.json"
        explicit.parent.mkdir(parents=True, exist_ok=True)
        explicit.write_text('{"execute": true}', encoding="utf-8")
        registered = ctx["outputs"].create(
            "data", filename="data.json", media_type="application/json", primary=True
        )
        registered.write_text('{"data": true}', encoding="utf-8")
        return {
            "value": ctx["parameters"]["value"],
            "artifacts": [{"name": "execute", "media_type": "application/json",
                           "storage_path": str(explicit)}],
        }

    def postprocess(self, result, ctx):
        explicit = ctx.run_dir / "summary.json"
        explicit.write_text('{"summary": true}', encoding="utf-8")
        report = ctx.outputs.create(
            "report", filename="report.json", media_type="application/json", primary=True
        )
        primary = result.execution.primary_output
        assert primary.name == "data", primary
        assert primary.path == str(ctx.run_dir / "data.json")
        assert [output.name for output in result.execution.outputs] == ["execute", "data"]
        assert [output.name for output in result.execution.outputs if output.primary] == ["data"]
        report.write_text(json.dumps({"value": result.payload["value"], "version": "original"}), encoding="utf-8")
        payload = {**result.payload, "postprocessed": True,
                   "artifacts": [{"name": "summary", "media_type": "application/json",
                                  "storage_path": str(explicit)}]}
        EXPLICIT_OUTPUT
        RETURN_OUTCOME


WORKFLOW = ReportWorkflow
""".replace(
            "EXPLICIT_OUTPUT",
            'payload["output_path"] = str(explicit)' if explicit_output else "",
        ).replace(
            "RETURN_OUTCOME",
            "return PostprocessOutcome(payload=payload)"
            if outcome
            else "return payload",
        )
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 7}')
    project = {"root": source, "plugin": source}
    if mode == "frozen":
        built = adapter.build_project(
            project, tmp_path / "build", repository=REPOSITORY
        )
        project["plugin"] = Path(built["plugin_root"])
        before = {
            path: path.read_bytes()
            for path in project["plugin"].rglob("*")
            if path.is_file()
        }
        workflow.write_text(workflow.read_text().replace('"original"', '"source-edit"'))
    if mode == "check":
        response = adapter.check_project(project, repository=REPOSITORY)
        result = response["example_run"]
    else:
        response = adapter.run_project(
            project, request, tmp_path / "run", repository=REPOSITORY, dev=mode == "dev"
        )
        result = response["result"]
        assert json.loads(Path(response["result_path"]).read_text()) == result

    assert response["status"] in {"succeeded", "ready"}
    assert result["postprocessed"] is True
    artifacts = {artifact["name"]: artifact for artifact in result["artifacts"]}
    assert set(artifacts) == {"execute", "data", "summary", "report"}
    assert artifacts["report"]["media_type"] == "application/json"
    assert [
        name for name, artifact in artifacts.items() if artifact.get("primary")
    ] == ["report"]
    expected_output = artifacts["summary" if explicit_output else "report"][
        "storage_path"
    ]
    assert result["output_path"] == expected_output
    assert json.loads(Path(artifacts["report"]["storage_path"]).read_text()) == {
        "value": 7,
        "version": "original",
    }
    assert all(
        Path(artifact["storage_path"]).is_file() for artifact in artifacts.values()
    )
    if mode == "frozen":
        assert {
            path: path.read_bytes()
            for path in project["plugin"].rglob("*")
            if path.is_file()
        } == before


@pytest.mark.parametrize("mode", ["dev", "frozen", "check"])
@pytest.mark.parametrize("supplementary", [False, True])
@pytest.mark.parametrize("selection", ["output_path", "artifact_flag", "path_only"])
def test_postprocess_preserves_execute_output_selection(
    tmp_path, mode, supplementary, selection
):
    source = tmp_path / "postprocess"
    adapter.init_project(
        source, "postprocess", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    (source / "workflow.py").write_text(
        """from plugin_sdk import PluginWorkflow, PostprocessOutcome


class SelectedWorkflow(PluginWorkflow):
    def execute(self, ctx):
        auxiliary = ctx["outputs"].create(
            "auxiliary", filename="auxiliary.json", media_type="application/json",
            primary=True,
        )
        auxiliary.write_text('{"auxiliary": true}', encoding="utf-8")
        selected = ctx["run_dir"] / "selected.json"
        selected.write_text('{"selected": true}', encoding="utf-8")
        result = {
            "value": ctx["parameters"]["value"],
            "artifacts": [{"name": "selected", "storage_path": str(selected),
                           "media_type": "application/json"}],
        }
        if SELECTION == "artifact_flag":
            result["artifacts"][0]["primary"] = True
        else:
            result["output_path"] = str(selected)
        if SELECTION == "path_only":
            result.pop("artifacts")
        return result
SUPPLEMENTARY


WORKFLOW = SelectedWorkflow
""".replace(
            "SUPPLEMENTARY",
            """
    def postprocess(self, result, ctx):
        selected = "primary" if SELECTION == "path_only" else "selected"
        assert result.execution.primary_output.name == selected
        assert result.execution.primary_output.path == str(ctx.run_dir / "selected.json")
        assert [
            item.name for item in result.execution.outputs if item.primary
        ] == [selected]
        supplementary = ctx.outputs.create(
            "supplementary", filename="supplementary.json", media_type="application/json"
        )
        supplementary.write_text('{"supplementary": true}', encoding="utf-8")
        return PostprocessOutcome(payload={**result.payload, "output_path": None})
"""
            if supplementary
            else "",
        ).replace("SELECTION", repr(selection))
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 7}')
    project = {"root": source, "plugin": source}
    if mode == "frozen":
        built = adapter.build_project(
            project, tmp_path / "build", repository=REPOSITORY
        )
        project["plugin"] = Path(built["plugin_root"])
    if mode == "check":
        result = adapter.check_project(project, repository=REPOSITORY)["example_run"]
    else:
        result = adapter.run_project(
            project,
            request,
            tmp_path / "run",
            repository=REPOSITORY,
            dev=mode == "dev",
        )["result"]

    artifacts = {artifact["name"]: artifact for artifact in result["artifacts"]}
    selected = Path(result["output_path"])
    assert selected.name == "selected.json"
    assert json.loads(selected.read_text()) == {"selected": True}
    names = {"auxiliary"}
    if selection != "path_only":
        names.add("selected")
        assert str(selected) == artifacts["selected"]["storage_path"]
        assert artifacts["selected"].get("primary") is (
            True if selection == "artifact_flag" else None
        )
    assert artifacts["auxiliary"]["primary"] is True
    assert set(artifacts) == names | ({"supplementary"} if supplementary else set())
    assert all(
        json.loads(Path(artifact["storage_path"]).read_text()) == {name: True}
        for name, artifact in artifacts.items()
    )


@pytest.mark.parametrize("mode", ["dev", "frozen", "check"])
@pytest.mark.parametrize("metadata_source", ["execute", "postprocess", "registry"])
def test_postprocess_preserves_explicit_artifact_metadata(
    tmp_path, mode, metadata_source
):
    source = tmp_path / "postprocess"
    adapter.init_project(
        source, "postprocess", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    (source / "workflow.py").write_text(
        """from plugin_sdk import PluginWorkflow, PostprocessOutcome


class MetadataWorkflow(PluginWorkflow):
    def execute(self, ctx):
        selected = ctx["outputs"].create(
            "selected", filename="selected.json", media_type="application/octet-stream",
            primary=METADATA_SOURCE == "registry",
        )
        selected.write_text('{"selected": true}', encoding="utf-8")
        artifact = {
            "name": "selected", "storage_path": str(selected),
            "media_type": "application/json", "size_bytes": selected.stat().st_size,
        }
        if METADATA_SOURCE != "registry":
            artifact["primary"] = True
        return {"output_path": str(selected), "artifacts": [artifact]}
POSTPROCESS_METADATA


WORKFLOW = MetadataWorkflow
""".replace("METADATA_SOURCE", repr(metadata_source)).replace(
            "POSTPROCESS_METADATA",
            """
    def postprocess(self, result, ctx):
        selected = ctx.run_dir / "selected.json"
        return PostprocessOutcome(payload={"artifacts": [{
            "name": "selected", "storage_path": str(selected),
            "media_type": "application/vnd.report+json", "primary": True,
            "size_bytes": selected.stat().st_size, "stage": "postprocess",
        }]})
"""
            if metadata_source == "postprocess"
            else "",
        )
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 7}')
    project = {"root": source, "plugin": source}
    if mode == "frozen":
        built = adapter.build_project(
            project, tmp_path / "build", repository=REPOSITORY
        )
        project["plugin"] = Path(built["plugin_root"])
    if mode == "check":
        result = adapter.check_project(project, repository=REPOSITORY)["example_run"]
    else:
        result = adapter.run_project(
            project,
            request,
            tmp_path / "run",
            repository=REPOSITORY,
            dev=mode == "dev",
        )["result"]

    assert len(result["artifacts"]) == 1
    artifact = result["artifacts"][0]
    assert artifact["media_type"] == (
        "application/vnd.report+json"
        if metadata_source == "postprocess"
        else "application/json"
    )
    assert artifact["primary"] is True
    assert artifact["size_bytes"] == Path(artifact["storage_path"]).stat().st_size
    if metadata_source == "postprocess":
        assert artifact["stage"] == "postprocess"
    assert json.loads(Path(artifact["storage_path"]).read_text()) == {"selected": True}


def test_run_rejects_invalid_input_before_hook_executes(plugin, tmp_path):
    request = tmp_path / "request.json"
    request.write_text('{"value": "wrong-type"}')
    with pytest.raises(ValueError, match="request|Request"):
        adapter.run_project(
            plugin, request, tmp_path / "run", repository=REPOSITORY, dev=True
        )


@pytest.mark.parametrize(
    ("target", "message"),
    [("missing", "unknown next stage 'missing'"), ("prepare", "cycle.*'prepare'")],
)
def test_prepare_transition_rejects_unknown_targets_and_cycles(
    plugin, tmp_path, target, message
):
    workflow = Path(plugin["plugin"]) / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + f'\n\ndef prepare(ctx):\n    return {{"next_stage_id": {target!r}}}\n'
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    with pytest.raises(ValueError, match=message):
        adapter.run_project(
            plugin, request, tmp_path / "run", repository=REPOSITORY, dev=True
        )


def test_check_reports_partial_readiness_without_claiming_full_pass(plugin):
    source = Path(plugin["plugin"])
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["developer"] = {
        "readiness": {
            "recommended_check_phase": "prepare",
            "env": [{"name": "PNMS_TEST_DELIBERATELY_MISSING_ENV", "required": True}],
        }
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    report = adapter.check_project(plugin, repository=REPOSITORY)
    assert report["status"] == "needs_setup"
    assert report["coverage"]["executed_phases"] == ["prepare"]
    assert report["coverage"]["complete_workflow"] is False
    assert report["_exit_code"] != 0


def test_check_config_only_does_not_execute_hooks(plugin):
    report = adapter.check_project(plugin, repository=REPOSITORY, config_only=True)
    assert report["status"] == "valid"
    assert report["coverage"]["executed_phases"] == []
    assert report["coverage"]["complete_workflow"] is False


def test_direct_run_rejects_fanout_with_service_action(tmp_path):
    source = tmp_path / "ensemble"
    adapter.init_project(
        source, "ensemble", repository=REPOSITORY, pipeline_profile="ensemble"
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')
    with pytest.raises(ValueError, match="fanout.*pnms serve"):
        adapter.run_project(
            {"root": source, "plugin": source},
            request,
            tmp_path / "run",
            repository=REPOSITORY,
            dev=True,
        )


def test_serve_dev_reuses_local_topology_without_docker_or_native_builder(
    plugin, tmp_path, monkeypatch
):
    monkeypatch.setenv("PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE", "/other/python")
    sibling = tmp_path / "malformed-sibling"
    sibling.mkdir()
    (sibling / "plugin.yaml").write_text("invalid: [\n")
    workspace = tmp_path / "service"
    report = adapter.serve_project(
        plugin,
        repository=REPOSITORY,
        workspace=workspace,
        port=18081,
        redis_port=16381,
        dry_run=True,
    )
    assert report["status"] == "planned"
    assert report["port"] == 18081
    assert report["redis_port"] == 16381
    assert {process["name"] for process in report["processes"]} >= {
        "redis",
        "inference_server",
    }
    assert all("docker" not in process["argv"] for process in report["processes"])
    runtime_config = json.loads((workspace / "runtime_config.json").read_text())
    assert (
        runtime_config["python_runtime_envs"]["python.test"]["python_executable"]
        == sys.executable
    )
    server = next(
        process
        for process in report["processes"]
        if process["name"] == "inference_server"
    )
    assert server["env"]["PLUGIN_DIR"] == str(Path(plugin["plugin"]) / "plugin.yaml")
    assert server["env"]["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"] == "demo"
    assert server["env"]["PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE"] == sys.executable


def test_serve_dev_builds_the_launch_server_before_validating_ingress(
    plugin, tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(REPOSITORY / "scripts"))
    import plugin_dev as legacy
    from pnms_app import python_host, request_schema

    validator = Path(request_schema._validator_binary(REPOSITORY))
    target = tmp_path / "cargo-target"
    service_bin_dir = target / "debug"
    server = service_bin_dir / ("inference_server" + validator.suffix)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(target))
    monkeypatch.setenv("PNMS_SERVICE_BIN_DIR", str(tmp_path / "stale-service-bin"))
    monkeypatch.setenv("DEFAULT_OUTPUT_DIR", str(tmp_path / "unused"))
    calls = []

    def check_prerequisites(*, skip_build, service_bin_dir):
        assert not skip_build
        calls.append("prerequisites")

    def cargo_build():
        assert not server.exists()
        calls.append("build")
        service_bin_dir.mkdir(parents=True)
        shutil.copy2(validator, server)

    def launch(plan):
        calls.append("launch")
        server_process = next(
            item for item in plan["processes"] if item["name"] == "inference_server"
        )
        assert Path(server_process["argv"][0]) == server

    monkeypatch.setattr(legacy, "ensure_run_local_prerequisites", check_prerequisites)
    monkeypatch.setattr(legacy, "build_run_local_binaries", cargo_build)
    monkeypatch.setattr(legacy, "run_local_stack", launch)
    report = python_host.dispatch(
        {
            "operation": "serve",
            "plugin": str(plugin["plugin"]),
            "workspace": str(tmp_path / "workspace"),
            "port": 0,
            "redis_port": 0,
            "skip_build": False,
            "bootstrap_python_bindings": False,
            "dry_run": False,
        },
        repository=REPOSITORY,
    )

    assert report["status"] == "completed"
    assert calls == ["prerequisites", "build", "launch"]


def test_serve_dev_preserves_authored_readme_in_custom_workspace(plugin, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Authored workspace\n", encoding="utf-8")

    commands_by_path = {}
    for port in (18081, 18082):
        report = adapter.serve_project(
            plugin, repository=REPOSITORY, workspace=tmp_path, port=port, dry_run=True
        )

        assert report["port"] == port
        commands_path = Path(report["commands_path"])
        assert commands_path == Path(report["workspace"]) / "commands.json"
        commands_by_path[commands_path] = report["processes"]

    assert tmp_path / "commands.json" in commands_by_path
    assert len(commands_by_path) == 2
    for commands_path, processes in commands_by_path.items():
        commands = json.loads(commands_path.read_text(encoding="utf-8"))
        assert commands["processes"] == processes
    assert readme.read_text(encoding="utf-8") == "# Authored workspace\n"


@pytest.mark.parametrize(
    "occupied",
    [
        "runtime_config.json",
        "submit_example.sh",
        "commands.json",
        "generated_request.json",
        "artifacts",
        "outputs",
        "logs",
    ],
)
def test_dev_serve_preserves_authored_workspace_paths_on_missing_redis(
    plugin, tmp_path, occupied
):
    source = Path(plugin["plugin"])
    target = tmp_path / occupied
    if occupied in {"artifacts", "outputs", "logs"}:
        target.mkdir()
        target /= "authored.txt"
    target.write_bytes(b"authored workspace data\n")
    original_mode = target.stat().st_mode

    result = python_cli(
        "serve",
        source,
        "--dev",
        "--skip-build",
        "--output",
        tmp_path,
        cwd=tmp_path,
        environment={**os.environ, "PATH": str(tmp_path / "missing-bin")},
    )

    assert result.returncode == 2
    assert "Local run prerequisites are missing: redis-server" in result.stderr
    assert target.read_bytes() == b"authored workspace data\n"
    assert target.stat().st_mode == original_mode
    [session] = tmp_path.glob("serve-*")
    commands = json.loads((session / "commands.json").read_text(encoding="utf-8"))
    server = next(
        process
        for process in commands["processes"]
        if process["name"] == "inference_server"
    )
    assert server["env"]["ARTIFACT_DIR"] == str(session / "artifacts")
    assert server["env"]["DEFAULT_OUTPUT_DIR"] == str(session / "outputs")
    assert (session / "runtime_config.json").is_file()
    assert (session / "generated_request.json").is_file()
    assert str(session / "generated_request.json") in (
        session / "submit_example.sh"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("authored", "expected"),
    [
        ("8080", "port must be an integer in 1..65535"),
        (None, "port must be an integer in 1..65535"),
        (True, "port must be an integer in 1..65535"),
        (8080.0, "port must be an integer in 1..65535"),
        (0, "port must be 1..65535"),
        (65536, "port must be 1..65535"),
    ],
)
def test_dev_serve_validates_selected_port_and_accepts_flag_override(
    plugin, tmp_path, authored, expected
):
    source = Path(plugin["plugin"])
    (source / "pnms.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "demo",
                "runtime": "python",
                "plugin": ".",
                "serve": {"port": authored},
            }
        ),
        encoding="utf-8",
    )
    workspace = tmp_path / "service"
    args = ("serve", source, "--dev", "--skip-build", "--output", workspace)
    runner = {
        "cwd": tmp_path,
        "environment": {**os.environ, "PATH": str(tmp_path / "missing-bin")},
    }

    invalid = python_cli(*args, **runner)
    assert invalid.returncode == 2
    assert invalid.stderr.strip() == f"pnms: {expected}"
    assert not workspace.exists()

    override = python_cli(*args, "--port", "18081", **runner)
    assert override.returncode == 2
    assert "Local run prerequisites are missing: redis-server" in override.stderr
    commands = json.loads((workspace / "commands.json").read_text(encoding="utf-8"))
    server = next(
        process
        for process in commands["processes"]
        if process["name"] == "inference_server"
    )
    assert server["env"]["PORT"] == "18081"


@pytest.mark.parametrize("occupied", ["directory", "file", "symlink", "dangling-link"])
def test_dev_serve_preserves_existing_runtime_destination_on_failure(
    postprocess_plugin, tmp_path, occupied
):
    source = Path(postprocess_plugin["plugin"])
    workspace = tmp_path / "service"
    destination = workspace / "plugins" / source.name
    destination.parent.mkdir(parents=True)
    target = tmp_path / "existing-data"
    if occupied == "directory":
        destination.mkdir()
        marker = destination / "authored-notes.txt"
    elif occupied == "file":
        marker = destination
    else:
        destination.symlink_to(target, target_is_directory=True)
        original_link_target = destination.readlink()
        marker = target / "authored-notes.txt"
        if occupied == "symlink":
            target.mkdir()
    if occupied != "dangling-link":
        marker.write_bytes(b"notes for a different workflow")

    result = python_cli(
        "serve",
        source,
        "--dev",
        "--skip-build",
        "--output",
        workspace,
        cwd=tmp_path,
        environment={**os.environ, "PATH": str(tmp_path / "missing-bin")},
    )

    if occupied == "dangling-link":
        assert not target.exists()
    else:
        assert marker.read_bytes() == b"notes for a different workflow"
    if occupied in {"symlink", "dangling-link"}:
        assert destination.readlink() == original_link_target
    assert result.returncode == 2
    assert "Local run prerequisites are missing: redis-server" in result.stderr
    commands = json.loads((workspace / "commands.json").read_text(encoding="utf-8"))
    server = next(
        process
        for process in commands["processes"]
        if process["name"] == "inference_server"
    )
    runtime = Path(server["env"]["PLUGIN_DIR"]).parent
    assert runtime != destination and runtime.is_relative_to(workspace)
    assert (runtime / "workflow.py").read_bytes() == (
        source / "workflow.py"
    ).read_bytes()


@pytest.mark.parametrize("workspace_kind", ["default", "internal", "external"])
def test_serve_dev_preserves_adjacent_dotenv(plugin, tmp_path, workspace_kind):
    source = Path(plugin["plugin"])
    credential = "PNMS_FAKE_CREDENTIAL=dev-regression-sentinel\n"
    (source / ".env").write_text(credential)
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + "\nfrom pathlib import Path\n"
        + f'assert Path(__file__).with_name(".env").read_text() == {credential!r}\n'
    )
    workspace = {
        "default": None,
        "internal": source / "service-output",
        "external": tmp_path / "service",
    }[workspace_kind]

    report = adapter.serve_project(
        plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
    )

    assert report["status"] == "planned"
    assert (source / ".env").read_text() == credential


def test_serve_simple_uses_authored_source_with_external_asset_link(plugin, tmp_path):
    source = Path(plugin["plugin"])
    asset = tmp_path / "shared.txt"
    asset.write_text("shared fixture", encoding="utf-8")
    (source / "asset.txt").symlink_to(asset)
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            "\nfrom pathlib import Path\n"
            'assert Path(__file__).with_name("asset.txt").read_text() == "shared fixture"\n'
        )

    report = adapter.serve_project(
        plugin, repository=REPOSITORY, dry_run=True, skip_build=True
    )

    assert report["status"] == "planned"
    server = next(
        process
        for process in report["processes"]
        if process["name"] == "inference_server"
    )
    assert Path(server["env"]["PLUGIN_DIR"]) == source / "plugin.yaml"
    assert not (Path(report["workspace"]) / "source").exists()


@pytest.mark.parametrize("profile", ["simple", "postprocess"])
def test_dev_serve_skip_build_checks_authored_readiness_paths(
    tmp_path, monkeypatch, profile
):
    from pnms_app import cli

    source = tmp_path / "demo"
    monkeypatch.delenv("PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG", raising=False)
    monkeypatch.delenv(
        "PHYSICSNEMO_SERVE_OUTPUT_PUBLICATION_CONFIG_JSON", raising=False
    )
    adapter.init_project(
        source, "demo", repository=REPOSITORY, pipeline_profile=profile
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["developer"] = {
        "readiness": {"paths": [{"path": "../model.bin", "kind": "file"}]}
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    (tmp_path / "model.bin").touch()
    invoke = adapter._invoke

    def plan(project, repository, operation, **options):
        assert options["skip_build"] and options.pop("foreground")
        options["dry_run"] = True
        return invoke(project, repository, operation, **options)

    monkeypatch.setattr(adapter, "_invoke", plan)
    report = cli.execute(
        cli.parser().parse_args(
            [
                "serve",
                str(source),
                "--dev",
                "--skip-build",
                "--repository",
                str(REPOSITORY),
            ]
        )
    )

    workspace = Path(report["workspace"])
    assert report["status"] == "planned"
    assert workspace.parent == source / ".pnms/runs"
    processes = {process["name"]: process for process in report["processes"]}
    assert "publish" not in processes
    server_env = processes["inference_server"]["env"]
    assert server_env["ARTIFACT_DIR"] == str(workspace / "artifacts")
    assert server_env["DEFAULT_OUTPUT_DIR"] == str(workspace / "outputs")
    runtime = source if profile == "simple" else workspace / "plugins" / source.name
    assert Path(server_env["PLUGIN_DIR"]) == runtime / "plugin.yaml"
    assert (
        runtime.joinpath("workflow.py").read_bytes()
        == source.joinpath("workflow.py").read_bytes()
    )


@pytest.mark.parametrize(
    "destination", ["staged", "escaped", "fallback-staged", "inside-staged"]
)
def test_serve_compact_pipeline_protects_source_and_workspace(tmp_path, destination):
    source = tmp_path / "demo"
    adapter.init_project(
        source, "demo", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    workspace = source / "service-output"
    staged_parent = workspace / "source"
    staged_parent.mkdir(parents=True)
    external = tmp_path / "external"
    (external / "demo").mkdir(parents=True)
    preserved = external / "demo/existing.txt"
    preserved.touch()
    (source / "assets").mkdir()
    runtime_parent = {
        "escaped": external,
        "inside-staged": staged_parent / "demo/assets",
    }.get(destination, staged_parent)
    (workspace / "plugins").symlink_to(runtime_parent, target_is_directory=True)
    if destination == "fallback-staged":
        (workspace / ".run-local").mkdir()
        (workspace / ".run-local/plugins").symlink_to(
            staged_parent, target_is_directory=True
        )

    def plan():
        return adapter.serve_project(
            {"root": source, "plugin": source},
            repository=REPOSITORY,
            workspace=workspace,
            dry_run=True,
        )

    if destination == "staged":
        assert plan()["status"] == "planned"
        assert (workspace / ".run-local/plugins/demo/workflow.py").is_file()
    else:
        with pytest.raises(
            ValueError, match="destination must stay inside the workspace"
        ):
            plan()

    assert (workspace / "source/demo/workflow.py").is_file()
    assert preserved.is_file()


@pytest.mark.parametrize("target_kind", ["relative-file", "absolute-directory"])
def test_dev_serve_skip_build_accepts_contained_symlinks(
    postprocess_plugin, monkeypatch, target_kind
):
    from pnms_app import cli

    source = Path(postprocess_plugin["plugin"])
    fixtures = source / "fixtures"
    fixtures.mkdir()
    (fixtures / "fixture.txt").write_text("fixture content")
    if target_kind == "relative-file":
        link = source / "fixture-link.txt"
        link.symlink_to("fixtures/fixture.txt")
        asset = link.name
    else:
        link = source / "fixtures-link"
        link.symlink_to(fixtures, target_is_directory=True)
        asset = link.name + "/fixture.txt"
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + "\nfrom pathlib import Path\n"
        + f"assert Path(__file__).with_name({link.name!r}).exists()\n"
        + f"assert (Path(__file__).parent / {asset!r}).read_text() == 'fixture content'\n"
    )
    invoke = adapter._invoke

    def plan(project, repository, operation, **options):
        assert options.pop("skip_build")
        assert options.pop("foreground")
        options["dry_run"] = True
        return invoke(project, repository, operation, skip_build=True, **options)

    monkeypatch.setattr(adapter, "_invoke", plan)
    report = cli.execute(
        cli.parser().parse_args(
            [
                "serve",
                str(source),
                "--dev",
                "--skip-build",
                "--repository",
                str(REPOSITORY),
            ]
        )
    )
    workspace = Path(report["workspace"])
    assert report["status"] == "planned"
    assert workspace.parent == source / ".pnms/runs"
    assert (workspace / "source" / source.name / asset).read_text() == "fixture content"
    assert link.is_symlink()


@pytest.mark.parametrize("target_kind", ["cycle", "generated", "venv"])
def test_dev_serve_rejects_links_to_cyclic_or_excluded_trees(
    postprocess_plugin, target_kind
):
    source = Path(postprocess_plugin["plugin"])
    first, second = source / "first", source / "second"
    first.mkdir()
    second.mkdir()
    workspace = source / ".pnms/dev/session"
    workspace.mkdir(parents=True)
    (workspace / "prior-output.txt").write_text("prior output")
    if target_kind == "cycle":
        (first / "back").symlink_to(second, target_is_directory=True)
        (second / "cycle").symlink_to(first, target_is_directory=True)
        diagnostic = "symlink.*recursive"
    elif target_kind == "generated":
        (second / "generated").symlink_to(workspace, target_is_directory=True)
        diagnostic = "symlink.*excluded"
    else:
        environment = source / ".venv-cpu"
        venv.EnvBuilder().create(environment)
        (second / "environment-config").symlink_to(environment / "pyvenv.cfg")
        diagnostic = "symlink.*excluded"
    with pytest.raises(ValueError, match=diagnostic):
        adapter.serve_project(
            postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
        )
    assert (workspace / "prior-output.txt").read_text() == "prior output"
    assert not (workspace / "source").exists()


def test_python_dev_service_process_receives_loopback_binding(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "plugin_dev.py").write_text(
        "import os\n"
        "def run_local_plugin(*args, **kwargs):\n"
        "    return {'bind_host': os.environ.get('PHYSICSNEMO_SERVE_BIND_HOST')}\n"
    )
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("metadata:\n  id: loopback\n", encoding="utf-8")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_BIND_HOST", "0.0.0.0")
    report = adapter.serve_project(
        {"root": plugin, "plugin": plugin},
        repository=repository,
        workspace=tmp_path / "workspace",
        dry_run=True,
    )
    assert report["bind_host"] == "127.0.0.1"


@pytest.mark.parametrize(
    "location",
    [
        "snapshot",
        "renamed",
        "snapshot-postprocess",
        "renamed-authored",
        "renamed-symlink",
        "renamed-with-comma",
        "underscore-authored",
    ],
)
def test_local_serve_discovers_plugin_by_manifest_id(plugin, tmp_path, location):
    source = Path(plugin["plugin"])
    if location == "snapshot-postprocess":
        adapter.init_project(
            tmp_path / "postprocess",
            "postprocess",
            repository=REPOSITORY,
            pipeline_profile="postprocess",
        )
        source = tmp_path / "postprocess"
        plugin = {**plugin, "root": source, "plugin": source, "name": "postprocess"}
    if location == "renamed-with-comma":
        selected = source.rename(tmp_path / "my,plugin")
    elif location.startswith("renamed"):
        selected = source.rename(tmp_path / "different-directory")
    elif location == "underscore-authored":
        selected = tmp_path / "demo_local"
        adapter.init_project(selected, "demo-local", repository=REPOSITORY)
    else:
        built = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)
        selected = Path(built["plugin_root"])
        shutil.rmtree(source)
    manifest_path = selected / "plugin.yaml"
    if location == "renamed-symlink":
        manifest_path.rename(selected / "authored.yaml")
        manifest_path.symlink_to("authored.yaml")
    manifest = manifest_path.read_bytes()
    workflow_id = yaml.safe_load(manifest)["metadata"]["id"]
    fixture = selected / workflow_id
    fixture.mkdir()
    (fixture / "plugin.yaml").write_bytes(manifest)
    workspace = (selected if location.endswith("-authored") else tmp_path) / "service"
    report = adapter.serve_project(
        {**plugin, "root": selected, "plugin": selected},
        repository=REPOSITORY,
        workspace=workspace,
        port=0,
        redis_port=0,
        dry_run=True,
    )
    runtime = (
        workspace / "plugins" / selected.name
        if location == "snapshot-postprocess"
        else selected
    )
    processes = {row["name"]: row for row in report["processes"]}
    assert processes["inference_server"]["env"]["PLUGIN_DIR"] == str(
        runtime / "plugin.yaml"
    )
    for process, resolver in (
        ("prepare", "from plugin_runtime import resolve_plugin_manifest as resolve"),
        (
            "runtime_env_launcher",
            "from inference_worker import _resolve_plugin_manifest as resolve",
        ),
    ):
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                resolver + "; import json,sys; "
                "root,manifest=resolve(sys.argv[1]); "
                "print(json.dumps({'root':str(root),'id':manifest['metadata']['id']}))",
                workflow_id,
            ],
            env={
                **os.environ,
                **processes[process]["env"],
                "PYTHONPATH": str(REPOSITORY / "scripts"),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert probe.returncode == 0, probe.stderr
        discovered = json.loads(probe.stdout)
        assert discovered["id"] == workflow_id
        assert Path(discovered["root"]) == runtime
        assert (runtime / "workflow.py").read_bytes() == (
            selected / "workflow.py"
        ).read_bytes()
        assert processes[process]["env"]["PLUGIN_DIR"] == str(runtime / "plugin.yaml")
    assert (selected / "plugin.yaml").read_bytes() == manifest


def test_postprocess_result_operations_require_service(plugin, tmp_path):
    root = tmp_path / "post"
    adapter.init_project(
        root, "post", repository=REPOSITORY, pipeline_profile="postprocess"
    )
    workflow = root / "workflow.py"
    workflow.write_text(
        workflow.read_text().replace(
            'return PostprocessOutcome(payload=final_payload, status="succeeded")',
            'return {"result_ops": [{"op": "test"}], **final_payload}',
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')
    with pytest.raises(ValueError, match="postprocess result operations.*pnms serve"):
        adapter.run_project(
            {"root": root, "plugin": root},
            request,
            tmp_path / "run",
            repository=REPOSITORY,
            dev=True,
        )


def test_full_check_rejects_batching_but_prepare_only_reports_coverage(tmp_path):
    root = tmp_path / "batch"
    adapter.init_project(root, "batch", repository=REPOSITORY, pipeline_profile="batch")
    project = {"root": root, "plugin": root}
    partial = adapter.check_project(
        project, repository=REPOSITORY, through_phase="prepare"
    )
    assert partial["coverage"]["executed_phases"] == ["prepare"]
    assert partial["coverage"]["complete_workflow"] is False
    with pytest.raises(ValueError, match="batching.*pnms serve"):
        adapter.check_project(project, repository=REPOSITORY)


@pytest.mark.parametrize(
    ("workspace_kind", "source_name", "profile"),
    [
        pytest.param("default", "source", "prefetch", id="default"),
        pytest.param("internal", "source", "prefetch", id="internal"),
        pytest.param("external", "source", "prefetch", id="external"),
        pytest.param("ancestor", "source", "prefetch", id="ancestor"),
        pytest.param("ancestor", "plugins", "postprocess", id="ancestor-plugins"),
        pytest.param("ancestor", "Plugins", "postprocess", id="ancestor-Plugins"),
    ],
)
def test_serve_dev_copies_authored_plugin_without_generated_files(
    tmp_path, workspace_kind, source_name, profile
):
    source = tmp_path / source_name
    adapter.init_project(
        source, source_name, repository=REPOSITORY, pipeline_profile=profile
    )
    generated = source / ".pnms/builds/prior"
    generated.mkdir(parents=True)
    (generated / "build.json").write_text("prior generated build")
    venv.EnvBuilder().create(source / ".venv-cpu")
    dotenv = "PNMS_FAKE_CREDENTIAL=dev-staging-sentinel\n"
    (source / ".env").write_text(dotenv)
    marker = tmp_path / "prepare-entrypoint.txt"
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + "\nfrom pathlib import Path\n"
        + f'assert Path(__file__).with_name(".env").read_text() == {dotenv!r}\n'
        + "\ndef prepare(request, ctx):\n"
        + f"    Path({str(marker)!r}).write_text(__file__)\n"
        + "    return ScaffoldWorkflow().prepare(request, ctx)\n"
    )
    workspace = {
        "default": None,
        "internal": source / "service-output",
        "external": tmp_path / "service",
        "ancestor": tmp_path,
    }[workspace_kind]
    project = {"root": source, "plugin": source}
    report = adapter.serve_project(
        project, repository=REPOSITORY, workspace=workspace, dry_run=True
    )
    runtime = next(
        Path(process["env"]["PLUGIN_DIR"]).parent
        for process in report["processes"]
        if process["name"] == "inference_server"
    )
    assert runtime.is_relative_to(Path(report["workspace"]))
    if workspace_kind == "ancestor":
        assert not runtime.is_relative_to(source)
    if source_name.lower() == "plugins":
        snapshot = tmp_path / "source" / source.name
        assert (snapshot / "workflow.py").is_file()
        assert not runtime.is_relative_to(snapshot)
    assert Path(marker.read_text()) == workflow
    assert (runtime / "workflow.py").read_bytes() == workflow.read_bytes()
    assert (runtime / ".env").read_text() == (source / ".env").read_text() == dotenv
    assert not (runtime / ".pnms").exists()
    assert not (runtime / ".venv-cpu").exists()
    assert not (source / source.name).exists()


@pytest.mark.parametrize(
    "relative_workspace", ["service-output", "assets/service-output"]
)
def test_serve_custom_workspace_copies_source_without_recursive_service_output(
    postprocess_plugin, relative_workspace
):
    source = Path(postprocess_plugin["plugin"])
    assets = source / "assets"
    assets.mkdir()
    (assets / "factor.json").write_bytes(b"3")
    original = {
        path.relative_to(source): path.read_bytes()
        for path in source.rglob("*")
        if path.is_file()
    }
    workspace = source / relative_workspace
    workspace.mkdir(parents=True)
    prior_output = workspace / "prior.log"
    prior_output.write_bytes(b"prior service output")
    report = adapter.serve_project(
        postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
    )
    runtime = workspace / "plugins" / source.name
    assert report["status"] == "planned"
    assert report["workspace"] == str(workspace)
    assert not (runtime / relative_workspace).exists()
    assert prior_output.read_bytes() == b"prior service output"
    assert all(
        (runtime / name).read_bytes() == content
        for name, content in original.items()
        if name != Path("plugin.yaml")
    )
    assert all(
        (source / name).read_bytes() == content for name, content in original.items()
    )


@pytest.mark.parametrize(
    "relative_workspace", ["service-output", "assets/service-output"]
)
def test_serve_reuses_custom_workspace_without_overwriting_previous_snapshot(
    postprocess_plugin, relative_workspace
):
    source = Path(postprocess_plugin["plugin"])
    workspace = source / relative_workspace
    workspace.mkdir(parents=True)
    prior_output = workspace / "prior.log"
    prior_output.write_bytes(b"prior service output")
    workflow = source / "workflow.py"
    original_workflow = workflow.read_bytes()
    first = adapter.serve_project(
        postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
    )
    updated_workflow = original_workflow + b"\n# edited between service sessions\n"
    workflow.write_bytes(updated_workflow)
    second = adapter.serve_project(
        postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
    )

    staged = workspace / "source" / source.name
    first_runtime, second_runtime = (
        Path(process["env"]["PLUGIN_DIR"]).parent
        for report in (first, second)
        for process in report["processes"]
        if process["name"] == "inference_server"
    )
    assert first_runtime == workspace / "plugins" / source.name
    assert second_runtime != first_runtime
    assert (staged / "workflow.py").read_bytes() == original_workflow
    assert (first_runtime / "workflow.py").read_bytes() == original_workflow
    assert (second_runtime / "workflow.py").read_bytes() == updated_workflow
    assert not (second_runtime / relative_workspace).exists()
    assert workflow.read_bytes() == updated_workflow
    assert prior_output.read_bytes() == b"prior service output"


@pytest.mark.parametrize("link_in_workspace", [False, True])
def test_serve_custom_workspace_validates_symlinks_only_in_copied_source(
    postprocess_plugin, tmp_path, link_in_workspace
):
    source = Path(postprocess_plugin["plugin"])
    workspace = source / "assets/service-output"
    workspace.mkdir(parents=True)
    target = tmp_path / "outside.txt"
    target.write_text("external content")
    link = (workspace if link_in_workspace else workspace.parent) / "shortcut"
    link.symlink_to(target)
    if link_in_workspace:
        report = adapter.serve_project(
            postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
        )
        assert report["status"] == "planned"
        assert link.is_symlink()
        assert not (
            workspace / "source" / source.name / "assets/service-output"
        ).exists()
    else:
        with pytest.raises(ValueError, match="symlink"):
            adapter.serve_project(
                postprocess_plugin,
                repository=REPOSITORY,
                workspace=workspace,
                dry_run=True,
            )
        assert not (workspace / "source").exists()


@pytest.mark.parametrize("escapes_workspace", [False, True])
def test_serve_staging_alias_stays_inside_workspace(
    postprocess_plugin, escapes_workspace
):
    source = Path(postprocess_plugin["plugin"])
    workflow = (source / "workflow.py").read_bytes()
    workspace = source / "service-output"
    workspace.mkdir()
    target = source / "assets" if escapes_workspace else workspace / "snapshots"
    target.mkdir()
    staging_alias = workspace / "source"
    staging_alias.symlink_to(target, target_is_directory=True)
    if escapes_workspace:
        with pytest.raises(ValueError, match="staging.*workspace"):
            adapter.serve_project(
                postprocess_plugin,
                repository=REPOSITORY,
                workspace=workspace,
                dry_run=True,
            )
        assert not list(target.iterdir())
    else:
        report = adapter.serve_project(
            postprocess_plugin, repository=REPOSITORY, workspace=workspace, dry_run=True
        )
        assert report["status"] == "planned"
        assert (target / source.name / "workflow.py").read_bytes() == workflow
    assert staging_alias.is_symlink()
    assert (source / "workflow.py").read_bytes() == workflow


def test_serve_rejects_plugin_directory_workspace_before_copying(plugin, monkeypatch):
    source = Path(plugin["plugin"])
    existing_source = source / "source"
    existing_source.mkdir()
    monkeypatch.setattr(
        adapter, "_invoke", lambda *args, **kwargs: pytest.fail("invoked")
    )
    recursion_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(90)
        with pytest.raises(ValueError, match="workspace.*plugin directory"):
            adapter.serve_project(
                plugin, repository=REPOSITORY, workspace=source, dry_run=True
            )
    finally:
        sys.setrecursionlimit(recursion_limit)
    assert not list(existing_source.iterdir())


def test_declared_python_environment_is_used_for_plugin_checks(
    plugin, tmp_path, monkeypatch
):
    selected = tmp_path / "chosen-python"
    selected = python_executable(
        selected,
        f"import os,sys\nos.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n",
    )
    commands = []
    original = subprocess.run

    def record(argv, **kwargs):
        commands.append(argv)
        return original(argv, **kwargs)

    monkeypatch.setattr(adapter.subprocess, "run", record)
    adapter.check_project(
        {**plugin, "build": {"python": str(selected)}},
        repository=REPOSITORY,
        config_only=True,
    )
    assert commands[0][0] == str(selected)


def test_failed_python_result_is_not_reported_as_a_successful_check(plugin, tmp_path):
    workflow = Path(plugin["plugin"]) / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + '\n\ndef execute(ctx):\n    return {"status": "failed", "value": 7, "doubled": 14}\n'
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    report = adapter.run_project(
        plugin, request, tmp_path / "run", repository=REPOSITORY, dev=True
    )
    assert report["status"] == "failed"
    assert report.get("_exit_code", 0) != 0
    checked = adapter.check_project(plugin, repository=REPOSITORY)
    assert checked["status"] == "failed"
    assert checked.get("_exit_code", 0) != 0


def test_built_python_run_reads_snapshot_relative_assets(plugin, tmp_path):
    source = Path(plugin["plugin"])
    (source / "factor.json").write_text("2")
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + '\n\ndef execute(ctx):\n    import json\n    from pathlib import Path\n    value = ctx["parameters"]["value"]\n    return {"value": value, "doubled": value * json.loads(Path("factor.json").read_text())}\n'
    )
    built = adapter.build_project(plugin, tmp_path / "build", repository=REPOSITORY)
    (source / "factor.json").write_text("3")
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    normal = adapter.run_project(
        {**plugin, "plugin": Path(built["plugin_root"])},
        request,
        tmp_path / "normal",
        repository=REPOSITORY,
    )
    dev = adapter.run_project(
        plugin, request, tmp_path / "dev", repository=REPOSITORY, dev=True
    )
    assert normal["result"]["doubled"] == 14
    assert dev["result"]["doubled"] == 21


@pytest.fixture
def multipart_plugin(plugin, tmp_path):
    source = Path(plugin["plugin"])
    marker = tmp_path / "multipart-hooks-called"
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_type": "multipart/form-data",
        "form_schema_inline": {
            "type": "object",
            "required": ["note"],
            "properties": {"note": {"type": "string"}},
            "additionalProperties": False,
        },
        "files": [
            {
                "name": "sample",
                "required": True,
                "media_types": ["application/octet-stream"],
                "max_size_mb": 1,
            },
            {
                "name": "optional",
                "required": False,
                "media_types": ["text/plain"],
                "max_size_mb": 1,
            },
        ],
    }
    manifest.setdefault("outputs", {}).pop("result_schema", None)
    manifest["outputs"]["result_schema_inline"] = {"type": "object"}
    manifest_path.write_text(yaml.safe_dump(manifest))
    (source / "workflow.py").write_text(
        "from pathlib import Path\n"
        "def prepare(ctx):\n"
        f"    Path({str(marker)!r}).write_text('prepare invoked')\n"
        "    return {}\n"
        "def execute(ctx):\n"
        "    uploads = {\n"
        "        item['field_name']: item['sha256']\n"
        "        for item in ctx['request']['input_artifacts']\n"
        "    }\n"
        "    return {'status': 'succeeded', 'note': ctx['parameters'].get('note'),\n"
        "            'uploads': uploads}\n"
    )
    (source / "sample.bin").write_bytes(b"sample bytes")
    (source / "optional.txt").write_text("optional upload")
    (source / "examples/default_request.multipart.json").write_text(
        json.dumps(
            {"form_fields": {"note": "example"}, "files": {"sample": "sample.bin"}}
        )
    )
    return plugin, marker


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize(
    "violation,diagnostic",
    [
        ("form-schema", "note|schema|required"),
        ("missing-file", "required.*sample|sample.*required"),
        ("unknown-file", "unknown|unexpected"),
        ("media-type", "media.type"),
        ("oversized", "max_size|size|limit"),
        ("zero-limit", "max_size|size|limit"),
    ],
)
def test_multipart_run_rejects_invalid_contract_before_hooks(
    multipart_plugin, tmp_path, frozen, violation, diagnostic
):
    project, marker = multipart_plugin
    if violation == "zero-limit":
        plugin_root = Path(project["plugin"])
        manifest_path = plugin_root / "plugin.yaml"
        manifest = yaml.safe_load(manifest_path.read_text())
        manifest["ingress"]["files"][0]["max_size_mb"] = 0
        manifest_path.write_text(yaml.safe_dump(manifest))
        # The frozen build validates its stored example before the external upload.
        (plugin_root / "sample.bin").write_bytes(b"")
    if frozen:
        built = adapter.build_project(
            project, tmp_path / "build", repository=REPOSITORY
        )
        project = {**project, "plugin": Path(built["plugin_root"])}
    request = tmp_path / "request.json"
    upload = tmp_path / "sample.bin"
    upload.write_bytes(b"sample bytes")
    body = {"form_fields": {"note": "accepted form"}, "files": {"sample": upload.name}}
    if violation == "form-schema":
        body["form_fields"] = {}
    elif violation == "missing-file":
        body["files"] = {}
    elif violation == "unknown-file":
        body["files"]["unknown"] = upload.name
    elif violation == "media-type":
        upload = upload.rename(tmp_path / "sample.png")
        body["files"]["sample"] = upload.name
    elif violation == "oversized":
        upload.write_bytes(b"x" * (1024 * 1024 + 1))
    request.write_text(json.dumps(body))
    assert not marker.exists(), "plugin snapshot validation must not invoke hooks"

    with pytest.raises(ValueError, match=diagnostic):
        adapter.run_project(
            project, request, tmp_path / "run", repository=REPOSITORY, dev=not frozen
        )

    assert not marker.exists(), "invalid multipart requests must not invoke user hooks"


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_multipart_run_accepts_declared_optional_uploads_and_relative_paths(
    multipart_plugin, tmp_path, frozen, optional
):
    project, marker = multipart_plugin
    if frozen:
        built = adapter.build_project(
            project, tmp_path / "build", repository=REPOSITORY
        )
        project = {**project, "plugin": Path(built["plugin_root"])}
    # The required upload resolves beside the external request. The optional
    # upload resolves from the selected plugin source or frozen snapshot.
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"request relative upload")
    files = {"sample": sample.name}
    uploads = {"sample": sample}
    if optional:
        files["optional"] = "optional.txt"
        uploads["optional"] = Path(project["plugin"]) / "optional.txt"
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"form_fields": {"note": "accepted form"}, "files": files})
    )

    report = adapter.run_project(
        project, request, tmp_path / "run", repository=REPOSITORY, dev=not frozen
    )

    assert report["status"] == "succeeded"
    assert report["result"]["note"] == "accepted form"
    assert report["result"]["uploads"] == {
        field: hashlib.sha256(path.read_bytes()).hexdigest()
        for field, path in uploads.items()
    }
    assert marker.read_text() == "prepare invoked"
