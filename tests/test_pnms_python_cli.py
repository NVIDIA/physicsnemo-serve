"""CPU subprocess components for the public CLI's existing Python contracts.

These checks execute Python hooks, never HTTP/queue acceptance or GPU tests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import py_compile
import shutil
import socket
import subprocess
import sys
import sysconfig
import textwrap
import venv

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[1]
FORBIDDEN_TOOLS = ("docker", "tsh", "lep", "nvidia-smi", "nvcc", "pnms-model-builder")


def executable(path, program):
    if sys.platform == "win32":
        # Use pip's native launcher so CreateProcess can resolve the bare tool name.
        from pip._vendor.distlib.scripts import ScriptMaker

        sources = path.parent / ".launcher-sources"
        sources.mkdir(exist_ok=True)
        (sources / path.name).write_text("#!python\n" + program, encoding="utf-8")
        maker = ScriptMaker(str(sources), str(path.parent))
        maker.executable = sys.executable
        [launcher] = maker.make(path.name)
        return Path(launcher)
    path.write_text(f"#!{sys.executable}\n" + program, encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture
def environment(tmp_path):
    binaries = tmp_path / "forbidden-tools"
    binaries.mkdir()
    marker = tmp_path / "unexpected-tool.txt"
    for name in FORBIDDEN_TOOLS:
        executable(
            binaries / name,
            f"from pathlib import Path\nPath({str(marker)!r}).write_text({name!r})\nraise SystemExit(97)\n",
        )
    guard = tmp_path / "subprocess-guard"
    guard.mkdir()
    # Windows may search System32 before PATH. Intercept in Python before launch.
    (guard / "sitecustomize.py").write_text(
        textwrap.dedent(
            f"""\
            import os
            from pathlib import Path
            import sys

            def guard(event, arguments):
                if event != "subprocess.Popen":
                    return
                program, argv, *_ = arguments
                if program is None:
                    if isinstance(argv, (str, bytes)):
                        command = os.fsdecode(argv).lstrip()
                        if command.startswith('"'):
                            program = command[1:].split('"', 1)[0]
                        else:
                            program = command.split(maxsplit=1)[0] if command else ""
                    elif isinstance(argv, (list, tuple)) and argv:
                        program = argv[0]
                if not isinstance(program, (str, bytes, os.PathLike)):
                    return
                name = os.fsdecode(program).replace("\\\\", "/").rsplit("/", 1)[-1].casefold()
                if name.endswith(".exe"):
                    name = name[:-4]
                if name in {FORBIDDEN_TOOLS!r}:
                    Path({str(marker)!r}).write_text(name, encoding="utf-8")
                    os._exit(97)

            sys.addaudithook(guard)
            """
        ),
        encoding="utf-8",
    )
    return {
        **os.environ,
        "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
        "PYTHONPATH": str(guard) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PNMS_FORBIDDEN_TOOL_MARKER": str(marker),
    }


@pytest.mark.parametrize("tool", FORBIDDEN_TOOLS)
def test_forbidden_tool_sentinels_execute_real_programs(environment, tool):
    binaries = Path(environment["PATH"].split(os.pathsep, 1)[0])
    program = binaries / (f"{tool}.exe" if sys.platform == "win32" else tool)
    result = subprocess.run(
        [str(program)],
        # Prove the native launcher works independently of the Python audit hook.
        env={**environment, "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 97, result.stderr or result.stdout
    assert Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).read_text() == tool


@pytest.mark.parametrize("tool", FORBIDDEN_TOOLS)
def test_forbidden_tool_guard_intercepts_bare_subprocess_lookup(environment, tool):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import subprocess, sys; raise SystemExit(subprocess.call([sys.argv[1]]))",
            tool,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 97, result.stderr or result.stdout
    assert Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).read_text() == tool


@pytest.mark.parametrize("tool", FORBIDDEN_TOOLS)
@pytest.mark.parametrize("launch", ["argv", "executable"])
def test_forbidden_tool_guard_intercepts_resolved_executables(
    tmp_path, environment, tool, launch
):
    resolved = tmp_path / "system tools"
    resolved.mkdir()
    program = executable(resolved / tool, "raise SystemExit(0)\n")
    command = (
        "subprocess.call([sys.argv[1]])"
        if launch == "argv"
        else "subprocess.call(['harmless-argv-alias'], executable=sys.argv[1])"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import subprocess, sys; raise SystemExit({command})",
            str(program),
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 97, result.stderr or result.stdout
    assert Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).read_text() == tool


def cli(*arguments, cwd, environment):
    return subprocess.run(
        [sys.executable, str(REPOSITORY / "pnms"), *map(str, arguments)],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )


def succeeded(result):
    assert result.returncode == 0, result.stderr or result.stdout
    return json.loads(result.stdout)


def legacy_init(path, environment, *arguments):
    result = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY / "scripts/plugin_dev.py"),
            "init",
            str(path),
            *arguments,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    succeeded(result)


def test_new_python_public_workflow_is_local_and_uses_requested_input(
    tmp_path, environment
):
    source = tmp_path / "new-python"
    initialized = succeeded(
        cli(
            "init", source, "--runtime", "python", cwd=tmp_path, environment=environment
        )
    )
    assert initialized["runtime_profile"] == "python-test"
    assert (source / "plugin.yaml").is_file()
    assert not (source / "pnms.yaml").exists()
    request = source / "examples/request.json"
    request.write_text('{"value": 19}')
    checked = succeeded(
        cli("check", "--config-only", cwd=source, environment=environment)
    )
    assert checked["status"] == "valid"
    assert checked["coverage"]["executed_phases"] == []
    built = succeeded(
        cli("build", "--environment", "local", cwd=source, environment=environment)
    )
    assert built["runtime"] == "python"
    assert "models" not in built
    assert built["checks"]["http"] == "not_run"
    assert built["checks"]["model"] == "not_run"
    result = succeeded(
        cli("run", "--input", request, cwd=source, environment=environment)
    )
    assert result["result"]["doubled"] == 38
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize("command", ["check", "run", "build"])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("next", "unknown-stage", "references unknown next stage 'unknown-stage'"),
        ("next", " ", "pipeline.stages[].next must not be empty"),
        (
            "operations",
            {"default": "run", "allowed": []},
            "ingress.operations.allowed must contain at least one operation",
        ),
        (
            "operations",
            {"default": "run", "allowed": ["refine"]},
            "default operation 'run' must be present in ingress.operations.allowed",
        ),
        (
            "operations",
            {"default": "run", "allowed": ["run", " "]},
            "ingress.operations.allowed[] must not be empty",
        ),
        (
            "operations",
            {"default": 42, "allowed": [42]},
            "ingress.operations.default must be a non-empty string",
        ),
        (
            "operations",
            {"default": " ", "allowed": ["run"]},
            "ingress.operations.default must be a non-empty string",
        ),
        (
            "operations",
            {"default": "run", "allowed": ["run", True]},
            "ingress.operations.allowed[] must be a string",
        ),
        (
            "operations",
            {"default": "run", "allowed": ["run", ["refine"]]},
            "ingress.operations.allowed[] must be a string",
        ),
        ("id", 42, "pipeline.stages[].id must be a non-empty string"),
        ("id", " ", "pipeline.stages[].id must be a non-empty string"),
        ("id", "execute", "duplicate pipeline stage id 'execute'"),
        ("next", True, "pipeline.stages[].next must be a string or null"),
        ("next", ["execute"], "pipeline.stages[].next must be a string or null"),
        ("queue", "on", "Quote the queue in pipeline stage 'prepare'"),
    ],
    ids=[
        "unknown-next",
        "blank-next",
        "empty-allowed",
        "missing-default",
        "blank-operation",
        "numeric-default",
        "blank-default",
        "boolean-allowed",
        "array-allowed",
        "numeric-stage-id",
        "blank-stage-id",
        "duplicate-stage-id",
        "boolean-next",
        "array-next",
        "boolean-queue",
    ],
)
def test_python_cli_rejects_invalid_authored_manifest(
    tmp_path, environment, command, field, value, message
):
    source = tmp_path / "invalid-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    if field in {"id", "next", "queue"}:
        authored["pipeline"] = {
            "stages": [
                {
                    "id": "prepare",
                    "phase": "prepare",
                    "handler": "plugin_phase",
                    "queue": "prepare",
                },
                {
                    "id": "execute",
                    "phase": "execute",
                    "handler": "plugin_phase",
                    "queue": "execute.python.test",
                },
                {
                    "id": "results",
                    "phase": "results",
                    "handler": "persist_results",
                    "queue": "results",
                },
            ],
        }
        authored["pipeline"]["stages"][0][field] = (
            "QUEUE_PLACEHOLDER" if field == "queue" else value
        )
    else:
        authored["ingress"] = {field: value}
    document = yaml.safe_dump(authored)
    if field == "queue":
        document = document.replace("QUEUE_PLACEHOLDER", value)
    path.write_text(document)
    request = source / "examples/request.json"
    operation = "refine" if field == "operations" else "run"
    request.write_text(json.dumps({"operation": operation, "value": 19}))
    arguments = {
        "check": ("--config-only",),
        "run": ("--dev", "--input", request),
        "build": (),
    }
    result = cli(command, *arguments[command], cwd=source, environment=environment)

    assert result.returncode != 0
    assert message in result.stderr


@pytest.mark.parametrize("command", ["check", "run", "build", "serve"])
def test_python_cli_rejects_manifest_yaml_merge(
    tmp_path, environment, monkeypatch, capsys, command
):
    source = tmp_path / "merge-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    profile = authored.pop("pipeline")["profile"]
    path.write_text(
        yaml.safe_dump(authored) + f"pipeline: {{<<: {{profile: {profile}}}}}\n"
    )
    request = source / "examples/request.json"
    request.write_text(json.dumps({"value": 19}))

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    from pnms_app import cli as app_cli, python

    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    arguments = {
        "check": ("--config-only",),
        "run": ("--dev", "--input", str(request)),
        "build": (),
        "serve": ("--dev", "--output", str(tmp_path / "serve")),
    }
    status = app_cli.main(
        [command, str(source), *arguments[command], "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert status == 2, captured.err
    assert "Spell out the merged fields" in captured.err


def test_python_cli_accepts_quoted_yaml_merge_spelling_and_ordinary_alias(
    tmp_path, environment
):
    source = tmp_path / "literal-yaml"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    authored.pop("ingress", None)
    path.write_text(
        yaml.safe_dump(authored) + "ingress:\n  json_schema_inline:\n    properties:\n"
        '      "<<": &value { const: 2026-12-07 }\n'
        "      alias: *value\n"
        "      sample: { const: 1e-7 }\n"
    )
    request = source / "examples/request.json"
    payload = {"value": 7, "<<": "2026-12-07", "alias": "2026-12-07", "sample": 1e-7}
    request.write_text(json.dumps(payload))
    arguments = ("run", "--dev", "--input", request)
    response = succeeded(cli(*arguments, cwd=source, environment=environment))
    assert response["result"]["doubled"] == 14

    payload["<<"] = "tomorrow"
    request.write_text(json.dumps(payload))
    result = cli(*arguments, cwd=source, environment=environment)
    assert result.returncode == 2
    assert "Request does not conform to schema at '<<'" in result.stderr


@pytest.mark.parametrize("phase", ["prepare", "execute", "results"])
@pytest.mark.parametrize("queue", [None, "", "  "], ids=["missing", "empty", "blank"])
def test_python_cli_requires_queues_in_explicit_pipeline(
    tmp_path, environment, phase, queue
):
    source = tmp_path / "authored-queues"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    stages = [
        {
            "id": "execute",
            "phase": "execute",
            "handler": "plugin_phase",
            "queue": "execute.python.test",
            "next": "results",
        },
        {
            "id": "results",
            "phase": "results",
            "handler": "persist_results",
            "queue": "results",
        },
    ]
    if phase == "prepare":
        stages.insert(
            0,
            {
                "id": "prepare",
                "phase": "prepare",
                "handler": "plugin_phase",
                "queue": "prepare",
                "next": "execute",
            },
        )
    authored["pipeline"] = {"stages": stages}
    valid = yaml.safe_dump(authored)
    stage = next(stage for stage in stages if stage["phase"] == phase)
    if queue is None:
        del stage["queue"]
    else:
        stage["queue"] = queue
    path.write_text(yaml.safe_dump(authored))

    checked = cli("check", "--config-only", cwd=source, environment=environment)
    built = cli("build", cwd=source, environment=environment)
    for result in (checked, built):
        assert result.returncode == 2, result.stdout or result.stderr
        assert f"Pipeline stage {phase!r} requires a non-empty queue" in result.stderr

    path.write_text(valid)
    checked = succeeded(
        cli("check", "--config-only", cwd=source, environment=environment)
    )
    assert checked["status"] == "valid"
    built = succeeded(cli("build", cwd=source, environment=environment))
    assert built["status"] == "complete"


@pytest.mark.parametrize(
    ("stage_name", "operation"),
    [("on", "run"), ("012", "run"), ("execute", "yes"), ("execute", "2026-12-06")],
)
@pytest.mark.parametrize(
    "quote_reference", [False, True], ids=["plain-reference", "quoted-reference"]
)
def test_python_cli_accepts_mixed_quoted_manifest_names(
    tmp_path, environment, stage_name, operation, quote_reference
):
    source = tmp_path / "yaml-names"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    authored.pop("pipeline")
    stage_id = stage_name if quote_reference else json.dumps(stage_name)
    stage_next = json.dumps(stage_name) if quote_reference else stage_name
    default = operation if quote_reference else json.dumps(operation)
    allowed = json.dumps(operation) if quote_reference else operation
    path.write_text(
        yaml.safe_dump(authored)
        + textwrap.dedent(
            f"""\
            pipeline:
              stages:
                - {{id: prepare, phase: prepare, handler: plugin_phase, queue: prepare, next: {stage_next}}}
                - {{id: {stage_id}, phase: execute, handler: plugin_phase, queue: execute.python.test}}
                - {{id: results, phase: results, handler: persist_results, queue: results}}
            ingress:
              operations: {{default: {default}, allowed: [{allowed}]}}
            """
        )
    )
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\ndef execute(ctx):\n"
            '    return {"doubled": 38, "operation": ctx["operation"]}\n'
        )
    request = source / "examples/request.json"
    request.write_text('{"value": 19}')

    assert (
        succeeded(cli("check", "--config-only", cwd=source, environment=environment))[
            "status"
        ]
        == "valid"
    )
    result = succeeded(
        cli("run", "--dev", "--input", request, cwd=source, environment=environment)
    )
    assert result["result"]["operation"] == operation


@pytest.mark.parametrize(
    ("ingress", "expected"),
    [
        ("operation: on", "on"),
        ("operation: 012", "012"),
        ("operation: 2026-12-06", "2026-12-06"),
        ("operation: true", None),
        ("operation: false", None),
        ("operation: 42", None),
        ("operations: on\n  operation: on", None),
    ],
)
def test_python_run_normalizes_singular_operation_alias(
    tmp_path, environment, ingress, expected
):
    source = tmp_path / "operation-alias"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    authored.pop("ingress", None)
    path.write_text(yaml.safe_dump(authored) + f"ingress:\n  {ingress}\n")
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            '\n\ndef execute(ctx):\n    return {"operation": ctx["operation"]}\n'
        )
    request = source / "examples/request.json"
    request.write_text('{"value": 19}')

    result = cli(
        "run", "--dev", "--input", request, cwd=source, environment=environment
    )

    if expected is None:
        assert result.returncode != 0
        assert "ingress.operations must be an object" in result.stderr
    else:
        assert succeeded(result)["result"]["operation"] == expected


@pytest.mark.parametrize("queue", ["2026-12-06", "2026-12-06 12:34:56.070Z"])
def test_python_run_preserves_authored_queue_name(tmp_path, environment, queue):
    source = tmp_path / "yaml-queue"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    authored = yaml.safe_load(path.read_text())
    authored.pop("pipeline")
    path.write_text(
        yaml.safe_dump(authored)
        + textwrap.dedent(
            f"""\
            pipeline:
              stages:
                - {{id: prepare, phase: prepare, handler: plugin_phase, queue: {queue}}}
                - {{id: execute, phase: execute, handler: plugin_phase, queue: execute.python.test}}
                - {{id: results, phase: results, handler: persist_results, queue: results}}
            """
        )
    )
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\ndef prepare(ctx):\n"
            "    return {}\n"
            "\n\ndef execute(ctx):\n"
            '    return {"queue": ctx["stage_context"]["pipeline"][0]["queue"]}\n'
        )
    request = source / "examples/request.json"
    request.write_text('{"value": 19}')

    result = succeeded(
        cli("run", "--dev", "--input", request, cwd=source, environment=environment)
    )

    assert result["result"]["queue"] == queue


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks require privileges")
def test_python_build_records_only_selected_plugin_and_application_inputs(
    tmp_path, environment
):
    source = tmp_path / "application"
    source.mkdir()
    plugin = source / "plugin"
    succeeded(cli("init", plugin, cwd=source, environment=environment))
    (source / "pnms.yaml").write_text(
        "schema_version: 1\nname: application\nruntime: python\nplugin: plugin\n"
    )
    outside = tmp_path / "outside.txt"
    outside.write_text("outside content")
    unrelated = source / "other-component"
    unrelated.mkdir()
    (unrelated / "data.txt").symlink_to(outside)
    (unrelated / "config.txt").write_text("unrelated content")

    checked = succeeded(
        cli("check", "--config-only", cwd=source, environment=environment)
    )
    assert checked["status"] == "valid"

    built = succeeded(cli("build", cwd=source, environment=environment))
    inputs = {entry["path"]: entry for entry in built["inputs"]}
    assert "pnms.yaml" in inputs
    assert "plugin/plugin.yaml" in inputs
    assert not any(path.startswith("other-component/") for path in inputs)
    workflow = next(
        entry for entry in built["python"]["files"] if entry["path"] == "workflow.py"
    )
    assert inputs["plugin/workflow.py"] == {
        "path": "plugin/workflow.py",
        "sha256": workflow["sha256"],
        "size_bytes": workflow["size_bytes"],
    }

    request = tmp_path / "request.json"
    request.write_text('{"value": 21}')
    run = succeeded(cli("run", "--input", request, cwd=source, environment=environment))
    assert run["result"]["doubled"] == 42


@pytest.mark.parametrize("venv_name", ["venv", ".venv-cpu"])
@pytest.mark.parametrize(
    "symlinks",
    [
        pytest.param(False, id="copies"),
        pytest.param(
            True,
            id="symlinks",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="venv symlinks require privileges"
            ),
        ),
    ],
)
def test_python_build_uses_in_tree_venv_without_freezing_it(
    tmp_path, environment, symlinks, venv_name
):
    source = tmp_path / "in-tree-venv"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    fixture = source / ".venv-fixture/pyvenv.cfg"
    fixture.parent.mkdir()
    fixture.write_text("authored test fixture")
    selected = source / venv_name
    venv.EnvBuilder(symlinks=symlinks).create(selected)
    python = selected / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    # Reuse the test runner's dependencies without installing packages into the venv.
    environment["PYTHONPATH"] = os.pathsep.join(
        [environment["PYTHONPATH"], sysconfig.get_path("purelib")]
    )
    if not symlinks and sys.platform == "darwin":
        # Standalone Python builds can load libpython relative to the executable.
        environment["DYLD_LIBRARY_PATH"] = os.pathsep.join(
            [
                str(Path(sys.base_prefix) / "lib"),
                environment.get("DYLD_LIBRARY_PATH", ""),
            ]
        )
    checked = succeeded(
        cli(
            "check",
            "--config-only",
            "--python",
            python,
            cwd=source,
            environment=environment,
        )
    )
    assert checked["status"] == "valid"

    built = succeeded(
        cli("build", "--python", python, cwd=source, environment=environment)
    )
    assert Path(built["environment"]["python_executable"]) == python
    snapshot = Path(built["root"]) / built["python"]["plugin_root"]
    assert (snapshot / "workflow.py").read_bytes() == (
        source / "workflow.py"
    ).read_bytes()
    assert not (snapshot / venv_name).exists()
    assert (snapshot / fixture.relative_to(source)).read_text() == fixture.read_text()
    for inventory in (built["inputs"], built["python"]["files"]):
        assert all(Path(item["path"]).parts[:1] != (venv_name,) for item in inventory)
        assert any(
            item["path"] == fixture.relative_to(source).as_posix() for item in inventory
        )
    assert str(selected) not in (source / "pnms.lock").read_text()
    request = tmp_path / "request.json"
    request.write_text('{"value": 21}')
    run = succeeded(cli("run", "--input", request, cwd=source, environment=environment))
    assert run["result"]["doubled"] == 42


def test_existing_plugin_preserves_files_and_frozen_run_while_dev_sees_edits(
    tmp_path, environment
):
    source = tmp_path / "legacy-python"
    legacy_init(source, environment)
    originals = {
        path: path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    built = succeeded(cli("build", source, cwd=tmp_path, environment=environment))
    receipt = Path(built["root"]) / "build.json"
    receipt_bytes = receipt.read_bytes()
    assert all(path.read_bytes() == content for path, content in originals.items())
    assert not (source / "pnms.yaml").exists()
    workflow = source / "workflow.py"
    workflow.write_text(workflow.read_text().replace("value * 2", "value * 3"))
    dev = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )
    normal = succeeded(
        cli("run", source, "--input", request, cwd=tmp_path, environment=environment)
    )
    assert dev["result"]["doubled"] == 21
    assert normal["result"]["doubled"] == 14
    assert receipt.read_bytes() == receipt_bytes


@pytest.mark.parametrize("name", ["_affine", "-affine"])
def test_adopted_python_workflow_keeps_id_in_check_build_and_run(
    tmp_path, environment, name
):
    source = tmp_path / "legacy-python"
    legacy_init(source, environment)
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["metadata"]["id"] = name
    manifest_path.write_text(yaml.safe_dump(manifest))
    authored_manifest = manifest_path.read_bytes()

    checked = succeeded(
        cli("check", "--config-only", cwd=source, environment=environment)
    )
    assert (checked["status"], checked["workflow_id"]) == ("valid", name)

    built = succeeded(cli("build", cwd=source, environment=environment))
    build_root = Path(built["root"])
    receipt = json.loads((build_root / "build.json").read_text())
    assert built["name"] == receipt["name"] == receipt["application"]["name"] == name
    snapshot = build_root / receipt["python"]["plugin_root"] / "plugin.yaml"
    assert yaml.safe_load(snapshot.read_text())["metadata"]["id"] == name
    assert manifest_path.read_bytes() == authored_manifest
    assert not (source / "pnms.yaml").exists()

    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    result = succeeded(
        cli("run", "--input", request, cwd=source, environment=environment)
    )
    assert result["result"]["doubled"] == 14


def test_adopted_python_workflow_keeps_long_generated_id(tmp_path, environment):
    name = "p" * 129
    source = tmp_path / name
    legacy_init(source, environment)

    checked = succeeded(
        cli("check", "--config-only", cwd=source, environment=environment)
    )

    assert checked["workflow_id"] == name
    assert (
        yaml.safe_load((source / "plugin.yaml").read_text())["metadata"]["id"] == name
    )


@pytest.mark.parametrize("runtime", ["python", "cpp"])
@pytest.mark.parametrize("name", ["_affine", "-affine"])
def test_pnms_descriptor_requires_alphanumeric_application_name_start(
    tmp_path, environment, name, runtime
):
    (tmp_path / "pnms.yaml").write_text(
        f"schema_version: 1\nname: {name}\nruntime: {runtime}\n"
    )

    rejected = cli("check", "--config-only", cwd=tmp_path, environment=environment)

    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert "name must be a simple application identifier" in rejected.stderr


@pytest.mark.parametrize("name", ["_affine/other", r"_affine\other", ".."])
def test_adopted_python_workflow_id_cannot_be_a_path(tmp_path, environment, name):
    source = tmp_path / "legacy-python"
    legacy_init(source, environment)
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["metadata"]["id"] = name
    manifest_path.write_text(yaml.safe_dump(manifest))

    rejected = cli("check", "--config-only", cwd=source, environment=environment)

    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert "name must be a simple application identifier" in rejected.stderr


def test_dev_execution_does_not_require_or_publish_a_build(tmp_path, environment):
    source = tmp_path / "developer-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    request = tmp_path / "request.json"
    request.write_text('{"value": 8}')
    dev = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert dev["result"]["doubled"] == 16
    assert not (source / ".pnms/last-build.json").exists()
    normal = cli(
        "run", source, "--input", request, cwd=tmp_path, environment=environment
    )
    assert normal.returncode != 0
    assert "pnms build" in normal.stderr


def test_dev_run_reads_workflow_source_despite_stale_timestamp_bytecode(
    tmp_path, environment
):
    environment.pop("PYTHONPYCACHEPREFIX", None)
    environment.pop("PYTHONOPTIMIZE", None)
    source = tmp_path / "developer-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    workflow = source / "workflow.py"
    original = workflow.read_bytes()
    edited = original.replace(b"value * 2", b"value * 3")
    assert edited != original and len(edited) == len(original)
    original_stat = workflow.stat()
    cache = source / "__pycache__" / f"workflow.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(
        str(workflow),
        cfile=str(cache),
        doraise=True,
        optimize=0,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    stale_bytecode = cache.read_bytes()
    workflow.write_bytes(edited)
    os.utime(workflow, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')

    result = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )

    assert result["result"]["doubled"] == 21
    assert workflow.read_bytes() == edited
    assert cache.read_bytes() == stale_bytecode


def test_python_dev_serve_requires_authored_manifest(
    tmp_path, environment, monkeypatch, capsys
):
    source = tmp_path / "developer-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    succeeded(cli("build", cwd=source, environment=environment))
    manifest = source / "plugin.yaml"
    assert not (source / "pnms.yaml").exists()

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    # Run the normal CLI and Python service planner without starting the stack.
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    arguments = ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    assert app_cli.main([*arguments, "--output", str(tmp_path / "authored-serve")]) == 0
    report = json.loads(capsys.readouterr().out)
    server = next(
        process
        for process in report["processes"]
        if process["name"] == "inference_server"
    )
    assert Path(server["env"]["PLUGIN_DIR"]) == manifest

    manifest.rename(tmp_path / "removed-plugin.yaml")
    output = tmp_path / "missing-manifest-serve"
    assert app_cli.main([*arguments, "--output", str(output)]) == 2
    captured = capsys.readouterr()
    assert (
        "Python development serving requires an authored Python project" in captured.err
    )
    assert "pnms.yaml or plugin.yaml" in captured.err
    assert not captured.out
    assert not output.exists()
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


def test_python_dev_serve_rejects_application_directory_as_output(
    tmp_path, environment
):
    plugin = tmp_path / "plugin"
    succeeded(cli("init", plugin, cwd=tmp_path, environment=environment))
    (tmp_path / "pnms.yaml").write_text(
        "schema_version: 1\nname: demo\nruntime: python\nplugin: plugin\n",
        encoding="utf-8",
    )
    readme = tmp_path / "README.md"
    readme.write_text("# Authored application\n", encoding="utf-8")
    prior_files = set(tmp_path.iterdir())

    result = cli(
        "serve",
        "--dev",
        "--output",
        ".",
        cwd=tmp_path,
        environment={**environment, "PATH": ""},
    )

    assert readme.read_text(encoding="utf-8") == "# Authored application\n"
    assert set(tmp_path.iterdir()) == prior_files
    assert result.returncode == 2
    assert "workspace cannot be the application directory" in result.stderr


@pytest.mark.parametrize(
    ("updates", "gpus_required", "device_kind"),
    [
        pytest.param({}, None, "cpu", id="omitted"),
        pytest.param({"resource_profile": None}, None, "cpu", id="null"),
        pytest.param({}, 0, "cpu", id="infer-cpu"),
        pytest.param({}, 1, "gpu", id="infer-gpu"),
    ],
)
def test_python_dev_serve_keeps_default_resource_profile(
    tmp_path, environment, monkeypatch, capsys, updates, gpus_required, device_kind
):
    source = tmp_path / "cpu-profile"
    pipeline = "batch" if device_kind == "gpu" else "simple"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            pipeline,
            cwd=tmp_path,
            environment=environment,
        )
    )
    if gpus_required is not None:
        manifest_path = source / "plugin.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        defaults = manifest["resources"]["defaults"]
        defaults.pop("device_kind")
        defaults["gpus_required"] = gpus_required
        manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(f"\n\ndef prepare(ctx):\n    return {updates!r}\n")

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    plan = json.loads(captured.out)
    assert plan["status"] == "planned"
    [registration] = plan["execute_registration_streams"]
    assert registration.split(":", 1)[0] == "execute.python.test"
    runtime = json.loads(Path(plan["runtime_config_path"]).read_text(encoding="utf-8"))
    launch = runtime["python_runtime_envs"]["python.test"]["launch"]
    assert launch["enabled"] is True
    assert launch["device_kind"] == device_kind
    if device_kind == "cpu":
        assert registration == "execute.python.test"
        assert launch["replicas"] == 1
    else:
        assert registration.startswith("execute.python.test:gpu:")
        assert launch["workers_per_device"] == 1
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize(
    ("defaults", "declares_cpu"),
    [
        pytest.param({"device_kind": "cpu", "gpus_required": 0}, True, id="cpu"),
        pytest.param({}, False, id="undeclared"),
        pytest.param({"device_kind": "gpu", "gpus_required": 1}, False, id="gpu"),
    ],
)
def test_python_dev_serve_without_memory_default(
    tmp_path, environment, monkeypatch, capsys, defaults, declares_cpu
):
    source = tmp_path / "no-memory-default"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["runtime"] = {
        "kind": "python",
        "entrypoint": "workflow.py",
        "executor_class": "python.test",
    }
    manifest["resources"]["defaults"] = defaults
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\ndef prepare(ctx):\n"
            '    assert ctx["resource_profile"] is None\n'
            "    return {}\n"
        )

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()
    if not declares_cpu:
        assert status == 2, captured.out
        assert "prepare() did not produce a valid resource_profile" in captured.err
        return

    assert status == 0, captured.err
    plan = json.loads(captured.out)
    assert plan["status"] == "planned"
    assert plan["execute_registration_streams"] == ["execute.python.test"]
    runtime = json.loads(Path(plan["runtime_config_path"]).read_text(encoding="utf-8"))
    assert runtime["python_runtime_envs"]["python.test"]["launch"] == {
        "enabled": True,
        "device_kind": "cpu",
        "replicas": 1,
        "memory_mb": 4096,
        "tags": [],
    }


@pytest.mark.parametrize("device_kind", ["cpu", "gpu"])
def test_python_dev_serve_uses_admitted_profile_for_custom_executor(
    tmp_path, environment, monkeypatch, capsys, device_kind
):
    source = tmp_path / "custom-executor"
    executor = "python.custom.demo"
    legacy_init(
        source,
        environment,
        "--pipeline",
        "simple" if device_kind == "cpu" else "batch",
        "--runtime",
        "custom",
        "--executor-class",
        executor,
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if device_kind == "cpu":
        manifest["resources"]["defaults"] = {"memory_mb": 1024}
    else:
        # Admission leaves the profile unset without positive memory. Prepare
        # can supply the whole profile for a scheduled GPU route.
        manifest["resources"]["defaults"] = {"gpus_required": 1}
        with (source / "workflow.py").open("a", encoding="utf-8") as handle:
            handle.write(
                textwrap.dedent(
                    f"""

                    def prepare(ctx):
                        assert ctx["resource_profile"] is None
                        return {{"resource_profile": {{"executor_class": {executor!r},
                                                      "gpus_required": 1,
                                                      "memory_mb": 4096}}}}
                    """
                )
            )
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    plan = json.loads(captured.out)
    runtime = json.loads(Path(plan["runtime_config_path"]).read_text(encoding="utf-8"))
    launch = runtime["python_runtime_envs"][executor]["launch"]
    assert launch["device_kind"] == device_kind
    assert launch["enabled"] is True
    [registration] = plan["execute_registration_streams"]
    if device_kind == "cpu":
        assert launch["memory_mb"] == 1024
        assert launch["replicas"] == 1
        assert registration == f"execute.{executor}"
        assert "scheduler" not in runtime["roles"]
    else:
        assert launch["workers_per_device"] == 1
        assert registration.startswith(f"execute.{executor}:gpu:")
        assert "scheduler" in runtime["roles"]
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize(
    "pipeline,executor,error",
    [
        ("simple", "python.gpu.demo", "schedule stage immediately before execute"),
        ("batch", "python.cpu.demo", "requires an enabled GPU executor"),
        ("ensemble", "python.cpu.demo", "requires an enabled GPU executor"),
        ("explicit", "python.cpu.demo", "requires an enabled GPU executor"),
    ],
)
def test_python_dev_serve_rejects_unroutable_pipeline(
    tmp_path, environment, monkeypatch, capsys, pipeline, executor, error
):
    source = tmp_path / "unroutable-pipeline"
    legacy_init(
        source,
        environment,
        "--pipeline",
        "batch" if pipeline == "explicit" else pipeline,
        "--runtime",
        "custom",
        "--executor-class",
        executor,
    )
    if pipeline == "explicit":
        manifest_path = source / "plugin.yaml"
        scripts = REPOSITORY / "scripts"
        monkeypatch.syspath_prepend(str(scripts))
        from plugin_runtime import load_plugin_manifest

        manifest = load_plugin_manifest(manifest_path)
        manifest["pipeline"] = {"stages": manifest["pipeline"]["stages"][1:]}
        manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert status == 2, captured.out
    assert error in captured.err


def test_python_dev_serve_validates_explicit_scheduler_with_compact_profile(
    tmp_path, environment, monkeypatch, capsys
):
    source = tmp_path / "authored-schedule"
    legacy_init(source, environment, "--pipeline", "postprocess")
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["pipeline"]["stages"] = [
        dict(
            id="prepare",
            phase="prepare",
            handler="plugin_phase",
            queue="prepare",
            next="chosen",
        ),
        dict(
            id="chosen",
            phase="schedule",
            handler="schedule",
            queue="schedule",
            next="execute",
        ),
        dict(
            id="execute",
            phase="execute",
            handler="plugin_phase",
            queue="execute.python.test",
            next="results",
        ),
        dict(
            id="results",
            phase="results",
            handler="persist_results",
            queue="results",
            next=None,
        ),
    ]
    authored = yaml.safe_dump(manifest)
    manifest_path.write_text(authored, encoding="utf-8")
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write('\n\ndef prepare(ctx):\n    return {"next_stage_id": "chosen"}\n')

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        ["serve", str(source), "--dev", "--repository", str(REPOSITORY)]
    )
    captured = capsys.readouterr()
    assert status == 2, captured.out
    assert "scheduler requires an enabled GPU executor" in captured.err
    assert manifest_path.read_text(encoding="utf-8") == authored
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize(
    "wrapped", [False, True], ids=["flat-example", "wrapped-example"]
)
def test_python_dev_serve_materializes_authored_operation_names(
    tmp_path, environment, monkeypatch, capsys, wrapped
):
    source = tmp_path / "cpu-postprocess"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    manifest_path = source / "plugin.yaml"
    authored = manifest_path.read_text(encoding="utf-8")
    authored = authored.replace(
        "ingress:\n", "ingress:\n  operations: {default: yes, allowed: [yes]}\n", 1
    )
    manifest_path.write_text(authored, encoding="utf-8")
    if wrapped:
        (source / "examples/default_request.json").write_text(
            '{"parameters": {"value": 7}}', encoding="utf-8"
        )
        workflow = source / "workflow.py"
        with workflow.open("a", encoding="utf-8") as handle:
            handle.write(
                "\n\ndef prepare(ctx):\n"
                '    assert ctx["parameters"] == {"value": 7}\n'
                '    assert ctx["operation"] == "yes"\n'
                "    return {}\n"
            )

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    output = tmp_path / "serve"
    arguments = [
        "serve",
        str(source),
        "--dev",
        "--skip-build",
        "--repository",
        str(REPOSITORY),
        "--output",
        str(output),
    ]
    status = app_cli.main(arguments)
    captured = capsys.readouterr()
    assert status == 0, captured.err
    plan = json.loads(captured.out)
    server = next(
        process
        for process in plan["processes"]
        if process["name"] == "inference_server"
    )
    materialized_path = Path(server["env"]["PLUGIN_DIR"])
    assert materialized_path.is_relative_to(output)
    materialized = yaml.safe_load(materialized_path.read_text(encoding="utf-8"))
    assert materialized["ingress"]["operations"] == {
        "default": "yes",
        "allowed": ["yes"],
    }
    assert manifest_path.read_text(encoding="utf-8") == authored


@pytest.mark.parametrize("command", ["check", "build", "run", "serve"])
@pytest.mark.parametrize("violation", ["invalid-default", "text-only", "text-and-file"])
def test_python_rejects_ingress_contract_mismatches(
    tmp_path, environment, monkeypatch, capsys, command, violation
):
    source = tmp_path / "ingress-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_types": ["multipart/form-data"],
        "form_schema_inline": {"type": "object"},
        "files": [
            {
                "name": "note",
                "required": False,
                "media_types": ["text/plain"],
                "max_size_mb": 1,
            }
        ],
    }
    if violation == "invalid-default":
        manifest["ingress"]["default_content_type"] = "application/json"
        manifest["ingress"]["json_schema_inline"] = {"type": "object"}
        request = source / "examples/default_request.json"
        request.write_text('{"value": 7}')
        message = "default content type 'application/json' must be present in ingress.content_types"
    else:
        request = source / "examples/default_request.multipart.json"
        body = {"form_fields": {"value": 7, "note": "hello"}}
        if violation == "text-and-file":
            request.with_name("sample.txt").write_text("upload")
            body["files"] = {"note": "sample.txt"}
        request.write_text(json.dumps(body))
        message = "Multipart form_fields cannot use file field 'note'"
    manifest_path.write_text(yaml.safe_dump(manifest))

    if command == "serve":
        monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
        from pnms_app import cli as app_cli, python

        for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
            monkeypatch.setenv(key, environment[key])
        monkeypatch.setattr(
            python, "serve_project", partial(python.serve_project, dry_run=True)
        )
        output = tmp_path / "serve"
        status = app_cli.main(
            ["serve", str(source), "--dev", "--skip-build", "--output", str(output)]
        )
        stderr = capsys.readouterr().err
        assert not (output / "submit_example.sh").exists()
    else:
        options = ("--dev", "--input", request) if command == "run" else ()
        result = cli(command, *options, cwd=source, environment=environment)
        status, stderr = result.returncode, result.stderr

    assert status == 2, stderr
    assert message in stderr


@pytest.mark.parametrize("dev", [True, False], ids=["dev", "frozen"])
@pytest.mark.parametrize(
    ("filename", "media_types", "root_file", "expected_media_type"),
    [
        pytest.param(
            "sample.tensor",
            ["application/x-tensor", "application/x-other"],
            True,
            "application/x-tensor",
            id="declared-media-type",
        ),
        pytest.param(
            "sample.txt",
            ["application/x-tensor", "text/plain"],
            True,
            "text/plain",
            id="detected-media-type-and-root-path",
        ),
        pytest.param(
            "sample.txt",
            ["text/plain"],
            False,
            "text/plain",
            id="sibling-path-fallback",
        ),
    ],
)
def test_python_authored_multipart_file_admission(
    tmp_path,
    environment,
    monkeypatch,
    capsys,
    filename,
    media_types,
    root_file,
    expected_media_type,
    dev,
):
    project = tmp_path / "multipart-python"
    source = project / "plugin"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    (project / "pnms.yaml").write_text(
        "schema_version: 1\nname: multipart-python\nruntime: python\nplugin: plugin\n"
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_type": "multipart/form-data",
        "form_schema_inline": {"type": "object"},
        "files": [
            {
                "name": "values",
                "required": True,
                "media_types": media_types,
                "max_size_mb": 1,
            }
        ],
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    example = source / "examples/default_request.multipart.json"
    example.write_text(
        json.dumps({"form_fields": {"value": 7}, "files": {"values": filename}})
    )
    example.with_name(filename).write_text("example")
    if root_file:
        (source / filename).write_text("root")

    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                """

                from pathlib import Path

                def execute(ctx):
                    artifact = ctx["request"]["input_artifacts"][0]
                    return {
                        "sample": Path(artifact["storage_path"]).read_text(),
                        "media_type": artifact["media_type"],
                        "value": ctx["parameters"]["value"],
                    }
                """
            )
        )

    checked = succeeded(cli("check", project, cwd=tmp_path, environment=environment))
    expected_sample = "root" if root_file else "example"
    assert checked["example_run"]["sample"] == expected_sample
    assert checked["example_run"]["media_type"] == expected_media_type
    built = succeeded(cli("build", project, cwd=tmp_path, environment=environment))
    assert built["runtime"] == "python"

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    arguments = [
        "serve",
        str(project),
        "--dev",
        "--skip-build",
        "--repository",
        str(REPOSITORY),
        "--output",
        str(tmp_path / "serve"),
        "--port",
        str(port),
    ]
    status = app_cli.main(arguments)
    captured = capsys.readouterr()
    assert status == 0, captured.err
    assert json.loads(captured.out)["status"] == "planned"

    if not dev:
        (source / filename).write_text("modified after build")
        (project / "pnms.yaml").write_text("runtime: [unfinished edit")
        example.write_text(
            json.dumps({"form_fields": {"value": 8}, "files": {"values": filename}})
        )
    args = ["run", project, *(["--dev"] if dev else []), "--input", example]
    if filename == "sample.tensor":
        rejected = cli(*args, cwd=tmp_path, environment=environment)
        assert rejected.returncode == 2
        assert "Unsupported file media type for field 'values'" in rejected.stderr
        args.extend(["--input-file-media-type", f"values={expected_media_type}"])
    result = succeeded(cli(*args, cwd=tmp_path, environment=environment))["result"]
    assert result["sample"] == expected_sample
    assert result["media_type"] == expected_media_type
    assert result["value"] == (7 if dev else 8)


@pytest.mark.skipif(
    os.name != "posix" or not shutil.which("bash") or not shutil.which("curl"),
    reason="The example script requires Bash and curl",
)
@pytest.mark.parametrize(
    ("location", "extra_field", "file_field", "filename", "extra_dispositions"),
    [
        ("root", None, "values", "sample.tensor", ()),
        ("staged-example", None, "values", "sample data,raw;tensor.tensor", ()),
        ("external", None, "values", "sample data,raw;tensor.tensor", ()),
        pytest.param(
            "root",
            "value=number",
            'file="input"',
            'sample "data",raw;tensor.tensor',
            (
                'form-data; name="value=number"',
                r'form-data; name="file=\"input\""; filename="sample \"data\",raw;tensor.tensor"',
            ),
            id="quoted-field-names",
        ),
        pytest.param(
            "root",
            r"label\kind",
            r"file\name",
            r"payload\example.tensor",
            (
                r'form-data; name="label\kind"',
                r'form-data; name="file\name"; filename="payload\example.tensor"',
            ),
            id="literal-backslashes",
        ),
        pytest.param(
            "root",
            "label\\",
            "file\\",
            "payload.tensor\\",
            (
                "form-data; name=label\\",
                "form-data; name=file\\; filename=payload.tensor\\",
            ),
            id="trailing-backslashes",
        ),
        pytest.param(None, None, None, None, (), id="empty-multipart"),
    ],
)
def test_python_dev_serve_submits_admitted_multipart_file(
    tmp_path,
    environment,
    monkeypatch,
    capsys,
    location,
    extra_field,
    file_field,
    filename,
    extra_dispositions,
):
    source = tmp_path / "multipart-python"
    pipeline = "simple" if location == "root" else "postprocess"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            pipeline,
            cwd=tmp_path,
            environment=environment,
        )
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_type": "multipart/form-data",
        "form_schema_inline": {"type": "object"},
        "files": [
            {
                "name": file_field,
                "required": True,
                "media_types": ["application/x-tensor"],
                "max_size_mb": 1,
            }
        ]
        if file_field
        else [],
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    example = source / "examples/default_request.multipart.json"
    form_fields = {}
    files = {}
    if file_field:
        if location == "root":
            sample_path = source / filename
            example.with_name(filename).write_bytes(b"lower-priority example")
        elif location == "external":
            sample_path = tmp_path / filename
        else:
            sample_path = example.with_name(filename)
        sample_path.write_bytes(b"sample\x00data")
        files[file_field] = str(sample_path) if location == "external" else filename
        form_fields = {"value": 7, "label": "7", "options": {"enabled": True}}
        if extra_field is not None:
            form_fields[extra_field] = {"note": 'a ;<@ filename="with quotes"'}
    else:
        workflow = source / "workflow.py"
        workflow.write_text(
            workflow.read_text().replace(
                'request.raw_fields["value"]', 'request.raw_fields.get("value", 0)'
            )
        )
    example.write_text(json.dumps({"form_fields": form_fields, "files": files}))

    received = []

    class CaptureRequest(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append((self.headers.get("Content-Type", ""), body))
            self.send_response(204)
            self.end_headers()

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python, service

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    with HTTPServer(("127.0.0.1", 0), CaptureRequest) as server:

        def allow_test_receiver(port):
            assert port == server.server_port

        # The mock receiver already owns the port used by the dry-run plan.
        monkeypatch.setattr(service, "_available", allow_test_receiver)
        status = app_cli.main(
            [
                "serve",
                str(source),
                "--dev",
                "--skip-build",
                "--repository",
                str(REPOSITORY),
                "--output",
                str(tmp_path / "serve"),
                "--port",
                str(server.server_port),
            ]
        )
        captured = capsys.readouterr()
        assert status == 0, captured.err
        plan = json.loads(captured.out)
        if location == "staged-example":
            sample_path.unlink()

        server.timeout = 3
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(server.handle_request)
            result = subprocess.run(
                ["bash", plan["submit_example_script"]],
                env={**environment, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"},
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert result.returncode == 0, result.stderr
    [(content_type, body)] = received
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body
    )
    assert message.get_content_type() == "multipart/form-data"
    boundary = message.get_boundary()
    assert boundary
    if not files:
        assert body == f"--{boundary}--\r\n".encode()
        return

    *form_parts, file_part = message.iter_parts()
    expected_dispositions = [
        f'form-data; name="{name}"' for name in form_fields if name != extra_field
    ]
    expected_dispositions.extend(
        extra_dispositions
        or (f'form-data; name="{file_field}"; filename="{filename}"',)
    )
    # The email parser normalizes backslash escapes when reading parameters.
    assert [
        dict(part.raw_items())["Content-Disposition"]
        for part in [*form_parts, file_part]
    ] == expected_dispositions
    assert {
        name: json.loads(part.get_payload(decode=True))
        for name, part in zip(form_fields, form_parts, strict=True)
    } == form_fields
    assert file_part.get_content_type() == "application/x-tensor"
    assert file_part.get_payload(decode=True) == b"sample\x00data"


def test_python_run_and_check_accept_null_resource_defaults(tmp_path, environment):
    source = tmp_path / "optional-resources"
    legacy_init(source, environment)
    manifest = source / "plugin.yaml"
    authored = yaml.safe_load(manifest.read_text())
    authored["runtime"] = {"kind": "python", "executor_class": "python.test"}
    authored["resources"]["defaults"] = None
    authored.setdefault("ingress", {})["json_schema_inline"] = {"type": "object"}
    manifest.write_text(yaml.safe_dump(authored, sort_keys=False))
    (source / "workflow.py").write_text(
        textwrap.dedent(
            """\
            from plugin_sdk import PluginWorkflow


            class Workflow(PluginWorkflow):
                def prepare(self, ctx):
                    return {}

                def execute(self, ctx):
                    return {"resource_profile": ctx["resource_profile"]}


            WORKFLOW = Workflow
            """
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 8}')

    checked = succeeded(cli("check", cwd=source, environment=environment))
    assert checked["example_run"]["resource_profile"] is None
    succeeded(cli("build", cwd=source, environment=environment))
    for options in ((), ("--dev",)):
        run = succeeded(
            cli(
                "run", "--input", request, *options, cwd=source, environment=environment
            )
        )
        assert run["result"]["resource_profile"] is None


@pytest.mark.parametrize(
    "content_types,files,error",
    [
        ([], [], "ingress.content_types must contain at least one content type"),
        (
            ["application/json"],
            [
                {
                    "name": "sample",
                    "required": False,
                    "media_types": ["text/plain"],
                    "max_size_mb": 1,
                }
            ],
            "file upload fields require 'multipart/form-data' in ingress.content_types",
        ),
    ],
)
def test_python_check_rejects_http_invalid_ingress(
    tmp_path, environment, content_types, files, error
):
    source = tmp_path / "invalid-ingress"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["ingress"] = {"content_types": content_types, "files": files}
    path.write_text(yaml.safe_dump(manifest))

    result = cli("check", "--config-only", cwd=source, environment=environment)

    assert result.returncode == 2, result.stdout
    assert error in result.stderr


@pytest.mark.parametrize(
    "command", [("check", "--config-only"), ("run", "--dev"), ("build",)]
)
def test_python_cli_rejects_unused_upload_with_empty_media_types(
    tmp_path, environment, command
):
    source = tmp_path / "invalid-upload"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "default_content_type": "application/json",
        "json_schema_inline": {"type": "object"},
        "form_schema_inline": {"type": "object"},
        "files": [
            {
                "name": "sample",
                "required": False,
                "media_types": [],
                "max_size_mb": 1,
            }
        ],
    }
    path.write_text(yaml.safe_dump(manifest))
    request = source / "examples/default_request.json"
    request.parent.mkdir(exist_ok=True)
    request.write_text('{"value": 7}', encoding="utf-8")
    if command[0] == "run":
        command = (*command, "--input", request)

    result = cli(*command, cwd=source, environment=environment)

    assert result.returncode == 2, result.stdout
    assert (
        "ingress.files entry 'sample' must declare at least one media type"
        in result.stderr
    )


@pytest.mark.parametrize(
    ("defaults", "expected"),
    [
        pytest.param(
            {"memory_mb": 128},
            {"executor_class": "python.test", "gpus_required": 0, "memory_mb": 128},
            id="memory-only",
        ),
        pytest.param({"gpus_required": 1, "memory_mb": 0}, None, id="zero-memory"),
        pytest.param({"gpus_required": 1}, None, id="omitted-memory"),
        pytest.param(
            {"gpus_required": 1, "memory_mb": 128, "device_kind": "gpu"},
            {"executor_class": "python.test", "gpus_required": 1, "memory_mb": 128},
            id="explicit-gpu-count",
        ),
    ],
)
def test_python_run_and_check_match_service_resource_defaults(
    tmp_path, environment, defaults, expected
):
    source = tmp_path / "resource-defaults"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    # The python-test runtime profile supplies its own resource defaults.
    manifest["runtime"] = {"kind": "python", "executor_class": "python.test"}
    manifest["resources"]["defaults"] = defaults
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            '\n\ndef execute(ctx):\n    return {"resource_profile": ctx["resource_profile"]}\n'
        )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 8}', encoding="utf-8")

    run = succeeded(
        cli("run", "--dev", "--input", request, cwd=source, environment=environment)
    )
    checked = succeeded(cli("check", cwd=source, environment=environment))
    legacy = succeeded(
        subprocess.run(
            [
                sys.executable,
                str(REPOSITORY / "scripts/plugin_dev.py"),
                "check",
                str(source),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
    )

    assert run["result"]["resource_profile"] == expected
    assert checked["example_run"]["resource_profile"] == expected
    assert legacy["example_run"]["resource_profile"]["memory_mb"] == defaults.get(
        "memory_mb"
    )


@pytest.mark.parametrize(
    "fields, operation, command",
    [
        pytest.param({"value": 7}, "primary", "run", id="flat"),
        pytest.param(
            {"operation": "refine", "value": 7},
            "refine",
            "run",
            id="flat-with-operation",
        ),
        *[
            pytest.param(
                {"operation": "refine", "parameters": {"value": 7}},
                "refine",
                command,
                id=f"wrapped-{command}",
            )
            for command in ("run", "check", "check-config", "build")
        ],
        pytest.param(
            {"operation": None, "value": 7}, "primary", "run", id="null-operation"
        ),
        pytest.param(
            {"operation": 19, "parameters": {"value": 7}},
            "primary",
            "run",
            id="numeric-operation",
        ),
        pytest.param(
            {"operation": "unknown", "value": 7}, None, "run", id="unknown-operation"
        ),
    ],
)
@pytest.mark.parametrize("multipart", [False, True], ids=["json", "multipart"])
def test_python_admits_parameters_and_preserves_raw_fields(
    tmp_path, environment, fields, operation, command, multipart
):
    source = tmp_path / "strict-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    ingress = {"operations": {"default": "primary", "allowed": ["primary", "refine"]}}
    body = fields
    artifacts = []
    request = source / "examples/default_request.json"
    if multipart:
        ingress.update(
            content_type="multipart/form-data",
            form_schema_inline=schema,
            files=[
                {
                    "name": "sample",
                    "required": True,
                    "media_types": ["application/octet-stream"],
                    "max_size_mb": 1,
                }
            ],
        )
        request = source / "examples/default_request.multipart.json"
        (request.parent / "sample.bin").write_bytes(b"sample")
        body = {"form_fields": fields, "files": {"sample": "sample.bin"}}
        artifacts = ["sample"]
    else:
        ingress["json_schema_inline"] = schema
    manifest["ingress"] = ingress
    manifest["resources"]["defaults"].pop("device_kind")
    manifest_path.write_text(yaml.safe_dump(manifest))
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """

            def prepare(ctx):
                return {"inputs": ctx["parameters"]}

            def execute(ctx):
                return {
                    "doubled": ctx["parameters"]["value"] * 2,
                    "run_id": ctx["run_id"],
                    "resource_profile": ctx["resource_profile"],
                    "operation": ctx["operation"],
                    "raw_fields": ctx["request"]["raw_fields"],
                    "artifacts": [
                        item["field_name"] for item in ctx["request"]["input_artifacts"]
                    ],
                }
            """
        )
    )
    request.write_text(json.dumps(body))

    arguments = {
        "run": ("run", "--dev", "--input", request),
        "check": ("check",),
        "check-config": ("check", "--config-only"),
        "build": ("build",),
    }
    current = cli(*arguments[command], cwd=source, environment=environment)
    if operation is None:
        assert current.returncode == 2, current.stderr or current.stdout
        assert "Request operation 'unknown' is not allowed" in current.stderr
        return

    report = succeeded(current)
    if command == "check-config":
        assert report["status"] == "valid"
        return
    if command == "build":
        assert report["runtime"] == "python"
        return
    result = report["example_run" if command == "check" else "result"]
    assert result["doubled"] == 14
    assert result["operation"] == operation
    assert result["raw_fields"] == fields
    assert result["artifacts"] == artifacts
    assert result["resource_profile"] == {
        "executor_class": "python.test",
        "gpus_required": 0,
        "memory_mb": 1024,
    }
    if command == "check":
        assert result["run_id"].startswith("example-")


@pytest.mark.parametrize(
    "profile", ["default", "prefetch", "postprocess", "batch", "ensemble"]
)
def test_python_scaffold_provides_http_result_schema(tmp_path, environment, profile):
    source = tmp_path / "schema-example"
    succeeded(
        cli(
            "init", source, "--pipeline", profile, cwd=tmp_path, environment=environment
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY / "scripts/plugin_contract_probe.py"),
            "--plugin-root",
            str(source),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    schema = json.loads(result.stdout)["result_schema"]
    assert schema is not None
    assert {"value", "doubled"} <= set(schema["required"])
    if profile == "postprocess":
        assert schema["properties"]["postprocessed"]["type"] == "boolean"
    if profile == "ensemble":
        assert schema["properties"]["item_index"]["anyOf"] == [
            {"type": "integer"},
            {"type": "null"},
        ]


@pytest.mark.parametrize("command", ["run", "check"])
@pytest.mark.parametrize("token", ["NaN", "1e999", "-1e999"])
def test_python_rejects_nonfinite_json_requests(tmp_path, environment, command, token):
    source = tmp_path / "nonfinite-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    marker = tmp_path / "hook-called"
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            f"""

            def prepare(ctx):
                from pathlib import Path
                Path({str(marker)!r}).write_text("prepare invoked")
                return {{}}
            """
        ),
        encoding="utf-8",
    )
    request = source / "examples/default_request.json"
    request.write_text(f'{{"value": 7, "operation": {token}}}', encoding="utf-8")
    arguments = {
        "run": ("run", "--dev", "--input", request),
        "check": ("check", "--config-only"),
    }

    rejected = cli(*arguments[command], cwd=source, environment=environment)

    assert not marker.exists()
    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert f"nonfinite JSON value: {token}" in rejected.stderr


@pytest.mark.parametrize("command", ["dev", "frozen", "check", "check-config", "build"])
@pytest.mark.parametrize(
    "format_name, accepted, rejected",
    [
        (
            "date",
            ("2026-12-06", "0000-02-29"),
            ("0000-02-30", "00000229"),
        ),
        (
            "date-time",
            (
                "2026-12-06T09:05:00-05:00",
                "2016-12-31T23:59:60Z",
                "2017-01-01t05:29:60.5+05:30",
                "0000-02-29T09:05:00Z",
                "0000-02-29T23:59:60Z",
            ),
            (
                "tomorrow afternoon",
                "2016-12-31T23:59:60+00:30",
                "0000-02-30T09:05:00Z",
                "0000-02-29 09:05:00Z",
            ),
        ),
        (
            "email",
            (
                "traveler+alerts@example.com",
                "réservations@example.com",
                "שָׁלוֹם@example.com",
                '"a b"@example.com',
                '"슀"@example.com',
            ),
            (
                "@",
                "traveler @example.com",
                "traveler@example..com",
                '"ó"@example.com',
                "a😀@example.com",
                "a\u00a0b@example.com",
            ),
        ),
        (
            "time",
            ("09:05:00-05:00", "23:59:60Z", "05:29:60.5+05:30"),
            ("12:00:00", "23:59:60+00:30"),
        ),
        (
            "idn-email",
            (
                "traveler+alerts@example.com",
                "réservations@bücher.example",
                "traveler@उदाहरण.example",
                "traveler@xn--ls8h.com",
            ),
            (
                "traveler@example..com",
                "traveler @bücher.example",
                "a😀@bücher.example",
                "traveler@💩.com",
            ),
        ),
        (
            "hostname",
            ("example.com", "internal-host"),
            ("example.com.", "example..com"),
        ),
        (
            "idn-hostname",
            (
                "bücher.example",
                "BÜCHER.example",
                "xn--ls8h.com",
                "💩.com",
                "l·l.example",
            ),
            (
                "bücher.example.",
                "bücher..example",
                "a·b.example",
                "xn--ab-0ea.example",
                "a💩_b.com",
                "a💩.مثال",
                "ab--💩.com",
            ),
        ),
        (
            "relative-json-pointer",
            ("101/foo", "101#", "101", "0", "0/a~0b/~1"),
            ("01/foo", "١/foo", "²1/foo", "101/a~2b", "101/a~", "101##"),
        ),
    ],
    ids=[
        "date",
        "date-time",
        "email",
        "time",
        "idn-email",
        "hostname",
        "idn-hostname",
        "relative-json-pointer",
    ],
)
def test_python_validates_request_formats(
    tmp_path, environment, command, format_name, accepted, rejected
):
    source = tmp_path / "formatted-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest.setdefault("ingress", {})["json_schema_inline"] = {
        "type": "object",
        "properties": {
            "value": {"type": "integer"},
            "formatted": {"type": "string", "format": format_name},
        },
        "required": ["value", "formatted"],
    }
    manifest_path.write_text(yaml.safe_dump(manifest))

    request = source / "examples/default_request.json"
    if command == "frozen":
        request.write_text(json.dumps({"value": 7, "formatted": accepted[0]}))
        succeeded(cli("build", cwd=source, environment=environment))
        request = tmp_path / "request.json"
    arguments = {
        "dev": ("run", "--dev", "--input", request),
        "frozen": ("run", "--input", request),
        "check": ("check",),
        "check-config": ("check", "--config-only"),
        "build": ("build",),
    }
    for value in accepted:
        request.write_text(json.dumps({"value": 7, "formatted": value}))
        succeeded(cli(*arguments[command], cwd=source, environment=environment))

    for value in rejected:
        request.write_text(json.dumps({"value": 7, "formatted": value}))
        result = cli(*arguments[command], cwd=source, environment=environment)
        assert result.returncode == 2, result.stderr or result.stdout
        assert "Request does not conform to schema at 'formatted'" in result.stderr
        assert f'is not a "{format_name}"' in result.stderr


@pytest.mark.parametrize("command", ["check", "serve"])
@pytest.mark.parametrize(
    "sample",
    ["invalid-generated", "authored", "valid-generated", "operation", "parameters"],
)
def test_python_admits_example_requests_before_hooks(
    tmp_path, environment, monkeypatch, capsys, command, sample
):
    source = tmp_path / "formatted-example"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    email_schema = {"type": "string", "format": "email"}
    if sample not in {"invalid-generated", "authored"}:
        email_schema["examples"] = ["generated@example.com"]
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}, "email": email_schema},
        "required": ["value", "email"],
    }
    has_reserved_field = sample in {"operation", "parameters"}
    if has_reserved_field:
        schema["properties"][sample] = {"type": "string", "examples": ["domain"]}
        schema["required"].append(sample)
    manifest.setdefault("ingress", {})["json_schema_inline"] = schema
    manifest_path.write_text(yaml.safe_dump(manifest))
    fixture = source / "examples/default_request.json"
    if sample == "authored":
        parameters = {"value": 7, "email": "authored@example.com"}
        body = {"parameters": parameters}
        fixture.write_text(json.dumps(body))
    else:
        parameters = {"value": 1, "email": "generated@example.com"}
        body = parameters
        if has_reserved_field:
            parameters[sample] = "domain"
            body = {"parameters": parameters}

    marker = tmp_path / "prepare-request.json"
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                f"""\

                def prepare(ctx):
                    import json
                    from pathlib import Path

                    Path({str(marker)!r}).write_text(json.dumps(ctx["parameters"]))
                    ctx["request"]["raw_fields"]["email"] = "changed during prepare"
                    return {{}}

                def execute(ctx):
                    value = ctx["parameters"]["value"]
                    return {{"value": value, "doubled": value * 2}}
                """
            )
        )

    if command == "check":
        if sample == "invalid-generated":
            checked = succeeded(
                cli("check", "--config-only", cwd=source, environment=environment)
            )
            assert checked["status"] == "valid"
            built = succeeded(cli("build", cwd=source, environment=environment))
            assert built["runtime"] == "python"
            assert not marker.exists()
        result = cli("check", cwd=source, environment=environment)
        status, stdout, stderr = result.returncode, result.stdout, result.stderr
    else:
        monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
        from pnms_app import cli as app_cli, python

        for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
            monkeypatch.setenv(key, environment[key])
        monkeypatch.setattr(
            python, "serve_project", partial(python.serve_project, dry_run=True)
        )
        workspace = tmp_path / "serve"
        status = app_cli.main(
            ["serve", str(source), "--dev", "--skip-build", "--output", str(workspace)]
        )
        captured = capsys.readouterr()
        stdout, stderr = captured.out, captured.err

    if sample == "invalid-generated":
        assert status == 2, stderr or stdout
        assert "examples/default_request.json" in stderr
        assert '"email"' in stderr
        assert not marker.exists()
        if command == "serve":
            assert not (workspace / "generated_request.json").exists()
            assert not (workspace / "submit_example.sh").exists()
    else:
        assert status == 0, stderr
        report = json.loads(stdout)
        assert json.loads(marker.read_text()) == parameters
        if command == "check":
            assert report["status"] == "ready"
            assert report["example_run"]["doubled"] == parameters["value"] * 2
        else:
            path = Path(report["example_request"]["fixture_path"])
            assert path == (
                fixture
                if sample == "authored"
                else workspace / "generated_request.json"
            )
            assert json.loads(path.read_text()) == body


@pytest.mark.parametrize(
    "constraint, accepted, rejected",
    [
        pytest.param(
            {"format": "regex"},
            r"(?<word>\w+)",
            r"(?<word>",
            id="ecmascript-regex-format",
        ),
        pytest.param(
            {"format": "regex"},
            r"\cA",
            r"\c1",
            id="ecmascript-control-escape-regex-format",
        ),
        pytest.param(
            {"format": "regex"},
            r"\\a[\a]",
            r"\a",
            id="http-bell-escape-regex-format",
        ),
        pytest.param(
            {"format": "regex"},
            r"(?x)word # \a",
            r"(?x)\a",
            id="http-bell-escape-verbose-comment",
        ),
        pytest.param(
            {"pattern": r"^(?<word>[a-z]+)$"},
            "abc",
            "123",
            id="ecmascript-pattern",
        ),
        pytest.param(
            {"pattern": r"^\p{L}+$"},
            "Éλ",
            "É1",
            id="unicode-property-pattern",
        ),
        pytest.param(
            {"type": "integer", "maximum": 2**64 - 2},
            2**64 - 2,
            2**64 - 1,
            id="adjacent-unsigned-wire-integers",
        ),
        pytest.param(
            {"pattern": r"^\cA$"},
            "\x01",
            "\x02",
            id="ecmascript-control-escape-pattern",
        ),
        pytest.param(
            {"pattern": r"^\\cA$"},
            r"\cA",
            "\x01",
            id="ecmascript-escaped-backslash-pattern",
        ),
        pytest.param(
            {"pattern": r"^\d\w$"},
            "1a",
            "１é",
            id="ecmascript-character-classes",
        ),
        pytest.param(
            {"pattern": r"^\s[\d]$"},
            "\N{NO-BREAK SPACE}1",
            " １",
            id="ecmascript-whitespace-and-digit-classes",
        ),
        pytest.param(
            {"pattern": r"^\s$"},
            "\ufeff",
            "\x85",
            id="http-whitespace-class",
        ),
        pytest.param(
            {"pattern": r"^[\S]$"},
            "\x85",
            "\ufeff",
            id="http-whitespace-complement-in-character-class",
        ),
        pytest.param(
            {"pattern": r"^[a-z]+$"},
            "abc",
            "abc\n",
            id="http-strict-end-anchor",
        ),
        pytest.param(
            {"pattern": r"(?m:^[a-z]+$)|^123$"},
            "123\nabc\n456",
            "123\n",
            id="http-scoped-multiline-end-anchor",
        ),
        pytest.param(
            {"pattern": r"^[]$]\$$"},
            "$$",
            "$$\n",
            id="http-literal-dollar-and-end-anchor",
        ),
        pytest.param(
            {"pattern": r"^(?=.)\d$"},
            "１",
            "W",
            id="lookaround-character-classes",
        ),
        pytest.param(
            {
                "patternProperties": {r"^\w+$": {"type": "integer"}},
                "additionalProperties": False,
            },
            {"lookup_1": 3},
            {"é": 3},
            id="pattern-properties-character-classes",
        ),
        pytest.param(
            {
                "patternProperties": {r"^[\cz]$": {"type": "integer"}},
                "additionalProperties": False,
            },
            {"\x1a": 3},
            {"\x19": 3},
            id="ecmascript-control-escape-pattern-properties",
        ),
        pytest.param(
            {
                "patternProperties": {r"^[\s]$": {"type": "integer"}},
                "additionalProperties": False,
            },
            {"\ufeff": 3},
            {"\ufeff\n": 3},
            id="http-pattern-properties-whitespace-and-end-anchor",
        ),
        pytest.param(
            {
                "patternProperties": {
                    r"^\w+$": {"minimum": 0},
                    "^[A-Za-z0-9_]+$": {"maximum": 9},
                },
                "additionalProperties": False,
            },
            {"lookup_1": 3},
            {"lookup_1": 10},
            id="pattern-properties-normalization-collision",
        ),
        pytest.param(
            {
                "$defs": {
                    "lookup": {"patternProperties": {r"^\w+$": {"type": "integer"}}}
                },
                "$ref": "#/properties/sample/$defs/lookup/patternProperties/%5E%5Cw%2B%24",
            },
            3,
            "three",
            id="pattern-properties-reference",
        ),
        pytest.param(
            {
                "$schema": "http://json-schema.org/draft-04/schema#",
                "allOf": [{"format": "date"}, {"format": "idn-hostname"}],
            },
            "2026-12-06",
            "tomorrow",
            id="draft4-date-format",
        ),
        pytest.param(
            {
                "$schema": "http://json-schema.org/draft-04/schema#",
                "format": "idn-hostname",
            },
            "not a hostname",
            None,
            id="draft4-unknown-format",
        ),
        pytest.param(
            {
                "$defs": {
                    "older": {
                        "$schema": "http://json-schema.org/draft-04/schema#",
                        "id": "urn:pnms:older-draft",
                        "format": "idn-hostname",
                    }
                },
                "$ref": "urn:pnms:older-draft",
            },
            "not a hostname",
            None,
            id="mixed-draft-reference",
        ),
        pytest.param(
            {"type": "integer", "minimum": 2**64 - 1},
            2**64 - 1,
            2**64 - 2,
            id="unsigned-json-integer",
        ),
        pytest.param(
            {"format": "duration"}, "PT1S", "PT0.5S", id="duration-integer-seconds"
        ),
        pytest.param(
            {"format": "duration"},
            "P1Y2M3DT4H5M6S",
            "PT1S2M",
            id="duration-unit-order",
        ),
        pytest.param(
            {"format": "duration"}, "P2WT1S", "P2W1D", id="duration-week-rule"
        ),
        pytest.param({"format": "duration"}, "P1D", "P1DT", id="duration-empty-time"),
        pytest.param({"format": "duration"}, 12, "P", id="duration-non-string"),
        pytest.param(
            {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "format": "duration",
            },
            "PT0.5S",
            None,
            id="duration-unknown-in-draft7",
        ),
    ],
)
def test_python_request_schema_matches_http_admission(
    tmp_path, environment, constraint, accepted, rejected
):
    source = tmp_path / "schema-parity"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    schema = {"type": "object", "required": ["value", "sample"]}
    draft = constraint.get("$schema")
    if draft is not None:
        schema["$schema"] = draft
    schema["properties"] = {
        "value": {"type": "integer"},
        "sample": {key: value for key, value in constraint.items() if key != "$schema"},
    }
    manifest.setdefault("ingress", {})["json_schema_inline"] = schema
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    request = tmp_path / "request.json"

    def run(value):
        request.write_text(json.dumps({"value": 7, "sample": value}), encoding="utf-8")
        return cli(
            "run", "--dev", "--input", request, cwd=source, environment=environment
        )

    assert succeeded(run(accepted))["result"]["doubled"] == 14
    if rejected is not None:
        result = run(rejected)
        assert result.returncode == 2, result.stderr or result.stdout
        assert "Request does not conform to schema at 'sample" in result.stderr


def test_python_distinguishes_invalid_schema_from_invalid_request(
    tmp_path, environment
):
    source = tmp_path / "invalid-schema"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"value": 7, "nested": [{"a/~": "word"}]}))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    field = {"type": "integer"}
    manifest.setdefault("ingress", {})["json_schema_inline"] = {
        "type": "object",
        "properties": {
            "nested": {"type": "array", "items": {"properties": {"a/~": field}}}
        },
    }

    def run():
        manifest_path.write_text(yaml.safe_dump(manifest))
        return cli(
            "run", "--dev", "--input", request, cwd=source, environment=environment
        )

    invalid_request = run()
    assert invalid_request.returncode == 2, invalid_request.stdout
    assert (
        "Request does not conform to schema at 'nested.0.a/~'" in invalid_request.stderr
    )

    field["pattern"] = "["
    invalid_schema = run()
    assert invalid_schema.returncode == 2, invalid_schema.stdout
    assert "Invalid request schema" in invalid_schema.stderr


@pytest.mark.parametrize("schema_key", ["json_schema_inline", "request_schema_inline"])
@pytest.mark.parametrize("literal", ["yes", "0000-01-01"])
def test_python_preserves_http_inline_yaml_scalar_types(
    tmp_path, environment, monkeypatch, capsys, schema_key, literal
):
    source = tmp_path / "yaml-scalar"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {
        schema_key: {
            "type": "object",
            "properties": {"sample": {"const": "placeholder"}},
            "required": ["sample"],
        }
    }
    authored = yaml.safe_dump(manifest).replace(
        "const: placeholder", f"const: {literal}"
    )
    manifest_path.write_text(authored, encoding="utf-8")
    fixture = source / "examples/default_request.json"
    fixture.write_text(json.dumps({"value": 7, "sample": literal}), encoding="utf-8")

    succeeded(cli("check", "--config-only", cwd=source, environment=environment))
    succeeded(cli("build", cwd=source, environment=environment))
    assert manifest_path.read_text(encoding="utf-8") == authored
    for options in ((), ("--dev",)):
        result = succeeded(
            cli(
                "run", *options, "--input", fixture, cwd=source, environment=environment
            )
        )
        assert result["result"]["doubled"] == 14

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python, service

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(
        [
            "serve",
            str(source),
            "--dev",
            "--output",
            str(tmp_path / "serve"),
            "--port",
            str(service._free_port()),
        ]
    )
    captured = capsys.readouterr()
    assert status == 0, captured.err
    server = next(
        process
        for process in json.loads(captured.out)["processes"]
        if process["name"] == "inference_server"
    )
    runtime_manifest_path = Path(server["env"]["PLUGIN_DIR"])
    assert runtime_manifest_path != manifest_path
    runtime_manifest = yaml.safe_load(runtime_manifest_path.read_text(encoding="utf-8"))
    properties = runtime_manifest["ingress"]["json_schema_inline"]["properties"]
    assert properties["sample"]["const"] == literal
    assert manifest_path.read_text(encoding="utf-8") == authored

    fixture.write_text('{"value": 7, "sample": true}', encoding="utf-8")
    result = cli(
        "run", "--dev", "--input", fixture, cwd=source, environment=environment
    )
    assert result.returncode == 2, result.stderr or result.stdout
    assert "Request does not conform to schema at 'sample'" in result.stderr


@pytest.mark.parametrize("arguments", [("check", "--config-only"), ("build",)])
@pytest.mark.parametrize("field", ["json_schema", "form_schema"])
def test_python_preflight_rejects_empty_request_schema_path(
    tmp_path, environment, arguments, field
):
    source = tmp_path / "empty-request-schema-path"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {field: ""}
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    if field == "form_schema":
        workflow = source / "workflow.py"
        workflow.write_text(
            workflow.read_text(encoding="utf-8").replace(
                "class ScaffoldWorkflow(PluginWorkflow):",
                "@dataclass\nclass ScaffoldForm:\n    value: str\n\n\n"
                "class ScaffoldWorkflow(PluginWorkflow):\n"
                "    form_model = ScaffoldForm",
            ),
            encoding="utf-8",
        )
        (source / "examples/default_request.multipart.json").write_text(
            '{"form_fields":{"value":"7"},"files":{}}', encoding="utf-8"
        )

    result = cli(*arguments, cwd=source, environment=environment)
    assert result.returncode == 2, result.stderr
    assert f"ingress.{field} must not be empty" in result.stderr


@pytest.mark.parametrize("arguments", [("check", "--config-only"), ("build",)])
def test_python_preflight_compiles_unused_advertised_schema(
    tmp_path, environment, arguments
):
    source = tmp_path / "invalid-multipart-schema"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "json_schema_inline": {"type": "object"},
        "form_schema_inline": {"properties": {"note": {"pattern": "["}}},
    }
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    result = cli(*arguments, cwd=source, environment=environment)
    assert result.returncode == 2, result.stderr or result.stdout
    assert "Invalid request schema for 'multipart/form-data'" in result.stderr


@pytest.mark.parametrize("schema", [True, False], ids=["admits-all", "rejects-all"])
@pytest.mark.parametrize(
    "authored_fixture", [True, False], ids=["authored", "generated"]
)
def test_python_admits_using_referenced_boolean_request_schema(
    tmp_path, environment, schema, authored_fixture
):
    source = tmp_path / "boolean-request-schema"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {"json_schema": "request-schema.json"}
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (source / "request-schema.json").write_text(json.dumps(schema), encoding="utf-8")
    request = tmp_path / "request.json"
    if authored_fixture:
        request.write_text('{"value": 7}', encoding="utf-8")
        shutil.copyfile(request, source / "examples/default_request.json")
    else:
        request.write_text("{}", encoding="utf-8")
        workflow = source / "workflow.py"
        workflow.write_text(
            workflow.read_text(encoding="utf-8").replace(
                "class ScaffoldInput:\n    value: int\n",
                "class ScaffoldInput:\n    value: int = 7\n",
            ),
            encoding="utf-8",
        )

    for arguments in (
        ("check", "--config-only"),
        ("check",),
        ("build",),
        ("run", "--dev", "--input", request),
    ):
        result = cli(*arguments, cwd=source, environment=environment)
        if schema:
            succeeded(result)
        else:
            assert result.returncode == 2, result.stderr or result.stdout
            assert "does not conform to schema" in result.stderr
            if not authored_fixture and arguments[0] != "run":
                assert "Update the request schema to admit an example" in result.stderr


@pytest.mark.parametrize(
    ("wrapper", "accepted_depth"),
    [
        pytest.param("", 127, id="unwrapped"),
        pytest.param("parameters", 126, id="wrapped"),
        pytest.param("ignored", 126, id="ignored-field"),
    ],
)
def test_python_check_applies_json_nesting_limit_to_the_entire_request(
    tmp_path, environment, wrapper, accepted_depth
):
    source = tmp_path / "nested-json-request"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {"json_schema": "request-schema.json"}
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (source / "request-schema.json").write_text("true", encoding="utf-8")
    request_path = source / "examples/default_request.json"
    request_path.parent.mkdir(exist_ok=True)

    def check(depth):
        array = "[" * depth + "null" + "]" * depth
        body = {
            "": array,
            "parameters": f'{{"parameters": {array}}}',
            "ignored": f'{{"parameters": null, "ignored": {array}}}',
        }[wrapper]
        request_path.write_text(body, encoding="utf-8")
        return cli("check", "--config-only", cwd=source, environment=environment)

    succeeded(check(accepted_depth))
    rejected = check(accepted_depth + 1)
    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert "Invalid JSON request body" in rejected.stderr
    assert "recursion limit exceeded" in rejected.stderr


@pytest.mark.parametrize("skip_build", [True, False], ids=["skip-build", "build"])
def test_python_dev_serve_uses_service_bin_dir_only_for_skip_build(
    tmp_path, environment, monkeypatch, capsys, skip_build
):
    source = tmp_path / "service-bin-override"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    binaries = tmp_path / "service-bin"
    binaries.mkdir()
    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python
    from pnms_app.request_schema import _validator_binary

    validator = Path(_validator_binary(REPOSITORY))
    server = binaries / ("inference-server" + validator.suffix)
    shutil.copy2(validator, server)
    worker = executable(binaries / "worker-runtime", "raise SystemExit(0)\n")

    monkeypatch.chdir(tmp_path)
    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setenv("PNMS_SERVICE_BIN_DIR", binaries.name)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "cargo-target"))
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    arguments = ["serve", str(source), "--dev", "--output", str(tmp_path / "serve")]
    if skip_build:
        arguments.append("--skip-build")
    status = app_cli.main(arguments)
    captured = capsys.readouterr()
    assert status == 0, captured.err
    processes = json.loads(captured.out)["processes"]
    server_path = next(
        Path(process["argv"][0])
        for process in processes
        if process["name"] == "inference_server"
    )
    worker_path = next(
        Path(process["argv"][0])
        for process in processes
        if process["name"] == "results"
    )
    if skip_build:
        assert (server_path, worker_path) == (server, worker)
    else:
        assert (
            server_path.parent == worker_path.parent == tmp_path / "cargo-target/debug"
        )


@pytest.mark.parametrize("stale", [False, True], ids=["missing", "stale"])
def test_python_reports_incompatible_validator_from_explicit_directory(
    tmp_path, environment, stale
):
    source = tmp_path / "validator-override"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    binaries = tmp_path / "service-bin"
    binaries.mkdir()
    invoked = tmp_path / "validator-invoked"
    if stale:
        executable(
            binaries / "inference-server",
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "assert sys.argv[1:] == ['--read-request-ingress']\n"
            "assert os.environ['PORT'] == 'pnms-offline-validator'\n"
            "assert 'metadata:' in sys.stdin.read()\n"
            f"Path({str(invoked)!r}).touch()\n"
            "print(json.dumps({'protocol_version': 0, 'status': 'valid', 'errors': []}))\n",
        )

    result = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment={**environment, "PNMS_SERVICE_BIN_DIR": binaries.name},
    )

    assert result.returncode == 2, result.stdout
    assert str(binaries) in result.stderr
    assert ("protocol version 1" if stale else "was not found") in result.stderr
    assert "cargo build --locked -p inference_server" in result.stderr
    assert invoked.exists() == stale


@pytest.mark.parametrize(
    "ingress",
    [
        {"form_schema_inline": {}},
        {
            "files": [],
            "request_schema_inline": {
                "type": "object",
                "required": ["value"],
                "properties": {"value": {"type": "integer"}},
            },
        },
    ],
    ids=["empty-form-schema", "file-rule-presence"],
)
@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_python_run_uses_http_inferred_multipart(
    tmp_path, environment, ingress, explicit
):
    source = tmp_path / "implicit-form"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    manifest["ingress"] = ingress
    path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    request = tmp_path / "form.json"
    request.write_text('{"form_fields":{"value":7},"files":{}}', encoding="utf-8")
    options = ["--content-type", "multipart/form-data"] if explicit else []
    result = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            *options,
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert result["result"]["doubled"] == 14


def test_python_serve_example_uses_admitted_implicit_multipart(
    tmp_path, environment, monkeypatch, capsys
):
    source = tmp_path / "implicit-form-serve"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["ingress"] = {"form_schema_inline": {}}
    manifest_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    fixture = source / "examples/default_request.multipart.json"
    fixture.write_text('{"form_fields":{"value":7},"files":{}}', encoding="utf-8")
    (source / "examples/default_request.json").unlink(missing_ok=True)

    monkeypatch.syspath_prepend(str(REPOSITORY / "application-cli/src"))
    from pnms_app import cli as app_cli, python

    for key in ("PATH", "PYTHONPATH", "PNMS_FORBIDDEN_TOOL_MARKER"):
        monkeypatch.setenv(key, environment[key])
    monkeypatch.setattr(
        python, "serve_project", partial(python.serve_project, dry_run=True)
    )
    status = app_cli.main(["serve", str(source), "--dev", "--skip-build"])
    captured = capsys.readouterr()
    assert status == 0, captured.err
    example = json.loads(captured.out)["example_request"]
    assert example["content_type"] == "multipart/form-data"
    assert Path(example["fixture_path"]) == fixture
    assert "--form-string value=7" in example["command"]


def test_python_run_selects_admitted_nondefault_content_type(tmp_path, environment):
    source = tmp_path / "dual-ingress"
    legacy_init(source, environment)
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
    }
    manifest["ingress"] = {
        "content_types": ["multipart/form-data", "application/json"],
        "default_content_type": "multipart/form-data",
        "json_schema_inline": schema,
        "form_schema_inline": schema,
    }
    path.write_text(yaml.safe_dump(manifest))
    request = tmp_path / "request.json"
    request.write_text('{"form_fields": {"value": 5}, "files": {}}')

    def run(*options):
        return cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            *options,
            cwd=tmp_path,
            environment=environment,
        )

    assert succeeded(run())["result"]["doubled"] == 10
    request.write_text('{"value": 7}')
    assert (
        succeeded(run("--content-type", "application/json"))["result"]["doubled"] == 14
    )

    manifest["ingress"]["content_types"] = ["multipart/form-data"]
    path.write_text(yaml.safe_dump(manifest))
    rejected = run("--content-type", "application/json")
    assert rejected.returncode != 0
    assert "application/json" in rejected.stderr
    assert "does not admit" in rejected.stderr


@pytest.mark.parametrize(
    ("value", "schema"),
    [
        pytest.param(7, {"type": "integer"}, id="scalar"),
        pytest.param(
            [7, 8], {"type": "array", "items": {"type": "integer"}}, id="array"
        ),
        pytest.param(None, {"type": "null"}, id="null"),
    ],
)
def test_python_run_accepts_non_object_json(tmp_path, environment, value, schema):
    source = tmp_path / "dual-ingress"
    legacy_init(source, environment)
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["ingress"] = {
        "content_types": ["multipart/form-data", "application/json"],
        "default_content_type": "multipart/form-data",
        "json_schema_inline": schema,
        "form_schema_inline": {"type": "object"},
        "operations": {"default": "primary", "allowed": ["primary", "refine"]},
    }
    path.write_text(yaml.safe_dump(manifest))
    (source / "examples/default_request.multipart.json").write_text(
        '{"form_fields": {}, "files": {}}'
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """\


            def prepare(request, ctx):
                assert isinstance(request.raw_fields, dict)
                if request.operation == "primary":
                    assert request.raw_fields == {}

            def execute(ctx):
                return {
                    "operation": ctx["operation"],
                    "parameters": ctx["parameters"],
                    "raw_fields": ctx["request"]["raw_fields"],
                }
            """
        )
    )
    request = tmp_path / "request.json"
    for body, operation in (
        ({"parameters": value, "operation": "refine"}, "refine"),
        (value, "primary"),
    ):
        request.write_text(json.dumps(body))
        result = succeeded(
            cli(
                "run",
                source,
                "--dev",
                "--input",
                request,
                "--content-type",
                "application/json",
                cwd=tmp_path,
                environment=environment,
            )
        )["result"]
        assert result["operation"] == operation
        assert result["parameters"] == value
        assert result["raw_fields"] == body

    rejected = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment=environment,
    )
    assert rejected.returncode == 2
    assert "Request file must contain a JSON object" in rejected.stderr


@pytest.mark.parametrize(
    ("schema", "generated", "supplied"),
    [
        pytest.param({"type": "integer"}, 1, 7, id="integer"),
        pytest.param(
            {"type": "array", "items": {"type": "integer"}}, [1], [7, 8], id="array"
        ),
        pytest.param({"type": "null"}, None, None, id="null"),
    ],
)
def test_python_generates_non_object_json_examples(
    tmp_path, environment, schema, generated, supplied
):
    source = tmp_path / "generated-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {"json_schema_inline": schema}
    manifest["outputs"] = {"result_schema_inline": {"type": "object"}}
    manifest_path.write_text(yaml.safe_dump(manifest))
    (source / "workflow.py").write_text(
        "def prepare(ctx):\n"
        "    return {}\n\n"
        "def execute(ctx):\n"
        '    return {"echo": ctx["parameters"]}\n'
    )

    run = partial(cli, cwd=source, environment=environment)
    request = tmp_path / "request.json"
    request.write_text(json.dumps(supplied))
    dev = succeeded(run("run", "--dev", "--input", request))
    assert dev["result"]["echo"] == supplied
    checked = succeeded(run("check", "--config-only"))
    assert checked["status"] == "valid"
    assert checked["coverage"]["executed_phases"] == []
    checked = succeeded(run("check"))
    assert checked["status"] == "ready"
    assert checked["example_run"]["echo"] == generated
    built = succeeded(run("build"))
    assert built["runtime"] == "python"
    frozen = succeeded(run("run", "--input", request))
    assert frozen["result"]["echo"] == supplied
    assert not (source / "examples/default_request.json").exists()


def test_dev_python_run_preserves_legacy_success_status(tmp_path, environment):
    source = tmp_path / "success-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + '\n\ndef execute(ctx):\n    return {"status": "success", "counts": {7: 4, "total": 4}}\n'
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert report["status"] == report["result"]["status"] == "success"
    assert report["result"]["counts"] == {"7": 4, "total": 4}
    assert json.loads(Path(report["result_path"]).read_text())["counts"] == {
        "7": 4,
        "total": 4,
    }


def test_python_run_keeps_previous_result_when_hook_returns_nonfinite_value(
    tmp_path, environment
):
    source = tmp_path / "nonfinite-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            '\n\ndef execute(ctx):\n    return {"status": "success", "value": float("nan")}\n'
        )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    output = tmp_path / "output"
    output.mkdir()
    result_path = output / "result.json"
    previous_result = '{"status": "succeeded", "doubled": 14}\n'
    result_path.write_text(previous_result)

    result = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        "--output",
        output,
        cwd=tmp_path,
        environment=environment,
    )

    assert result.returncode == 2
    assert "Out of range float" in result.stderr
    assert result_path.read_text() == previous_result


@pytest.mark.parametrize("mode", ["check", "dev"])
def test_python_execute_requires_a_result_object(tmp_path, environment, mode):
    source = tmp_path / "missing-result-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\ndef prepare(ctx):\n    return None\n"
            "\n\ndef execute(ctx):\n    return None\n"
        )

    run = partial(cli, cwd=source, environment=environment)
    prepare_only = succeeded(run("check", "--through-phase", "prepare"))
    assert prepare_only["example_run"] == {}
    assert prepare_only["coverage"]["executed_phases"] == ["prepare"]
    assert prepare_only["coverage"]["complete_workflow"] is False

    if mode == "check":
        current = run("check")
    else:
        request = tmp_path / "request.json"
        request.write_text('{"value": 7}')
        current = run("run", "--dev", "--input", request)
    assert current.returncode == 2, current.stderr or current.stdout
    assert "Plugin execute hook returned NoneType, expected dict" in current.stderr


@pytest.mark.parametrize(
    ("status", "expected_status"),
    [
        ("failed", "failed"),
        ("cancelled", "cancelled"),
        ("fail", "failed"),
        ("error", "failed"),
        ("canceled", "cancelled"),
        (" Failure ", "failed"),
        ("running", "failed"),
    ],
)
@pytest.mark.parametrize("mode", ["check", "dev", "frozen"])
def test_python_execute_failure_skips_postprocess_and_preserves_terminal_result(
    tmp_path, environment, status, expected_status, mode
):
    source = tmp_path / "terminal-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    marker = tmp_path / "postprocess-called.txt"
    error = {"message": f"execute {status}"}
    traceback = "Traceback from execute"
    # Keep the status under test from being masked by unsupported fanout updates.
    updates = (
        {} if status in {"fail", "running"} else {"fanout_items": [{"item_index": 0}]}
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            f"""

            def execute(ctx):
                return {{
                    "status": {status!r},
                    "error": {error!r},
                    "error_traceback": {traceback!r},
                    "_pipeline_updates": {updates!r},
                }}

            def postprocess(result, ctx):
                from pathlib import Path
                Path({str(marker)!r}).write_text("called", encoding="utf-8")
                return {{"value": 7, "doubled": 14}}
            """
        )
    )
    if mode == "check":
        current = cli("check", source, cwd=tmp_path, environment=environment)
    else:
        if mode == "frozen":
            succeeded(cli("build", source, cwd=tmp_path, environment=environment))
        request = tmp_path / "request.json"
        request.write_text('{"value": 7}')
        current = cli(
            "run",
            source,
            *(["--dev"] if mode == "dev" else []),
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    assert current.returncode == 1, current.stderr or current.stdout
    assert not marker.exists()
    report = json.loads(current.stdout)
    result = report["example_run" if mode == "check" else "result"]
    assert report["status"] == expected_status
    assert result["status"] == status
    assert result["error"] == error
    assert result["error_traceback"] == traceback
    assert "_pipeline_updates" not in result
    if mode != "check":
        assert json.loads(Path(report["result_path"]).read_text()) == result
    assert report["coverage"]["executed_phases"] == ["prepare", "execute"]
    assert report["coverage"]["complete_workflow"] is False
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize("mode", ["check", "dev"])
def test_direct_execute_applies_pipeline_updates_before_postprocess(
    tmp_path, environment, mode
):
    source = tmp_path / "execute-updates"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """

            def execute(ctx):
                return {
                    "executed_value": ctx["parameters"]["value"],
                    "_pipeline_updates": {
                        "operation": "updated",
                        "parameters": {"value": 19},
                        "request": {
                            "raw_fields": {"parameters": {"value": 13}},
                            "input_artifacts": [{"name": "updated-input"}],
                        },
                        "resource_profile": {"gpus_required": 0, "memory_mb": 2048},
                        "services": {"unexpected_service": True},
                    },
                }

            def postprocess(result, ctx):
                return {
                    "executed_value": result.payload["executed_value"],
                    "operation": ctx.request.operation,
                    "parameters": ctx.request.raw_fields,
                    "input_artifacts": [artifact.name for artifact in ctx.request.input_artifacts],
                    "resource_profile": ctx.resource_profile,
                    "has_unexpected_service": "unexpected_service" in ctx.services,
                    "has_private_updates": "_pipeline_updates" in result.payload,
                }
            """
        )
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 7}')
    arguments = (
        ["check", source]
        if mode == "check"
        else ["run", source, "--dev", "--input", request]
    )
    report = succeeded(cli(*arguments, cwd=tmp_path, environment=environment))
    outcome = report["example_run" if mode == "check" else "result"]
    assert outcome["executed_value"] == 7
    assert outcome["operation"] == "updated"
    assert outcome["parameters"] == {"value": 19}
    assert outcome["input_artifacts"] == ["updated-input"]
    assert outcome["resource_profile"] == {"gpus_required": 0, "memory_mb": 2048}
    assert outcome["has_unexpected_service"] is False
    assert outcome["has_private_updates"] is False
    assert "_pipeline_updates" not in outcome
    assert report["coverage"]["executed_phases"] == [
        "prepare",
        "execute",
        "postprocess",
    ]


@pytest.mark.parametrize("dev", [True, False], ids=["dev", "frozen"])
def test_direct_execute_cancellation_persists_result_and_artifact(
    tmp_path, environment, dev
):
    source = tmp_path / "cancelled-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    with (source / "workflow.py").open("a", encoding="utf-8") as workflow:
        workflow.write(
            textwrap.dedent(
                """

                def execute(ctx):
                    from pathlib import Path
                    from plugin_sdk import PluginCancelledError

                    partial = Path(__file__).with_name("partial.txt")
                    partial.write_text("partial output", encoding="utf-8")
                    ctx["outputs"].register(
                        "partial", partial, media_type="text/plain", primary=True
                    )
                    raise PluginCancelledError("cancelled during execute")

                def postprocess(result, ctx):
                    raise AssertionError("cancelled execution must skip postprocess")
                """
            )
        )
    if not dev:
        succeeded(cli("build", source, cwd=tmp_path, environment=environment))
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}', encoding="utf-8")
    output = tmp_path / "output"
    current = cli(
        "run",
        source,
        *(["--dev"] if dev else []),
        "--input",
        request,
        "--output",
        output,
        cwd=tmp_path,
        environment=environment,
    )

    assert current.returncode == 1, current.stderr or current.stdout
    report = json.loads(current.stdout)
    result_path = output / "result.json"
    assert Path(report["result_path"]) == result_path
    result = report["result"]
    assert json.loads(result_path.read_text()) == result
    assert report["status"] == result["status"] == "cancelled"
    assert result["error"] == "cancelled during execute"
    assert result["output_path"] is None
    assert result["execution_time_seconds"] >= 0
    assert report["coverage"]["executed_phases"] == ["prepare", "execute"]
    [artifact] = result["artifacts"]
    assert artifact["name"] == "partial"
    assert artifact["media_type"] == "text/plain"
    assert artifact["primary"] is True
    artifact_path = Path(artifact["storage_path"])
    assert artifact_path.read_text() == "partial output"
    if not dev:
        assert artifact_path.is_relative_to(output / "artifacts")


@pytest.mark.parametrize("through_execute", [False, True])
def test_direct_execute_collects_registered_and_explicit_artifacts(
    tmp_path, environment, through_execute
):
    source = tmp_path / "execute-artifacts"
    pipeline = "postprocess" if through_execute else "simple"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            pipeline,
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """

            def execute(ctx):
                declared = ctx["outputs"].create(
                    "declared", filename="declared.json", media_type="application/json"
                )
                declared.write_text("{}", encoding="utf-8")
                registered = ctx["outputs"].create(
                    "registered", filename="registered.json",
                    media_type="application/json", primary=True,
                )
                registered.write_text("{}", encoding="utf-8")
                return {
                    "artifacts": [{
                        "name": "declared", "output_path": str(declared),
                        "media_type": "application/vnd.report+json", "size_bytes": 2,
                        "filename": "daily.json",
                    }],
                    "_pipeline_updates": {"parameters": {"value": 19}},
                }

            def postprocess(result, ctx):
                raise AssertionError("execute was the terminal phase")
            """
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            *(["--through-phase", "execute"] if through_execute else []),
            cwd=tmp_path,
            environment=environment,
        )
    )
    result = report["result"]
    assert "_pipeline_updates" not in result
    declared, registered = result["artifacts"]
    assert declared == {
        "name": "declared",
        "output_path": declared["storage_path"],
        "storage_path": declared["storage_path"],
        "media_type": "application/vnd.report+json",
        "size_bytes": 2,
        "filename": "daily.json",
    }
    assert registered["name"] == "registered"
    assert registered["primary"] is True
    assert registered["storage_path"] == result["output_path"]
    assert Path(result["output_path"]).read_text() == "{}"
    assert report["coverage"]["executed_phases"] == ["prepare", "execute"]


@pytest.mark.parametrize("mode", ["check", "dev", "frozen"])
def test_repeated_execute_stages_register_their_own_primary_output(
    tmp_path, environment, mode
):
    source = tmp_path / "repeated-execute"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    stages = [
        {
            "id": stage_id,
            "phase": "execute",
            "handler": "plugin_phase",
            "queue": "execute.python.test",
        }
        for stage_id in ("first", "second")
    ]
    stages.append(
        {
            "id": "results",
            "phase": "results",
            "handler": "persist_results",
            "queue": "results",
        }
    )
    manifest["pipeline"]["stages"] = stages
    manifest_path.write_text(yaml.safe_dump(manifest))
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """

            def execute(ctx):
                from pathlib import Path

                stage = ctx["stage_context"]["current_stage_id"]
                path = ctx["outputs"].create(
                    stage, filename=f"{stage}.txt", media_type="text/plain", primary=True
                )
                text = stage
                if stage == "second":
                    prior = ctx["result"]
                    [artifact] = prior["artifacts"]
                    assert artifact["name"] == "first" and artifact["primary"]
                    assert artifact["storage_path"] == prior["output_path"]
                    text = Path(prior["output_path"]).read_text(encoding="utf-8") + " second"
                path.write_text(text, encoding="utf-8")
                return {"text": text}
            """
        )
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value":7}')
    if mode == "check":
        report = succeeded(cli("check", cwd=source, environment=environment))
        result = report["example_run"]
    else:
        if mode == "frozen":
            succeeded(cli("build", cwd=source, environment=environment))
        options = ["--dev"] if mode == "dev" else []
        report = succeeded(
            cli(
                "run", "--input", request, *options, cwd=source, environment=environment
            )
        )
        result = report["result"]

    assert report["coverage"]["executed_phases"] == ["execute", "execute"]
    [artifact] = result["artifacts"]
    assert artifact["name"] == "second"
    assert artifact["primary"] is True
    assert artifact["storage_path"] == result["output_path"]
    assert result["text"] == "first second"
    assert Path(result["output_path"]).read_text(encoding="utf-8") == "first second"


@pytest.mark.parametrize("declare_primary", [False, True])
def test_direct_postprocess_artifact_overlay_preserves_unspecified_fields(
    tmp_path, environment, declare_primary
):
    source = tmp_path / "postprocess-artifacts"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            f"""

            def execute(ctx):
                output = ctx["outputs"].create(
                    "data", filename="data.json", media_type="application/json", primary=True
                )
                output.write_text("{{}}", encoding="utf-8")
                details = output.with_name("details.json")
                details.write_text("{{}}", encoding="utf-8")
                return {{"artifacts": [
                    {{"name": "data", "storage_path": str(output), "size_bytes": 2}},
                    {{"name": "details", "output_path": str(details)}},
                ]}}

            def postprocess(result, ctx):
                output = result.execution.primary_output
                _, details = result.execution.outputs
                assert details.path == str(ctx.run_dir / "details.json")
                artifact = {{
                    "name": output.name, "path": output.path,
                    "media_type": "application/vnd.report+json",
                }}
                if {declare_primary!r}:
                    artifact["primary"] = False
                return {{"artifacts": [artifact]}}
            """
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )
    result = report["result"]
    artifact, details = result["artifacts"]
    assert artifact["name"] == "data"
    assert artifact["storage_path"] == result["output_path"]
    assert artifact["media_type"] == "application/vnd.report+json"
    assert artifact["size_bytes"] == 2
    assert artifact["primary"] is (not declare_primary)
    assert Path(result["output_path"]).read_text() == "{}"
    assert details["name"] == "details"
    assert Path(details["output_path"]).read_text() == "{}"


@pytest.mark.parametrize("operation", ["check", "build"])
@pytest.mark.parametrize("selection", ["absolute", "relative", "command"])
def test_python_rejects_unsupported_interpreter_before_plugin_import(
    tmp_path, environment, operation, selection
):
    source = tmp_path / "old-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    marker = tmp_path / "host-started.txt"
    binaries = tmp_path / "forbidden-tools"
    environment["PATH"] = os.pathsep.join(
        entry for entry in environment["PATH"].split(os.pathsep) if os.path.isabs(entry)
    )
    directory = binaries if selection == "command" else tmp_path
    selected = executable(
        directory / "pnms-test-interpreter",
        "import sys\n"
        "from pathlib import Path\n"
        "if '-c' in sys.argv:\n"
        "    print('3.10.14')\n"
        "else:\n"
        f"    Path({str(marker)!r}).touch()\n",
    )
    option = {
        "absolute": str(selected),
        "relative": f"./{selected.name}",
        "command": selected.name,
    }[selection]
    result = cli(
        operation, source, "--python", option, cwd=tmp_path, environment=environment
    )
    assert result.returncode == 2
    assert "Python 3.11 or newer" in result.stderr
    assert "Python 3.10.14" in result.stderr
    assert str(selected) in result.stderr
    assert not marker.exists()
    assert not result.stdout


def test_foreground_python_host_reports_progress_on_stderr(tmp_path, environment):
    source = tmp_path / "foreground-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    repository = tmp_path / "test-repository"
    scripts = repository / "scripts"
    scripts.mkdir(parents=True)
    (repository / "native-inference").mkdir()
    (scripts / "plugin_runtime.py").write_text(
        "def load_plugin_manifest(path):\n"
        "    return {'runtime': {'kind': 'python'}, 'metadata': {'id': 'foreground-python'}}\n"
    )
    (scripts / "plugin_dev.py").write_text(
        textwrap.dedent(
            """\
            import os
            import sys

            def run_local_plugin(*args, **kwargs):
                print("Python host progress")
                os.write(1, b"Python child progress\\n")
                return {"status": "stopped", "python": sys.executable,
                        "worker_python": os.environ["PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE"]}
            """
        )
    )
    environment["PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE"] = "/some/other/python"
    result = cli(
        "serve",
        source,
        "--dev",
        "--repository",
        repository,
        cwd=tmp_path,
        environment=environment,
    )
    assert succeeded(result) == {
        "status": "stopped",
        "python": sys.executable,
        "worker_python": sys.executable,
    }
    assert "Python host progress" in result.stderr
    assert "Python child progress" in result.stderr


@pytest.mark.parametrize("early_results", [False, True])
def test_python_run_links_implicit_stage_transitions(
    tmp_path, environment, early_results
):
    source = tmp_path / "implicit-pipeline-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\ndef prepare(ctx):\n"
            '    stage = next(stage for stage in ctx["stage_context"]["pipeline"] if stage["id"] == "results")\n'
            '    assert stage["next"] is None\n'
            '    return {"parameters": {"value": 7, "doubled": 14}}\n'
        )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    phases = ["prepare", "execute", "postprocess", "results"]
    if early_results:
        phases[-2:] = ["results", "postprocess"]
    stages = [
        {
            "id": phase,
            "phase": phase,
            "handler": "persist_results" if phase == "results" else "plugin_phase",
            "queue": phase,
        }
        for phase in phases
    ]
    if early_results:
        stages[-2]["next"] = "postprocess"
    manifest["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(manifest))
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')

    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )

    expected = ["prepare", "execute"] if early_results else phases[:-1]
    assert report["coverage"]["executed_phases"] == expected
    assert report["coverage"]["complete_workflow"] == (not early_results)
    assert report["result"]["doubled"] == 14


@pytest.mark.parametrize(
    "authored_tail", [("results", "publish"), ("publish", "results")]
)
@pytest.mark.parametrize("command", ["check", "run"])
def test_direct_python_rejects_reachable_authored_publication(
    tmp_path, environment, authored_tail, command
):
    source = tmp_path / "publication-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    handlers = {
        "prepare": "plugin_phase",
        "execute": "plugin_phase",
        "publish": "publish_outputs",
        "results": "persist_results",
    }
    manifest["pipeline"]["stages"] = [
        {"id": phase, "phase": phase, "handler": handlers[phase], "queue": phase}
        for phase in ("prepare", "execute", *authored_tail)
    ]
    manifest_path.write_text(yaml.safe_dump(manifest))
    with (source / "workflow.py").open("a", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                """

                def prepare(ctx):
                    return {"stage_links": [
                        [stage["id"], stage["next"]]
                        for stage in ctx["stage_context"]["pipeline"]
                    ]}
                """
            )
        )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')
    arguments = ["--dev", "--input", request] if command == "run" else []

    full = cli(command, *arguments, cwd=source, environment=environment)
    assert full.returncode == 2, full.stderr or full.stdout
    assert "does not support publish stages (publish_outputs)" in full.stderr
    assert "pnms serve --dev" in full.stderr

    partial = succeeded(
        cli(
            command,
            *arguments,
            "--through-phase",
            "prepare",
            cwd=source,
            environment=environment,
        )
    )
    assert partial["coverage"]["executed_phases"] == ["prepare"]
    assert partial["coverage"]["complete_workflow"] is False
    outcome = partial["example_run" if command == "check" else "result"]
    assert outcome["stage_links"] == [
        ["prepare", "execute"],
        ["execute", "publish"],
        ["publish", "results"],
        ["results", None],
    ]
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize(
    ("authored_next", "prepare_updates", "bypasses_execute"),
    [
        pytest.param("postprocess", {}, False, id="authored-jump"),
        pytest.param(None, {}, False, id="authored-null"),
        pytest.param("execute", {"next_stage_id": None}, False, id="prepare-null"),
        pytest.param(
            "execute", {"next_stage_id": "postprocess"}, True, id="prepare-jump"
        ),
    ],
)
def test_python_run_uses_service_stage_order_with_prepare_override(
    tmp_path, environment, authored_next, prepare_updates, bypasses_execute
):
    source = tmp_path / "routed-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "postprocess",
            cwd=tmp_path,
            environment=environment,
        )
    )
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            f"""

            def prepare(ctx):
                return {prepare_updates!r}

            def execute(ctx):
                return {{"status": "failed", "error": "execute was reached"}}

            def postprocess(result, ctx):
                return {{"bypassed": True}}
            """
        )
    )
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["pipeline"]["stages"] = [
        {
            "id": phase,
            "phase": phase,
            "handler": "persist_results" if phase == "results" else "plugin_phase",
            "queue": "execute.python.test" if phase == "execute" else phase,
            "next": next_stage,
        }
        for phase, next_stage in [
            ("prepare", authored_next),
            ("execute", "postprocess"),
            ("postprocess", "results"),
            ("results", None),
        ]
    ]
    manifest_path.write_text(yaml.safe_dump(manifest))
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')
    result = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment=environment,
    )
    assert result.returncode == (2 if bypasses_execute else 1), (
        result.stderr or result.stdout
    )
    if bypasses_execute:
        assert "Python workflow did not exercise the execute phase" in result.stderr
        partial = succeeded(
            cli(
                "run",
                source,
                "--dev",
                "--input",
                request,
                "--through-phase",
                "postprocess",
                cwd=tmp_path,
                environment=environment,
            )
        )
        assert partial["result"]["bypassed"] is True
        assert partial["coverage"]["executed_phases"] == ["prepare", "postprocess"]
    else:
        report = json.loads(result.stdout)
        assert report["status"] == "failed"
        assert report["result"]["error"] == "execute was reached"
        assert report["coverage"]["executed_phases"] == ["prepare", "execute"]
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


@pytest.mark.parametrize(
    ("prepare_updates", "expected"),
    [
        pytest.param(
            {"operation": None, "parameters": None},
            {"operation": "run", "parameters": {"value": 7}},
            id="null",
        ),
        pytest.param(
            {"operation": "", "parameters": {}},
            {"operation": "", "parameters": {}},
            id="empty",
        ),
    ],
)
def test_python_run_applies_non_null_prepare_updates(
    tmp_path, environment, prepare_updates, expected
):
    source = tmp_path / "prepare-fields"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    workflow = source / "workflow.py"
    with workflow.open("a", encoding="utf-8") as handle:
        handle.write(
            f"\n\ndef prepare(ctx):\n    return {prepare_updates!r}\n"
            "\n\ndef execute(ctx):\n"
            '    return {"prepared": {"operation": ctx["operation"], "parameters": ctx["parameters"]}}\n'
        )
    request = tmp_path / "request.json"
    request.write_text('{"value": 7}')

    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert report["result"]["prepared"] == expected


@pytest.mark.parametrize("command", ["run", "check"])
def test_full_python_execution_requires_execute(tmp_path, environment, command):
    source = tmp_path / "prepare-only-route"
    legacy_init(source, environment)
    with (source / "workflow.py").open("a") as workflow:
        workflow.write(
            '\n\ndef prepare(ctx):\n    return {"next_stage_id": "results"}\n'
        )
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')
    arguments = ["--dev", "--input", request] if command == "run" else []
    invoke = partial(cli, cwd=tmp_path, environment=environment)

    rejected = invoke(command, source, *arguments)

    assert rejected.returncode == 2, rejected.stderr or rejected.stdout
    assert "Python workflow did not exercise the execute phase" in rejected.stderr
    assert "Executed phases ['prepare']." in rejected.stderr
    allowed = succeeded(
        invoke(command, source, *arguments, "--through-phase", "prepare")
    )
    assert allowed["coverage"]["executed_phases"] == ["prepare"]
    assert allowed["coverage"]["complete_workflow"] is False


@pytest.mark.parametrize("options", [[], ["--config-only"]], ids=["full", "config"])
def test_python_check_loads_workflow_once(tmp_path, environment, options):
    source = tmp_path / "register-once"
    legacy_init(source, environment)
    with (source / "workflow.py").open("a") as workflow:
        workflow.write(
            "\n\nimport builtins\n"
            "if hasattr(builtins, '_pnms_test_registered'):\n"
            "    raise RuntimeError('workflow loaded twice')\n"
            "builtins._pnms_test_registered = True\n"
        )

    checked = succeeded(
        cli("check", source, *options, cwd=tmp_path, environment=environment)
    )

    assert checked["status"] == ("valid" if options else "ready")


@pytest.mark.parametrize("command", ["run", "check"])
def test_python_through_phase_stops_before_route_that_skips_requested_hook(
    tmp_path, environment, command
):
    source = tmp_path / "routed-python"
    legacy_init(source, environment, "--pipeline", "postprocess")
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            """

            def prepare(ctx):
                return {"next_stage_id": "postprocess"}

            def execute(ctx):
                raise RuntimeError("execute must be bypassed")

            def postprocess(result, ctx):
                return {"bypassed": True}
            """
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')
    arguments = ["--dev", "--input", request] if command == "run" else []

    report = cli(
        command,
        source,
        *arguments,
        "--through-phase",
        "execute",
        cwd=tmp_path,
        environment=environment,
    )
    assert report.returncode != 0
    assert "Requested plugin phase 'execute' was not exercised" in report.stderr
    assert "Executed phases ['prepare']." in report.stderr


def test_python_through_phase_follows_manifest_stage_order(tmp_path, environment):
    source = tmp_path / "reordered-python"
    legacy_init(source, environment, "--pipeline", "postprocess")
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["pipeline"]["stages"] = [
        {
            "id": phase,
            "phase": phase,
            "handler": "plugin_phase",
            "queue": f"{phase}.python.test",
            "next": next_stage,
        }
        for phase, next_stage in [
            ("prepare", "postprocess"),
            ("execute", None),
            ("postprocess", "execute"),
        ]
    ]
    manifest_path.write_text(yaml.safe_dump(manifest))
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + '\n\ndef postprocess(result, ctx):\n    raise RuntimeError("postprocess must follow execute")\n'
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 2}')

    report = succeeded(
        cli(
            "run",
            source,
            "--dev",
            "--input",
            request,
            "--through-phase",
            "execute",
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert report["coverage"]["executed_phases"] == [
        "prepare",
        "execute",
    ]
    assert report["result"]["doubled"] == 4


def test_partial_check_is_not_reported_as_full_success_and_legacy_exit_is_unchanged(
    tmp_path, environment
):
    source = tmp_path / "partial-python"
    legacy_init(source, environment)
    path = source / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text())
    manifest["developer"] = {
        "readiness": {
            "recommended_check_phase": "prepare",
            "env": [{"name": "PNMS_COMPONENT_MISSING_DEPENDENCY", "required": True}],
        }
    }
    path.write_text(yaml.safe_dump(manifest))
    environment.pop("PNMS_COMPONENT_MISSING_DEPENDENCY", None)
    current = cli("check", source, cwd=tmp_path, environment=environment)
    assert current.returncode != 0
    report = json.loads(current.stdout)
    assert report["status"] == "needs_setup"
    assert report["coverage"]["executed_phases"] == ["prepare"]
    assert report["coverage"]["complete_workflow"] is False
    original = subprocess.run(
        [
            sys.executable,
            str(REPOSITORY / "scripts/plugin_dev.py"),
            "check",
            str(source),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert original.returncode == 0, original.stderr
    assert json.loads(original.stdout)["status"] == "needs_setup"


def test_custom_python_phase_executors_survive_common_build(tmp_path, environment):
    source = tmp_path / "custom-python"
    legacy_init(
        source,
        environment,
        "--runtime",
        "custom",
        "--executor-class",
        "custom.execute",
        "--phase-executor",
        "prepare=custom.prepare",
    )
    original = (source / "plugin.yaml").read_bytes()
    built = succeeded(cli("build", source, cwd=tmp_path, environment=environment))
    snapshot = Path(built["root"]) / built["python"]["plugin_root"]
    assert (snapshot / "plugin.yaml").read_bytes() == original
    manifest = yaml.safe_load(original)
    assert manifest["runtime"]["prepare_executor_class"] == "custom.prepare"
    assert (source / "plugin.yaml").read_bytes() == original


def test_fanout_direct_run_requires_service_and_prepare_check_remains_available(
    tmp_path, environment
):
    source = tmp_path / "ensemble-python"
    succeeded(
        cli(
            "init",
            source,
            "--pipeline",
            "ensemble",
            cwd=tmp_path,
            environment=environment,
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 8}')
    partial = succeeded(
        cli(
            "check",
            source,
            "--through-phase",
            "prepare",
            cwd=tmp_path,
            environment=environment,
        )
    )
    assert partial["coverage"]["executed_phases"] == ["prepare"]
    assert partial["coverage"]["complete_workflow"] is False
    direct = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment=environment,
    )
    assert direct.returncode != 0
    assert "fanout" in direct.stderr and "pnms serve" in direct.stderr


@pytest.mark.parametrize("mode", ["check", "dev", "frozen"])
@pytest.mark.parametrize(
    ("updates", "capability"),
    [
        pytest.param(
            {
                "fanout_items": [
                    {"item_index": 0, "parameters": {"value": 41}},
                    {"item_index": 1, "parameters": {"value": 42}},
                ]
            },
            "fanout",
            id="fanout",
        ),
        pytest.param(
            {
                "prefetch_plan": [
                    {
                        "kind": "file_copy",
                        "source_uri": "examples/default_request.json",
                        "target_artifact_name": "input",
                    }
                ]
            },
            "prefetch downloads",
            id="prefetch",
        ),
        pytest.param(
            {"batch_profile": {"enabled": True, "max_batch_size": 4}},
            "batching",
            id="batching",
        ),
        pytest.param(
            {
                "fanout_items": [],
                "prefetch_plan": [],
                "batch_profile": {"enabled": False},
            },
            None,
            id="inactive",
        ),
    ],
)
def test_direct_python_rejects_service_plans_from_execute(
    tmp_path, environment, mode, updates, capability
):
    source = tmp_path / "preprocess-python"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    stages = [
        ("prepare", "prepare", "plugin_phase"),
        ("preprocess", "execute", "plugin_phase"),
    ]
    if "prefetch_plan" in updates:
        stages.append(("prefetch", "prefetch", "prefetch"))
    stages.extend(
        [
            ("schedule", "schedule", "schedule"),
            ("execute", "execute", "plugin_phase"),
            ("results", "results", "persist_results"),
        ]
    )
    manifest["pipeline"] = {
        "stages": [
            {
                "id": stage_id,
                "phase": phase,
                "handler": handler,
                "queue": "execute.python.test" if phase == "execute" else phase,
                "next": stages[index + 1][0] if index + 1 < len(stages) else None,
            }
            for index, (stage_id, phase, handler) in enumerate(stages)
        ]
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    marker = tmp_path / "downstream-execute.txt"
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + textwrap.dedent(
            f"""

            def execute(ctx):
                from pathlib import Path

                if ctx["stage_context"]["current_stage_id"] == "preprocess":
                    return {{"_pipeline_updates": {updates!r}}}
                Path({str(marker)!r}).write_text("called", encoding="utf-8")
                return {{"value": ctx["parameters"]["value"]}}
            """
        )
    )
    request = source / "examples/default_request.json"
    request.write_text('{"value": 7}')

    if mode == "check":
        result = cli("check", cwd=source, environment=environment)
    else:
        if mode == "frozen":
            succeeded(cli("build", cwd=source, environment=environment))
        options = ["--dev"] if mode == "dev" else []
        result = cli(
            "run", "--input", request, *options, cwd=source, environment=environment
        )

    if capability is None:
        report = succeeded(result)
        outcome = report["example_run" if mode == "check" else "result"]
        assert outcome["value"] == 7
        assert report["coverage"]["complete_workflow"] is True
        assert marker.is_file()
    else:
        assert result.returncode == 2, result.stderr or result.stdout
        assert f"does not support {capability}" in result.stderr
        assert "pnms serve --dev" in result.stderr
        assert not marker.exists()
    assert not Path(environment["PNMS_FORBIDDEN_TOOL_MARKER"]).exists()


def test_python_rejects_native_flags_and_bad_requests_before_execution(
    tmp_path, environment
):
    source = tmp_path / "python-flags"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    flags = cli("build", source, "--gpu", "0", cwd=tmp_path, environment=environment)
    assert flags.returncode != 0
    assert "python" in flags.stderr.lower() and "native" in flags.stderr
    assert not (source / ".pnms/builds").exists()
    request = tmp_path / "request.json"
    request.write_text('{"value": "invalid"}')
    bad = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment=environment,
    )
    assert bad.returncode != 0
    assert "request" in bad.stderr.lower()
    extra = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        "--input-file",
        "mesh=mesh.dat",
        cwd=tmp_path,
        environment=environment,
    )
    assert extra.returncode != 0
    assert "native-only" in extra.stderr


def test_frozen_run_keeps_its_interpreter_while_dev_uses_new_configuration(
    tmp_path, environment
):
    source = tmp_path / "selected-environment"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    succeeded(cli("build", source, cwd=tmp_path, environment=environment))
    broken = executable(
        tmp_path / "new-environment-python",
        'import sys\nprint("selected development environment unavailable",file=sys.stderr)\nraise SystemExit(95)\n',
    )
    (source / "pnms.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": source.name,
                "runtime": "python",
                "plugin": ".",
                "build": {"python": str(broken)},
            }
        )
    )
    request = tmp_path / "request.json"
    request.write_text('{"value": 13}')
    normal = succeeded(
        cli("run", source, "--input", request, cwd=tmp_path, environment=environment)
    )
    assert normal["result"]["doubled"] == 26
    dev = cli(
        "run",
        source,
        "--dev",
        "--input",
        request,
        cwd=tmp_path,
        environment=environment,
    )
    assert dev.returncode != 0
    assert "selected development environment unavailable" in dev.stderr


@pytest.mark.parametrize("different_minor", [False, True])
def test_frozen_run_checks_the_recorded_python_major_and_minor(
    tmp_path, environment, different_minor
):
    source = tmp_path / "frozen-interpreter-version"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    venv_root = tmp_path / "selected-environment"
    venv.EnvBuilder(symlinks=sys.platform != "win32").create(venv_root)
    selected = venv_root / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    environment["PYTHONPATH"] += os.pathsep + sysconfig.get_path("purelib")
    built = succeeded(
        cli(
            "build", source, "--python", selected, cwd=tmp_path, environment=environment
        )
    )
    recorded = built["environment"]["python_version"]
    major, minor, patch, *_ = sys.version_info
    version = f"{major}.{minor + different_minor}.{patch + 1}"
    invoked = tmp_path / "host-started.txt"
    replacement = executable(
        tmp_path / "simulated-python",
        "import os, sys\n"
        "from pathlib import Path\n"
        "if '-I' in sys.argv and '-c' in sys.argv:\n"
        f"    print({version!r})\n"
        "else:\n"
        f"    Path({str(invoked)!r}).touch()\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n",
    )
    selected.unlink()
    replacement.replace(selected)

    request = tmp_path / "request.json"
    request.write_text('{"value": 13}')
    run = cli("run", source, "--input", request, cwd=tmp_path, environment=environment)
    if different_minor:
        assert run.returncode == 2
        assert (
            f"Build requires Python {major}.{minor} (recorded {recorded})" in run.stderr
        )
        assert f"found Python {version} at {selected}" in run.stderr
        assert not invoked.exists()
        assert not run.stdout
    else:
        assert succeeded(run)["result"]["doubled"] == 26
        assert invoked.exists()


@pytest.mark.parametrize("selection", ["flag", "descriptor"])
def test_python_container_environment_is_rejected_instead_of_ignored(
    tmp_path, environment, selection
):
    source = tmp_path / "python-environment"
    succeeded(cli("init", source, cwd=tmp_path, environment=environment))
    arguments = ["build", source]
    if selection == "flag":
        arguments += ["--environment", "container"]
    else:
        (source / "pnms.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "name": source.name,
                    "runtime": "python",
                    "plugin": ".",
                    "build": {"environment": "container"},
                }
            )
        )
        arguments += ["--plan"]
    result = cli(*arguments, cwd=tmp_path, environment=environment)
    assert result.returncode != 0
    assert "python" in result.stderr.lower() and "container" in result.stderr.lower()
    assert not (source / ".pnms/builds").exists()
