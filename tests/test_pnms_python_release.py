"""CPU component checks for release configuration of the existing Python stack."""

from copy import deepcopy
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from textwrap import indent
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import cli, images, python, service  # noqa: E402
from pnms_app.common import (  # noqa: E402
    digest,
    file_identity,
    inventory,
    legacy_module,
    write_json,
)
from pnms_app.python_release import (  # noqa: E402
    configure,
    prepare,
    start,
    validate_python_manifest,
)


def manifest():
    return {
        "metadata": {"id": "my-python-plugin"},
        "runtime": {
            "kind": "python",
            "entrypoint": "workflow.py",
            "executor_class": "custom.cpu",
        },
        "resources": {
            "defaults": {"device_kind": "cpu", "gpus_required": 0, "memory_mb": 1024}
        },
        "pipeline": {
            "stages": [
                {
                    "id": "prepare",
                    "phase": "prepare",
                    "handler": "plugin_phase",
                    "queue": "prepare",
                    "next": "execute",
                },
                {
                    "id": "execute",
                    "phase": "execute",
                    "handler": "plugin_phase",
                    "queue": "execute.custom.cpu",
                    "next": "results",
                },
                {
                    "id": "results",
                    "phase": "results",
                    "handler": "persist_results",
                    "queue": "results",
                    "next": None,
                },
            ]
        },
    }


@pytest.mark.parametrize("field", ["json_schema", "form_schema"])
@pytest.mark.parametrize("reference_kind", ["absolute", "outside"])
def test_authored_python_manifest_requires_contained_ingress_schema_paths(
    tmp_path, field, reference_kind
):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    authored = manifest()
    authored["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "default_content_type": "application/json",
        "operations": {"default": "run", "allowed": ["run"]},
        field: "schemas/unused.json",
    }
    authored["runtime"]["entrypoint"] = "../unused.py"
    authored["outputs"] = {"result_schema": "../unused.json"}
    manifest_path = plugin / "plugin.yaml"
    validate_python_manifest(authored, manifest_path, None)

    authored["ingress"][field] = (
        str(plugin / "unused.json")
        if reference_kind == "absolute"
        else "../unused.json"
    )
    with pytest.raises(
        ValueError, match=rf"ingress\.{field} must be a plugin-relative path"
    ):
        validate_python_manifest(authored, manifest_path, None)


def test_python_release_registers_new_cpu_executor_and_isolates_plugin():
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    before = deepcopy(base)
    result = configure(
        manifest(),
        base,
        python="/opt/server/bin/python",
        legacy=legacy_module(ROOT, "plugin_dev"),
    )
    environments = result["runtime_config"]["python_runtime_envs"]
    assert "custom.cpu" in environments, (
        "release must register the declared Python executor"
    )
    assert environments["custom.cpu"]["launch"]["device_kind"] == "cpu"
    assert environments["custom.cpu"]["python_executable"] == "/opt/server/bin/python"
    assert "earth2-gpu" not in environments
    assert result["environment"]["PLUGIN_DIR"] == "/opt/pnms/plugins"
    assert result["environment"]["WORKFLOW_DIR"] == "/opt/pnms/plugin"
    assert (
        result["environment"]["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"]
        == "my-python-plugin"
    )
    assert result["environment"]["INFERENCE_STREAM"] == "physicsnemo:prepare"
    assert result["runtime_config"]["max_retries"] == base["max_retries"]
    assert base == before


def test_python_release_start_overrides_inherited_loopback_bind(tmp_path, monkeypatch):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text(yaml.safe_dump(manifest()))
    monkeypatch.setenv("PHYSICSNEMO_SERVE_BIND_HOST", "127.0.0.1")
    prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )
    env = {}
    monkeypatch.setattr(os, "execvpe", lambda _command, _args, child: env.update(child))

    start(root=tmp_path)

    assert env["PHYSICSNEMO_SERVE_BIND_HOST"] == "0.0.0.0"


@pytest.mark.parametrize("queue", ["prepare-batch", "prepare%batch"])
@pytest.mark.parametrize(
    "base_prefix,prefix",
    [
        ("physicsnemo:", "physicsnemo:"),
        ("pnms%test:", "pnms%test:"),
        ("pnms%test", "pnms%test:"),
    ],
)
def test_python_release_start_preserves_literal_inference_stream(
    tmp_path, monkeypatch, queue, base_prefix, prefix
):
    authored = manifest()
    authored["pipeline"]["stages"][0]["queue"] = queue
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    base["stream_prefix"] = base_prefix
    launch = configure(
        authored,
        base,
        python="/opt/server/bin/python",
        legacy=legacy_module(ROOT, "plugin_dev"),
    )
    write_json(tmp_path / "python-launch.json", launch)
    env = {}
    monkeypatch.setattr(os, "execvpe", lambda _command, _args, child: env.update(child))

    start(root=tmp_path)

    assert launch["runtime_config"]["stream_prefix"] == prefix
    assert queue in launch["runtime_config"]["streams"]
    # The packaged entrypoint interpolates this value into Supervisor's
    # program environment, which expands percent escapes before passing it on.
    for name, value in {
        "INFERENCE_STREAM": prefix + queue,
        "REDIS_STREAM_PREFIX": prefix,
        "PREFETCH_STREAM": prefix + "prefetch",
    }.items():
        assert launch["environment"][name] == value
        assert env[name] % {} == value

    launcher = legacy_module(ROOT, "runtime_env_launcher")
    worker = legacy_module(ROOT, "inference_worker")
    runtime_config = launch["runtime_config"]
    config_path = tmp_path / "worker_runtime_config.json"
    write_json(config_path, runtime_config)
    # The entrypoint gives this program a decoded STREAM_PREFIX. Supervisor's
    # inherited environment still provides REDIS_STREAM_PREFIX to the launcher.
    monkeypatch.setenv("STREAM_PREFIX", env["REDIS_STREAM_PREFIX"] % {})
    monkeypatch.setenv("REDIS_STREAM_PREFIX", env["REDIS_STREAM_PREFIX"])
    monkeypatch.setenv("PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG", str(config_path))
    monkeypatch.setenv(
        "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES", env["PHYSICSNEMO_SERVE_EXECUTOR_CLASSES"]
    )
    monkeypatch.setenv("PHYSICSNEMO_SERVE_EARTH2STUDIO_DATA_CACHE_ROOT", str(tmp_path))
    child_environment = {}
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda argv, *, env, **kwargs: child_environment.update(env),
    )
    (spec,) = launcher._load_launch_specs()
    launcher.spawn_worker(spec)

    (results_input,) = runtime_config["roles"]["results"]["inputs"]
    results_key = runtime_config["stream_prefix"] + results_input["stream"]
    monkeypatch.setattr(
        worker, "REDIS_STREAM_PREFIX", child_environment["REDIS_STREAM_PREFIX"]
    )
    assert worker.resolve_output_stream(results_input["stream"]) == results_key


@pytest.mark.parametrize(
    "base_prefix,authored_queue,physical_key",
    [
        ("tenant", None, "tenant:results"),
        ("tenant", "tenantish:postprocess", "tenant:tenantish:postprocess"),
        ("tenant%:", "other:post%", "tenant%:other:post%"),
    ],
)
def test_python_image_completion_matches_role_subscription(
    tmp_path, monkeypatch, base_prefix, authored_queue, physical_key
):
    worker = legacy_module(ROOT, "inference_worker")
    authored = manifest()
    stages = authored["pipeline"]["stages"]
    prefix = base_prefix if base_prefix.endswith(":") else base_prefix + ":"
    role = "results"
    if authored_queue is not None:
        role = "postprocess"
        stages[1]["next"] = role
        stages.insert(
            2,
            {
                "id": role,
                "phase": role,
                "handler": "plugin_phase",
                "queue": authored_queue,
                "next": "results",
            },
        )
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    manifest_path = plugin / "plugin.yaml"
    source = yaml.safe_dump(authored)
    manifest_path.write_text(source)
    base = tmp_path / "base.json"
    write_json(base, {"stream_prefix": base_prefix})

    launch = prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base)
    runtime = launch["runtime_config"]
    manifest_stages = yaml.safe_load(manifest_path.read_text())["pipeline"]["stages"]
    (role_input,) = runtime["roles"][role]["inputs"]
    # RedisTransport subscribes using the configured prefix plus the role input.
    subscription = runtime["stream_prefix"] + role_input["stream"]
    redis = Mock()
    monkeypatch.setattr(
        worker, "REDIS_STREAM_PREFIX", launch["environment"]["REDIS_STREAM_PREFIX"]
    )
    monkeypatch.setenv("GPU_DEVICE_KIND", "cpu")
    worker.complete_job(
        redis,
        prefix + "execute.custom.cpu",
        {
            "payload": json.dumps(
                {
                    "workflow_id": authored["metadata"]["id"],
                    "stage_context": {
                        "pipeline": manifest_stages,
                        "current_stage_id": "execute",
                        "current_phase": "execute",
                    },
                }
            ),
        },
        {"run_id": "run-1", "status": "succeeded"},
    )

    assert redis.xadd.call_args_list[0].args[0] == subscription == physical_key
    assert redis.xadd.call_count == 1
    logical_queue = authored_queue or "results"
    assert role_input["stream"] == manifest_stages[2]["queue"] == logical_queue
    assert launch["environment"]["INFERENCE_STREAM"] == prefix + "prepare"
    assert manifest_path.read_text() == source


@pytest.mark.parametrize(
    "base_prefix,stage_index,queue,prefix",
    [
        ("physicsnemo:", 0, "physicsnemo:prepare", "physicsnemo:"),
        ("tenant", 1, "tenant:execute.custom.cpu", "tenant:"),
        (" tenant ", 2, "tenant:results.custom", "tenant:"),
        ("tenant%", 2, "tenant%:tenant%:results%", "tenant%:"),
        (None, 2, "physicsnemo:release", "physicsnemo:"),
    ],
)
def test_python_image_rejects_queues_with_the_deployment_prefix(
    tmp_path, base_prefix, stage_index, queue, prefix
):
    authored = manifest()
    stage = authored["pipeline"]["stages"][stage_index]
    stage["queue"] = queue
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    manifest_path = plugin / "plugin.yaml"
    source = yaml.safe_dump(authored)
    manifest_path.write_text(source)
    base = tmp_path / "base.json"
    write_json(base, {} if base_prefix is None else {"stream_prefix": base_prefix})

    with pytest.raises(
        ValueError, match="Declare a logical queue name without the prefix"
    ) as error:
        prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base)

    message = str(error.value)
    assert repr(stage["id"]) in message
    assert repr(queue) in message
    assert repr(prefix) in message
    assert manifest_path.read_text() == source
    assert not (tmp_path / "worker_runtime_config.json").exists()
    assert not (tmp_path / "python-launch.json").exists()


@pytest.mark.parametrize(
    ("field", "character"),
    [
        pytest.param("queue", '"', id="queue-quote"),
        pytest.param("stream_prefix", '"', id="prefix-quote"),
        pytest.param("queue", "\r", id="carriage-return"),
        pytest.param("queue", "\n", id="newline"),
        pytest.param("queue", "\0", id="null"),
    ],
)
def test_python_release_rejects_inference_stream_that_breaks_supervisor(
    field, character
):
    authored = manifest()
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    if field == "queue":
        authored["pipeline"]["stages"][0]["queue"] = f"prepare{character}batch"
    else:
        base["stream_prefix"] = f"pnms{character}test:"
    with pytest.raises(ValueError, match="inference stream.*Supervisor"):
        configure(
            authored,
            base,
            python="/opt/server/bin/python",
            legacy=legacy_module(ROOT, "plugin_dev"),
        )


@pytest.mark.parametrize("name", ["10:30", "1:02:03.50"])
@pytest.mark.parametrize(
    "operation_fields",
    [
        pytest.param("operation: {name}", id="alias"),
        pytest.param("operations: {{default: {name}}}", id="default-only"),
        pytest.param(
            "operations: {{default: {name}, allowed: [fallback, {name}]}}",
            id="default-and-allowed",
        ),
    ],
)
def test_image_prepare_preserves_sexagesimal_operation_names(
    tmp_path, monkeypatch, name, operation_fields
):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    manifest_path = plugin / "plugin.yaml"
    source = (
        yaml.safe_dump(manifest())
        + f"ingress:\n  {operation_fields.format(name=name)}\n"
    )
    manifest_path.write_text(source)
    configure_release = Mock(wraps=configure)
    monkeypatch.setattr("pnms_app.python_release.configure", configure_release)

    prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )

    operations = configure_release.call_args.args[0]["ingress"]["operations"]
    allowed = ["fallback", name] if "allowed:" in operation_fields else [name]
    assert operations == {"default": name, "allowed": allowed}
    assert manifest_path.read_text() == source


@pytest.mark.parametrize(
    ("ingress", "media_type"),
    [
        pytest.param(
            {"default_content_type": "multipart/form-data", "form_schema_inline": {}},
            "multipart/form-data",
            id="empty-form-schema",
        ),
        pytest.param(
            {"files": [], "request_schema_inline": {"type": "object"}},
            "multipart/form-data",
            id="empty-file-list-with-schema-alias",
        ),
        pytest.param(None, "application/json", id="no-ingress"),
        pytest.param(
            {"content_type": "application/json", "form_schema_inline": {}},
            "application/json",
            id="explicit-content-type",
        ),
        pytest.param(
            {"content_types": ["application/json"], "files": []},
            "application/json",
            id="explicit-content-types",
        ),
    ],
)
def test_image_prepare_infers_ingress_content_type(
    tmp_path, monkeypatch, ingress, media_type
):
    import plugin_runtime

    authored = manifest()
    if ingress is not None:
        authored["ingress"] = ingress
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    manifest_path = plugin / "plugin.yaml"
    source = yaml.safe_dump(authored)
    manifest_path.write_text(source)

    load_manifest = plugin_runtime.load_plugin_manifest

    def load_with_default_files(path):
        expanded = load_manifest(path)
        expanded["ingress"].setdefault("files", [])
        return expanded

    monkeypatch.setattr(plugin_runtime, "load_plugin_manifest", load_with_default_files)
    configure_release = Mock(wraps=configure)
    monkeypatch.setattr("pnms_app.python_release.configure", configure_release)

    launch = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )

    normalized = configure_release.call_args.args[0]["ingress"]
    assert normalized["content_types"] == [media_type]
    assert normalized["default_content_type"] == media_type
    if ingress and "request_schema_inline" in ingress:
        assert normalized["form_schema_inline"] == ingress["request_schema_inline"]
        assert "json_schema_inline" not in normalized
    assert launch["workflow_id"] == authored["metadata"]["id"]
    assert manifest_path.read_text() == source


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("next", "unknown-stage", "references unknown next stage 'unknown-stage'"),
        (
            "operations",
            {"default": "run", "allowed": []},
            "ingress.operations.allowed must contain at least one operation",
        ),
        (
            "operations",
            {"default": 42, "allowed": [42]},
            "ingress.operations.default must be a non-empty string",
        ),
        ("operation", 10.5, "ingress.operations must be an object"),
        (
            "operations",
            {"default": "run", "allowed": ["run", 10.5]},
            "ingress.operations.allowed[] must be a string",
        ),
        (
            "default_content_type",
            "application/xml",
            "default content type 'application/xml' must be present in ingress.content_types",
        ),
        (
            "content_types",
            [],
            "ingress.content_types must contain at least one content type",
        ),
        (
            "files",
            [{"name": "sample", "media_types": ["text/plain"], "max_size_mb": 1}],
            "file upload fields require 'multipart/form-data' in ingress.content_types",
        ),
    ],
)
def test_image_prepare_rejects_invalid_authored_manifest(
    tmp_path, field, value, message
):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    authored = manifest()
    if field == "next":
        authored["pipeline"]["stages"][0][field] = value
    else:
        authored["ingress"] = {field: value}
        if field == "files":
            authored["ingress"]["content_types"] = ["application/json"]
    (plugin / "plugin.yaml").write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError) as error:
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )

    assert message in str(error.value)
    assert not (tmp_path / "python-launch.json").exists()


@pytest.mark.parametrize("explicit_empty", [True, False])
def test_python_release_uses_entrypoint_prefix_when_base_has_no_prefix(explicit_empty):
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    base.pop("stream_prefix")
    if explicit_empty:
        base["stream_prefix"] = ""

    result = configure(
        manifest(),
        base,
        python="/opt/server/bin/python",
        legacy=legacy_module(ROOT, "plugin_dev"),
    )

    assert result["runtime_config"]["stream_prefix"] == "physicsnemo:"
    assert result["environment"]["REDIS_STREAM_PREFIX"] == "physicsnemo:"
    assert result["environment"]["INFERENCE_STREAM"] == "physicsnemo:prepare"


def test_python_release_retains_existing_selected_runtime_and_pipeline_tuning():
    legacy = legacy_module(ROOT, "plugin_dev")
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    authored = manifest()
    authored["runtime"]["executor_class"] = "physicsnemo-cfd-gpu"
    authored["runtime"]["prepare_executor_class"] = "earth2-cpu"
    authored["resources"]["defaults"].update(device_kind="gpu", gpus_required=1)
    authored["pipeline"] = {"profile": "batch"}
    authored = legacy_module(ROOT, "plugin_runtime").expand_plugin_manifest(authored)
    result = configure(
        authored,
        base,
        python="/opt/server/bin/python",
        legacy=legacy,
    )
    environments = result["runtime_config"]["python_runtime_envs"]
    assert (
        environments["physicsnemo-cfd-gpu"]["python_executable"]
        == "/opt/physicsnemo-cfd-venv/bin/python"
    )
    assert environments["physicsnemo-cfd-gpu"]["launch"]["enabled"] is True
    assert (
        environments["physicsnemo-cfd-gpu"]["launch"]["tags"]
        == base["python_runtime_envs"]["physicsnemo-cfd-gpu"]["launch"]["tags"]
    )
    assert (
        environments["earth2-cpu"]["python_executable"]
        == "/opt/physicsnemo-serve-venv/bin/python"
    )
    assert (
        environments["physicsnemo-cfd-gpu"]["env"]
        == base["python_runtime_envs"]["physicsnemo-cfd-gpu"]["env"]
    )
    assert (
        result["runtime_config"]["roles"]["prepare"]["config"]
        == base["roles"]["prepare"]["config"]
    )


@pytest.mark.parametrize("has_base_config", [True, False])
def test_image_prepare_honors_aifs2ens_prepare_timeout(tmp_path, has_base_config):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    manifest_path = ROOT / "plugins/earth2-aifs2ens/plugin.yaml"
    (plugin / "plugin.yaml").write_text(manifest_path.read_text())
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    if not has_base_config:
        base["roles"]["prepare"]["config"] = None
    base_path = tmp_path / "base-runtime.json"
    write_json(base_path, base)

    prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_path)

    roles = json.loads((tmp_path / "worker_runtime_config.json").read_text())["roles"]
    assert roles["prepare"]["config"] == {
        **(base["roles"]["prepare"]["config"] or {}),
        "hook_timeout_secs": 7200,
    }
    assert "postprocess" not in roles


def test_image_prepare_preserves_base_timeout_for_unset_hook(tmp_path):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="postprocess")
    manifest_path = plugin / "plugin.yaml"
    authored = yaml.safe_load(manifest_path.read_text())
    authored["runtime"]["hook_timeout_seconds"] = {"postprocess": 1800}
    manifest_path.write_text(yaml.safe_dump(authored))
    base_path = ROOT / "scripts/worker_runtime_config.json"
    base = json.loads(base_path.read_text())

    launch = prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_path)

    roles = launch["runtime_config"]["roles"]
    assert roles["prepare"]["config"] == base["roles"]["prepare"]["config"]
    assert roles["postprocess"]["config"] == {
        **base["roles"]["postprocess"]["config"],
        "hook_timeout_secs": 1800,
    }


@pytest.mark.parametrize("launch", [{}, {"launch": None}])
def test_python_release_retains_phase_only_runtime(launch):
    legacy = legacy_module(ROOT, "plugin_dev")
    authored = manifest()
    authored["runtime"]["prepare_executor_class"] = "prepare.only"
    phase_runtime = {"python_executable": sys.executable, "env": {}, **launch}
    result = configure(
        authored,
        {"python_runtime_envs": {"prepare.only": phase_runtime}},
        python=sys.executable,
        legacy=legacy,
    )
    assert (
        result["runtime_config"]["python_runtime_envs"]["prepare.only"] == phase_runtime
    )
    assert result["environment"]["PHYSICSNEMO_SERVE_EXECUTOR_CLASSES"] == "custom.cpu"


@pytest.mark.parametrize(
    "executor_class",
    [
        pytest.param("team,model", id="comma"),
        pytest.param(" team-model", id="surrounding-whitespace"),
        pytest.param("team\0model", id="null"),
    ],
)
def test_python_image_prepare_rejects_unselectable_executor_class(
    tmp_path, executor_class
):
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    authored = manifest()
    authored["runtime"]["executor_class"] = executor_class
    authored["pipeline"] = {"profile": "simple"}
    (plugin / "plugin.yaml").write_text(yaml.safe_dump(authored))

    with pytest.raises(
        ValueError, match=r"executor class.*PHYSICSNEMO_SERVE_EXECUTOR_CLASSES"
    ):
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )

    assert not (tmp_path / "python-launch.json").exists()


def test_python_release_rejects_unselectable_inherited_executor_class():
    authored = manifest()
    authored["pipeline"] = {"profile": "batch"}
    authored = legacy_module(ROOT, "plugin_runtime").expand_plugin_manifest(authored)
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    base["python_runtime_envs"]["team,model"] = {
        "python_executable": sys.executable,
        "launch": {"enabled": True, "device_kind": "cpu"},
    }

    with pytest.raises(
        ValueError, match=r"team,model.*PHYSICSNEMO_SERVE_EXECUTOR_CLASSES"
    ):
        configure(
            authored,
            base,
            python=sys.executable,
            legacy=legacy_module(ROOT, "plugin_dev"),
        )


def test_python_release_rejects_empty_runtime_executor_key():
    legacy = legacy_module(ROOT, "plugin_dev")
    authored = manifest()
    authored["pipeline"] = {"profile": "batch"}
    authored = legacy_module(ROOT, "plugin_runtime").expand_plugin_manifest(authored)
    base = {
        "python_runtime_envs": {
            "": {"python_executable": sys.executable, "launch": {"enabled": True}}
        }
    }

    with pytest.raises(ValueError, match="python_runtime_envs.*nonempty.*executor"):
        configure(authored, base, python=sys.executable, legacy=legacy)


@pytest.mark.parametrize("max_retries", [0, -1, True, "1", 1.0, 2**64])
def test_python_release_rejects_invalid_max_retries(max_retries):
    with pytest.raises(ValueError, match="max_retries.*positive.*integer"):
        configure(
            manifest(),
            {"max_retries": max_retries},
            python=sys.executable,
            legacy=legacy_module(ROOT, "plugin_dev"),
        )


def test_existing_e2s_plugin_inherits_gpu_launch_from_image_base():
    legacy = legacy_module(ROOT, "plugin_dev")
    authored = legacy.load_plugin_manifest(
        ROOT / "plugins/e2s-deterministic/plugin.yaml"
    )
    assert authored["resources"]["defaults"] is None
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    base_launch = base["python_runtime_envs"]["earth2-gpu"]["launch"]
    result = configure(authored, base, python=sys.executable, legacy=legacy)
    launch = result["runtime_config"]["python_runtime_envs"]["earth2-gpu"]["launch"]
    assert launch == {**base_launch, "enabled": True}
    assert launch["device_kind"] == "gpu"


@pytest.mark.parametrize("route", ["simple", "inherited", "misordered"])
def test_image_configuration_rejects_gpu_execute_without_scheduler(tmp_path, route):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, runtime_profile="custom", executor_class="earth2-gpu")
    manifest_path = plugin / "plugin.yaml"
    if route == "inherited":
        authored = yaml.safe_load(manifest_path.read_text())
        authored["resources"]["defaults"] = None
        manifest_path.write_text(yaml.safe_dump(authored))
    if route == "misordered":
        authored = legacy.load_plugin_manifest(manifest_path)
        stages = authored["pipeline"]["stages"]
        stages[0]["next"] = "schedule"
        stages[1]["queue"] = "custom-execution"
        stages.insert(
            2,
            {
                "id": "schedule",
                "phase": "schedule",
                "handler": "schedule",
                "queue": "schedule",
                "next": "execute",
            },
        )
        manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match=r"GPU executor 'earth2-gpu'.*schedule stage"):
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
            python=sys.executable,
        )

    assert not (tmp_path / "python-launch.json").exists()
    assert not (tmp_path / "worker_runtime_config.json").exists()


@pytest.mark.parametrize(
    "phase,prefetch_setting",
    [("publish", None), ("prefetch", "false"), ("prefetch", "0"), ("prefetch", None)],
)
def test_image_configuration_uses_effective_gpu_stage_order(
    tmp_path, monkeypatch, phase, prefetch_setting
):
    if prefetch_setting is None:
        monkeypatch.delenv("USE_PREFETCH", raising=False)
    else:
        monkeypatch.setenv("USE_PREFETCH", prefetch_setting)
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(
        plugin,
        pipeline_profile="batch",
        runtime_profile="custom",
        executor_class="earth2-gpu",
    )
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages.insert(
        2,
        {
            "id": phase,
            "phase": phase,
            "handler": "publish_outputs" if phase == "publish" else "prefetch",
            "queue": phase,
        },
    )
    if phase == "publish":
        stages.insert(3, stages.pop())
    before = yaml.safe_dump(authored)
    manifest_path.write_text(before)

    options = {
        "root": tmp_path,
        "scripts": ROOT / "scripts",
        "base_config": ROOT / "scripts/worker_runtime_config.json",
        "python": sys.executable,
    }
    if phase == "prefetch" and prefetch_setting is None:
        with pytest.raises(ValueError, match="schedule stage"):
            prepare(**options)
        assert not (tmp_path / "python-launch.json").exists()
        return

    launch = prepare(**options)

    assert {"scheduler", phase} <= launch["runtime_config"]["roles"].keys()
    assert manifest_path.read_text() == before


@pytest.mark.parametrize(
    "first_queue,second_queue,error",
    [
        ("schedule", "schedule", None),
        ("schedule", "schedule-other", "same queue"),
        ("release", "release", "reserved release queue"),
        ("release ", "release ", "reserved release queue"),
        (" schedule", " schedule", "remove surrounding whitespace"),
        (
            yaml.safe_load("2026-12-06"),
            yaml.safe_load("2026-12-06"),
            None,
        ),
        ("on", "on", None),
        (yaml.safe_load("on"), yaml.safe_load("on"), "Quote the schedule queue"),
    ],
)
def test_image_configuration_checks_gpu_scheduler_queues(
    first_queue, second_queue, error
):
    authored = manifest()
    authored["resources"]["defaults"].update(device_kind="gpu", gpus_required=1)
    authored["pipeline"] = {"profile": "batch"}
    authored = legacy_module(ROOT, "plugin_runtime").expand_plugin_manifest(authored)
    stages = authored["pipeline"]["stages"]
    stages[1]["queue"] = first_queue
    stages[-1:-1] = [
        {**stages[1], "id": "schedule-other", "queue": second_queue},
        {**stages[2], "id": "execute-other"},
    ]
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    legacy = legacy_module(ROOT, "plugin_dev")

    if error:
        with pytest.raises(ValueError, match=error):
            configure(authored, base, python=sys.executable, legacy=legacy)
        return

    plan = configure(authored, base, python=sys.executable, legacy=legacy)
    inputs = plan["runtime_config"]["roles"]["scheduler"]["inputs"]
    assert [entry["stream"] for entry in inputs] == [str(first_queue), "release"]


@pytest.mark.parametrize(
    "queue,expected",
    [
        ("on", "on"),
        ("2026-12-06", "2026-12-06"),
        ("2026-12-06 12:34:56", "2026-12-06 12:34:56"),
        ("012", "012"),
        ("!!timestamp 2026-12-06 12:34:56", "2026-12-06 12:34:56"),
        ("true", None),
        ("42", None),
        ("null", None),
        ("!!int 012", None),
        ("10:30", None),
        ("1:02:03.50", None),
    ],
)
def test_image_configuration_preserves_authored_schedule_queue(
    tmp_path, queue, expected
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(
        plugin,
        pipeline_profile="batch",
        runtime_profile="custom",
        executor_class="earth2-gpu",
    )
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    authored["pipeline"]["stages"][1]["queue"] = "QUEUE_PLACEHOLDER"
    manifest_path.write_text(
        yaml.safe_dump(authored).replace("QUEUE_PLACEHOLDER", queue)
    )

    options = {
        "root": tmp_path,
        "scripts": ROOT / "scripts",
        "base_config": ROOT / "scripts/worker_runtime_config.json",
        "python": sys.executable,
    }
    if expected is None:
        with pytest.raises(ValueError, match="Quote the schedule queue"):
            prepare(**options)
        return

    launch = prepare(**options)

    scheduler = launch["runtime_config"]["roles"]["scheduler"]
    assert [entry["stream"] for entry in scheduler["inputs"]] == [expected, "release"]


def test_image_configuration_rejects_earlier_gpu_scheduler_dispatch_to_prefetch():
    authored = manifest()
    authored["resources"]["defaults"].update(device_kind="gpu", gpus_required=1)
    authored["pipeline"] = {"profile": "batch"}
    authored = legacy_module(ROOT, "plugin_runtime").expand_plugin_manifest(authored)
    stages = authored["pipeline"]["stages"]
    stages[2:2] = [
        {
            "id": "prefetch",
            "phase": "prefetch",
            "handler": "prefetch",
            "queue": "prefetch",
        },
        {**stages[1], "id": "schedule-other"},
    ]
    with pytest.raises(
        ValueError, match="schedule stage.*immediately followed by execute"
    ):
        configure(
            authored,
            {},
            python=sys.executable,
            legacy=legacy_module(ROOT, "plugin_dev"),
        )


@pytest.mark.parametrize(
    "base_storage,publication_override,error",
    [
        (True, None, None),
        (False, None, None),
        (True, '{"enabled": false}', "schedule stage"),
        (True, '{"enabled": true}', "requires a storage config"),
    ],
)
def test_image_configuration_honors_gpu_publication_override(
    tmp_path, monkeypatch, base_storage, publication_override, error
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(
        plugin,
        pipeline_profile="batch",
        runtime_profile="custom",
        executor_class="earth2-gpu",
    )
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[2:4] = [stages[3], stages[2]]
    manifest_path.write_text(yaml.safe_dump(authored))

    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    base["output_publication"] = {
        "enabled": True,
        "storage": {"type": "s3", "bucket": "example", "prefix": "runs"},
    }
    if not base_storage:
        del base["output_publication"]["storage"]
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base))
    env_name = "PHYSICSNEMO_SERVE_OUTPUT_PUBLICATION_CONFIG_JSON"
    options = {"root": tmp_path, "scripts": ROOT / "scripts", "base_config": base_path}
    if error:
        monkeypatch.setenv(env_name, publication_override)
        with pytest.raises(ValueError, match=error):
            prepare(**options)
        return

    monkeypatch.delenv(env_name, raising=False)
    assert "publish" in prepare(**options)["runtime_config"]["roles"]


@pytest.mark.parametrize("enabled", [True, False])
def test_image_configuration_honors_cpu_publication_override(
    tmp_path, monkeypatch, enabled
):
    legacy_module(ROOT, "plugin_dev").init_plugin(
        tmp_path / "plugin", pipeline_profile="simple"
    )
    base_path = ROOT / "scripts/worker_runtime_config.json"
    publication = {
        "enabled": True,
        "storage": {"type": "s3", "bucket": "example", "prefix": "runs"},
    }
    if not enabled:
        base = json.loads(base_path.read_text())
        base["output_publication"] = publication
        base_path = tmp_path / "base.json"
        base_path.write_text(json.dumps(base))
        publication = {"enabled": False}
    monkeypatch.setenv(
        "PHYSICSNEMO_SERVE_OUTPUT_PUBLICATION_CONFIG_JSON", json.dumps(publication)
    )

    launch = prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_path)

    config = json.loads((tmp_path / "worker_runtime_config.json").read_text())
    assert ("publish" in launch["environment"]["WORKERS"].split(",")) is enabled
    assert ("publish" in config["roles"]) is enabled
    assert config["output_publication"] == publication
    if enabled:
        assert [entry["stream"] for entry in config["roles"]["publish"]["inputs"]] == [
            "publish"
        ]


@pytest.mark.parametrize("pipeline_profile", ["simple", "batch"])
def test_image_configuration_does_not_import_user_workflow(tmp_path, pipeline_profile):
    legacy = legacy_module(ROOT, "plugin_dev")
    legacy.init_plugin(tmp_path / "plugin", pipeline_profile=pipeline_profile)
    workflow = tmp_path / "plugin/workflow.py"
    workflow.write_text(
        'raise RuntimeError("image packaging must not import my model")\n'
    )
    result = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
        python=sys.executable,
    )
    assert result["workflow_id"] == "plugin"
    assert (
        result["runtime_config"]["python_runtime_envs"]["python.test"]["launch"][
            "device_kind"
        ]
        == "cpu"
    )
    assert "must not import my model" in workflow.read_text()
    assert (
        json.loads((tmp_path / "python-launch.json").read_text())["workflow_id"]
        == "plugin"
    )


@pytest.mark.parametrize("profile", ["postprocess", "prefetch"])
def test_stock_cpu_image_routes_around_gpu_scheduler(tmp_path, profile):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile=profile)
    manifest_path = plugin / "plugin.yaml"
    manifest_path.write_text(
        manifest_path.read_text() + "\nconfiguration:\n  label: on\n"
    )
    authored_content = manifest_path.read_bytes()
    files = inventory(plugin, include_directories=True, include_execute_bits=True)
    authored = legacy.load_plugin_manifest(manifest_path)
    assert authored["resources"]["defaults"]["gpus_required"] == 0
    assert "schedule" in {stage["phase"] for stage in authored["pipeline"]["stages"]}

    launch = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )

    assert "scheduler" not in launch["runtime_config"]["roles"]
    assert "scheduler" not in launch["environment"]["WORKERS"].split(",")
    runtime_plugin = tmp_path / "plugins" / launch["workflow_id"]
    stages = legacy.load_plugin_manifest(runtime_plugin / "plugin.yaml")["pipeline"][
        "stages"
    ]
    phases = (
        ["prepare", "execute", "postprocess", "results"]
        if profile == "postprocess"
        else ["prepare", "prefetch", "execute", "results"]
    )
    assert [stage["phase"] for stage in stages] == phases
    assert [stage["next"] for stage in stages] == [
        *[stage["id"] for stage in stages[1:]],
        None,
    ]
    assert (tmp_path / "authored-plugin.yaml").read_bytes() == authored_content
    assert "label: on" in manifest_path.read_text()

    launch["environment"]["PLUGIN_DIR"] = str(tmp_path / "plugins")
    write_json(tmp_path / "python-launch.json", launch)
    command = [
        sys.executable,
        "-c",
        images.PYTHON_CONTENT_PROBE.replace("/opt/pnms/", tmp_path.as_posix() + "/"),
        "--directories",
        "--execute-bits",
        digest(files),
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
    assert json.loads(subprocess.check_output(command, env=env, text=True))[
        "plugin_digest"
    ] == digest(files)

    manifest_path.write_text(
        manifest_path.read_text().replace("label: on", "label: off")
    )
    probe = subprocess.run(command, env=env, capture_output=True, text=True)
    assert probe.returncode
    assert "Python runtime manifest differs" in probe.stderr


@pytest.mark.parametrize("profile", ["batch", "ensemble"])
def test_cpu_image_rejects_compact_scheduler_profile_without_gpu_pool(
    tmp_path, profile
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile=profile)
    base_path = tmp_path / "base.json"
    write_json(base_path, {"python_runtime_envs": {}})

    with pytest.raises(ValueError, match="scheduler requires an enabled GPU executor"):
        prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_path)


def test_cpu_image_rejects_explicit_scheduler_without_selected_gpu_pool(tmp_path):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="batch")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    authored["pipeline"] = {"stages": authored["pipeline"]["stages"][1:]}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match="scheduler requires an enabled GPU executor"):
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )

    assert not (tmp_path / "python-launch.json").exists()


def test_python_image_preserves_explicit_stages_with_compact_profile_name(tmp_path):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="postprocess")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    manifest_path.write_text(yaml.safe_dump(authored))
    before = manifest_path.read_bytes()

    launch = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )

    assert "scheduler" in launch["runtime_config"]["roles"]
    assert "earth2-gpu" in launch["environment"]["PHYSICSNEMO_SERVE_EXECUTOR_CLASSES"]
    assert manifest_path.read_bytes() == before


@pytest.mark.parametrize("merged_field", ["manifest", "pipeline"])
def test_python_release_rejects_authored_yaml_merge(tmp_path, merged_field):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="simple")
    manifest_path = plugin / "plugin.yaml"
    authored = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    stages = legacy.load_plugin_manifest(manifest_path)["pipeline"]["stages"]
    stages[0]["queue"] = "authored-prepare"
    if merged_field == "manifest":
        authored["pipeline"]["stages"] = stages
        document = "<<:\n" + indent(yaml.safe_dump(authored), "  ")
    else:
        authored.pop("pipeline")
        document = yaml.safe_dump(authored) + "pipeline:\n  profile: simple\n  <<:\n"
        document += indent(yaml.safe_dump({"stages": stages}), "    ")
    manifest_path.write_text(document, encoding="utf-8")

    with pytest.raises(ValueError, match="Spell out the merged fields"):
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )

    assert manifest_path.read_text(encoding="utf-8") == document
    assert not (tmp_path / "worker_runtime_config.json").exists()
    assert not (tmp_path / "python-launch.json").exists()


@pytest.mark.parametrize("explicit_stages", [False, True], ids=["compact", "explicit"])
def test_python_release_preserves_date_like_inline_request_schema(
    tmp_path, explicit_stages
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="postprocess")
    manifest_path = plugin / "plugin.yaml"
    authored = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if explicit_stages:
        authored["pipeline"]["stages"] = legacy.load_plugin_manifest(manifest_path)[
            "pipeline"
        ]["stages"]
    authored["ingress"] = {"json_schema_inline": {"const": "DATE_PLACEHOLDER"}}
    document = yaml.safe_dump(authored).replace("DATE_PLACEHOLDER", "0000-01-01")
    manifest_path.write_text(document, encoding="utf-8")

    launch = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
    )

    assert ("scheduler" in launch["runtime_config"]["roles"]) == explicit_stages
    assert "const: 0000-01-01" in manifest_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("authored_queue", "first_queue"),
    [
        ("prepare-first", "prepare-first"),
        ("prepare", "prepare"),
        ("'on'", "on"),
        ("2026-12-06", "2026-12-06"),
        ("2026-12-06 12:34:56", "2026-12-06 12:34:56"),
        ("2026-12-06T12:34:56Z", "2026-12-06T12:34:56Z"),
    ],
)
@pytest.mark.parametrize("mode", ["release", "dev"])
def test_python_pipeline_listens_to_every_prepare_queue(
    tmp_path, mode, authored_queue, first_queue
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="postprocess")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages.insert(
        0,
        {
            "id": "prepare-first",
            "phase": "prepare",
            "handler": "plugin_phase",
            "queue": "QUEUE_PLACEHOLDER",
            "next": "prepare",
        },
    )
    authored["pipeline"] = {"stages": stages}
    source = yaml.safe_dump(authored).replace("QUEUE_PLACEHOLDER", authored_queue)
    manifest_path.write_text(source)

    if mode == "release":
        launch = prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )
        assert launch["first_queue"] == first_queue
        assert launch["environment"]["INFERENCE_STREAM"] == f"physicsnemo:{first_queue}"
        config_path = tmp_path / "worker_runtime_config.json"
    else:
        plan = legacy.build_run_local_plan(
            plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
        )
        config_path = Path(plan["runtime_config_path"])

    config = json.loads(config_path.read_text())
    inputs = config["roles"]["prepare"]["inputs"]
    assert [spec["stream"] for spec in inputs] == list(
        dict.fromkeys([first_queue, "prepare"])
    )
    assert all(spec["stream"] in config["streams"] for spec in inputs)
    assert manifest_path.read_text() == source


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize("with_publication", [False, True])
def test_http_planners_reject_consecutive_effective_postprocess_stages(
    tmp_path, mode, with_publication
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin)
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    prepare_stage, execute_stage, results = authored["pipeline"]["stages"]
    postprocess = {
        "id": "postprocess-first",
        "phase": "postprocess",
        "handler": "plugin_phase",
        "queue": "postprocess",
    }
    stages = [prepare_stage, execute_stage, postprocess]
    if with_publication:
        # The HTTP server moves this stage to the tail of the effective route.
        stages.append(
            {
                "id": "publish",
                "phase": "publish",
                "handler": "publish_outputs",
                "queue": "publish",
            }
        )
    stages.extend([{**postprocess, "id": "postprocess-second"}, results])
    for stage, successor in zip(stages, stages[1:] + [None], strict=True):
        stage["next"] = successor["id"] if successor else None
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(
        ValueError,
        match=r"Postprocess stage 'postprocess-first'.*publish or results.*'postprocess'",
    ):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize(
    "queue,error",
    [
        ("' my-prepare'", "Pipeline stage 'prepare'.*surrounding whitespace"),
        ("'my-prepare '", "Pipeline stage 'prepare'.*surrounding whitespace"),
        ("on", "Quote the queue in pipeline stage 'prepare'"),
        ("42", "Quote the queue in pipeline stage 'prepare'"),
    ],
)
def test_python_pipeline_rejects_invalid_prepare_queue(tmp_path, mode, queue, error):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin)
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[0]["queue"] = "QUEUE_PLACEHOLDER"
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(
        yaml.safe_dump(authored).replace("QUEUE_PLACEHOLDER", queue)
    )

    with pytest.raises(ValueError, match=error):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize("phase", ["prepare", "schedule", "results", "publish"])
def test_python_pipeline_rejects_consumer_group_suffix(tmp_path, mode, phase):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="batch")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[-2]["next"] = "publish"
    stages.insert(
        -1,
        {
            "id": "publish",
            "phase": "publish",
            "handler": "publish_outputs",
            "queue": "publish",
            "next": "results",
        },
    )
    queue = f"custom-{phase}:grp"
    next(stage for stage in stages if stage["phase"] == phase)["queue"] = queue
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match=f"Stream {queue!r}.*reserved.*consumer group"):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


@pytest.mark.parametrize("mode", ["release", "dev"])
def test_python_pipeline_rejects_empty_python_executable(tmp_path, monkeypatch, mode):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin)
    monkeypatch.setenv("PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE", "")

    with pytest.raises(ValueError, match=r"python\.test.*python_executable.*nonempty"):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize(
    "route,queue,error_stage",
    [
        ("direct", "execute.python.test", None),
        ("direct", "audit-execute", "execute"),
        ("scheduled", "audit-execute", None),
        ("before-schedule", "audit-execute", "execute-before-schedule"),
        ("after-results", "audit-execute", None),
    ],
)
def test_python_cpu_pipeline_validates_direct_execute_queue(
    tmp_path, mode, route, queue, error_stage
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    profile = "simple" if route == "direct" else "batch"
    legacy.init_plugin(plugin, pipeline_profile=profile)
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    execute = next(stage for stage in stages if stage["phase"] == "execute")
    if route == "before-schedule":
        stages.insert(1, {**execute, "id": "execute-before-schedule", "queue": queue})
    elif route == "after-results":
        stages.append({**execute, "id": "execute-after-results", "queue": queue})
    else:
        execute["queue"] = queue
    for index, stage in enumerate(stages):
        stage["next"] = stages[index + 1]["id"] if index + 1 < len(stages) else None
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    def build_plan():
        if mode == "release":
            return prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        return legacy.build_run_local_plan(
            plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
        )

    if error_stage:
        with pytest.raises(
            ValueError, match=f"Execute stage {error_stage!r}.*{queue!r}.*enabled CPU"
        ):
            build_plan()
    else:
        build_plan()


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize(
    "profile,queues",
    [
        ("simple", ["audit-results"]),
        ("postprocess", ["audit-results"]),
        ("postprocess", ["audit-results", "review-results", "audit-results"]),
        ("postprocess", ["results", "results"]),
    ],
)
def test_python_pipeline_listens_to_authored_and_default_results_queues(
    tmp_path, mode, profile, queues
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile=profile)
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    result_stage = stages[-1]
    result_stage["queue"] = queues[0]
    for index, queue in enumerate(queues[1:], start=1):
        stage_id = f"results-{index}"
        stages[-1]["next"] = stage_id
        stages.append({**result_stage, "id": stage_id, "queue": queue, "next": None})
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    if mode == "release":
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
        )
        config_path = tmp_path / "worker_runtime_config.json"
    else:
        plan = legacy.build_run_local_plan(
            plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
        )
        config_path = Path(plan["runtime_config_path"])

    config = json.loads(config_path.read_text())
    result_queues = list(dict.fromkeys([*queues, "results"]))
    inputs = config["roles"]["results"]["inputs"]
    assert [spec["stream"] for spec in inputs] == result_queues
    assert all(config["streams"].count(queue) == 1 for queue in result_queues)


@pytest.mark.parametrize("mode", ["dev", "image"])
def test_python_cpu_pipeline_reserves_release_queue(
    tmp_path, monkeypatch, capsys, mode
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="simple")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    assert all(stage["phase"] != "schedule" for stage in stages)
    stages[-1]["queue"] = "release"
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    if mode == "image":
        with pytest.raises(ValueError, match="reserved release queue"):
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
    else:
        monkeypatch.setattr(
            python, "serve_project", partial(python.serve_project, dry_run=True)
        )
        status = cli.main(["serve", str(plugin), "--dev", "--repository", str(ROOT)])
        captured = capsys.readouterr()
        assert status == 2, captured.out
        assert "reserved release queue" in captured.err


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize(
    "phase,queue,roles",
    [
        ("prepare", "results", "'prepare' and 'results'"),
        ("prepare", "audit-results", "'prepare' and 'results'"),
        ("prefetch", "prepare", "'prepare' and 'prefetch'"),
        ("prepare", "collect", "'prepare' and 'collect'"),
    ],
)
def test_python_pipeline_rejects_shared_role_input(
    tmp_path, monkeypatch, mode, phase, queue, roles
):
    monkeypatch.setenv("USE_PREFETCH", "false")
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="prefetch")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    next(stage for stage in stages if stage["phase"] == phase)["queue"] = queue
    stages[-1]["queue"] = "audit-results"
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match=f"Queue {queue!r}.*roles {roles}"):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


@pytest.mark.parametrize(
    "mode,base,queue",
    [
        ("dev", {}, "dlq"),
        ("release", {}, "dlq"),
        (
            "release",
            {"stream_prefix": "tenant:", "shared_dlq_stream": "errors"},
            "errors",
        ),
    ],
)
def test_python_pipeline_rejects_dead_letter_queue_as_input(
    tmp_path, mode, base, queue
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin)
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[0]["queue"] = queue
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match=f"Queue {queue!r}.*shared dead-letter stream"):
        if mode == "release":
            base_config = tmp_path / "base.json"
            base_config.write_text(json.dumps(base))
            prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_config)
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


def test_python_release_allows_default_dlq_name_with_custom_dead_letter_stream():
    authored = manifest()
    authored["pipeline"]["stages"][0]["queue"] = "dlq"
    launch = configure(
        authored,
        {"stream_prefix": "tenant:", "shared_dlq_stream": "errors"},
        python=sys.executable,
        legacy=legacy_module(ROOT, "plugin_dev"),
    )

    assert launch["runtime_config"]["shared_dlq_stream"] == "errors"
    assert launch["runtime_config"]["stream_prefix"] == "tenant:"
    assert launch["environment"]["INFERENCE_STREAM"] == "tenant:dlq"


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize(
    "executor,queue,conflicts",
    [
        ("python.test", "execute.python.test", True),
        ("python.test", "execute.python.test.extra", False),
        ("earth2-gpu", "execute.earth2-gpu:gpu:default:unknown:0", True),
        ("earth2-gpu", "execute.earth2-gpu:gpu:metrics", False),
        ("earth2-gpu", "execute.earth2-gpu:gpu:default:unknown:metrics", False),
        ("earth2-gpu", "execute.earth2-gpu:gpu:default:unknown:١", False),
        ("earth2-gpu", "execute.earth2-gpu:gpu:default:unknown:01", False),
        ("earth2-gpu", "execute.earth2-gpu", False),
    ],
)
def test_python_pipeline_reserves_active_execute_streams(
    tmp_path, mode, executor, queue, conflicts
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(
        plugin,
        pipeline_profile="batch",
        runtime_profile="custom",
        executor_class=executor,
    )
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[0]["queue"] = queue
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    def build_config():
        if mode == "release":
            return prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )["runtime_config"]
        plan = legacy.build_run_local_plan(
            plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
        )
        return json.loads(Path(plan["runtime_config_path"]).read_text())

    if conflicts:
        with pytest.raises(ValueError, match="reserved for execute workers.*'prepare'"):
            build_config()
    else:
        config = build_config()
        assert config["roles"]["prepare"]["inputs"][0]["stream"] == queue


def test_python_release_rejects_execute_stream_as_dead_letter_stream():
    with pytest.raises(ValueError, match="reserved for execute workers.*dead-letter"):
        configure(
            manifest(),
            {"stream_prefix": "tenant:", "shared_dlq_stream": "execute.custom.cpu"},
            python=sys.executable,
            legacy=legacy_module(ROOT, "plugin_dev"),
        )


@pytest.mark.parametrize("mode", ["release", "dev"])
@pytest.mark.parametrize("use_prefetch", [True, False])
def test_python_scheduled_route_cannot_skip_enabled_prefetch(
    tmp_path, monkeypatch, mode, use_prefetch
):
    monkeypatch.setenv("USE_PREFETCH", "1" if use_prefetch else "0")
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="prefetch")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[1], stages[2] = stages[2], stages[1]
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    def make_plan():
        if mode == "release":
            return prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        return legacy.build_run_local_plan(
            plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
        )

    if use_prefetch:
        with pytest.raises(
            ValueError, match="schedule stage 'schedule'.*followed by execute"
        ):
            make_plan()
    else:
        make_plan()


@pytest.mark.parametrize("mode", ["release", "dev"])
def test_cpu_pipeline_rejects_two_schedule_queues(tmp_path, mode):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin, pipeline_profile="batch")
    manifest_path = plugin / "plugin.yaml"
    authored = legacy.load_plugin_manifest(manifest_path)
    stages = authored["pipeline"]["stages"]
    stages[2]["next"] = "schedule-other"
    stages[-1:-1] = [
        {
            **stages[1],
            "id": "schedule-other",
            "queue": "schedule-other",
            "next": "execute-other",
        },
        {**stages[2], "id": "execute-other", "next": "results"},
    ]
    authored["pipeline"] = {"stages": stages}
    manifest_path.write_text(yaml.safe_dump(authored))

    with pytest.raises(ValueError, match="schedule stages.*same queue"):
        if mode == "release":
            prepare(
                root=tmp_path,
                scripts=ROOT / "scripts",
                base_config=ROOT / "scripts/worker_runtime_config.json",
            )
        else:
            legacy.build_run_local_plan(
                plugin, workspace=tmp_path / "run-local", port=0, redis_port=0
            )


def test_image_configuration_isolates_plugin_with_nested_manifest(
    tmp_path, monkeypatch
):
    legacy = legacy_module(ROOT, "plugin_dev")
    authored = tmp_path / "my-plugin"
    legacy.init_plugin(authored)
    plugin = authored.rename(tmp_path / "plugin")
    fixture = plugin / "test-fixture"
    fixture.mkdir()
    (fixture / "plugin.yaml").write_bytes((plugin / "plugin.yaml").read_bytes())

    result = prepare(
        root=tmp_path,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
        python=sys.executable,
    )

    discovery = tmp_path / Path(result["environment"]["PLUGIN_DIR"]).name
    alias = discovery / result["workflow_id"]
    assert list(discovery.iterdir()) == [alias]
    assert alias.readlink() == Path("../plugin")
    assert alias.resolve() == plugin.resolve()
    monkeypatch.setenv("PLUGIN_DIR", str(discovery))
    for resolver in (
        legacy_module(ROOT, "plugin_runtime").resolve_plugin_manifest,
        legacy_module(ROOT, "inference_worker")._resolve_plugin_manifest,
    ):
        root, manifest = resolver("my-plugin")
        assert root.resolve() == plugin.resolve()
        assert manifest["metadata"]["id"] == "my-plugin"


@pytest.mark.parametrize("workflow_id", ["../escape", "/escape", "other\\plugin", "."])
def test_image_configuration_rejects_workflow_id_with_invalid_path(
    tmp_path, workflow_id
):
    legacy = legacy_module(ROOT, "plugin_dev")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(plugin)
    manifest_path = plugin / "plugin.yaml"
    manifest_path.write_text(
        manifest_path.read_text().replace(
            "id: plugin\n", f"id: {json.dumps(workflow_id)}\n", 1
        )
    )

    with pytest.raises(ValueError, match="workflow ID.*single directory name"):
        prepare(
            root=tmp_path,
            scripts=ROOT / "scripts",
            base_config=ROOT / "scripts/worker_runtime_config.json",
            python=sys.executable,
        )


def test_python_release_keeps_scheduler_pipeline_and_base_batch_tuning():
    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    authored = manifest()
    authored["pipeline"]["stages"].insert(
        1,
        {
            "id": "schedule",
            "phase": "schedule",
            "handler": "schedule",
            "queue": "schedule",
            "next": "execute",
        },
    )
    before = deepcopy(authored)
    result = configure(
        authored, base, python=sys.executable, legacy=legacy_module(ROOT, "plugin_dev")
    )
    assert (
        result["runtime_config"]["roles"]["scheduler"]["config"]
        == base["roles"]["scheduler"]["config"]
    )
    assert "scheduler" in result["environment"]["WORKERS"].split(",")
    assert "collect" in result["environment"]["WORKERS"].split(",")
    assert authored == before


@pytest.mark.parametrize(
    "primary, selected_gpu",
    [("python.test", "earth2-gpu"), ("physicsnemo-cfd-gpu", "physicsnemo-cfd-gpu")],
)
def test_packaged_scheduler_launches_base_worker_selected_by_prepare(
    tmp_path, monkeypatch, primary, selected_gpu
):
    legacy = legacy_module(ROOT, "plugin_dev")
    launcher = legacy_module(ROOT, "runtime_env_launcher")
    plugin = tmp_path / "plugin"
    legacy.init_plugin(
        plugin,
        pipeline_profile="batch",
        runtime_profile="custom",
        executor_class=primary,
    )
    (plugin / "workflow.py").write_text(
        """\
class Workflow:
    def prepare(self, ctx):
        return {"resource_profile": {
            "executor_class": "custom.cpu", "device_kind": "cpu", "gpus_required": 0,
            "memory_mb": 2048, "tags": ["custom"],
        }}

    def execute(self, ctx):
        return {"status": "succeeded"}


WORKFLOW = Workflow
"""
    )
    authored = legacy.load_plugin_manifest(plugin / "plugin.yaml")
    (profile,) = legacy._derive_run_local_execute_worker_profiles(plugin, authored)
    assert profile["executor_class"] != authored["runtime"]["executor_class"]

    base = json.loads((ROOT / "scripts/worker_runtime_config.json").read_text())
    worker = {
        "python_executable": "/opt/custom/bin/python",
        "env": {"CUSTOM_RUNTIME": "enabled"},
        "launch": {
            "enabled": True,
            "device_kind": "cpu",
            "replicas": 2,
            "memory_mb": 8192,
            "tags": ["custom"],
        },
    }
    base["python_runtime_envs"]["custom.cpu"] = worker
    base["python_runtime_envs"]["disabled.cpu"] = {
        **worker,
        "launch": {**worker["launch"], "enabled": False},
    }
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base))
    monkeypatch.setattr(
        launcher,
        "detect_gpus",
        lambda: [
            {
                "device_index": 0,
                "device_name": "test",
                "device_uuid": "test",
                "memory_mb": 32768,
            }
        ],
    )
    monkeypatch.setenv("PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG", str(base_path))
    monkeypatch.delenv("PHYSICSNEMO_SERVE_EXECUTOR_CLASSES", raising=False)
    monkeypatch.delenv("EXECUTOR_CLASSES", raising=False)
    monkeypatch.delenv("STREAM_PREFIX", raising=False)
    monkeypatch.setenv("REDIS_STREAM_PREFIX", base["stream_prefix"])

    def routed_specs():
        return [
            spec
            for spec in launcher._load_launch_specs()
            if spec["executor_class"] == profile["executor_class"]
        ]

    base_specs = routed_specs()
    assert len(base_specs) == 2
    prepare(root=tmp_path, scripts=ROOT / "scripts", base_config=base_path)
    launch = json.loads((tmp_path / "python-launch.json").read_text())
    for key, value in launch["environment"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(
        "PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG",
        str(tmp_path / "worker_runtime_config.json"),
    )

    assert routed_specs() == base_specs
    assert {
        spec["executor_class"]
        for spec in launcher._load_launch_specs()
        if spec["env"]["GPU_DEVICE_KIND"] == "gpu"
    } == {selected_gpu}
    assert "disabled.cpu" not in launch["runtime_config"]["python_runtime_envs"]


@pytest.mark.parametrize(
    "profile,selector,legacy_receipt,error",
    [
        ("batch", None, False, None),
        ("batch", "GPU-allocated", False, None),
        ("batch", "GPU-other", False, "outside current allocation"),
        ("batch", "GPU-allocated", True, "rebuild"),
        ("simple", None, False, None),
        ("simple", "GPU-allocated", False, "no enabled GPU executor"),
        ("gpu-primary", None, True, None),
        ("gpu-primary", "GPU-allocated", True, None),
    ],
)
def test_python_image_serve_uses_packaged_executor_pools(
    tmp_path, monkeypatch, capsys, profile, selector, legacy_receipt, error
):
    legacy = legacy_module(ROOT, "plugin_dev")
    project = tmp_path / "project"
    state = project / ".pnms"
    image_root = state / "builds" / "test"
    plugin = image_root / "plugin"
    gpu_primary = profile == "gpu-primary"
    if gpu_primary:
        legacy.init_plugin(
            plugin,
            pipeline_profile="batch",
            runtime_profile="custom",
            executor_class="earth2-gpu",
        )
    else:
        legacy.init_plugin(plugin, pipeline_profile=profile)
    (project / "pnms.yaml").write_text(
        "schema_version: 1\nname: plugin\nruntime: python\n"
    )
    if profile == "batch":
        workflow = plugin / "workflow.py"
        workflow.write_text(
            workflow.read_text().replace(
                "            batch_profile={",
                '            resource_profile={"executor_class": "earth2-gpu", '
                '"device_kind": "gpu", "gpus_required": 1},\n'
                "            batch_profile={",
            )
        )
        monkeypatch.setattr(sys, "dont_write_bytecode", True)
        authored = legacy.load_plugin_manifest(plugin / "plugin.yaml")
        (resource_profile,) = legacy._derive_run_local_execute_worker_profiles(
            plugin, authored
        )
        assert resource_profile["executor_class"] == "earth2-gpu"

    launch = prepare(
        root=image_root,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
        python=sys.executable,
    )
    # Point the image's paths at the test filesystem and run the actual probe.
    launch["environment"]["PLUGIN_DIR"] = str(image_root / "plugins")
    write_json(image_root / "python-launch.json", launch)
    files = inventory(plugin)
    contents = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                images.PYTHON_CONTENT_PROBE.replace(
                    "/opt/pnms/", image_root.as_posix() + "/"
                ),
                digest(files),
            ],
            env={**os.environ, "PYTHONPATH": str(ROOT / "scripts")},
            text=True,
        )
    )
    assert contents["device_kind"] == ("gpu" if gpu_primary else "cpu")

    receipt = image_root / "receipt.json"
    write_json(
        receipt,
        {
            "status": "complete",
            "runtime": "python",
            "name": "plugin",
            "source_sha": "a" * 40,
            "python": {"plugin_root": "plugin", "files": files},
        },
    )
    if legacy_receipt:
        contents.pop("gpu_executor_classes", None)
    write_json(
        state / "last-image.json",
        {
            "build_receipt": str(receipt),
            "identity": file_identity(receipt),
            "image": {
                "image_id": "sha256:" + "c" * 64,
                "image_config_digest": "sha256:" + "d" * 64,
                "contents": contents,
            },
        },
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-allocated")
    monkeypatch.setattr(service, "_available", lambda port: None)
    monkeypatch.setattr(service, "_serve_image", lambda plan: plan)
    output = tmp_path / "serve"
    args = ["serve", str(project), "--repository", str(ROOT), "--output", str(output)]
    if selector is not None:
        args.extend(["--gpu", selector])

    status = cli.main(args)
    captured = capsys.readouterr()
    if error is not None:
        assert status == 2 and error in captured.err
        assert not output.exists()
        return

    assert status == 0, captured.err
    plan = json.loads(captured.out)
    argv = plan["argv"]
    if not legacy_receipt:
        assert contents["gpu_executor_classes"] == (
            ["earth2-gpu"] if profile == "batch" else []
        )
    if gpu_primary or selector is not None:
        assert argv[argv.index("--gpus") + 1] == "device=GPU-allocated"
        assert plan.get("python_gpu_executor") == (
            None if gpu_primary else "earth2-gpu"
        )
    else:
        assert "--gpus" not in argv
        if profile == "batch":
            assert "CUDA_VISIBLE_DEVICES=-1" in argv
