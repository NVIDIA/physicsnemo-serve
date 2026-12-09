"""Compose existing Python server launch configuration without model execution.

This file is also copied into Python release images as a standalone script.
Only prepare imports the existing image's manifest/configuration helpers; start
uses the standard library and executes the existing server entrypoint.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
import json
import os
from pathlib import Path
import re
import sys


def validate_python_manifest(manifest, manifest_path, document, *, frozen=False):
    """Check HTTP manifest invariants before PNMS uses an expanded plugin."""
    from yaml import SequenceNode

    raw_ingress = _yaml_field(document, "ingress")
    raw_content_types = _yaml_field(raw_ingress, "content_types")
    # Python's legacy loader fills in defaults for an explicitly empty array.
    if isinstance(raw_content_types, SequenceNode) and not raw_content_types.value:
        raise ValueError("ingress.content_types must contain at least one content type")
    ingress = manifest["ingress"]
    default_content_type = ingress["default_content_type"]
    if default_content_type not in ingress["content_types"]:
        raise ValueError(
            f"default content type {default_content_type!r} must be present in ingress.content_types"
        )
    if ingress.get("files") and "multipart/form-data" not in ingress["content_types"]:
        raise ValueError(
            "file upload fields require 'multipart/form-data' in ingress.content_types"
        )
    _validate_plugin_paths(manifest, manifest_path.parent, frozen=frozen)

    operations = ingress["operations"]
    if isinstance(operations, (date, int, float)) and "operation" in ingress:
        if _yaml_field(raw_ingress, "operations") is None:
            name = _authored_name(
                operations,
                _yaml_field(raw_ingress, "operation"),
                allow_sexagesimal=True,
            )
            if isinstance(name, str):
                operations = ingress["operations"] = {
                    "default": name,
                    "allowed": [name],
                }
    if not isinstance(operations, dict):
        raise ValueError("ingress.operations must be an object")
    allowed = operations["allowed"]
    if not isinstance(allowed, list):
        raise ValueError("ingress.operations.allowed must be an array")
    if not allowed:
        raise ValueError(
            "ingress.operations.allowed must contain at least one operation"
        )
    stages = manifest["pipeline"].get("stages", [])
    names = [operations["default"], *allowed]
    names.extend(stage.get(field) for stage in stages for field in ("id", "next"))
    if any(isinstance(name, (date, int, float)) for name in names) or any(
        isinstance(stage.get("queue"), date) for stage in stages
    ):
        _restore_authored_manifest_names(operations, stages, document)

    default = operations["default"]
    if not isinstance(default, str) or not default.strip():
        raise ValueError("ingress.operations.default must be a non-empty string")
    allowed = operations["allowed"]
    for operation in allowed:
        if not isinstance(operation, str):
            raise ValueError("ingress.operations.allowed[] must be a string")
        if not operation.strip():
            raise ValueError("ingress.operations.allowed[] must not be empty")
    if default not in allowed:
        raise ValueError(
            f"default operation {default!r} must be present in ingress.operations.allowed"
        )

    stage_ids = set()
    for stage in stages:
        stage_id = stage.get("id")
        if not isinstance(stage_id, str) or not stage_id.strip():
            raise ValueError("pipeline.stages[].id must be a non-empty string")
        if stage_id in stage_ids:
            raise ValueError(f"duplicate pipeline stage id {stage_id!r}")
        stage_ids.add(stage_id)
        # Scheduler queues are normalized and validated by runtime configuration.
        if stage.get("phase") == "schedule":
            continue
        queue = stage.get("queue")
        if queue is None or (isinstance(queue, str) and not queue.strip()):
            raise ValueError(f"Pipeline stage {stage_id!r} requires a non-empty queue.")
        if not isinstance(queue, str):
            raise ValueError(
                f"Quote the queue in pipeline stage {stage_id!r} to make it a string."
            )

    for stage in stages:
        next_stage = stage.get("next")
        if next_stage is None:
            continue
        if not isinstance(next_stage, str):
            raise ValueError("pipeline.stages[].next must be a string or null")
        if not next_stage.strip():
            raise ValueError("pipeline.stages[].next must not be empty")
        if next_stage not in stage_ids:
            raise ValueError(
                f"pipeline stage {stage.get('id')!r} references unknown next stage {next_stage!r}"
            )


def _validate_plugin_paths(manifest, plugin_root, *, frozen):
    root = plugin_root.resolve()
    location = "snapshot" if frozen else "plugin directory"
    for section, fields in (
        ("runtime", ("entrypoint",)),
        ("ingress", ("json_schema", "form_schema")),
        ("outputs", ("result_schema",)),
    ):
        if not frozen and section != "ingress":
            continue
        values = manifest.get(section) or {}
        for field in fields:
            reference = values.get(field)
            if not reference:
                continue
            path = Path(str(reference))
            if path.is_absolute() or not (root / path).resolve().is_relative_to(root):
                raise ValueError(
                    f"{section}.{field} must be a plugin-relative path inside the {location}: {reference!r}"
                )


def _authored_yaml(manifest_path, *, loader=None):
    import yaml

    return yaml.compose(
        manifest_path.read_text(encoding="utf-8"), Loader=loader or yaml.BaseLoader
    )


def read_authored_python_manifest(manifest_path):
    """Read YAML nodes and reject merge keys before expanding the manifest."""
    import yaml

    class AuthoredLoader(yaml.BaseLoader):
        pass

    # Keep original scalar spellings for validation and resolve only merge keys.
    merge_tag = "tag:yaml.org,2002:merge"
    AuthoredLoader.add_implicit_resolver(merge_tag, re.compile(r"\A<<\Z"), ["<"])
    document = _authored_yaml(manifest_path, loader=AuthoredLoader)
    pending = [document]
    # Aliases share node objects and can point back to a parent.
    visited = set()
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                if key.tag == merge_tag:
                    raise ValueError(
                        f"YAML merge key in {manifest_path.name} at line {key.start_mark.line + 1}. "
                        "Spell out the merged fields so PNMS and the HTTP server read the same manifest."
                    )
                pending.extend((key, value))
        elif isinstance(node, yaml.SequenceNode):
            pending.extend(node.value)
    return document


def _yaml_field(node, field):
    import yaml

    if not isinstance(node, yaml.MappingNode):
        return None
    return next(
        (value for key, value in reversed(node.value) if key.value == field), None
    )


def _restore_inferred_multipart(ingress, raw_ingress):
    multipart = "multipart/form-data"
    if (
        _yaml_field(raw_ingress, "content_types") is not None
        or str(ingress.get("content_type") or "").strip()
        or ingress["content_types"] == [multipart]
    ):
        return
    # Base-image loaders can test truthiness or supply a default files list.
    # Infer from the authored fields, as the HTTP manifest loader does.
    if not any(
        _yaml_field(raw_ingress, field) is not None
        for field in ("form_schema", "form_schema_inline", "files")
    ):
        return

    ingress["content_types"] = [multipart]
    if _yaml_field(raw_ingress, "default_content_type") is None:
        ingress["default_content_type"] = multipart
    # The legacy loader routed request schema aliases to JSON before inference.
    for suffix in ("schema", "schema_inline"):
        if (alias := ingress.get(f"request_{suffix}")) is not None:
            ingress.setdefault(f"form_{suffix}", alias)
            if _yaml_field(raw_ingress, f"json_{suffix}") is None:
                ingress.pop(f"json_{suffix}", None)


def _yaml_items(node, count):
    import yaml

    if isinstance(node, yaml.SequenceNode) and len(node.value) == count:
        return node.value
    return [None] * count


def _authored_name(decoded, scalar, *, allow_sexagesimal=False):
    import yaml

    # Recover scalar spellings that HTTP manifest loading treats as strings.
    if not isinstance(scalar, yaml.ScalarNode) or scalar.tag not in {
        "tag:yaml.org,2002:str",
        "tag:yaml.org,2002:timestamp",
    }:
        return decoded
    name = scalar.value
    if (
        isinstance(decoded, date)
        or (isinstance(decoded, bool) and name.lower() in {"on", "off", "yes", "no"})
        or (
            type(decoded) is int
            and len(name) > 1
            and name.startswith("0")
            and name.isascii()
            and name.isdecimal()
        )
        # PyYAML resolves untagged colon-separated numbers as YAML 1.1 sexagesimal.
        or (allow_sexagesimal and type(decoded) in (int, float) and ":" in name)
    ):
        return name
    return decoded


def _restore_authored_manifest_names(operations, stages, document):
    ingress = _yaml_field(document, "ingress")
    raw_operations = _yaml_field(ingress, "operations") or _yaml_field(
        ingress, "operation"
    )
    default = operations["default"]
    operations["default"] = _authored_name(
        default, _yaml_field(raw_operations, "default"), allow_sexagesimal=True
    )
    allowed = operations["allowed"]
    raw_allowed = _yaml_field(raw_operations, "allowed")
    if raw_allowed is None and allowed == [default]:
        operations["allowed"] = [operations["default"]]
    else:
        operations["allowed"] = [
            _authored_name(name, raw, allow_sexagesimal=True)
            for name, raw in zip(
                allowed, _yaml_items(raw_allowed, len(allowed)), strict=True
            )
        ]

    raw_stages = _yaml_field(_yaml_field(document, "pipeline"), "stages")
    for stage, raw_stage in zip(
        stages, _yaml_items(raw_stages, len(stages)), strict=True
    ):
        for field in ("id", "next"):
            if field in stage:
                stage[field] = _authored_name(
                    stage[field], _yaml_field(raw_stage, field)
                )
        queue = stage.get("queue")
        if isinstance(queue, date):
            stage["queue"] = _authored_name(queue, _yaml_field(raw_stage, "queue"))


def _authored_schedule_queues(stages, manifest_path):
    if not any(
        stage["phase"] == "schedule" and not isinstance(stage.get("queue"), str)
        for stage in stages
    ):
        return stages

    document = _authored_yaml(manifest_path)
    raw_stages = _yaml_field(_yaml_field(document, "pipeline"), "stages")
    return [
        {
            **stage,
            "queue": _authored_name(stage.get("queue"), _yaml_field(raw, "queue")),
        }
        if stage["phase"] == "schedule"
        else stage
        for stage, raw in zip(stages, _yaml_items(raw_stages, len(stages)), strict=True)
    ]


def _validate_gpu_schedule_queues(stages, executor_class):
    schedule_queues = set()
    for stage in stages:
        if stage["phase"] != "schedule":
            continue
        queue = stage["queue"]
        # PyYAML's date-only scalars keep their ISO spelling. Its other
        # non-string scalars can stringify differently from the HTTP manifest.
        if not isinstance(queue, str) and type(queue) is not date:
            raise ValueError(
                f"Quote the schedule queue in stage {stage['id']!r} so the HTTP server "
                "and scheduler use the same stream name."
            )
        schedule_queues.add(str(queue))
    normalized_queues = {queue.strip() for queue in schedule_queues}
    if "release" in normalized_queues:
        raise ValueError(
            f"Python release GPU executor {executor_class!r} cannot schedule work "
            "on the reserved release queue."
        )
    if schedule_queues != normalized_queues:
        raise ValueError(
            f"Python release GPU executor {executor_class!r} must remove surrounding "
            "whitespace from schedule queues."
        )
    if len(schedule_queues) > 1:
        raise ValueError(
            f"Python release GPU executor {executor_class!r} requires all schedule stages "
            "to use the same queue because the scheduler listens to one work queue."
        )


def _compact_pipeline_profile(manifest, manifest_path):
    profile = str(manifest["pipeline"].get("profile") or "").strip()
    if not profile or manifest_path is None:
        return ""
    # Inspect the authored keys without constructing values in the request schema.
    authored = _authored_yaml(manifest_path)
    pipeline = _yaml_field(authored, "pipeline")
    if _yaml_field(pipeline, "stages") is not None:
        return ""
    return profile


def _write_direct_pipeline(manifest_path, stages):
    from shutil import copy2
    import yaml

    source = manifest_path.read_text(encoding="utf-8")
    document = yaml.compose(source, Loader=yaml.SafeLoader)
    # Keep authored scalar spellings and YAML types outside the generated stages.
    stages_node = yaml.compose(yaml.safe_dump(stages, sort_keys=False))
    for index in reversed(range(len(document.value))):
        key, pipeline = document.value[index]
        if key.value == "pipeline":
            document.value[index] = (
                key,
                yaml.MappingNode(
                    pipeline.tag,
                    [
                        *pipeline.value,
                        (yaml.ScalarNode(key.tag, "stages"), stages_node),
                    ],
                    flow_style=pipeline.flow_style,
                ),
            )
            break
    else:
        raise ValueError("Declare the compact Python pipeline directly in plugin.yaml")
    runtime = yaml.serialize(document, Dumper=yaml.SafeDumper)
    copy2(manifest_path, manifest_path.parent.parent / "authored-plugin.yaml")
    manifest_path.write_text(runtime, encoding="utf-8")


def _validate_launch_executor_class(executor):
    # The launcher splits the selection variable on commas and strips each name.
    if (
        not isinstance(executor, str)
        or not executor
        or executor != executor.strip()
        or "," in executor
        or "\0" in executor
    ):
        raise ValueError(
            f"Python release executor class {executor!r} cannot be selected by "
            "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES. Use a nonempty string without "
            "commas, surrounding whitespace, or NUL characters."
        )


def configure(
    manifest,
    base,
    *,
    python,
    legacy,
    use_prefetch=True,
    publication_override="",
    manifest_path=None,
):
    if __package__:
        from pipeline_runtime_config import (
            apply_hook_timeouts,
            build_runtime_config,
            direct_execute_stages,
            restore_timestamp_queues,
        )
    else:
        from pnms_release_support.pipeline_runtime_config import (
            apply_hook_timeouts,
            build_runtime_config,
            direct_execute_stages,
            restore_timestamp_queues,
        )

    runtime = manifest["runtime"]
    if runtime.get("kind") != "python":
        raise ValueError("Python release requires a Python plugin")
    defaults = (manifest.get("resources") or {}).get("defaults") or {}
    executor_class = runtime["executor_class"]
    _validate_launch_executor_class(executor_class)
    existing = base.get("python_runtime_envs", {})
    base_launch = existing.get(executor_class, {}).get("launch") or {}
    base_kind = base_launch.get("device_kind")
    kind = defaults.get("device_kind")
    if not kind and defaults.get("gpus_required") is not None:
        kind = "gpu" if defaults["gpus_required"] else "cpu"
    kind = kind or base_kind or "cpu"
    if kind not in ("cpu", "gpu"):
        raise ValueError("Python release requires declared CPU or GPU resources")
    stages = manifest["pipeline"]["stages"]
    publication = base.get("output_publication")
    if publication_override.strip():
        publication = json.loads(publication_override)
        if not isinstance(publication, dict) or not isinstance(
            publication.get("enabled", False), bool
        ):
            raise ValueError(
                "PHYSICSNEMO_SERVE_OUTPUT_PUBLICATION_CONFIG_JSON must be a JSON object "
                "with a boolean enabled field."
            )
        storage = publication.get("storage")
        if publication.get("enabled") and (
            not isinstance(storage, dict) or not storage.get("type")
        ):
            raise ValueError(
                "The enabled output publication override requires a storage config."
            )
    include_publish = bool((publication or {}).get("enabled"))
    if kind == "gpu":
        if manifest_path is not None:
            stages = _authored_schedule_queues(stages, manifest_path)
        _validate_gpu_schedule_queues(stages, executor_class)
    if manifest_path is not None:
        stages = restore_timestamp_queues(stages, manifest_path)
    direct_pipeline = False
    if kind == "cpu":
        compact_profile = _compact_pipeline_profile(manifest, manifest_path)
        if compact_profile and compact_profile not in {"batch", "ensemble"}:
            direct_stages = direct_execute_stages(stages)
            if direct_stages != stages:
                stages = direct_stages
                direct_pipeline = True
    profile = {
        "executor_class": executor_class,
        "device_kind": kind,
        "memory_mb": defaults.get("memory_mb", 4096),
        "tags": defaults.get("tags", []),
    }
    generated = legacy._build_run_local_python_runtime_envs(manifest, [profile])
    handlers = {(stage["phase"], stage["handler"]) for stage in stages}
    if {("prepare", "plugin_phase"), ("schedule", "schedule")} <= handlers:
        # Prepare can choose an executor per request. Preserve enabled pools
        # from the pinned image without importing or probing the plugin.
        for executor, value in existing.items():
            if (value.get("launch") or {}).get("enabled"):
                generated.setdefault(executor, value)
    environments = {}
    for executor, selection in generated.items():
        value = deepcopy(existing.get(executor, selection))
        launch = value.get("launch") or {}
        if executor not in existing:
            value["python_executable"] = python
        if executor == executor_class:
            if value.get("launch"):
                if base_kind and base_kind != kind:
                    raise ValueError(
                        f"declared device kind differs from the base runtime for {executor}"
                    )
                value["launch"]["device_kind"] = kind
                value["launch"]["enabled"] = True
                value["launch"]["tags"] = list(
                    dict.fromkeys([*value["launch"].get("tags", []), *profile["tags"]])
                )
            else:
                value["launch"] = {**selection["launch"], "enabled": True}
            if kind == "cpu":
                value["launch"].pop("workers_per_device", None)
            else:
                value["launch"].pop("replicas", None)
        elif kind == "gpu" and str(launch.get("device_kind")).strip().lower() == "gpu":
            # The launcher permits a single GPU executor class per device.
            launch["enabled"] = False
        environments[executor] = value
    raw_prefix = base.get("stream_prefix") or "physicsnemo:"
    # The inherited Python publisher trims the prefix and adds a colon.
    prefix = raw_prefix.strip() or "physicsnemo:"
    if not prefix.endswith(":"):
        prefix += ":"
    config = build_runtime_config(
        stages,
        python_runtime_envs=environments,
        include_publish=include_publish,
        output_publication=publication,
        publish_role_config=base.get("roles", {}).get("publish", {}).get("config"),
        stream_prefix=prefix,
        shared_dlq_stream=base.get("shared_dlq_stream", "dlq"),
        validate_direct_cpu_execute=kind == "cpu",
        validate_scheduler_gpu_pool=True,
        gpu_executor=executor_class if kind == "gpu" else None,
        use_prefetch=use_prefetch,
    )
    # worker-runtime reads this field as a usize on the 64-bit release target.
    max_retries = base.get("max_retries", config["max_retries"])
    if type(max_retries) is not int or not 0 < max_retries < 2**64:
        raise ValueError(
            "Worker runtime max_retries must be a positive 64-bit unsigned integer."
        )
    config["max_retries"] = max_retries
    for role, selected in config["roles"].items():
        if "config" in base.get("roles", {}).get(role, {}):
            selected["config"] = deepcopy(base["roles"][role]["config"])
    apply_hook_timeouts(config["roles"], runtime.get("hook_timeout_seconds"))
    first_queue = str(stages[0]["queue"])
    # The base entrypoint writes this value into a quoted Supervisor directive.
    if any(
        character in raw_prefix + first_queue for character in ('"', "\r", "\n", "\0")
    ):
        raise ValueError(
            "Python release inference stream contains a character unsupported by "
            "Supervisor. Rename the first pipeline queue or Redis stream prefix."
        )
    inference_stream = prefix + first_queue
    enabled_executors = sorted(
        name
        for name, value in environments.items()
        if (value.get("launch") or {}).get("enabled")
    )
    for name in enabled_executors:
        _validate_launch_executor_class(name)
        if "%" in prefix:
            # Supervisor passes a decoded STREAM_PREFIX to the launcher.
            # Python workers read REDIS_STREAM_PREFIX for completion streams.
            runtime_env = config["python_runtime_envs"][name]
            runtime_env["env"] = {
                **(runtime_env.get("env") or {}),
                "REDIS_STREAM_PREFIX": prefix,
            }
    config_path = "/opt/pnms/worker_runtime_config.json"
    return {
        "workflow_id": manifest["metadata"]["id"],
        "runtime_config": config,
        "first_queue": first_queue,
        **({"direct_execute_stages": stages} if direct_pipeline else {}),
        "environment": {
            "PLUGIN_DIR": "/opt/pnms/plugins",
            "WORKFLOW_DIR": "/opt/pnms/plugin",
            "PHYSICSNEMO_SERVE_BIND_HOST": "0.0.0.0",
            "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID": manifest["metadata"]["id"],
            "PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG": config_path,
            "WORKER_RUNTIME_CONFIG": config_path,
            "QUEUE_CONFIG": config_path,
            "PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE": python,
            "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES": ",".join(enabled_executors),
            "REDIS_STREAM_PREFIX": prefix,
            "INFERENCE_STREAM": inference_stream,
            "PREFETCH_STREAM": prefix + "prefetch",
            "WORKERS": ",".join(dict.fromkeys(["server", *config["roles"], "execute"])),
        },
    }


def prepare(
    *,
    root=Path("/opt/pnms"),
    scripts=Path("/app/scripts"),
    base_config=None,
    python=None,
):
    root = Path(root)
    sys.path.insert(0, str(scripts))
    if not __package__:
        # Prefer the helper copied alongside the launcher over a base-image copy.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import plugin_dev
    from plugin_runtime import load_plugin_manifest

    plugin = root / "plugin"
    manifest_path = plugin / "plugin.yaml"
    document = read_authored_python_manifest(manifest_path)
    manifest = load_plugin_manifest(manifest_path)
    _restore_inferred_multipart(manifest["ingress"], _yaml_field(document, "ingress"))
    validate_python_manifest(manifest, manifest_path, document, frozen=True)
    runtime = manifest["runtime"]
    hook_timeouts = runtime.get("hook_timeout_seconds")
    if isinstance(hook_timeouts, dict):
        # Expand profile defaults for validation, but retain the image's configured
        # timeout where the plugin did not explicitly override it.
        authored_timeouts = _yaml_field(
            _yaml_field(document, "runtime"), "hook_timeout_seconds"
        )
        runtime["hook_timeout_seconds"] = {
            phase: timeout
            for phase, timeout in hook_timeouts.items()
            if _yaml_field(authored_timeouts, phase) is not None
        }
    config_path = base_config or os.environ.get(
        "WORKER_RUNTIME_CONFIG", "/app/scripts/worker_runtime_config.json"
    )
    base = json.loads(Path(config_path).read_text())
    python = python or os.environ.get(
        "PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE", sys.executable
    )
    # Match the HTTP server's USE_PREFETCH default and false spellings.
    use_prefetch = os.environ.get("USE_PREFETCH", "").lower() not in ("false", "0")
    result = configure(
        manifest,
        base,
        python=python,
        legacy=plugin_dev,
        use_prefetch=use_prefetch,
        publication_override=os.environ.get(
            "PHYSICSNEMO_SERVE_OUTPUT_PUBLICATION_CONFIG_JSON", ""
        ),
        manifest_path=manifest_path,
    )
    workflow_id = result["workflow_id"]
    if (
        not isinstance(workflow_id, str)
        or not workflow_id.strip()
        or workflow_id in {".", ".."}
        or any(character in workflow_id for character in ("/", "\\", "\0"))
        or Path(workflow_id).name != workflow_id
    ):
        raise ValueError("Python release workflow ID must be a single directory name")

    # The base server can discover the selected plugin through its collection layout.
    collection = root / "plugins"
    alias = collection / workflow_id
    target = Path("../plugin")
    if collection.is_symlink():
        raise ValueError("Python release plugin collection must be a directory")
    collection.mkdir(exist_ok=True)
    if any(entry != alias for entry in collection.iterdir()):
        raise ValueError(
            "Python release plugin collection must contain only the selected plugin"
        )
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to(target, target_is_directory=True)
    if not alias.is_symlink() or alias.readlink() != target:
        raise ValueError(
            "Python release plugin alias must point to the packaged plugin"
        )

    if (stages := result.pop("direct_execute_stages", None)) is not None:
        _write_direct_pipeline(manifest_path, stages)
    (root / "worker_runtime_config.json").write_text(
        json.dumps(result["runtime_config"], indent=2) + "\n"
    )
    (root / "python-launch.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def start(*, root=Path("/opt/pnms")):
    selected = json.loads((root / "python-launch.json").read_text())
    environment = {**os.environ, **selected["environment"]}
    # The base entrypoint interpolates these values into its Supervisor config.
    for name in ("REDIS_STREAM_PREFIX", "INFERENCE_STREAM", "PREFETCH_STREAM"):
        if name in environment:
            environment[name] = environment[name].replace("%", "%%")
    os.execvpe(
        "/app/scripts/entrypoint.sh", ["/app/scripts/entrypoint.sh"], environment
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["start"]:
        start()
    else:
        raise SystemExit("usage: python_release.py prepare|start")
