# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Process boundary around the unchanged repository Python plugin tools."""

from __future__ import annotations

from contextlib import ExitStack
import json
from functools import partial
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import tempfile
from time import monotonic
from typing import Any
import uuid

_FAILURE_STATUSES = {"failed", "cancelled"}
_PIPELINE_PHASES = (
    "prepare",
    "prefetch",
    "schedule",
    "execute",
    "postprocess",
    "publish",
    "results",
)


def _capability_error(reason: str) -> ValueError:
    return ValueError(
        f"Direct Python execution does not support {reason}; use pnms serve --dev for the service pipeline"
    )


def _reject_service_plans(fields: dict[str, Any]) -> None:
    if fields.get("fanout_profile") or fields.get("fanout_items"):
        raise _capability_error("fanout")
    if fields.get("prefetch_plan"):
        raise _capability_error("prefetch downloads")
    batch = fields.get("batch_profile")
    if batch and batch.get("enabled", True):
        raise _capability_error("batching")


def _coverage(
    manifest: dict[str, Any], executed: list[str], requested: str | None
) -> dict[str, Any]:
    stages = manifest.get("pipeline", {}).get("stages", [])
    hooks = [
        str(stage.get("phase"))
        for stage in stages
        if stage.get("handler") == "plugin_phase"
    ]
    return {
        "requested_through_phase": requested,
        "executed_phases": executed,
        "service_stages_not_run": [
            str(stage.get("phase"))
            for stage in stages
            if stage.get("handler") != "plugin_phase"
        ],
        "complete_workflow": executed == hooks,
        "service_qa": False,
    }


def _validate_request(
    value, schema, label, *, repository, is_json_body=False, validate_formats=True
):
    from pnms_app.request_schema import RequestValidationError, validate_request_schema

    try:
        validate_request_schema(
            value,
            schema,
            repository=repository,
            is_json_body=is_json_body,
            validate_formats=validate_formats,
        )
    except RequestValidationError as exc:
        if exc.status == "invalid_json":
            raise ValueError(f"Invalid JSON request body: {exc}") from exc
        prefix = (
            "Invalid request schema"
            if exc.status == "invalid_schema"
            else f"{label} does not conform to schema"
        )
        raise ValueError(f"{prefix}{exc.location}: {exc}") from exc


def _request_payload(
    legacy: Any,
    plugin: Path,
    manifest: dict[str, Any],
    request_text: str,
    content_type: str | None,
    input_file_media_types: dict[str, str] | None = None,
    *,
    request_path: Path | None = None,
    authored_example: bool = False,
    authored_plugin: Path | None = None,
    module: Any = None,
    request_schemas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from pnms_app.common import file_identity, parse_json

    body = parse_json(request_text)
    if content_type is None:
        content_type = legacy._default_content_type(manifest)
    elif content_type not in manifest["ingress"]["content_types"]:
        raise ValueError(f"Plugin ingress does not admit content type {content_type!r}")
    if content_type == "multipart/form-data" and not isinstance(body, dict):
        raise ValueError("Request file must contain a JSON object")
    media_types = input_file_media_types or {}
    if media_types and content_type != "multipart/form-data":
        raise ValueError("--input-file-media-type requires multipart/form-data")
    artifacts: list[dict[str, Any]] = []
    if request_schemas is None:
        request_schemas, _ = legacy._load_schema_documents(
            plugin,
            manifest,
            workflow_id=legacy._manifest_id(manifest),
            module=module,
            allow_boolean_request_schemas=True,
        )
    if content_type == "application/json":
        fields = body
    elif content_type == "multipart/form-data":
        if request_path is None:
            raise ValueError("Multipart request requires a request file path")
        fields = body.get("form_fields", {})
        files = body.get("files", {})
        if not isinstance(fields, dict) or not isinstance(files, dict):
            raise ValueError(
                "Multipart request requires object fields 'form_fields' and 'files'"
            )
        rules = {item["name"]: item for item in manifest["ingress"].get("files", [])}
        for field in fields:
            if field in rules:
                raise ValueError(
                    f"Multipart form_fields cannot use file field {field!r}"
                )
    else:
        raise _capability_error(f"content type {content_type}")
    if isinstance(fields, dict):
        operation = fields.get("operation")
        parameters = fields.get(
            "parameters",
            {key: value for key, value in fields.items() if key != "operation"},
        )
    else:
        operation = None
        parameters = fields
    is_json_body = content_type == "application/json"
    label = "Request" if is_json_body else "Request form_fields"
    schema = request_schemas.get(content_type)
    if schema is None:
        raise ValueError(f"Plugin ingress has no request schema for {content_type!r}")
    _validate_request(
        request_text if is_json_body else parameters,
        schema,
        label,
        repository=legacy.REPO_ROOT,
        is_json_body=is_json_body,
    )
    if content_type == "multipart/form-data":
        plugin_first = authored_example or any(
            request_path == Path(os.path.realpath(candidate))
            for candidate in legacy._request_fixture_candidates(
                authored_plugin or plugin, content_type
            )
        )
        first_base, fallback_base = (
            (plugin, request_path.parent)
            if plugin_first
            else (request_path.parent, plugin)
        )
        selected_files = {}
        for field, value in files.items():
            if not isinstance(value, str):
                raise ValueError("Multipart file paths must be strings")
            base = first_base if (first_base / value).is_file() else fallback_base
            selected_files[field] = str((base / value).resolve())
        if set(media_types) - set(selected_files):
            raise ValueError("--input-file-media-type must name supplied files")
        legacy._validate_example_multipart_fixture_files(
            plugin, manifest, selected_files, request_path
        )
        for field, value in selected_files.items():
            artifact = legacy._artifact_from_fixture(plugin, field, value)
            rule = rules[field]
            allowed_media_types = rule["media_types"]
            if field in media_types:
                artifact["media_type"] = media_types[field]
            elif (
                authored_example
                and artifact["media_type"] not in allowed_media_types
                and isinstance(allowed_media_types, list)
                and allowed_media_types
                and isinstance(allowed_media_types[0], str)
                and allowed_media_types[0].strip()
            ):
                # Authored fixtures contain paths alone. Use the first declared type
                # when the filename's type is outside the manifest's allowed list.
                artifact["media_type"] = allowed_media_types[0]
            if artifact["media_type"] not in allowed_media_types:
                raise ValueError(f"Unsupported file media type for field '{field}'")
            # The legacy fixture helper treats zero as unlimited; HTTP applies
            # the declared size limit even when it is zero.
            if artifact["size_bytes"] > int(rule.get("max_size_mb", 0)) * 1024 * 1024:
                raise ValueError(f"File exceeds max_size_mb for field '{field}'")
            artifact["sha256"] = file_identity(artifact["storage_path"])["sha256"]
            artifacts.append(artifact)
    operations = manifest["ingress"]["operations"]
    if not isinstance(operation, str):
        operation = operations["default"]
    if operation not in operations["allowed"]:
        raise ValueError(f"Request operation {operation!r} is not allowed")
    resource_defaults = (manifest.get("resources") or {}).get("defaults") or {}
    memory_mb = resource_defaults.get("memory_mb", 0)
    return {
        "run_id": f"pnms-{uuid.uuid4()}",
        "workflow_id": legacy._manifest_id(manifest),
        "operation": operation,
        "request": {
            "content_type": content_type,
            "raw_fields": fields,
            "input_artifacts": artifacts,
        },
        "parameters": parameters,
        "resource_profile": (
            {
                "executor_class": manifest["runtime"].get("executor_class"),
                "gpus_required": resource_defaults.get("gpus_required", 0),
                "memory_mb": memory_mb,
            }
            if memory_mb > 0
            else None
        ),
        "prefetch_plan": [],
        "result": None,
        "runtime": dict(manifest["runtime"]),
        "stage_context": {
            "pipeline": list(manifest.get("pipeline", {}).get("stages", []))
        },
    }


def _validate_plugin(
    legacy: Any,
    plugin: Path,
    manifest: dict[str, Any],
    *,
    admit_generated_example: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, Any]:
    from jsonschema import SchemaError
    from pnms_app.request_schema import check_request_schema

    contract = legacy._load_plugin_contract(plugin, manifest=manifest)
    admitted_request = None

    def validate_example(request_schemas: dict[str, Any]) -> None:
        nonlocal admitted_request
        for content_type in manifest["ingress"]["content_types"]:
            schema = request_schemas.get(content_type)
            if schema is None:
                raise ValueError(
                    f"Plugin ingress has no request schema for {content_type!r}"
                )
            try:
                check_request_schema(schema, repository=legacy.REPO_ROOT)
            except SchemaError as exc:
                path = ".".join(map(str, exc.path))
                location = f" at '{path}'" if path else ""
                raise ValueError(
                    f"Invalid request schema for {content_type!r}{location}: {exc.message}"
                ) from exc
        content_type = legacy._default_content_type(manifest)
        try:
            request_path = legacy._request_fixture_path(plugin, content_type)
        except FileNotFoundError:
            if content_type != "application/json":
                raise
            schema = request_schemas[content_type]
            try:
                parameters = legacy._generate_example_from_schema(schema)
                if not admit_generated_example:
                    _validate_request(
                        parameters,
                        schema,
                        "Generated example request",
                        repository=legacy.REPO_ROOT,
                        validate_formats=False,
                    )
                    return
                body = parameters
                if isinstance(parameters, dict) and (
                    "operation" in parameters or "parameters" in parameters
                ):
                    body = {"parameters": parameters}
                generated_json = json.dumps(body, indent=2, allow_nan=False) + "\n"
                admitted_request = _request_payload(
                    legacy,
                    plugin,
                    manifest,
                    generated_json,
                    content_type,
                    request_schemas=request_schemas,
                )
            except (TypeError, ValueError) as exc:
                hint = (
                    "Update the request schema to admit an example."
                    if schema is False
                    else "Supply examples/default_request.json."
                )
                raise ValueError(
                    f"Generated example request is invalid: {exc}. {hint}"
                ) from exc
            admitted_request["generated_example_json"] = generated_json
            return
        admitted_request = _request_payload(
            legacy,
            plugin,
            manifest,
            request_path.read_text(encoding="utf-8"),
            content_type,
            request_path=request_path,
            authored_example=True,
            request_schemas=request_schemas,
        )

    validation = legacy.validate_plugin(
        plugin,
        validate_request_example=validate_example,
        loaded_contract=contract,
        allow_boolean_request_schemas=True,
    )
    return validation, admitted_request, contract[2]


def _invoke_postprocess_hook(
    legacy: Any, hook: Any, payload: dict[str, Any]
) -> dict[str, Any]:
    from plugin_runtime import (
        merge_artifact_lists,
        merge_registered_artifacts,
        primary_output_path_from_outputs,
    )

    # Postprocess reads execute outputs through the prior result and registers its own outputs.
    prior_result = payload.get("result")
    outputs = payload["outputs"]
    if legacy._supports_explicit_contract(hook):
        result = hook(
            legacy.build_prior_result(payload),
            legacy.build_postprocess_context(payload),
        )
    else:
        result = hook(legacy.build_context(payload))
    result = legacy.serialize_postprocess_result(result)
    primary_output = outputs.primary_output()
    prior_artifacts = (prior_result or {}).get("artifacts", [])
    if result.get("output_path") in (None, ""):
        if primary_output is not None:
            result["output_path"] = str(primary_output.path)
        elif prior_result and prior_result.get("output_path"):
            result["output_path"] = prior_result["output_path"]
        else:
            output_path = primary_output_path_from_outputs(outputs)
            if output_path is not None:
                result["output_path"] = output_path
    if primary_output is not None:
        prior_artifacts = list(prior_artifacts)
        for index, artifact in enumerate(prior_artifacts):
            if isinstance(artifact, dict) and artifact.get("primary"):
                prior_artifacts[index] = {
                    key: value for key, value in artifact.items() if key != "primary"
                }
    artifacts = merge_artifact_lists(
        prior_artifacts, result.get("artifacts"), field_precedence="current"
    )
    result["artifacts"] = merge_registered_artifacts(artifacts, outputs)
    return legacy._merge_legacy_result_metadata(result, prior_result)


def _route_may_reach_phase(
    stage: dict[str, Any], stage_by_id: dict[str, dict[str, Any]], phase: str
) -> bool:
    seen = set()
    while True:
        # A prepare hook can select a different outgoing edge.
        if stage.get("handler") == "plugin_phase" and stage.get("phase") in {
            phase,
            "prepare",
        }:
            return True
        next_id = stage.get("next")
        if next_id is None:
            return False
        next_id = str(next_id)
        if next_id in seen or next_id not in stage_by_id:
            # Let traversal report malformed routes.
            return True
        seen.add(next_id)
        stage = stage_by_id[next_id]


def _execute(
    legacy: Any,
    plugin: Path,
    manifest: dict[str, Any],
    module: Any,
    payload: dict[str, Any],
    through_phase: str | None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    from plugin_direct_runner import _normalize_status
    from plugin_runtime import apply_pipeline_updates, merge_registered_artifacts
    from plugin_sdk import PluginCancelledError

    stages = [dict(stage) for stage in manifest.get("pipeline", {}).get("stages", [])]
    publish = next((stage for stage in stages if stage["phase"] == "publish"), None)
    if publish is not None:
        # The HTTP server moves the first publish and results stages to the tail.
        stages.remove(publish)
        stages.append(publish)
        results = next((stage for stage in stages if stage["phase"] == "results"), None)
        if results is not None:
            stages.remove(results)
            stages.append(results)
    for index, stage in enumerate(stages):
        # Follow manifest order as the HTTP server does. Results end traversal.
        next_id = None
        if stage.get("handler") != "persist_results" and index + 1 < len(stages):
            next_id = stages[index + 1]["id"]
        stage["next"] = next_id
    payload["stage_context"]["pipeline"] = stages
    phases = legacy.plugin_phases_from_manifest(manifest)
    if through_phase is not None and through_phase not in phases:
        raise ValueError(
            f"Unknown plugin phase {through_phase!r}; available phases: {phases}"
        )
    later_phases = (
        _PIPELINE_PHASES[_PIPELINE_PHASES.index(through_phase) + 1 :]
        if through_phase in _PIPELINE_PHASES
        else ()
    )
    stage_by_id = {str(stage.get("id")): stage for stage in stages}
    stage = stages[0] if stages else None
    visited: set[str] = set()
    executed = []
    result: dict[str, Any] | None = None
    status = "succeeded"
    while stage is not None:
        stage_id = str(stage.get("id") or "")
        if stage_id in visited:
            raise ValueError(f"Plugin pipeline contains a cycle at stage '{stage_id}'")
        visited.add(stage_id)
        phase, handler = stage.get("phase"), stage.get("handler")
        if (
            through_phase is not None
            and phase in later_phases
            and not _route_may_reach_phase(stage, stage_by_id, through_phase)
        ):
            break
        if handler == "plugin_phase" and phase not in {
            "prepare",
            "execute",
            "postprocess",
        }:
            raise _capability_error(f"{phase} stages")
        if handler not in {"plugin_phase", "prefetch", "schedule", "persist_results"}:
            raise _capability_error(f"{phase} stages ({handler})")
        payload["stage_context"].update(current_stage_id=stage_id, current_phase=phase)
        next_stage_id = stage.get("next")
        if handler == "plugin_phase":
            phase = str(phase)
            # Workers create a registry per stage and receive earlier outputs as result data.
            payload.pop("outputs", None)
            payload["outputs"] = legacy.build_context(payload)["outputs"]
            hook = legacy.resolve_phase_hook(
                module, legacy._manifest_id(manifest), phase
            )
            if phase == "execute":
                started = monotonic()
                try:
                    result = legacy._invoke_execute_hook(
                        hook, payload, allow_none=False
                    )
                except PluginCancelledError as exc:
                    result = {
                        "status": "cancelled",
                        "output_path": None,
                        "execution_time_seconds": monotonic() - started,
                        "error": str(exc),
                        "artifacts": [],
                    }
                result["artifacts"] = merge_registered_artifacts(
                    result["artifacts"],
                    payload["outputs"],
                    output_path=result["output_path"],
                )
            elif phase == "postprocess":
                result = _invoke_postprocess_hook(legacy, hook, payload)
            else:
                result = legacy._invoke_prepare_hook(hook, payload)
            status = _normalize_status(result.get("status"))
            if phase != "prepare" and status not in {"succeeded", "cancelled"}:
                status = "failed"
            executed.append(phase)
            if phase == "prepare":
                # The prepare worker treats null updates as omitted.
                legacy._merge_prepare_output(payload, result, omit_null_updates=True)
                selected_next_stage = result.get("next_stage_id")
                if selected_next_stage is not None:
                    next_stage_id = selected_next_stage
                # A requested prepare-only check may inspect these plans; execution may not skip them.
                if through_phase != "prepare":
                    _reject_service_plans(payload)
            else:
                if result.get("result_ops"):
                    raise _capability_error("postprocess result operations")
                if phase == "execute":
                    updates = result.pop("_pipeline_updates", None)
                    if status not in _FAILURE_STATUSES and isinstance(updates, dict):
                        _reject_service_plans(updates)
                        if status == "succeeded":
                            apply_pipeline_updates(payload, updates)
                payload["result"] = result
                if status in _FAILURE_STATUSES:
                    break
            if through_phase == phase:
                break
        stage = (
            stage_by_id.get(str(next_stage_id)) if next_stage_id is not None else None
        )
        if next_stage_id is not None and stage is None:
            raise ValueError(
                f"Pipeline stage '{stage_id}' selects unknown next stage '{next_stage_id}'"
            )
    if (
        through_phase is not None
        and through_phase not in executed
        and status not in _FAILURE_STATUSES
    ):
        raise ValueError(
            f"Requested plugin phase {through_phase!r} was not exercised. "
            f"Executed phases {executed}."
        )
    if (
        through_phase is None
        and "execute" not in executed
        and status not in _FAILURE_STATUSES
    ):
        raise ValueError(
            "Python workflow did not exercise the execute phase. "
            f"Executed phases {executed}."
        )
    if result is None:
        raise ValueError("Python workflow did not produce a result")
    return result, status, _coverage(manifest, executed, through_phase)


def _persist_snapshot_artifacts(
    result: dict[str, Any],
    snapshot_workspace: Path,
    artifacts: Path,
    cleanup: ExitStack,
) -> None:
    snapshot_root = snapshot_workspace.resolve()
    destination = None
    copied: dict[Path, Path] = {}

    def copy_file_once(source: Path | str, target: Path | str) -> None:
        # Overlapping artifacts can include files already copied into this run's directory.
        if not Path(target).is_file():
            shutil.copy2(source, target)

    def persist(value: Any) -> Any:
        nonlocal destination
        if not isinstance(value, str) or not value:
            return value
        try:
            source = Path(value).resolve()
        except (OSError, RuntimeError, ValueError):
            return value
        if not source.is_relative_to(snapshot_root):
            # An alias in the temporary copy will disappear even if its target survives.
            spelling = Path(os.path.abspath(value))
            if (
                spelling.is_relative_to(snapshot_workspace)
                or spelling.is_relative_to(snapshot_root)
            ) and (source.is_file() or source.is_dir()):
                return str(source)
            return value
        is_directory = source.is_dir()
        if not is_directory and not source.is_file():
            return value
        if source not in copied:
            if destination is None:
                artifacts.mkdir(parents=True, exist_ok=True)
                destination = Path(tempfile.mkdtemp(prefix="plugin-", dir=artifacts))
                cleanup.callback(shutil.rmtree, destination, ignore_errors=True)
            target = destination / source.relative_to(snapshot_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            if is_directory:
                shutil.copytree(
                    source, target, dirs_exist_ok=True, copy_function=copy_file_once
                )
            else:
                copy_file_once(source, target)
            copied[source] = target
        return str(copied[source])

    for field in ("output_path", "output_archive"):
        if field in result:
            result[field] = persist(result[field])
    entries = result.get("artifacts")
    if isinstance(entries, list):
        entries = list(entries)
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            artifact = dict(entry)
            for field in ("storage_path", "path", "output_path"):
                if field in artifact:
                    artifact[field] = persist(artifact[field])
            entries[index] = artifact
        result["artifacts"] = entries


def dispatch(options: dict[str, Any], *, repository: Path) -> dict[str, Any]:
    import plugin_dev as legacy
    from pnms_app.common import require, write_json
    from pnms_app.python_release import (
        read_authored_python_manifest,
        validate_python_manifest,
    )
    from pnms_app.request_schema import resolve_request_ingress

    plugin = Path(options["plugin"])
    manifest_path = plugin / "plugin.yaml"
    workspace = Path(options["workspace"]) if options.get("workspace") else None
    snapshot_workspace = options.get("snapshot_workspace")
    if workspace is not None:
        artifacts = workspace / "artifacts"
        require(
            artifacts.resolve().is_relative_to(workspace.resolve()),
            "Python artifacts directory must stay inside its workspace",
        )
        workspace.mkdir(parents=True, exist_ok=True)
        os.environ["DEFAULT_OUTPUT_DIR"] = str(artifacts)
    if options["operation"] == "init":
        return legacy.init_plugin(
            plugin,
            pipeline_profile=options["pipeline_profile"],
            runtime_profile=options["runtime_profile"],
            phase_runtime_overrides=options.get("phase_runtime_overrides"),
            executor_class=options.get("executor_class"),
            phase_executor_overrides=options.get("phase_executor_overrides"),
        )
    document = read_authored_python_manifest(manifest_path)
    ingress_reader = partial(resolve_request_ingress, repository=repository)
    if options["operation"] in {"check", "run", "validate"}:
        manifest = legacy.load_plugin_manifest(
            manifest_path, resolve_request_ingress=ingress_reader
        )
        validate_python_manifest(
            manifest,
            manifest_path,
            document,
            frozen=options["operation"] == "validate" or snapshot_workspace is not None,
        )
    if options["operation"] in {"check", "validate"}:
        validation, admitted_request, module = _validate_plugin(
            legacy,
            plugin,
            manifest,
            admit_generated_example=(
                options["operation"] == "check" and not options["config_only"]
            ),
        )
    if options["operation"] == "check":
        if options["config_only"]:
            return {
                **validation,
                "coverage": _coverage(manifest, [], options.get("through_phase")),
            }
        environment = legacy.check_env_plugin(plugin)
        requested = options.get("through_phase")
        selected = requested
        ready = environment["status"] == "ready"
        if selected is None and not ready:
            selected = environment.get("recommended_check_phase")
            if not selected:
                return {
                    "status": "not_ready",
                    "validation": validation,
                    "environment": environment,
                    "coverage": _coverage(manifest, [], requested),
                    "_exit_code": 1,
                }
        payload = legacy.build_example_payload(
            plugin, manifest, admitted_request=admitted_request
        )
        result, status, coverage = _execute(
            legacy, plugin, manifest, module, payload, selected
        )
        coverage["requested_through_phase"] = requested
        coverage["complete_workflow"] = coverage["complete_workflow"] and ready
        successful = status not in _FAILURE_STATUSES
        return {
            "status": ("ready" if ready else "needs_setup") if successful else status,
            "validation": validation,
            "environment": environment,
            "example_run": result,
            "example_phase": selected or "execute",
            "coverage": coverage,
            "_exit_code": 0 if ready and successful else 1,
        }
    if options["operation"] == "run":
        _, _, module = legacy._load_plugin_contract(plugin, manifest=manifest)
        request_path = Path(options["input"])
        payload = _request_payload(
            legacy,
            plugin,
            manifest,
            request_path.read_text(encoding="utf-8"),
            options.get("content_type"),
            options.get("input_file_media_types"),
            request_path=request_path,
            authored_plugin=Path(options["authored_plugin"]),
            module=module,
        )
        result, status, coverage = _execute(
            legacy, plugin, manifest, module, payload, options.get("through_phase")
        )
        failed = status in _FAILURE_STATUSES
        result_path = workspace / "result.json"
        with ExitStack() as cleanup:
            if snapshot_workspace is not None:
                _persist_snapshot_artifacts(
                    result, Path(snapshot_workspace), artifacts, cleanup
                )
            # Let JSON encode integer keys before any sorting.
            write_json(result_path, result, sort_keys=False)
            cleanup.pop_all()
        return {
            "status": status if failed else result.get("status", "succeeded"),
            "result": result,
            "result_path": str(result_path),
            "coverage": coverage,
            "_exit_code": 1 if failed else 0,
        }
    if options["operation"] == "serve":
        from pnms_app.python import _stage_dev_plugin

        def validate_contract(manifest):
            validate_python_manifest(manifest, manifest_path, document)
            _, request, _ = _validate_plugin(
                legacy, plugin, manifest, admit_generated_example=True
            )
            return request

        skip_build, dry_run = options["skip_build"], options["dry_run"]
        service_bin_dir = os.environ.get("PNMS_SERVICE_BIN_DIR")
        return legacy.run_local_plugin(
            plugin,
            workspace=workspace,
            port=options["port"],
            redis_port=options["redis_port"],
            skip_build=skip_build,
            bootstrap_python_bindings=options["bootstrap_python_bindings"],
            dry_run=dry_run,
            select_plugin_manifest=True,
            preserve_workspace=True,
            resolve_request_ingress=ingress_reader,
            service_bin_dir=(
                Path(service_bin_dir) if skip_build and service_bin_dir else None
            ),
            validate_contract=validate_contract,
            stage_runtime_copy=(
                partial(_stage_dev_plugin, plugin, workspace)
                if workspace is not None
                else None
            ),
        )
    if options["operation"] == "validate":
        return {
            "validation": validation,
            "resources": manifest.get("resources", {}),
            "environment": {
                "python_executable": sys.executable,
                "python_version": platform.python_version(),
            },
        }
    raise ValueError(f"Unknown Python operation: {options['operation']}")


def main() -> int:
    repository = Path(sys.argv[1]).resolve()
    report_path = Path(sys.argv[2])
    sys.path.insert(0, str(repository / "scripts"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        options = json.load(sys.stdin)
        if (
            os.name == "posix"
            and options["operation"] == "serve"
            and not options["dry_run"]
        ):
            # The parent forwards shutdown as SIGINT even when its shell ignores it.
            signal.signal(signal.SIGINT, signal.default_int_handler)
        report = dispatch(options, repository=repository)
    except Exception as exc:
        report_path.write_text(json.dumps({"error": str(exc)}), encoding="utf-8")
        return 1
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
