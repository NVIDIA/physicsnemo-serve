"""Relocatable native application bytes shared by direct execution and HTTP."""

from __future__ import annotations

import math
import copy
from functools import partial
import mimetypes
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys

from .common import (
    contained,
    digest,
    file_identity,
    inventory,
    legacy_module,
    read_json,
    require,
    same_json_value,
    verify_inventory,
    write_json,
)
from .request_schema import check_request_schema


_PLUGIN_DIRECTORY = "configuration/plugin"


def plugin_manifest_path(root: Path, workflow: str) -> Path:
    """Resolve the sealed manifest for current and older bundle layouts."""
    directory = root / _PLUGIN_DIRECTORY
    manifest = directory / "plugin.yaml"
    if manifest.exists() or manifest.is_symlink():
        return manifest
    return directory / workflow / "plugin.yaml"


def _array_schema(tensor):
    size = math.prod(tensor["shape"])
    return {
        "type": "array",
        "minItems": size,
        "maxItems": size,
        "items": {"type": "number"},
    }


def compare_artifacts(executed, case):
    expected = case.get("expected_artifacts")
    if expected is None:
        return
    actual = executed["result"].get("artifacts", [])
    require(
        isinstance(expected, dict) and isinstance(actual, list),
        "fixture artifact golden identities must be an object",
    )
    require(
        all(
            isinstance(item, dict) and isinstance(item.get("name"), str)
            for item in actual
        ),
        "invalid output artifact descriptor",
    )
    by_name = {item["name"]: item for item in actual}
    require(
        len(by_name) == len(actual) and set(by_name) == set(expected),
        "fixture artifact names differ from golden outputs",
    )
    for name, identity in expected.items():
        require(
            isinstance(identity, dict) and set(identity) == {"sha256", "size_bytes"},
            "fixture artifact requires a complete golden identity",
        )
        path = contained(executed["output_dir"], by_name[name]["path"])
        require(
            path.is_file()
            and not path.is_symlink()
            and file_identity(path) == identity,
            f"fixture artifact {name} identity differs from golden output",
        )


def _runtime_deadlines(settings, *, request_timeout=300):
    require(isinstance(settings, dict), "runtime deadlines must be a mapping")
    deadlines = {
        "request_timeout_seconds": request_timeout,
        "drain_timeout_seconds": 60,
        "startup_timeout_seconds": 300,
    }
    for name, default in deadlines.items():
        value = settings.get(name, default)
        require(
            type(value) is int and 0 < value <= 7200,
            f"runtime.{name} must be an integer from 1 through 7200",
        )
        deadlines[name] = value
    return deadlines


def _contract(project, manifests):
    settings = project.get("workflow", {})
    mapping = copy.deepcopy(settings.get("tensor_adapter"))
    alias = (mapping or {}).get(
        "model_alias",
        settings.get(
            "model_alias",
            "primary" if "primary" in manifests else next(iter(manifests)),
        ),
    )
    require(alias in manifests, "workflow.model_alias is not a fixed model alias")
    manifest = manifests[alias]
    mapping = mapping or {
        "model_alias": alias,
        "inputs": {
            item["name"]: {
                "request_field": "values"
                if len(manifest["inputs"]) == 1
                else item["name"],
                "codec": "json-array-fp32",
            }
            for item in manifest["inputs"]
        },
        "outputs": {
            item["name"]: {
                "response_field": "values"
                if len(manifest["outputs"]) == 1
                else item["name"],
                "codec": "json-array-fp32",
            }
            for item in manifest["outputs"]
        },
    }
    mapping.setdefault("model_alias", alias)
    schemas = {}
    for tensors, field, category in (
        (manifest["inputs"], "request_field", "inputs"),
        (manifest["outputs"], "response_field", "outputs"),
    ):
        require(
            set(mapping[category]) == {item["name"] for item in tensors},
            f"tensor_adapter.{category} must map every model tensor",
        )
        properties = {}
        for item in tensors:
            rule = mapping[category][item["name"]]
            require(
                rule.get("codec") in ("json-array-fp32", "raw-fp32-le"),
                "unsupported tensor codec",
            )
            properties[rule[field]] = (
                _array_schema(item)
                if rule["codec"] == "json-array-fp32"
                else {"type": "object"}
            )
        schemas[category] = {
            "type": "object",
            "required": list(properties),
            "properties": properties,
            "additionalProperties": category == "outputs",
        }
    for name, key in (("request", "inputs"), ("result", "outputs")):
        explicit = project.get("schemas", {}).get(name)
        if explicit is not None:
            schemas[key] = (
                copy.deepcopy(explicit)
                if isinstance(explicit, dict)
                else read_json(Path(project["root"]) / explicit, wire_integers=False)
            )
    return mapping, schemas["inputs"], schemas["outputs"]


def valid_multipart_file_name(name):
    # Accept pnms dotted aliases and legacy names with leading underscores or hyphens.
    return (
        isinstance(name, str)
        and len(name) <= 128
        and re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*|[_-]+[A-Za-z0-9][A-Za-z0-9_-]*", name
        )
        is not None
    )


def validate_native_ingress(ingress, root, repository):
    """Normalize and validate the transport settings authored for native ingress."""
    normalized = copy.deepcopy(ingress)
    legacy_module(repository, "plugin_runtime")._normalize_ingress_aliases(normalized)
    types = normalized["content_types"]
    require(
        types
        and set(types) <= {"application/json", "multipart/form-data"}
        and normalized["default_content_type"] in types,
        "native ingress requires application/json or multipart/form-data",
    )
    files = normalized.get("files", [])
    require(
        isinstance(files, list) and len(files) <= 64,
        "ingress.files must be a bounded list",
    )
    rules = {}
    bytes_per_mib = 1024 * 1024
    for item in files:
        require(isinstance(item, dict), "ingress file must be an object")
        name, size, media = (
            item.get("name"),
            item.get("max_size_mb"),
            item.get("media_types"),
        )
        require(
            valid_multipart_file_name(name)
            and name not in rules
            and type(item.get("required")) is bool
            and type(size) is int
            and 0 < size <= (2**64 - 1) // bytes_per_mib
            and isinstance(media, list)
            and media
            and all(
                isinstance(value, str)
                and value
                and "\r" not in value
                and "\n" not in value
                for value in media
            ),
            "ingress files require unique names, required, media_types and positive max_size_mb",
        )
        rules[name] = {
            "required": item["required"],
            "media_types": media,
            "max_size_bytes": size * bytes_per_mib,
        }
    require(
        not rules or "multipart/form-data" in types,
        "request files require multipart/form-data ingress",
    )
    require(
        "application/json" not in types
        or not any(rule["required"] for rule in rules.values()),
        "required native request files are incompatible with application/json ingress",
    )
    from .native import ingress_operations

    ingress_operations(normalized)
    schema_keys = [
        "form_schema" if kind == "multipart/form-data" else "json_schema"
        for kind in types
    ]
    load_schema = legacy_module(repository, "native_workflow")._schema
    check_schema = partial(check_request_schema, repository=repository)
    schemas = [
        load_schema(root, normalized, key, check_schema=check_schema)
        for key in schema_keys
        if key in normalized or key + "_inline" in normalized
    ]
    require(
        not schemas or all(same_json_value(item, schemas[0]) for item in schemas[1:]),
        "native JSON and multipart ingress must share the same request schema",
    )
    return normalized, rules, schema_keys, schemas[0] if schemas else None


def _ingress_contract(project, request_schema, mapping, repository):
    authored = project.get("ingress")
    normalized, rules, schema_keys, authored_schema = validate_native_ingress(
        {} if authored is None else authored, Path(project["root"]), repository
    )
    if authored is None:
        ingress = {
            "content_type": "application/json",
            "operation": {"default": "run", "allowed": ["run"]},
            "json_schema": "request.schema.json",
        }
    else:
        if authored_schema is not None:
            require(
                project.get("schemas", {}).get("request") is None
                or same_json_value(authored_schema, request_schema),
                "native JSON and multipart ingress must share the same request schema",
            )
            request_schema = authored_schema
        ingress = normalized
        for key in ("request_schema", "json_schema", "form_schema"):
            ingress.pop(key, None)
            ingress.pop(key + "_inline", None)
        for key in schema_keys:
            ingress[key] = "request.schema.json"
    raw_inputs = any(
        item["codec"] == "raw-fp32-le" for item in mapping["inputs"].values()
    )
    require(
        not raw_inputs or rules,
        "raw tensor inputs require declared multipart ingress.files and fixture inputs",
    )
    return ingress, request_schema, rules


def _capture_fixture_inputs(root, output, cases, rules):
    for index, case in enumerate(cases["cases"]):
        inputs, files = case.get("inputs", {}), case.get("files", {})
        require(
            isinstance(inputs, dict)
            and isinstance(files, dict)
            and not set(inputs) & set(files),
            "fixture inputs/files must be non-conflicting alias maps",
        )
        supplied = {
            **{name: {"source": source} for name, source in inputs.items()},
            **files,
        }
        require(
            set(supplied) <= set(rules),
            "fixture inputs must name declared ingress files",
        )
        require(
            all(
                not rule["required"] or name in supplied for name, rule in rules.items()
            ),
            "fixture is missing a required ingress file",
        )
        sealed_inputs, sealed_files = {}, {}
        for name, item in supplied.items():
            require(
                isinstance(item, dict) and isinstance(item.get("source"), str),
                "fixture files require an authored relative source path",
            )
            source = contained(root, item["source"])
            require(
                source.is_file() and not source.is_symlink(),
                "fixture input must be a regular non-symlink file",
            )
            identity = file_identity(source)
            media = (
                item.get("media_type")
                or mimetypes.guess_type(source.name)[0]
                or "application/octet-stream"
            )
            require(
                media in rules[name]["media_types"]
                and identity["size_bytes"] <= rules[name]["max_size_bytes"],
                "fixture file violates ingress size or media type policy",
            )
            require(
                all(item.get(key, value) == value for key, value in identity.items()),
                "fixture file differs from its declared identity",
            )
            target = output / "fixtures/inputs" / str(index) / name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            require(
                file_identity(target) == identity,
                "fixture input changed during capture",
            )
            relative = target.relative_to(output).as_posix()
            sealed_inputs[name] = relative
            sealed_files[name] = {"source": relative, "media_type": media, **identity}
        if supplied:
            case["inputs"], case["files"] = sealed_inputs, sealed_files


def valid_output_artifact_name(name):
    return (
        isinstance(name, str)
        and name not in {".", ".."}
        and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) is not None
    )


def _validate_artifact_golden(name, identity, *, where):
    require(
        valid_output_artifact_name(name),
        f"{where}: invalid expected artifact name {name!r}",
    )
    require(
        isinstance(identity, dict)
        and set(identity) == {"sha256", "size_bytes"}
        and isinstance(identity["sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])
        and type(identity["size_bytes"]) is int
        and 0 <= identity["size_bytes"] < 2**64,
        f"{where}: expected_artifacts.{name} requires a SHA256 and unsigned 64-bit byte size",
    )


def has_payload_assertion(value):
    """Check for a value or array assertion inside an expected payload."""
    return not isinstance(value, dict) or any(
        has_payload_assertion(item) for item in value.values()
    )


def _validate_fixture_expectations(case):
    where = f"case {case.get('name')}"
    expected = case.setdefault("expected", {})
    require(isinstance(expected, dict), f"{where}: expected must be a JSON object")
    goldens = case.get("expected_artifacts", {})
    require(isinstance(goldens, dict), f"{where}: expected_artifacts must be an object")
    for name, identity in goldens.items():
        _validate_artifact_golden(name, identity, where=where)
    require(
        has_payload_assertion(expected) or goldens,
        f"{where} requires an expected payload/artifact assertion",
    )


def _workflow_startup_cases(cases, selected, ingress):
    """Project selected qualification cases using their captured file identities."""
    if not selected:
        return []
    from .native import ingress_operations

    matches = [case for case in cases if case.get("name") in selected]
    by_name = {case["name"]: case for case in matches}
    require(
        len(matches) == len(by_name) == len(selected),
        "startup.workflow_cases must select unique existing qualification case names",
    )
    default_operation, _ = ingress_operations(ingress)

    startup_cases = []
    for name in selected:
        case = by_name[name]
        request, expected = case.get("request"), case.get("expected")
        require(
            isinstance(request, dict) and isinstance(expected, dict),
            f"startup case {name} requires request and expected JSON objects",
        )
        goldens = case.get("expected_artifacts")
        if goldens is not None:
            require(
                isinstance(goldens, dict) and len(goldens) <= 64,
                f"startup case {name}: expected_artifacts must be a bounded identity map",
            )
            for artifact in goldens:
                require(
                    re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", artifact),
                    f"startup case {name}: invalid expected artifact name {artifact!r}",
                )
        startup_case = {
            "name": name,
            "operation": case.get("operation", default_operation),
            "request": request,
            "expected": expected,
            **{key: case[key] for key in ("rtol", "atol") if key in case},
        }
        if goldens is not None:
            startup_case["expected_artifacts"] = goldens
        if case.get("files"):
            inputs = {}
            for field, item in case["files"].items():
                require(
                    re.fullmatch(r"[_-]*[A-Za-z0-9][A-Za-z0-9_-]*", field)
                    and item["size_bytes"] > 0
                    and len(item["media_type"].encode()) <= 128,
                    f"startup case {name}.files.{field}: invalid startup file name, size or media type",
                )
                inputs[field] = {
                    "path": item["source"],
                    **{
                        key: item[key] for key in ("sha256", "size_bytes", "media_type")
                    },
                }
            startup_case["input_artifacts"] = inputs
        startup_cases.append(startup_case)
    return startup_cases


def _model_asset_records(files):
    assets = [
        item
        for item in files
        if item["path"].startswith(("models/", "assets/")) and "sha256" in item
    ]
    for item in assets:
        require(
            item["size_bytes"] > 0,
            f"native model asset {item['path']} must have a positive byte size",
        )
    return assets


def capture_readiness_paths(source_root, plugin, manifest):
    """Seal declared plugin-relative readiness files at their original paths."""
    paths = manifest["developer"]["readiness"].get("paths", [])
    require(isinstance(paths, list), "developer.readiness.paths must be an array")
    if not paths:
        return
    projected = {
        PurePosixPath(path.relative_to(plugin).as_posix()) for path in plugin.rglob("*")
    }
    projected.add(PurePosixPath("."))
    pending_directories = []
    for check in paths:
        require(isinstance(check, dict), "readiness path check must be an object")
        raw_path, kind = check.get("path"), check.get("kind")
        required = check.get("required", True)
        require(
            isinstance(raw_path, str)
            and raw_path.strip()
            and "\0" not in raw_path
            and (kind is None or isinstance(kind, str))
            and type(required) is bool,
            "readiness path check has an invalid path, kind or required flag",
        )
        reference = raw_path.strip()
        relative = PurePosixPath(reference)
        if relative.is_absolute():
            # Absolute paths refer to deployment-provided resources.
            continue
        require(
            ".." not in relative.parts
            and "\\" not in reference
            and ":" not in reference,
            f"readiness path must stay inside the plugin: {reference}",
        )
        kind = (kind or "").strip()
        needs_directory = kind == "dir" or reference.endswith(("/", "/."))
        require(
            kind != "file" or not needs_directory,
            f"readiness path requiring a file cannot end with a directory suffix: {reference}",
        )
        target = plugin / relative.as_posix()
        if target.exists():
            require(
                relative in projected
                and (
                    target.is_dir()
                    if needs_directory
                    else kind != "file" or target.is_file()
                ),
                f"readiness path conflicts with the sealed plugin: {reference}",
            )
            continue
        source = source_root / relative.as_posix()
        require(
            not any(
                (source_root / part.as_posix()).is_symlink()
                for part in (relative, *relative.parents)
            ),
            f"readiness path cannot be a symlink: {reference}",
        )
        if not required and not source.exists():
            continue
        if needs_directory or (kind != "file" and source.is_dir()):
            pending_directories.append((target, relative, reference))
            continue
        require(
            source.is_file(),
            f"readiness path must reference a regular plugin file: {reference}",
        )
        for parent in relative.parents:
            directory = plugin / parent.as_posix()
            require(
                not directory.exists() or (parent in projected and directory.is_dir()),
                f"readiness path conflicts with the sealed plugin: {reference}",
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        projected.update((relative, *relative.parents))

    # Captured files may create the directories required by earlier checks.
    for target, relative, reference in pending_directories:
        require(
            relative in projected and target.is_dir(),
            f"readiness path must reference a sealed plugin directory: {reference}",
        )


def assemble(project, models, workflow, output, *, repository, environment, source_sha):
    from jsonschema.exceptions import SchemaError

    from .config import validate_asset_aliases

    root, output = Path(project["root"]), Path(output)
    require(not output.exists(), f"bundle output already exists: {output}")
    assets = project.get("assets", {})
    legacy = project.get("_legacy_native", {})
    asset_destinations = legacy.get("asset_destinations", {})
    validate_asset_aliases(assets)
    output.mkdir(parents=True)
    self_tests = read_json(
        root / project.get("fixtures", {}).get("self_test", "fixtures/self-test.json")
    )
    require(
        set(self_tests) == set(models),
        "self-test fixtures must cover every fixed model alias",
    )
    configuration = {
        "schema_version": 2,
        "adapter": "tensor.v1"
        if project.get("workflow", {}).get("template", "tensor") == "tensor"
        else "custom.v1",
        "models": {},
        "assets": {},
    }
    manifests = {}
    model_build_sources = {}
    for alias, info in models.items():
        source = info.get("compilation_source_sha")
        require(
            isinstance(source, str) and re.fullmatch(r"[a-f0-9]{40}", source),
            f"Model {alias} lacks a verified compilation source; rebuild the model",
        )
        model_build_sources[alias] = source
        model_root = Path(info["output_root"]) / "model"
        package = Path(info["package"])
        relative = package.relative_to(model_root)
        destination = output / "models" / alias
        shutil.copytree(model_root, destination)
        require(
            inventory(model_root) == inventory(destination),
            "compiled model bytes changed during bundling",
        )
        manifest = read_json(destination / relative / "model.json")
        for direction in ("inputs", "outputs"):
            for tensor in manifest[direction]:
                require(
                    tensor.get("dtype") == "float32"
                    and all(type(n) is int and n > 0 for n in tensor["shape"]),
                    "native workflow host requires static FP32 tensors: "
                    f"{alias}.{direction}.{tensor['name']}",
                )
        manifests[alias] = manifest
        configuration["models"][alias] = {
            "package_path": (Path("models") / alias / relative).as_posix(),
            "backend": project["backend"],
            "device": "cuda",
            "device_index": 0,
            "self_test": self_tests[alias],
        }
    shutil.copytree(workflow["install_root"], output / "workflow", symlinks=True)
    for alias, relative in assets.items():
        source = root / relative
        require(
            source.is_file() and not source.is_symlink(),
            f"asset must be a regular file: {source}",
        )
        destination = contained(
            output / "assets", asset_destinations.get(alias, alias), exists=False
        )
        # The destination filesystem can equate spellings that Path treats as distinct.
        require(
            not destination.exists()
            and not any(parent.is_file() for parent in destination.parents),
            f"asset alias {alias!r} conflicts with existing bundle destination {destination}",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        configuration["assets"][alias] = destination.relative_to(
            output.resolve()
        ).as_posix()
    mapping, request_schema, result_schema = _contract(project, manifests)
    ingress, request_schema, input_files = _ingress_contract(
        project, request_schema, mapping, repository
    )
    # Apply native schema admission to the effective deployment schemas.
    native_workflow = legacy_module(repository, "native_workflow")
    check_request = partial(check_request_schema, repository=repository)
    for key, schema in (
        ("request_schema", request_schema),
        ("result_schema", result_schema),
    ):
        if not isinstance(schema, bool):
            try:
                native_workflow._schema(
                    root,
                    {key + "_inline": schema},
                    key,
                    check_schema=check_request if key == "request_schema" else None,
                )
            except SchemaError as error:
                raise ValueError(f"invalid native {key}: {error.message}") from error
    if configuration["adapter"] == "tensor.v1":
        configuration["tensor_adapter"] = mapping
    else:
        configuration["custom"] = project.get("workflow", {}).get("custom", {})
    write_json(output / "configuration/workflow.json", configuration)
    write_json(output / "configuration/request.schema.json", request_schema)
    write_json(output / "configuration/result.schema.json", result_schema)
    fixtures = project.get("fixtures", {})
    cases_file = root / fixtures.get("cases", "fixtures/cases.json")
    cases = read_json(cases_file)
    require(
        cases.get("schema_version") == 1
        and isinstance(cases.get("cases"), list)
        and cases["cases"]
        and all(isinstance(case, dict) for case in cases["cases"]),
        "independent nonempty workflow fixtures required",
    )
    for case in cases["cases"]:
        for tolerance in ("rtol", "atol"):
            if tolerance in case:
                value = case[tolerance]
                require(
                    type(value) in (int, float) and 0 <= value <= sys.float_info.max,
                    f"case {case.get('name')}.{tolerance}: finite nonnegative tolerance required",
                )
    if "required_cases" in fixtures:
        required = fixtures["required_cases"]
        names = [
            case.get("name") if isinstance(case, dict) else None
            for case in cases["cases"]
        ]
        require(
            isinstance(required, list)
            and all(isinstance(name, str) and name for name in [*required, *names])
            and len(required) == len(set(required))
            and sorted(required) == sorted(names),
            "qualification.required_cases must match the complete nonempty case inventory",
        )
    if configuration["adapter"] == "tensor.v1":
        raw_outputs = {
            f"{name}.f32"
            for name, rule in mapping["outputs"].items()
            if rule["codec"] == "raw-fp32-le"
        }
        if raw_outputs:
            for case in cases["cases"]:
                goldens = case.get("expected_artifacts")
                require(
                    isinstance(goldens, dict) and set(goldens) == raw_outputs,
                    f"case {case['name']}: expected_artifacts must cover every raw output",
                )
    for case in cases["cases"]:
        _validate_fixture_expectations(case)
    _capture_fixture_inputs(root, output, cases, input_files)
    startup_cases = _workflow_startup_cases(
        cases["cases"],
        legacy.get("startup_workflow_cases", []),
        ingress,
    )
    write_json(output / "fixtures/cases.json", cases)
    write_json(output / "fixtures/self-test.json", self_tests)
    # The projection uses the existing public plugin contract and pipeline.
    executor = "native." + project["name"]
    manifest = {
        "metadata": {
            "id": project["name"],
            "display_name": project["name"],
            "version": "0.1.0",
            "description": "Compiled native workflow",
        },
        "runtime": {
            "kind": "cpp",
            "entrypoint": configuration["adapter"],
            "executor_class": executor,
        },
        "ingress": ingress,
        "pipeline": {
            "stages": [
                {
                    "id": "schedule",
                    "phase": "schedule",
                    "handler": "schedule",
                    "queue": "schedule",
                    "next": "execute",
                },
                {
                    "id": "execute",
                    "phase": "execute",
                    "handler": "native_workflow",
                    "queue": "execute." + executor,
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
        "resources": {
            "defaults": {
                "gpus_required": 1,
                "memory_mb": project.get("serve", {}).get("memory_mb", 2048),
            }
        },
        "configuration": {
            "native": {"tensor_adapter": mapping}
            if configuration["adapter"] == "tensor.v1"
            else {"custom": configuration.get("custom", {})}
        },
        "outputs": {
            "result_schema": "result.schema.json",
            "primary_artifact": {
                "name": "native_result",
                "media_type": "application/json",
            },
            "retention_hours": 24,
        },
    }
    if legacy:
        # Preserve the original public plugin contract. Paths are projected
        # into the bundle, while authored metadata, queues and resource policy
        # remain authoritative and the original files stay untouched.
        import yaml

        from .legacy import validate_worker_pipeline

        authored_path = contained(root, legacy["manifest"])
        authored = yaml.load(
            authored_path.read_text(encoding="utf-8"),
            Loader=native_workflow.NativeManifestLoader,
        )
        validate_worker_pipeline(authored)
        authored["ingress"] = manifest["ingress"]
        authored["outputs"].pop("result_schema_inline", None)
        authored["outputs"]["result_schema"] = "result.schema.json"
        manifest = authored
    plugin = output / _PLUGIN_DIRECTORY
    write_json(plugin / "plugin.yaml", manifest)
    write_json(plugin / "request.schema.json", request_schema)
    write_json(plugin / "result.schema.json", result_schema)
    # Validate through the same schema expansion as the HTTP server.
    validated = legacy_module(repository, "plugin_runtime").load_plugin_manifest(
        plugin / "plugin.yaml"
    )
    executor_class = validated["runtime"]["executor_class"]
    require(
        len(executor_class.encode("utf-8")) <= 128,
        "native executor class must be at most 128 bytes for worker admission",
    )
    if legacy:
        capture_readiness_paths(authored_path.parent, plugin, validated)
    schedule_queue = next(
        stage["queue"]
        for stage in validated["pipeline"]["stages"]
        if stage["phase"] == "schedule"
    )
    worker = read_json(
        Path(repository) / "native-inference/deploy/worker_runtime_config.json"
    )
    worker["streams"] = [
        schedule_queue if stream == "schedule" else stream
        for stream in worker["streams"]
    ]
    for item in worker["roles"]["scheduler"]["inputs"]:
        if item["stream"] == "schedule":
            item["stream"] = schedule_queue
    write_json(output / "configuration/worker_runtime_config.json", worker)
    descriptor = {
        "schema_version": 1,
        "name": project["name"],
        "runtime": "cpp",
        "backend": project["backend"],
        "source_sha": source_sha,
        "model_build_sources": model_build_sources,
        "workflow": {
            "config": "configuration/workflow.json",
            "runner": (
                Path("workflow")
                / Path(workflow["runner"]).relative_to(workflow["install_root"])
            ).as_posix(),
        },
        "environment": {
            key: value
            for key, value in environment.items()
            if key not in ("process_env",)
        },
        "models": {
            alias: configuration["models"][alias]["package_path"] for alias in models
        },
        "executor_class": executor_class,
        "runtime_deadlines": _runtime_deadlines(project.get("serve", {})),
    }
    if input_files:
        descriptor.update(
            input_files=input_files, manifest_version=manifest["metadata"]["version"]
        )
    if startup_cases:
        descriptor["startup_cases"] = startup_cases
    if runtime_paths := legacy.get("container_runtime_paths"):
        descriptor["container_runtime_paths"] = runtime_paths
    write_json(output / "bundle.json", descriptor)
    files = inventory(output, include_execute_bits=os.name == "posix")
    _model_asset_records(files)
    seal = {"schema_version": 1, "files": files, "bundle_digest": digest(files)}
    write_json(output / "inventory.json", seal)
    verify(output)
    return seal


def read_seal(output, expected=None):
    """Read the inventory bound to the expected bundle digest."""
    seal = read_json(contained(output, "inventory.json"))
    require(
        seal.get("schema_version") == 1
        and digest(seal["files"]) == seal.get("bundle_digest"),
        "bundle inventory digest differs",
    )
    require(
        expected is None or seal["bundle_digest"] == expected,
        "bundle digest differs from build",
    )
    return seal


def verify(output, expected=None):
    seal = read_seal(output, expected)
    verify_inventory(output, seal["files"], exclude=("inventory.json",))
    return seal


def compare(actual, expected, *, rtol=1e-5, atol=1e-6, where="fixture"):
    if isinstance(expected, dict):
        require(
            isinstance(actual, dict) and set(expected) <= set(actual),
            f"{where}: expected object fields differ",
        )
        for key, value in expected.items():
            compare(actual[key], value, rtol=rtol, atol=atol, where=f"{where}.{key}")
    elif isinstance(expected, list):
        require(
            isinstance(actual, list) and len(actual) == len(expected),
            f"{where}: expected array length differs",
        )
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, rtol=rtol, atol=atol, where=f"{where}[{index}]")
    elif isinstance(expected, bool):
        require(actual is expected, f"{where}: expected {expected}, got {actual}")
    elif isinstance(expected, (int, float)):
        require(
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            and (
                actual == expected
                if rtol == atol == 0
                else math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
            ),
            f"{where}: expected {expected}, got {actual}",
        )
    else:
        require(actual == expected, f"{where}: expected {expected}, got {actual}")


def materialize_deployment(bundle, output, *, artifact_root, input_cache):
    """Resolve portable references into a disposable host/image launch config."""
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    seal = verify(bundle)
    descriptor = read_json(bundle / "bundle.json")
    if descriptor.get("adapter") == "transolver_surface":
        from .cfd import materialize_deployment as materialize_cfd

        return materialize_cfd(
            bundle, output, artifact_root=artifact_root, input_cache=input_cache
        )
    workflow = read_json(bundle / descriptor["workflow"]["config"])
    sources = descriptor.get("model_build_sources")
    require(
        isinstance(sources, dict)
        and set(sources) == set(workflow["models"])
        and all(
            isinstance(source, str) and re.fullmatch(r"[a-f0-9]{40}", source)
            for source in sources.values()
        ),
        "Bundle lacks verified per-model compilation sources; rebuild the application",
    )
    for model in workflow["models"].values():
        model["package_path"] = str(contained(bundle, model["package_path"]))
    for alias, relative in workflow["assets"].items():
        workflow["assets"][alias] = str(contained(bundle, relative))
    gpu = descriptor["environment"]["gpu"]
    target = {
        "profile": "build-product-v1",
        "compilation": {
            "platform": "linux/amd64",
            "gpu_product": gpu["name"],
            "compute_capability": [gpu["major"], gpu["minor"]],
            "cuda_architecture": gpu.get(
                "architecture", f"sm{gpu['major']}{gpu['minor']}"
            ),
            "precision": "fp32",
            "mig": "disabled",
            "hardware_compatibility": "build-product-only",
        },
        "deployment": {
            "minimum_available_memory_mb": 256,
            "mig": "disabled",
            "driver_requirements": {
                "minimum_driver_version": gpu.get("driver_version", "0")
            },
        },
    }
    config = {
        "schema_version": 2,
        "workflow_id": descriptor["name"],
        "executor_class": descriptor["executor_class"],
        "device_index": 0,
        "target": target,
        "workflow": workflow,
        "model_build_sources": sources,
        "request_schema": read_json(bundle / "configuration/request.schema.json"),
        "response_schema": read_json(bundle / "configuration/result.schema.json"),
        "model_assets": [
            {
                "path": str(contained(bundle, item["path"])),
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
            }
            for item in _model_asset_records(seal["files"])
        ],
        "input_artifacts": {},
        "artifact_root": str(Path(artifact_root).resolve()),
        "input_cache": str(Path(input_cache).resolve()),
        **_runtime_deadlines(descriptor.get("runtime_deadlines", {})),
    }
    if descriptor.get("input_files"):
        config.update(
            input_files=descriptor["input_files"],
            ingress_root=str(Path(artifact_root).resolve()),
            manifest_version=descriptor["manifest_version"],
        )
    if descriptor.get("startup_cases"):
        config["startup_cases"] = descriptor["startup_cases"]
        for case in config["startup_cases"]:
            for item in case.get("input_artifacts", {}).values():
                item["path"] = str(contained(bundle, item["path"]))
    write_json(output / "deployment.json", config)
    write_json(
        output / "release-inventory.json", {"bundle_digest": seal["bundle_digest"]}
    )
    return config
