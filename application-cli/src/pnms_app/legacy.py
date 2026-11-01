"""Read existing native authoring inputs without invoking managed release tools."""

from __future__ import annotations

import copy
from functools import partial
from pathlib import Path, PurePosixPath
import re

import yaml

from .common import contained, legacy_module, require, same_json_value
from .request_schema import check_request_schema


OUTPUTS_MOUNT = PurePosixPath("/outputs")


def container_runtime_paths(runtime):
    """Capture legacy path overrides with Linux semantics on every build host."""
    require(isinstance(runtime, dict), "release runtime must be a mapping")
    paths = {}
    for name in ("artifact_root", "input_cache"):
        if name not in runtime:
            continue
        value = runtime[name]
        require(
            isinstance(value, str)
            and PurePosixPath(value).is_absolute()
            and not value.startswith("//")
            and "\\" not in value
            and ".." not in PurePosixPath(value).parts,
            f"runtime.{name} must be an absolute Linux container path without traversal",
        )
        paths[name] = str(PurePosixPath(value))
    if "artifact_root" in paths:
        root = PurePosixPath(paths["artifact_root"])
        require(
            root != OUTPUTS_MOUNT and root.is_relative_to(OUTPUTS_MOUNT),
            "runtime.artifact_root must be a dedicated directory under /outputs",
        )
    return paths


def validate_worker_pipeline(manifest):
    """Admit only authored pipelines honored by the native worker's wire format."""
    stages = manifest["pipeline"]["stages"]
    require(
        [stage["phase"] for stage in stages] == ["schedule", "execute", "results"],
        "native local adoption requires the schedule/execute/results pipeline",
    )
    # NativeRole publishes a fixed results stream/stage and never advances
    # through an authored successor after executing the native workflow.
    results = stages[2]
    require(
        results["id"] == "results",
        "native worker requires the results stage id to be 'results'",
    )
    require(
        results["queue"] == "results",
        "native worker requires the results queue to be 'results'",
    )
    require(
        results.get("next") is None,
        "native worker requires a terminal results stage (next: null)",
    )
    schedule_queue = stages[0].get("queue")
    require(
        isinstance(schedule_queue, str)
        and schedule_queue
        and schedule_queue == schedule_queue.strip(),
        "native schedule queue must be a nonempty string without surrounding whitespace",
    )
    require(
        schedule_queue not in {"release", "results", "dlq"},
        f"native schedule queue conflicts with reserved stream {schedule_queue!r}",
    )
    require(
        not schedule_queue.endswith(":grp"),
        "native schedule queue cannot use the reserved :grp consumer-group suffix",
    )


def native_document(root, repository, manifest, *, profile="release.yaml"):
    """Project the original plugin/profile into the common local build contract."""
    root = Path(root)
    from .config import UniqueLoader, validate_asset_alias

    release = yaml.load(
        contained(root, profile).read_text(encoding="utf-8"), Loader=UniqueLoader
    )
    require(
        isinstance(release, dict) and release.get("schema_version") == 1,
        "native release profile requires schema_version: 1",
    )
    name = manifest["metadata"]["id"]
    require(
        release.get("workflow") == name,
        "release workflow differs from plugin metadata.id",
    )
    backend = release.get("backend")
    require(
        backend in ("aoti", "tensorrt"),
        "native release backend must be aoti or tensorrt",
    )
    adapter = manifest["runtime"]["entrypoint"]
    if adapter == "transolver_surface":
        from .cfd import native_document as cfd_document

        return cfd_document(root, repository, manifest, release, profile=profile)
    from .bundle import _runtime_deadlines

    runtime = release.get("runtime", {})
    deadlines = _runtime_deadlines(runtime, request_timeout=600)
    runtime_paths = container_runtime_paths(runtime)
    require(
        adapter in ("tensor.v1", "custom.v1"),
        f"native adapter {adapter} requires its domain application adapter",
    )
    # The original three native stages are authoritative; do not silently drop
    # preprocessing, fanout or publication phases from an authored pipeline.
    validate_worker_pipeline(manifest)
    has_models, has_project = "models" in release, "model_project" in release
    require(
        has_models != has_project,
        "native release requires exactly one of models or model_project",
    )
    selections = (
        release["models"]
        if has_models
        else {"primary": {"project": release["model_project"]}}
    )
    require(
        isinstance(selections, dict) and selections,
        "native models must be a nonempty alias map",
    )
    for item in selections.values():
        require(
            isinstance(item, dict) and isinstance(item.get("project"), str),
            "native model selection requires project",
        )
        contained(root, item["project"])
    qualification = release.get("qualification", {})
    fixtures = {}
    for key in ("cases", "self_test"):
        require(
            isinstance(qualification.get(key), str),
            "native qualification requires " + key,
        )
        contained(root, qualification[key])
        fixtures[key] = qualification[key]
    if "required_cases" in qualification:
        fixtures["required_cases"] = qualification["required_cases"]
    startup = release.get("startup", {})
    require(isinstance(startup, dict), "startup.workflow_cases requires an object")
    startup_cases = startup.get("workflow_cases", [])
    require(
        set(startup) <= {"workflow_cases"}
        and isinstance(startup_cases, list)
        and len(startup_cases) <= 16
        and all(
            isinstance(case, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", case)
            for case in startup_cases
        )
        and len(set(startup_cases)) == len(startup_cases),
        "startup.workflow_cases must select up to 16 unique qualification case names of 1 to 128 bytes",
    )
    helper = legacy_module(repository, "native_workflow")
    ingress = copy.deepcopy(manifest["ingress"])
    check_schema = partial(check_request_schema, repository=repository)
    request_schemas = [
        helper._schema(
            root,
            ingress,
            "form_schema" if kind == "multipart/form-data" else "json_schema",
            check_schema=check_schema,
        )
        for kind in ingress["content_types"]
    ]
    require(
        request_schemas
        and all(
            same_json_value(value, request_schemas[0]) for value in request_schemas[1:]
        ),
        "native ingress requires one canonical parameter schema",
    )
    result_schema = helper._schema(root, manifest["outputs"], "result_schema")
    settings = copy.deepcopy(manifest.get("configuration", {}).get("native", {}))
    workflow = {"template": "tensor" if adapter == "tensor.v1" else "custom"}
    if adapter == "tensor.v1":
        mapping = settings.get("tensor_adapter")
        workflow["tensor_adapter"] = (
            {"model_alias": "primary", **mapping}
            if isinstance(mapping, dict)
            else mapping
        )
    else:
        selected = release.get("native_workflow", {})
        workflow.update(
            source_dir=selected.get("source_dir"),
            target=selected.get("cmake_target"),
            custom=settings.get("custom", {}),
        )
    assets, asset_destinations = {}, {}
    for asset in release.get("assets", []):
        require(isinstance(asset, dict), "native asset must be an object")
        source = asset.get("source")
        contained(root, source)
        destination = asset.get("destination")
        require(
            isinstance(destination, str),
            "native asset destination must be a file under assets/",
        )
        destination = Path(destination)
        require(
            len(destination.parts) >= 2
            and destination.parts[0] == "assets"
            and ".." not in destination.parts,
            "native asset destination must be a file under assets/",
        )
        alias = asset.get("name", destination.stem)
        require(
            isinstance(alias, str) and alias and alias not in assets,
            "native assets require unique names",
        )
        validate_asset_alias(alias)
        assets[alias] = source
        asset_destinations[alias] = destination.relative_to("assets").as_posix()
    destinations = {Path(path) for path in asset_destinations.values()}
    require(
        len(destinations) == len(asset_destinations)
        and all(destinations.isdisjoint(path.parents) for path in destinations),
        "native assets require unique file destinations without directory conflicts",
    )
    require(
        not release.get("input_artifacts"),
        "fixed native inputs require a supported domain adapter; use declared assets or request uploads",
    )
    images = release.get("images", {})
    return {
        "schema_version": 1,
        "name": name,
        "runtime": "cpp",
        "models": copy.deepcopy(selections),
        "build": {
            "backend": backend,
            "environment": "local",
            "target": "current-gpu",
            **({"builder_image": images["builder"]} if images.get("builder") else {}),
        },
        "workflow": workflow,
        "assets": assets,
        "schemas": {"request": request_schemas[0], "result": result_schema},
        "ingress": ingress,
        "fixtures": fixtures,
        "serve": {
            **deadlines,
            "memory_mb": manifest.get("resources", {})
            .get("defaults", {})
            .get("memory_mb", 2048),
            **({"image": images["server"]} if images.get("server") else {}),
        },
        "_legacy_native": {
            "manifest": "plugin.yaml",
            "profile": profile,
            "startup_workflow_cases": startup_cases,
            "asset_destinations": asset_destinations,
            "container_runtime_paths": runtime_paths,
        },
    }
