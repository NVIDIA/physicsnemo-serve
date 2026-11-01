"""Resolve authored runtime contracts without importing models or providers."""

from collections.abc import Hashable
from pathlib import Path
import re

import yaml
from yaml.constructor import ConstructorError

from .common import AppError, contained, legacy_module, read_json, require


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    pairs = loader.construct_pairs(node, deep=deep)
    for (key_node, _), (key, value) in zip(node.value, pairs):
        if not isinstance(key, Hashable):
            raise ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found unhashable key",
                key_node.start_mark,
            )
        require(key not in result, f"duplicate YAML field: {key}")
        result[key] = value
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def is_application_name(name, *, legacy_python=False):
    # The legacy generator derives the workflow ID from a directory name.
    pattern = (
        r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,254}"
        if legacy_python
        else r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
    )
    return isinstance(name, str) and re.fullmatch(pattern, name) is not None


def validate_generated_native_executor_name(name):
    require(
        len(f"native.{name}".encode("utf-8")) <= 128,
        "generated native executor class must be at most 128 bytes "
        "(use an application name of at most 121 ASCII characters)",
    )


def validate_asset_alias(alias):
    require(
        isinstance(alias, str)
        and re.fullmatch(r"[A-Za-z0-9_.-][A-Za-z0-9_./-]{0,127}", alias),
        "asset alias must be a relative path of up to 128 ASCII letters, "
        "digits, underscores, hyphens, dots, or forward slashes",
    )
    parts = Path(alias).parts
    require(
        parts and all(not part.endswith(".") for part in parts),
        "asset alias requires a filename and cannot contain '..' or components ending in '.'",
    )


def validate_asset_aliases(assets):
    require(isinstance(assets, dict), "assets must be an alias map")
    destinations = set()
    for alias in assets:
        validate_asset_alias(alias)
        destination = Path(alias)
        require(
            destination not in destinations,
            f"asset alias {alias!r} duplicates bundle destination {destination.as_posix()!r}",
        )
        destinations.add(destination)
    for destination in sorted(destinations):
        for parent in destination.parents:
            require(
                parent not in destinations,
                f"asset alias destination {destination.as_posix()!r} "
                f"uses asset destination {parent.as_posix()!r} as a directory",
            )


def validate_workflow_dependencies(workflow, root):
    dependencies = workflow.get("dependencies", [])
    require(
        isinstance(dependencies, list)
        and all(isinstance(name, str) for name in dependencies),
        "workflow.dependencies must list project-relative files or directories",
    )
    for name in dependencies:
        dependency = contained(root, name)
        require(
            not dependency.is_symlink()
            and (dependency.is_file() or dependency.is_dir()),
            f"workflow dependency must be a regular file or directory: {dependency}",
        )


def _load_legacy_manifest(repository, path):
    try:
        return legacy_module(repository, "plugin_runtime").load_plugin_manifest(path)
    except yaml.YAMLError as error:
        raise AppError(f"invalid YAML in {path}: {error}") from error


def load_project(
    path,
    repository,
    *,
    require_sources=True,
    require_python_sources=False,
    pinned_build=None,
    prefer_frozen=False,
    image=False,
):
    path = Path(path)
    if path.name in {"pnms.yaml", "plugin.yaml"} and path.is_file():
        # Resolve the project directory without following the descriptor's symlink.
        root = path.parent.resolve()
    else:
        path = path.resolve()
        root = path.parent if path.is_file() else path
    descriptor = root / "pnms.yaml"
    legacy_descriptor = root / "plugin.yaml"
    has_descriptor = descriptor.is_file()
    legacy_manifest = None
    # Python development uses the authored plugin even when a build pointer exists.
    if require_python_sources and not has_descriptor and legacy_descriptor.is_file():
        legacy_manifest = _load_legacy_manifest(repository, legacy_descriptor)
    built = None
    selection = None
    if (
        not require_sources
        and (prefer_frozen or not has_descriptor)
        and (legacy_manifest is None or legacy_manifest["runtime"]["kind"] != "python")
    ):
        from .build import read_build_receipt

        selection = read_build_receipt(
            root / ".pnms", image=image, pinned=pinned_build, missing_ok=True
        )
    if selection is not None:
        from .build import receipt_application, verified_build

        receipt, selected, sha256 = selection
        require(
            selected.get("runtime") in ("cpp", "python"),
            "application requires a completed build; run pnms build",
        )
        require(
            not require_python_sources or selected["runtime"] != "python",
            f"Python development serving requires an authored Python project in {root}. "
            "Restore pnms.yaml or plugin.yaml.",
        )
        built = verified_build(receipt, selected, sha256)
        if prefer_frozen:
            application = receipt_application(built)
            build = {}
            gpu = application.get("build", {}).get("gpu")
            if (
                built.get("environment", {}).get("docker_device") is None
                and gpu is not None
            ):
                build["gpu"] = gpu
            return {
                "root": root,
                "runtime": built["runtime"],
                "name": built["name"],
                "serve": application.get("serve", {}),
                "build": build,
                "_selected_build": built,
            }
    if has_descriptor and built is None:
        try:
            with descriptor.open(encoding="utf-8") as source:
                doc = yaml.load(source, Loader=UniqueLoader)
        except yaml.YAMLError as error:
            raise AppError(f"invalid YAML: {error}") from error
        require(
            isinstance(doc, dict) and doc.get("schema_version") == 1,
            "pnms.yaml requires schema_version: 1",
        )
        require(
            not set(doc)
            - {
                "schema_version",
                "name",
                "runtime",
                "models",
                "plugin",
                "build",
                "workflow",
                "serve",
                "assets",
                "fixtures",
                "schemas",
                "ingress",
            },
            "unknown pnms.yaml field",
        )
        kind, name = doc.get("runtime"), doc.get("name")
        require(kind in ("cpp", "python"), "runtime must be cpp or python")
    elif built is not None:
        kind, name = built["runtime"], built["name"]
        application = receipt_application(built)
        doc = {
            "schema_version": 1,
            "name": name,
            "runtime": kind,
            "serve": application.get("serve", {}),
        }
        if kind == "python":
            doc["plugin"] = str(Path(built["root"]) / built["python"]["plugin_root"])
        else:
            bundle = contained(built["root"], built["bundle"])
            captured = read_json(bundle / "bundle.json")
            configuration = read_json(contained(bundle, captured["workflow"]["config"]))
            template = (
                "transolver_surface"
                if captured.get("adapter") == "transolver_surface"
                else "tensor"
                if configuration["adapter"] == "tensor.v1"
                else "custom"
            )
            doc.update(
                models={}
                if template == "transolver_surface"
                else {alias: {"project": "."} for alias in captured["models"]},
                workflow={"template": template},
                build={"backend": captured["backend"], "environment": "local"},
            )
    else:
        require(
            legacy_descriptor.is_file(),
            f"No pnms.yaml or plugin.yaml found in {root}; use pnms init",
        )
        manifest = legacy_manifest or _load_legacy_manifest(
            repository, legacy_descriptor
        )
        kind, name = manifest["runtime"]["kind"], manifest["metadata"]["id"]
        if kind == "cpp":
            from .legacy import native_document

            profile = (
                path.name
                if path.is_file() and path.name != "plugin.yaml"
                else "release.yaml"
            )
            doc = native_document(root, repository, manifest, profile=profile)
        else:
            doc = {"schema_version": 1, "name": name, "runtime": kind, "plugin": "."}
    require(
        is_application_name(
            name, legacy_python=kind == "python" and not has_descriptor
        ),
        "name must be a simple application identifier",
    )
    project = {**doc, "root": root, "name": name, "runtime": kind, "document": doc}
    require(isinstance(doc.get("build", {}), dict), "build must be a mapping")
    build = dict(doc.get("build", {}))
    for field in ("python", "runtime", "sdk_prefix", "venv", "tensorrt_root"):
        value = build.get(field)
        require(
            value is None or isinstance(value, str),
            f"build.{field} must be a path string",
        )
        if value:
            build[field] = str((root / value).absolute())
    project["build"] = build
    require(isinstance(doc.get("serve", {}), dict), "serve must be a mapping")
    require(isinstance(doc.get("ingress", {}), dict), "ingress must be a mapping")
    if (
        kind == "cpp"
        and isinstance(doc.get("workflow"), dict)
        and doc["workflow"].get("template") == "transolver_surface"
    ):
        from .cfd import resolve_project

        return resolve_project(project, repository, require_sources=require_sources)
    if kind == "python":
        require(
            build.get("environment", "local") == "local",
            "Python source builds require build.environment: local; container execution is native-only. Use --image for Python Docker release packaging",
        )
        native = set(build) & {
            "backend",
            "target",
            "sdk_prefix",
            "runtime",
            "tensorrt_root",
            "gpu",
            "builder_image",
        }
        require(
            not native and not set(doc) & {"models", "workflow", "ingress"},
            f"python project cannot use native options: {', '.join(sorted(native or (set(doc) & {'models', 'workflow'})))}",
        )
        plugin_path = doc.get("plugin", ".")
        require(isinstance(plugin_path, str), "plugin must be a path string")
        plugin = (root / plugin_path).resolve()
        if require_sources or require_python_sources:
            manifest = legacy_manifest or _load_legacy_manifest(
                repository, plugin / "plugin.yaml"
            )
            require(
                manifest["runtime"]["kind"] == "python",
                "runtime python conflicts with plugin runtime",
            )
            project["manifest"] = manifest
        project["plugin"] = plugin
        return project
    if has_descriptor and built is None:
        validate_generated_native_executor_name(name)
    require(
        "plugin" not in doc,
        "cpp project uses a generated serving plugin; remove plugin field",
    )
    validate_asset_aliases(doc.get("assets", {}))
    require(
        build.get("environment", "local") in ("local", "container"),
        "build.environment must be local or container",
    )
    require(
        build.get("target", "current-gpu") == "current-gpu",
        "build.target must be current-gpu; build on the selected allocated GPU",
    )
    backend = build.get("backend", "aoti")
    require(backend in ("aoti", "tensorrt"), "build.backend must be aoti or tensorrt")
    models = doc.get("models")
    require(
        isinstance(models, dict) and models,
        "cpp project requires nonempty models alias map",
    )
    resolved = {}
    for alias, selection in models.items():
        require(
            isinstance(alias, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", alias),
            "model alias must be a simple identifier",
        )
        require(
            isinstance(selection, dict) and isinstance(selection.get("project"), str),
            f"models.{alias}.project required",
        )
        model = (root / selection["project"]).resolve()
        require(
            not require_sources or model.is_file(),
            f"models.{alias}.project missing: {model}",
        )
        resolved[alias] = {**selection, "project": model}
    workflow = doc.get("workflow", {"template": "tensor"})
    require(
        isinstance(workflow, dict)
        and workflow.get("template", "tensor") in ("tensor", "custom"),
        "workflow.template must be tensor or custom",
    )
    if require_sources:
        validate_workflow_dependencies(workflow, root)
    if require_sources and workflow.get("template", "tensor") == "custom":
        for field in ("source_dir", "target"):
            require(
                isinstance(workflow.get(field), str) and workflow[field].strip(),
                f"custom workflow requires nonempty workflow.{field}",
            )
        source = (root / workflow["source_dir"]).resolve()
        require(source.is_dir(), f"workflow.source_dir is missing: {source}")
        require(
            (source / "CMakeLists.txt").is_file(),
            f"custom workflow CMakeLists.txt is missing: {source / 'CMakeLists.txt'}",
        )
    project.update(
        models=resolved,
        backend=backend,
        build={"environment": "local", **build},
        workflow=workflow,
    )
    return project


def plan(project):
    return {
        "schema_version": 1,
        "status": "planned",
        "runtime": project["runtime"],
        "name": project["name"],
        "environment": project.get("build", {}).get("environment", "local"),
        "backend": project.get("backend"),
        "device_verification": "pending"
        if project["runtime"] == "cpp"
        else "not_required",
        "outputs": ["model_packages", "bundle"]
        if project["runtime"] == "cpp"
        else ["plugin_snapshot"],
        "checks": {"configuration": "pending", "native": "not_run", "http": "not_run"},
    }
