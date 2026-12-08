"""Compile and execute shared native workflows using an installed SDK.

This adapter orchestrates the existing SDK and WorkflowHost. Direct runs use
the HTTP server binary's offline request validator before starting a workflow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

from .common import contained, read_json, require, run_local_compiler
from .config import validate_workflow_dependencies
from .request_schema import RequestValidationError, validate_request_schema


def _validate_schema(bundle: Path, value, name: str, *, repository=None):
    path = bundle / "configuration" / f"{name}.schema.json"
    if path.is_file():
        validate_schema(value, read_json(path), name, repository=repository)


def validate_schema(value, schema, name, *, repository=None):
    from jsonschema import ValidationError, SchemaError, validate

    try:
        if name == "request":
            validate_request_schema(value, schema, repository=repository)
        else:
            validate(value, schema)
    except (ValidationError, SchemaError) as error:
        raise ValueError(
            f"native {name} schema validation failed: {error.message}"
        ) from error
    except RequestValidationError as error:
        prefix = (
            "native request schema is invalid"
            if error.status == "invalid_schema"
            else "native request schema validation failed"
        )
        raise ValueError(f"{prefix}{error.location}: {error}") from error


def tensorrt_library_directories(root: Path) -> list[Path]:
    return [root / suffix for suffix in ("lib", "lib64", "lib/x86_64-linux-gnu")]


def sdk_configurations(prefix: Path) -> list[Path]:
    config = "cmake/PhysicsNeMoInference/PhysicsNeMoInferenceConfig.cmake"
    candidates = sorted(prefix.glob(f"lib*/{config}"))
    if sys.platform == "linux":
        machine = platform.machine()
        if machine in {"x86_64", "aarch64"}:
            candidates.append(prefix / "lib" / f"{machine}-linux-gnu" / config)
    configurations = {}
    for path in candidates:
        if path.is_file():
            configurations.setdefault(path.resolve(), path)
    return list(configurations.values())


def _sdk_configure_arguments(prefix: Path) -> list[str]:
    configurations = sdk_configurations(prefix)
    if not configurations:
        raise ValueError(f"Installed SDK development files are missing under {prefix}.")
    if len(configurations) > 1:
        raise ValueError(
            f"Multiple PhysicsNeMoInference SDK configurations under {prefix}."
        )
    config = configurations[0]
    resolved_prefix = prefix.resolve()
    if any(
        not path.resolve().is_relative_to(resolved_prefix)
        for path in (config, config.parent, config.parents[2])
    ):
        raise ValueError(
            f"PhysicsNeMoInference SDK configuration resolves outside {prefix}."
        )
    return [
        f"-DPhysicsNeMoInference_DIR:PATH={config.parent.as_posix()}",
        f"-DPNMS_EXPECTED_INFERENCE_SDK_CONFIG:FILEPATH={config.as_posix()}",
    ]


def loader_environment(
    python: Path | None = None,
    sdk_prefix: Path | None = None,
    *,
    extra: Sequence[Path] = (),
) -> dict[str, str]:
    """Bind native dependencies from the explicitly selected environment."""
    environment = os.environ.copy()
    environment.pop("PYTHONHOME", None)
    directories = []
    if sdk_prefix is not None:
        prefix = Path(sdk_prefix)
        configs = sdk_configurations(prefix)
        if len(configs) == 1:
            directories.append(configs[0].parents[2])
        directories.extend(prefix / name for name in ("lib", "lib64", "bin"))
    if python is not None:
        result = subprocess.run(
            [
                str(python),
                "-c",
                "import importlib.util,json,pathlib; "
                "s=importlib.util.find_spec('torch'); "
                "print(json.dumps(str(pathlib.Path(s.origin).parent/'lib') if s and s.origin else None))",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=environment,
        )
        torch_library = json.loads(result.stdout)
        if torch_library is not None:
            directories.append(Path(torch_library))
    directories.extend(Path(path) for path in extra)
    selected = list(
        dict.fromkeys(str(path.resolve()) for path in directories if path.is_dir())
    )
    key = (
        "PATH"
        if sys.platform == "win32"
        else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    )
    # On Windows the system PATH remains necessary to start normal executables.
    # Unix loader search paths come only from the selected native environment;
    # do not silently prefer an unrelated global CUDA/Torch/SDK installation.
    if key == "PATH" and environment.get(key):
        selected.append(environment[key])
    environment[key] = os.pathsep.join(selected)
    return environment


def _project_configuration(project: Mapping | Path) -> tuple[dict, Path]:
    if isinstance(project, Mapping):
        return dict(project), Path(project.get("root", ".")).resolve()
    import yaml

    path = Path(project).resolve()
    descriptor = path / "pnms.yaml" if path.is_dir() else path
    configuration = yaml.safe_load(descriptor.read_text())
    if not isinstance(configuration, dict):
        raise ValueError("application project must contain an object")
    return configuration, descriptor.parent


def _execute(
    arguments: list[str], *, log: Path, environment: Mapping[str, str]
) -> None:
    with log.open("a", encoding="utf-8", errors="replace") as stream:
        stream.write(json.dumps({"command": arguments}) + "\n")
        stream.flush()
        run = run_local_compiler if arguments[0] == "cmake" else subprocess.run
        completed = run(
            arguments,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=dict(environment),
        )
    if completed.returncode:
        raise RuntimeError(
            f"native workflow command failed with exit {completed.returncode}; diagnostics: {log}"
        )


def build_workflow(
    project: Mapping | Path,
    output: Path,
    *,
    repository: Path,
    sdk_prefix: Path,
    python: Path,
    backend: str,
    custom_source: Path | None = None,
    custom_target: str | None = None,
    tensorrt_root: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict:
    """Build and install a shared host and runner in a new attempt directory."""
    if backend not in {"aoti", "tensorrt", "onnxruntime", "mock"}:
        raise ValueError(f"unsupported native workflow backend: {backend}")
    configuration, project_root = _project_configuration(project)
    workflow = configuration.get("workflow", {})
    template = workflow.get("template", "tensor")
    if template not in {"tensor", "custom"}:
        raise ValueError(f"unsupported native workflow template: {template}")
    if custom_source is None and workflow.get("source_dir"):
        custom_source = project_root / workflow["source_dir"]
    custom_target = custom_target or workflow.get("target")
    if template == "custom" and (custom_source is None or not custom_target):
        raise ValueError("custom workflow requires source_dir and target")
    if bool(custom_source) != bool(custom_target):
        raise ValueError("set both custom_source and custom_target")
    if (
        custom_source is not None
        and not (Path(custom_source) / "CMakeLists.txt").is_file()
    ):
        raise ValueError(f"custom workflow CMakeLists.txt is missing: {custom_source}")
    validate_workflow_dependencies(workflow, project_root)
    sdk_prefix = Path(sdk_prefix).resolve()
    sdk_arguments = _sdk_configure_arguments(sdk_prefix)
    output = Path(output).resolve()
    output.mkdir(parents=True)
    install, build, log = output / "install", output / "build", output / "build.log"
    prefixes = [str(sdk_prefix)]
    extra_libraries = (
        tensorrt_library_directories(Path(tensorrt_root)) if tensorrt_root else []
    )
    selected_environment = loader_environment(python, sdk_prefix, extra=extra_libraries)
    if environment is not None:
        selected_environment.update(environment)
    if backend == "aoti":
        result = subprocess.run(
            [str(python), "-c", "import torch; print(torch.utils.cmake_prefix_path)"],
            check=True,
            capture_output=True,
            text=True,
            env=selected_environment,
        )
        prefixes.append(result.stdout.strip())
    build_configuration = "Release"
    arguments = [
        "cmake",
        "-S",
        str(Path(repository) / "native-inference/workflows/runtime"),
        "-B",
        str(build),
        f"-DCMAKE_PREFIX_PATH={';'.join(prefixes)}",
        *sdk_arguments,
        f"-DCMAKE_INSTALL_PREFIX={install}",
        "-DCMAKE_INSTALL_LIBDIR=lib",
        f"-DPython3_EXECUTABLE={python}",
        f"-DCMAKE_BUILD_TYPE={build_configuration}",
        "-DBUILD_TESTING=OFF",
        f"-DPNMS_ENABLE_MOCK_BACKEND={'ON' if backend == 'mock' else 'OFF'}",
    ]
    toolkit = selected_environment.get("CUDAToolkit_ROOT") or selected_environment.get(
        "CUDA_HOME"
    )
    if toolkit:
        # Torch still uses legacy FindCUDA, which ignores these environment
        # variables and otherwise infers the prefix from a PATH nvcc symlink.
        arguments.append(
            f"-DCUDA_TOOLKIT_ROOT_DIR={Path(toolkit).expanduser().absolute()}"
        )
    for candidate in ("aoti", "tensorrt", "onnxruntime"):
        arguments.append(
            f"-DPNMS_ENABLE_{candidate.upper()}={'ON' if candidate == backend else 'OFF'}"
        )
    if custom_source is not None:
        arguments += [
            f"-DPNMS_CUSTOM_WORKFLOW_SOURCE_DIR={Path(custom_source).resolve()}",
            f"-DPNMS_CUSTOM_WORKFLOW_TARGET={custom_target}",
        ]
    if tensorrt_root is not None:
        arguments.append(f"-DPNMIR_TENSORRT_ROOT={Path(tensorrt_root).resolve()}")
    _execute(arguments, log=log, environment=selected_environment)
    _execute(
        [
            "cmake",
            "--build",
            str(build),
            "--config",
            build_configuration,
            "--parallel",
            "4",
        ],
        log=log,
        environment=selected_environment,
    )
    _execute(
        ["cmake", "--install", str(build), "--config", build_configuration],
        log=log,
        environment=selected_environment,
    )
    runner = (
        install
        / "bin"
        / ("pnms-native-run.exe" if sys.platform == "win32" else "pnms-native-run")
    )
    library_name = (
        "physicsnemo_workflow.dll"
        if sys.platform == "win32"
        else "libphysicsnemo_workflow.dylib"
        if sys.platform == "darwin"
        else "libphysicsnemo_workflow.so"
    )
    libraries = list(install.rglob(library_name))
    if not runner.is_file() or len(libraries) != 1:
        raise RuntimeError(
            f"native install omitted runner or shared workflow library; diagnostics: {log}"
        )
    from .compatibility import capture

    compatibility = capture(
        python,
        libraries[0],
        environment=selected_environment,
        output=output / "compatibility.json",
    )
    return {
        "install_root": str(install),
        "runner": str(runner),
        "library": str(libraries[0]),
        "reused": False,
        "sdk_prefix": str(sdk_prefix),
        "python": str(python),
        "loader_environment": {
            key: selected_environment[key]
            for key in (
                ("PATH",)
                if sys.platform == "win32"
                else ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
            )
            if key in selected_environment
        },
        "build_log": str(log),
        "system": platform.system(),
        "architecture": platform.machine(),
        "compatibility": compatibility,
    }


def _bundle_path(bundle: Path, relative: str) -> Path:
    value = Path(relative)
    if (
        value.is_absolute()
        or not value.parts
        or any(part in {".", ".."} for part in value.parts)
    ):
        raise ValueError(f"bundle path must be relative and contained: {relative}")
    path = bundle
    for part in value.parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"bundle symlinks are not admitted: {relative}")
    if not path.exists():
        raise ValueError(f"bundle path does not exist: {relative}")
    return path


def bundle_operations(bundle: Path, workflow: str | None) -> tuple[str, list[str]]:
    """Read the public operation contract from a native bundle."""
    from .bundle import plugin_manifest_path

    ingress = {}
    if workflow is not None:
        manifest = plugin_manifest_path(bundle, workflow)
        if manifest.exists():
            relative = manifest.relative_to(bundle).as_posix()
            ingress = read_json(_bundle_path(bundle, relative)).get("ingress", {})
    return ingress_operations(ingress)


def ingress_operations(ingress) -> tuple[str, list[str]]:
    legacy = ingress.get("operation", {})
    if isinstance(legacy, str):
        legacy = {"default": legacy}
    operations = ingress.get("operations", legacy)
    require(isinstance(operations, dict), "ingress.operations must be an object")
    default = operations.get("default", "run")
    allowed = operations.get("allowed", [default])
    require(
        isinstance(allowed, list)
        and allowed
        and all(
            isinstance(operation, str) and operation.strip() for operation in allowed
        ),
        "ingress.operations.allowed must contain at least one operation and each must be a nonempty string",
    )
    require(
        isinstance(default, str) and default in allowed,
        "ingress.operations.default must be present in ingress.operations.allowed",
    )
    return default, allowed


def _stage_inputs(supplied, media_types, captured, rules, directory: Path):
    admitted, metadata = {}, {}
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    for index, (alias, raw) in enumerate(supplied.items()):
        path = Path(raw).absolute()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"input must be a regular non-symlink file: {alias}")
        identity = captured.get(alias, {})
        media = (
            identity.get("media_type")
            or media_types.get(alias)
            or mimetypes.guess_type(path.name)[0]
            or "application/octet-stream"
        )
        rule = rules[alias]
        if media not in rule["media_types"]:
            raise ValueError(f"native input file media type is not admitted: {alias}")

        # Each input can keep its basename even when several inputs share one.
        parent = directory / str(index)
        staged = parent / path.name
        if staged.parent != parent or staged.name != path.name:
            raise ValueError(f"invalid native input filename: {alias}")
        parent.mkdir()
        limit = rule["max_size_bytes"]
        limit_error = f"native input file exceeds declared size limit: {alias}"
        size, digest = 0, hashlib.sha256()
        with os.fdopen(os.open(path, open_flags), "rb") as source:
            opened = os.fstat(source.fileno())
            if not stat.S_ISREG(opened.st_mode):
                raise ValueError(f"input must be a regular non-symlink file: {alias}")
            if opened.st_size > limit:
                raise ValueError(limit_error)
            with staged.open("xb") as target:
                while chunk := source.read(min(1024 * 1024, limit - size + 1)):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError(limit_error)
                    target.write(chunk)
                    digest.update(chunk)

        checksum = digest.hexdigest()
        if alias in captured and (
            identity.get("size_bytes") != size or identity.get("sha256") != checksum
        ):
            raise ValueError(
                f"native input file differs from captured identity: {alias}"
            )
        admitted[alias] = str(staged)
        metadata[alias] = {
            "artifact_id": alias,
            "size_bytes": size,
            "sha256": checksum,
            "media_type": media,
            "source": "request",
        }
    return admitted, metadata


def _validate_artifacts(artifacts, root: Path, limit: int) -> None:
    require(
        isinstance(artifacts, list) and len(artifacts) <= 64,
        "native output artifacts must be a list of up to 64 entries",
    )
    for artifact in artifacts:
        require(
            isinstance(artifact, dict) and isinstance(artifact.get("path"), str),
            "invalid native output artifact descriptor",
        )
        relative = artifact["path"]
        path = Path(relative)
        require(
            path.parts
            and not path.anchor
            and "\0" not in relative
            and ".." not in path.parts,
            f"native output artifact path must be relative and contained: {relative!r}",
        )

        # Recheck after the workflow exits, starting at the new attempt directory.
        candidate = root / path
        parents = candidate.parents[: len(path.parts) + 1]
        for current in (*reversed(parents), candidate):
            try:
                metadata = current.lstat()
            except (FileNotFoundError, NotADirectoryError) as error:
                raise ValueError(
                    f"missing native output artifact: {relative}"
                ) from error
            require(
                not stat.S_ISLNK(metadata.st_mode)
                and getattr(metadata, "st_reparse_tag", 0)
                != getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1),
                f"native output artifact path contains a symlink or junction: {relative}",
            )
        contained(root, path, exists=False)
        require(
            stat.S_ISREG(metadata.st_mode),
            f"native output artifact must be a regular file: {relative}",
        )
        require(
            metadata.st_size <= limit,
            f"native output artifact exceeds configured size limit: {relative}",
        )


def run_bundle(
    bundle: Path,
    input: Path,
    output: Path,
    *,
    inputs: Mapping[str, Path] | None = None,
    input_file_media_types: Mapping[str, str] | None = None,
    input_metadata: Mapping[str, Mapping] | None = None,
    environment: Mapping[str, str] | None = None,
    request_id: str | None = None,
    operation: str | None = None,
    repository: Path | None = None,
) -> dict:
    """Execute plain user parameters with a trusted, attempt-owned envelope."""
    bundle = Path(bundle).resolve()
    output = Path(output).absolute()
    # Canonicalize before creating parents so aliases cannot write into the
    # sealed bundle or leak symlinks into the WorkflowHost's paths.
    output = output.parent.resolve() / output.name
    if output.resolve().is_relative_to(bundle):
        raise ValueError(
            f"attempt output directory must be outside the bundle: {output}"
        )
    descriptor = json.loads((bundle / "bundle.json").read_text())
    if descriptor.get("adapter") == "transolver_surface":
        require(
            not input_file_media_types,
            "--input-file-media-type requires declared multipart ingress",
        )
        from .cfd import run_bundle as run_cfd

        return run_cfd(
            bundle,
            input,
            output,
            inputs=inputs,
            environment=environment,
            request_id=request_id,
            repository=repository,
        )
    if operation is None:
        operation, _ = bundle_operations(bundle, descriptor.get("name"))
    workflow = descriptor["workflow"]
    configuration = json.loads(_bundle_path(bundle, workflow["config"]).read_text())
    runner = _bundle_path(bundle, workflow["runner"])
    for model in configuration["models"].values():
        model["package_path"] = str(_bundle_path(bundle, model["package_path"]))
    for name, relative in configuration.get("assets", {}).items():
        configuration["assets"][name] = str(_bundle_path(bundle, relative))
    parameters = read_json(input)
    if not isinstance(parameters, dict):
        raise ValueError("native request parameters must be a JSON object")
    _validate_schema(bundle, parameters, "request", repository=repository)
    if output.exists():
        raise ValueError(f"attempt output directory already exists: {output}")
    supplied = inputs or {}
    media_types = input_file_media_types or {}
    if set(media_types) - set(supplied):
        raise ValueError("--input-file-media-type must name supplied files")
    captured = input_metadata or {}
    if set(captured) - set(supplied):
        raise ValueError("native input metadata must name supplied files")
    rules = descriptor.get("input_files", {})
    if set(supplied) - set(rules):
        raise ValueError("undeclared native input file")
    for alias, rule in rules.items():
        if rule["required"] and alias not in supplied:
            raise ValueError(f"missing required native input file: {alias}")
    with ExitStack() as staging:
        admitted, metadata = {}, {}
        if supplied:
            # Stage on the output filesystem without creating a rejected attempt.
            parent = next(parent for parent in output.parents if parent.is_dir())
            directory = staging.enter_context(
                TemporaryDirectory(prefix=".pnms-inputs-", dir=parent)
            )
            admitted, metadata = _stage_inputs(
                supplied, media_types, captured, rules, Path(directory)
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        output.mkdir()
        # Keep workflow artifacts separate from the runner's report and diagnostics.
        artifacts = output / "artifacts"
        retained = output / ".pnms-run"
        retained.mkdir()
        config_path, request_path = (
            retained / "workflow.json",
            retained / "request.json",
        )
        config_path.write_text(json.dumps(configuration))
        envelope = {
            "request_id": request_id or str(uuid.uuid4()),
            "operation": operation,
            "parameters": parameters,
            "output_dir": str(artifacts),
            "inputs": admitted,
            "input_metadata": metadata,
        }
        request_path.write_text(json.dumps(envelope))
        result_path, startup_path = output / "result.json", retained / "startup.json"
        log = retained / "native.log"
        directories = [bundle / "workflow/lib", bundle / "workflow/lib64"]
        if sys.platform == "win32":
            directories.insert(0, bundle / "workflow/bin")
        selected_environment = loader_environment(extra=directories)
        if environment is not None:
            selected_environment.update(environment)
        loader = (
            "PATH"
            if sys.platform == "win32"
            else (
                "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
            )
        )
        # The selected stack supplies dependencies; the sealed application always
        # supplies the workflow library, including its source-linked custom factory.
        selected_environment[loader] = os.pathsep.join(
            filter(
                None,
                [
                    *map(str, directories),
                    selected_environment.get(loader),
                ],
            )
        )
        _execute(
            [
                str(runner),
                "--config",
                str(config_path),
                "--request",
                str(request_path),
                "--output",
                str(result_path),
                "--startup-report",
                str(startup_path),
            ],
            log=log,
            environment=selected_environment,
        )
    result = read_json(result_path)
    payload = result.get("payload")
    require(isinstance(payload, dict), "native response payload must be an object")
    reserved = {"artifacts", "native", "output_path"} & payload.keys()
    require(
        not reserved,
        "native adapter overwrote reserved response fields: "
        + ", ".join(sorted(reserved)),
    )
    _validate_schema(bundle, payload, "result")
    _validate_artifacts(
        result.get("artifacts", []),
        artifacts,
        configuration.get("limits", {}).get("max_tensor_bytes", 64 * 1024 * 1024),
    )
    return {
        "output_dir": str(artifacts),
        "result": result,
        "result_path": str(result_path),
        "startup_path": str(startup_path),
        "log": str(log),
    }
