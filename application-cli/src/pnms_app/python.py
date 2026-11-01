# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Application adapter for the existing Python plugin development tools."""

from __future__ import annotations

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Any
import uuid

from .common import inventory, is_dotenv_path, require, verify_inventory

_GENERATED_DIRECTORIES = {
    ".git",
    ".pnms",
    ".venv",
    "venv",
    ".run-local",
    ".example-output",
    ".pytest_cache",
    "__pycache__",
}
_MINIMUM_PYTHON = (3, 11)
_PYTHON_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.[^\s]+)?")


def python_executable(project: dict[str, Any]) -> str:
    executable = str(
        project.get("python_executable")
        or project.get("build", {}).get("python")
        or sys.executable
    )
    if os.path.dirname(executable):
        # Resolving a venv's symlink would select its base interpreter.
        return str(Path(executable).expanduser().absolute())
    found = shutil.which(executable)
    return str(Path(found).absolute()) if found else executable


def require_python_version(
    executable: str, *, expected_version: str | None = None
) -> None:
    try:
        completed = subprocess.run(
            [
                executable,
                "-I",
                "-c",
                "import platform; print(platform.python_version())",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise ValueError(
            f"Cannot inspect selected Python at {executable}: {error}"
        ) from error
    actual_version = completed.stdout.strip()
    actual = _PYTHON_VERSION.fullmatch(actual_version)
    if completed.returncode != 0 or actual is None:
        detail = completed.stderr.strip() or actual_version or "no version reported"
        raise ValueError(f"Cannot inspect selected Python at {executable}: {detail}")
    actual_major_minor = tuple(map(int, actual.groups()))
    if actual_major_minor < _MINIMUM_PYTHON:
        raise ValueError(
            f"Python {'.'.join(map(str, _MINIMUM_PYTHON))} or newer required; "
            f"found Python {actual_version} at {executable}"
        )
    if expected_version is not None:
        expected = _PYTHON_VERSION.fullmatch(str(expected_version))
        if expected is None:
            raise ValueError(
                f"Build records invalid Python version {expected_version!r}"
            )
        if actual_major_minor != tuple(map(int, expected.groups())):
            required = ".".join(expected.groups())
            raise ValueError(
                f"Build requires Python {required} (recorded {expected_version}); "
                f"found Python {actual_version} at {executable}"
            )


def is_virtualenv_directory(directory: Path) -> bool:
    """Recognize a local Python environment independent of its directory name."""
    config = directory / "pyvenv.cfg"
    if directory.is_symlink() or config.is_symlink() or not config.is_file():
        return False
    executable = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return not executable.parent.is_symlink() and executable.is_file()


def init_project(
    root: Path,
    name: str,
    *,
    repository: Path,
    pipeline_profile: str = "simple",
    runtime_profile: str = "python-test",
    phase_runtime_overrides: list[str] | None = None,
    executor_class: str | None = None,
    phase_executor_overrides: list[str] | None = None,
) -> dict[str, Any]:
    return _invoke(
        {"plugin": root},
        repository,
        "init",
        pipeline_profile=pipeline_profile,
        runtime_profile=runtime_profile,
        phase_runtime_overrides=phase_runtime_overrides,
        executor_class=executor_class,
        phase_executor_overrides=phase_executor_overrides,
    )


def check_project(
    project: dict[str, Any],
    *,
    repository: Path,
    config_only: bool = False,
    through_phase: str | None = None,
) -> dict[str, Any]:
    workspace = Path(project["root"]) / ".pnms" / "dev" / f"check-{uuid.uuid4().hex}"
    return _invoke(
        project,
        repository,
        "check",
        config_only=config_only,
        through_phase=through_phase,
        workspace=str(workspace),
    )


def run_project(
    project: dict[str, Any],
    input: Path,
    output: Path | None = None,
    *,
    repository: Path,
    dev: bool = False,
    through_phase: str | None = None,
    content_type: str | None = None,
    input_file_media_types: dict[str, str] | None = None,
    authored_plugin: Path | None = None,
    expected_python_version: str | None = None,
    snapshot_inventory: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    output = Path(
        output
        or Path(project["root"])
        / ".pnms"
        / ("dev" if dev else "runs")
        / uuid.uuid4().hex
    ).resolve()
    return _invoke(
        project,
        repository,
        "run",
        input=str(Path(input).resolve()),
        workspace=str(output),
        through_phase=through_phase,
        content_type=content_type,
        input_file_media_types=input_file_media_types,
        authored_plugin=str(Path(authored_plugin or project["plugin"]).absolute()),
        expected_python_version=expected_python_version,
        snapshot_inventory=snapshot_inventory,
    )


def serve_project(
    project: dict[str, Any],
    *,
    repository: Path,
    dev: bool = True,
    port: int = 8080,
    workspace: Path | None = None,
    redis_port: int = 0,
    skip_build: bool = False,
    bootstrap_python_bindings: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    application_root = Path(project["root"]).resolve()
    workspace = Path(
        workspace or application_root / ".pnms" / "dev" / f"serve-{uuid.uuid4().hex}"
    ).resolve()
    source = Path(project["plugin"]).resolve()
    if workspace == source:
        raise ValueError("Python service workspace cannot be the plugin directory")
    if workspace == application_root:
        raise ValueError("Python service workspace cannot be the application directory")
    return _invoke(
        project,
        repository,
        "serve",
        foreground=not dry_run,
        workspace=str(workspace),
        port=port,
        redis_port=redis_port,
        skip_build=skip_build,
        bootstrap_python_bindings=bootstrap_python_bindings,
        dry_run=dry_run,
    )


def _stage_dev_plugin(source: Path, workspace: Path) -> Path:
    # Exclude service output before the legacy planner copies the plugin.
    excluded_directory = workspace if workspace.is_relative_to(source) else None
    staging_root = workspace / "source"
    if excluded_directory is None and staging_root.resolve().is_relative_to(source):
        # An ancestor workspace may already use its source directory for the plugin.
        staging_root = workspace / f".pnms-source-{uuid.uuid4().hex}"
    staged = staging_root / source.name
    if staged.exists() or staged.is_symlink():
        staged = staging_root / uuid.uuid4().hex / source.name
    if not staged.resolve().is_relative_to(workspace):
        raise ValueError("Python service staging must remain inside the workspace")
    _copy_plugin(
        source,
        staged,
        excluded_directory=excluded_directory,
        exclude_dotenv=False,
        allow_contained_symlinks=True,
    )
    return staged


def _invoke(
    project: dict[str, Any],
    repository: Path,
    operation: str,
    *,
    foreground: bool = False,
    expected_python_version: str | None = None,
    snapshot_inventory: list[dict[str, Any]] | None = None,
    **options: Any,
) -> dict[str, Any]:
    """Keep user imports, selected venv, stdout and module caches isolated."""
    executable = python_executable(project)
    require_python_version(executable, expected_version=expected_python_version)
    # Stream service progress even if the caller redirects stderr.
    interpreter = [executable, "-u"] if foreground else [executable]
    plugin = Path(project["plugin"]).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="pnms-python-") as directory:
        temporary = Path(directory)
        if snapshot_inventory is not None:
            # Keep both working-directory and module-relative writes off the seal.
            working_plugin = temporary / "source" / plugin.name
            shutil.copytree(plugin, working_plugin, symlinks=True)
            verify_plugin_snapshot(working_plugin, snapshot_inventory)
            plugin = working_plugin
            options["snapshot_workspace"] = str(temporary)
        report_path = temporary / "report.json"
        run = _run_foreground if foreground and os.name == "posix" else subprocess.run
        streams = {"stdout": sys.stderr} if foreground else {"capture_output": True}
        # A relative override belongs to the caller's directory, before entering the plugin.
        service_bin_dir = os.environ.get("PNMS_SERVICE_BIN_DIR")
        proc = run(
            [
                *interpreter,
                str(Path(__file__).with_name("python_host.py")),
                str(Path(repository).resolve()),
                str(report_path),
            ],
            input=json.dumps(
                {"operation": operation, "plugin": str(plugin), **options}
            ),
            text=True,
            env={
                **os.environ,
                **(
                    {"PNMS_SERVICE_BIN_DIR": str(Path(service_bin_dir).absolute())}
                    if service_bin_dir
                    else {}
                ),
                # Disabling bytecode writes still allows reads from existing caches.
                "PYTHONPYCACHEPREFIX": str(temporary / "pycache"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE": executable,
                **(
                    {"PHYSICSNEMO_SERVE_BIND_HOST": "127.0.0.1"}
                    if operation == "serve"
                    else {}
                ),
            },
            cwd=plugin if plugin.is_dir() else None,
            **streams,
        )
        if not report_path.is_file():
            raise ValueError(
                f"Python plugin {operation} failed: {(proc.stderr or '').strip() or (proc.stdout or '').strip() or proc.returncode}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if proc.returncode:
            raise ValueError(
                str(
                    report.get("error")
                    or proc.stderr
                    or "Python plugin operation failed"
                )
            )
        if proc.stdout or proc.stderr:
            report["diagnostics"] = {"stdout": proc.stdout, "stderr": proc.stderr}
        return report


def _run_foreground(argv, *, input, **options):
    from .service import _cleanup_signals

    process = subprocess.Popen(
        argv, stdin=subprocess.PIPE, start_new_session=True, **options
    )
    try:
        process.communicate(input)
    except KeyboardInterrupt:
        with _cleanup_signals():
            try:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        process.send_signal(signal.SIGINT)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
            finally:
                # The host first runs the legacy stack's owned-child cleanup.
                # Stop anything left in its isolated group after that deadline.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        raise
    return subprocess.CompletedProcess(argv, process.returncode)


def build_project(
    project: dict[str, Any], output: Path, *, repository: Path
) -> dict[str, Any]:
    """Capture source once; root seals the resulting application build receipt."""
    source = Path(project["plugin"]).resolve()
    output = Path(output).resolve()
    if output == source or (
        output.is_relative_to(source)
        and output.relative_to(source).parts[0] not in _GENERATED_DIRECTORIES
    ):
        raise ValueError("Python build output inside the plugin must be under .pnms")
    snapshot = output / "plugin"
    _copy_plugin(source, snapshot)
    try:
        # Validation imports user code, which can create files in the snapshot.
        inputs = inventory(snapshot)
        validation = _invoke({**project, "plugin": snapshot}, repository, "validate")
        _require_no_dotenv_paths(snapshot)
    except Exception:
        shutil.rmtree(snapshot)
        raise
    hashes = {
        str(path.relative_to(snapshot)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(snapshot.rglob("*"))
        if path.is_file()
    }
    return {
        "status": "complete",
        "runtime": {"kind": "python"},
        "resources": validation.get("resources", {}),
        "plugin_root": str(snapshot),
        "validation": validation["validation"],
        "environment": validation["environment"],
        "inventory": hashes,
        "inputs": inputs,
    }


def _require_no_dotenv_paths(root: Path) -> None:
    require(
        not any(is_dotenv_path(path.relative_to(root)) for path in root.rglob("*")),
        "Python plugin snapshot contains .env or .env.* paths; run pnms build "
        "to create a new snapshot and supply credentials through runtime environment variables",
    )


def verify_plugin_snapshot(root: Path, records: list[dict[str, Any]]) -> None:
    # Artifact verification must include every file, including unsafe old files.
    verify_inventory(root, records)
    _require_no_dotenv_paths(root)


def _copy_plugin(
    source: Path,
    destination: Path,
    *,
    excluded_directory: Path | None = None,
    exclude_dotenv: bool = True,
    allow_contained_symlinks: bool = False,
) -> None:
    def is_generated(path: Path) -> bool:
        return path.name in _GENERATED_DIRECTORIES or is_virtualenv_directory(path)

    def ignore(directory: str, names: list[str]) -> set[str]:
        parent = Path(directory)
        if allow_contained_symlinks:
            parent = parent.resolve()
        return {
            name
            for name in names
            if is_generated(parent / name)
            or (exclude_dotenv and is_dotenv_path(name))
            or parent / name == excluded_directory
        }

    for directory, folders, files in os.walk(
        source, followlinks=allow_contained_symlinks
    ):
        ignored = ignore(directory, [*folders, *files])
        folders[:] = [name for name in folders if name not in ignored]
        for name in [*folders, *files]:
            link = Path(directory) / name
            if name in ignored or not link.is_symlink():
                continue
            if not allow_contained_symlinks:
                raise ValueError(f"Python snapshots cannot contain a symlink: {link}")
            try:
                target = link.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(
                    f"Python development symlink is broken or recursive: {link}"
                ) from error
            require(
                target.is_relative_to(source),
                f"Python development symlink escapes the plugin directory: {link}",
            )
            relative_target = target.relative_to(source)
            require(
                not any(
                    is_generated(source / relative)
                    for relative in (relative_target, *relative_target.parents)
                    if relative.parts
                )
                and not (
                    excluded_directory and target.is_relative_to(excluded_directory)
                ),
                f"Python development symlink targets an excluded directory: {link}",
            )
            if target.is_dir():
                # copytree follows directory links, including links between siblings.
                require(
                    not any(parent.resolve() == target for parent in link.parents),
                    f"Python development symlink would cause a recursive copy: {link}",
                )
    shutil.copytree(source, destination, ignore=ignore)
