"""Provider-independent artifact and source utilities."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import uuid


class AppError(ValueError):
    pass


@contextmanager
def cleanup_signals():
    """Finish owned cleanup even if another termination signal arrives."""
    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, signal.SIG_IGN)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def stop_local_compiler(process):
    """Kill an interrupted compiler's owned group and reap its driver."""
    with cleanup_signals():
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        process.wait(timeout=5)


def run_local_compiler(command, *, capture_output=False, check=False, **options):
    """Run a local compiler command in its own POSIX process group."""
    if os.name != "posix":
        return subprocess.run(
            command, capture_output=capture_output, check=check, **options
        )
    if capture_output:
        options.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with subprocess.Popen(command, start_new_session=True, **options) as process:
        try:
            stdout, stderr = process.communicate()
        except KeyboardInterrupt:
            stop_local_compiler(process)
            raise
    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check:
        completed.check_returncode()
    return completed


def require(condition, message):
    if not condition:
        raise AppError(message)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def same_json_value(left, right):
    """Compare JSON structure without coercing scalar types."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            same_json_value(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            same_json_value(a, b) for a, b in zip(left, right)
        )
    return left == right


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path, *, wire_integers=True):
    return parse_json(
        Path(path).read_text(encoding="utf-8"), wire_integers=wire_integers
    )


def parse_json(contents, *, wire_integers=True):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, f"duplicate JSON field: {key}")
            value[key] = item
        return value

    def invalid(value):
        raise AppError(f"nonfinite JSON value: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    def wire_integer(value):
        # serde_json retains i64/u64 integers, using f64 for overflow and -0.
        if len(value) <= 20 and value != "-0":
            number = int(value)
            if -(2**63) <= number <= 2**64 - 1:
                return number
        return finite_float(value)

    return json.loads(
        contents,
        object_pairs_hook=pairs,
        parse_constant=invalid,
        parse_float=finite_float,
        parse_int=wire_integer if wire_integers else int,
    )


def write_json(path, value, *, sort_keys=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def file_identity(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return {"sha256": result.hexdigest(), "size_bytes": Path(path).stat().st_size}


def contained(root, relative, *, exists=True):
    root, relative = Path(root).resolve(), Path(relative)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"bundle reference must be relative and contained: {relative}",
    )
    result = root / relative
    require(
        result.resolve().is_relative_to(root),
        f"bundle reference escapes root: {relative}",
    )
    require(not exists or result.exists(), f"missing artifact: {result}")
    return result


IGNORED = {
    ".git",
    ".pnms",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    ".native-release",
}


def is_dotenv_path(path):
    return any(
        part.casefold() == ".env" or part.casefold().startswith(".env.")
        for part in Path(path).parts
    )


def _ignored_source_path(path):
    return is_dotenv_path(path) or any(
        part in IGNORED or part.startswith(".env") or part.endswith(".egg-info")
        for part in Path(path).parts
    )


def _walk_source(root, exclude_directory):
    for directory, folders, files in os.walk(root):
        parent = Path(directory)
        folders[:] = [
            name
            for name in folders
            if not _ignored_source_path(name) and not exclude_directory(parent / name)
        ]
        yield from (parent / name for name in (*folders, *files))


def inventory(
    root,
    *,
    exclude=(),
    source=False,
    include_directories=False,
    exclude_directory=None,
    include_execute_bits=False,
):
    root = Path(root)
    if include_directories:
        require(
            root.is_dir() and not root.is_symlink(),
            f"artifact must be a directory: {root}",
        )
    root = root.resolve()
    paths = (
        _walk_source(root, exclude_directory)
        if source and exclude_directory is not None
        else root.rglob("*")
    )
    # The root record distinguishes a sealed flat tree from a file-only inventory.
    result = [{"path": ".", "directory": True}] if include_directories else []
    for path in sorted(paths, key=lambda path: path.parts):
        relative = path.relative_to(root)
        if relative.as_posix() in exclude:
            continue
        if source and _ignored_source_path(relative):
            continue
        if path.is_symlink():
            require(
                path.resolve().is_relative_to(root) and path.resolve().is_file(),
                f"artifact symlink must name a file within its root: {path}",
            )
            result.append({"path": relative.as_posix(), "symlink": os.readlink(path)})
        elif path.is_file():
            record = {"path": relative.as_posix(), **file_identity(path)}
            if include_execute_bits:
                record["execute_bits"] = f"{path.stat().st_mode & 0o111:03o}"
            result.append(record)
        else:
            require(path.is_dir(), f"artifact must be a regular file: {path}")
            if include_directories:
                result.append({"path": relative.as_posix(), "directory": True})
    return result


def sorted_inventory(records):
    """Order records by the exact path components used by inventory."""
    return sorted(
        records, key=lambda item: [] if item["path"] == "." else item["path"].split("/")
    )


def inventory_seals_execute_bits(records):
    """Distinguish permission seals from bytes-only legacy inventories."""
    return any("execute_bits" in item for item in records)


def inventory_seals_directories(records):
    return {"path": ".", "directory": True} in records


def verify_inventory(root, records, *, exclude=()):
    # Existing seals used the originating platform's pathlib order.
    require(
        isinstance(records, list)
        and all(
            isinstance(item, dict) and isinstance(item.get("path"), str)
            for item in records
        )
        and inventory(
            root,
            exclude=exclude,
            include_directories=inventory_seals_directories(records),
            include_execute_bits=inventory_seals_execute_bits(records),
        )
        == sorted_inventory(records),
        f"artifact inventory differs: {root}",
    )
    return records


def snapshot(source, output, *, exclude_directory=None):
    source, output = Path(source).resolve(), Path(output)
    require(not output.exists(), f"snapshot already exists: {output}")
    entries = inventory(
        source,
        source=True,
        include_directories=True,
        exclude_directory=exclude_directory,
    )
    files = [item for item in entries if "directory" not in item]
    links = [item for item in files if "symlink" in item]
    for item in links:
        origin = source / item["path"]
        link = Path(item["symlink"])
        message = f"source symlink must remain within the snapshot: {origin}"
        require(not link.anchor, message)
        depth = len(origin.parent.relative_to(source).parts)
        for part in link.parts:
            depth += -1 if part == ".." else 1
            require(depth >= 0, message)

    output.mkdir(parents=True)
    try:
        for item in entries:
            origin, target = source / item["path"], output / item["path"]
            if "directory" in item:
                target.mkdir(parents=True, exist_ok=True)
            elif "symlink" in item:
                target.symlink_to(item["symlink"])
            else:
                shutil.copy2(origin, target)
                require(
                    file_identity(target)
                    == {key: item[key] for key in ("sha256", "size_bytes")},
                    f"source changed during snapshot: {origin}",
                )
        # Check chains after every included file and symlink is in place.
        captured = output.resolve()
        for item in links:
            path = captured / item["path"]
            require(
                path.is_file() and path.resolve().is_relative_to(captured),
                f"source symlink must name an included file in the snapshot: {source / item['path']}",
            )
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return files


def repository_root(explicit=None):
    selected = explicit or os.environ.get("PNMS_REPOSITORY")
    candidates = (
        [Path(selected)]
        if selected
        else [Path(__file__).resolve().parents[3], *Path.cwd().parents, Path.cwd()]
    )
    for candidate in candidates:
        if (candidate / "scripts/plugin_dev.py").is_file() and (
            candidate / "native-inference"
        ).is_dir():
            return candidate.resolve()
    raise AppError(
        "PhysicsNeMo Serve source checkout required; set PNMS_REPOSITORY or --repository"
    )


def legacy_module(repository, name):
    for directory in (Path(repository) / "scripts", Path(repository) / "python"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    return importlib.import_module(name)
