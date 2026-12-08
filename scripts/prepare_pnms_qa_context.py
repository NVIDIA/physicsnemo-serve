#!/usr/bin/env python3
"""Capture source-bound CPU Docker contexts for native Lepton CI.

This promotes the existing capture_dev_context.py snapshot recipe into a tested
controller utility. It does not compile models or run acceptance locally.
"""

from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tarfile


def _git(repository, *arguments, input_data=None):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repository), *arguments],
        input=input_data,
    )


def committed_source_sha256(repository, revision, relative):
    """Verify the checkout file and hash the bytes captured in a clean QA image."""
    try:
        data = _git(repository, "cat-file", "blob", f"{revision}:{relative}")
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            f"Cannot read QA source file {relative} at revision {revision}"
        ) from error
    try:
        checkout = (Path(repository) / relative).read_bytes()
    except OSError as error:
        raise ValueError(f"Cannot read QA checkout file {relative}") from error
    if checkout != data and checkout.replace(b"\r\n", b"\n") != data:
        raise ValueError(f"QA source file {relative} differs from revision {revision}")
    return hashlib.sha256(data).hexdigest()


def _record(data, mode):
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "mode": mode,
        "symlink": None,
    }


def _identity(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Source must be a regular non-symlink file: " + str(path))
    return _record(path.read_bytes(), stat.S_IMODE(path.stat().st_mode))


def _excluded(relative):
    path = Path(relative)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != relative
        or "\\" in relative
    ):
        raise ValueError("Unsafe source inventory path")
    blocked = {
        ".git",
        ".aws",
        ".ssh",
        ".kube",
        ".codex",
        ".claude",
        ".venv",
        "venv",
        ".pnms",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "target",
        "dist",
        ".egg-info",
    }
    for index, part in enumerate(path.parts):
        if part in blocked or part.startswith(".env") or part.endswith(".egg-info"):
            return True
        if part == "build" and path.parts[: index + 1] != (
            "native-inference",
            "model-builder",
            "src",
            "model_builder",
            "build",
        ):
            return True
    return (
        relative == "deploy/config.yaml"
        or relative.startswith("qa/artifacts/")
        or path.suffix in {".pyc", ".pyo", ".pem", ".key"}
        or path.name in {"credentials", "credentials.json", "id_rsa", "id_ed25519"}
    )


def _committed_files(repository, revision):
    # Read the tree directly so export attributes cannot omit or rewrite files.
    listing = _git(repository, "ls-tree", "--full-tree", "-r", "-z", revision)
    files = []
    for entry in listing.split(b"\0")[:-1]:
        metadata, name = entry.split(b"\t", 1)
        relative = name.decode()
        if _excluded(relative):
            continue
        mode, kind, oid = metadata.split()
        if kind != b"blob" or mode not in (b"100644", b"100755"):
            raise ValueError("Source must be a regular non-symlink file: " + relative)
        files.append((relative, int(mode, 8) & 0o777, oid))

    objects = _git(
        repository,
        "cat-file",
        "--batch",
        input_data=b"".join(oid + b"\n" for _, _, oid in files),
    )
    committed = {}
    with io.BytesIO(objects) as stream:
        for relative, mode, oid in files:
            header = stream.readline().split()
            if len(header) != 3 or header[:2] != [oid, b"blob"]:
                raise ValueError("Missing committed source blob: " + relative)
            size = int(header[2])
            data = stream.read(size)
            if len(data) != size or stream.read(1) != b"\n":
                raise ValueError("Incomplete committed source blob: " + relative)
            committed[relative] = (data, mode)
    return committed


def _worktree_records(repository):
    raw = _git(
        repository, "ls-files", "--cached", "--others", "--exclude-standard", "-z"
    )
    paths = sorted(
        set(
            value
            for value in raw.decode().split("\0")
            if value and not _excluded(value)
        )
    )
    records = {}
    for relative in paths:
        path = repository / relative
        current = path
        while current != repository:
            if current.is_symlink():
                raise ValueError("Source path is a symlink: " + relative)
            current = current.parent
        try:
            path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        records[relative] = _identity(path)
    return records


def _checkout_status(repository, output):
    arguments = ("status", "--porcelain")
    if not output.is_relative_to(repository):
        return (_git(repository, *arguments),)

    excluded = f":(exclude,top,literal){output.relative_to(repository).as_posix()}"
    # Ignore generated files in the output directory while still checking
    # tracked changes there, including deletions from before capture.
    return (
        _git(repository, *arguments, "--untracked-files=all", "--", excluded),
        _git(repository, *arguments, "--untracked-files=no"),
    )


def prepare(repository, output, *, expected_source_sha, allow_dirty=False):
    repository, output = Path(repository).resolve(), Path(output).resolve()
    revision = _git(repository, "rev-parse", "HEAD").decode().strip()
    if (
        not re.fullmatch("[a-f0-9]{40}", expected_source_sha)
        or revision != expected_source_sha
    ):
        raise ValueError("Source revision differs from the current checkout")
    initial_status = _checkout_status(repository, output)
    dirty = any(initial_status)
    if dirty and not allow_dirty:
        raise ValueError("Automatic QA requires a clean source checkout")
    committed = {} if dirty else _committed_files(repository, revision)
    records = (
        _worktree_records(repository)
        if dirty
        else {
            relative: _record(data, mode)
            for relative, (data, mode) in committed.items()
        }
    )
    builder_notice = ".licenses/licenses.txt"
    mandatory = {
        builder_notice,
        "pnms",
        "qa/native_inference/Dockerfile.pnms",
        "qa/native_inference/venv-requirements.txt",
        "native-inference/model-builder/src/model_builder/build/cli.py",
        "native-inference/model-builder/images/Dockerfile.builder",
        "native-inference/model-builder/images/Dockerfile.builder.dockerignore",
    }
    if not mandatory <= records.keys():
        raise ValueError("Required native QA/build source is absent")
    output.mkdir(parents=True, exist_ok=False)
    dev, builder = output / "dev-context", output / "builder-context"
    dev.mkdir()
    with tarfile.open(dev / "source.tar", "w") as archive:
        for relative, record in records.items():
            data = (
                (repository / relative).read_bytes()
                if dirty
                else committed[relative][0]
            )
            if dirty and _record(data, record["mode"]) != record:
                raise ValueError("Source identity changed during capture: " + relative)
            info = tarfile.TarInfo(relative)
            info.size, info.mode, info.mtime = len(data), record["mode"], 0
            archive.addfile(info, io.BytesIO(data))
            if relative == builder_notice or relative.startswith("native-inference/"):
                path = builder / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                path.chmod(record["mode"])
                copied = _identity(path)
                if os.name == "nt":
                    copied["mode"] = record["mode"]
                if copied != record:
                    raise ValueError("Builder source identity changed during copy")
            elif relative == "qa/native_inference/Dockerfile.pnms":
                (dev / "Dockerfile.pnms").write_bytes(data)
    if dirty and any(
        _identity(repository / relative) != record
        for relative, record in records.items()
    ):
        raise ValueError("Source identity changed during capture")
    if (
        _git(repository, "rev-parse", "HEAD").decode().strip() != revision
        or _checkout_status(repository, output) != initial_status
    ):
        raise ValueError("Source checkout changed during capture")
    (dev / "source-inventory.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n"
    )
    metadata = {
        "source_sha": revision,
        "source_dirty": dirty,
        "file_count": len(records),
        "source_archive_sha256": _identity(dev / "source.tar")["sha256"],
        "source_inventory_sha256": _identity(dev / "source-inventory.json")["sha256"],
    }
    (dev / "source.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-sha", required=True)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Explicit local snapshot capture; never used by automatic CI",
    )
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare(
                args.repository,
                args.output,
                expected_source_sha=args.expected_source_sha,
                allow_dirty=args.allow_dirty,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
