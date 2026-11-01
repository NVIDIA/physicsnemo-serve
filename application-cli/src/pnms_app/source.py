"""Source verification for application build receipts and image contexts."""

import hashlib
import os
from pathlib import Path
import re
import subprocess

from .common import file_identity, inventory, parse_json, read_json, require


GIT_LINE_ENDING_GUIDANCE = (
    "Git can report a clean checkout after converting line endings. "
    "Check with git ls-files --eol. If Git converted line endings, "
    "create a fresh checkout with git clone -c core.autocrlf=false "
    "<repository-url> <checkout> and use the required revision."
)


def _git(repository, *arguments):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "-C", str(repository), *arguments],
        stderr=subprocess.PIPE,
    )


def revision(repository):
    source = os.environ.get("PNMS_SOURCE_SHA")
    if not source:
        source = _git(repository, "rev-parse", "HEAD").decode().strip()
    require(
        re.fullmatch(r"[0-9a-f]{40}", source),
        "source identity requires a full Git revision (PNMS_SOURCE_SHA for an exported checkout)",
    )
    return source


def export_inventory(metadata, source_sha, *, guidance=""):
    require(metadata, "image source metadata is required without Git. " + guidance)
    metadata = Path(metadata)
    identity = read_json(metadata)
    require(isinstance(identity, dict), "image source metadata must be an object")
    inventory_path = metadata.with_name("source-inventory.json")
    require(inventory_path.is_file(), "image source inventory is missing. " + guidance)
    contents = inventory_path.read_bytes()
    require(
        identity.get("source_sha") == source_sha,
        f"image source revision differs from the build receipt: export {identity.get('source_sha')}, "
        f"build {source_sha}. " + guidance,
    )
    inventory_sha = hashlib.sha256(contents).hexdigest()
    require(
        identity.get("source_dirty") is False
        and identity.get("source_inventory_sha256") == inventory_sha,
        "image source metadata/inventory differs or records dirty source. " + guidance,
    )
    records = parse_json(contents.decode())
    require(isinstance(records, dict) and records, "image source inventory is empty")
    return records, {
        "kind": "source-inventory",
        "source_sha": source_sha,
        "source_inventory_sha256": inventory_sha,
    }


def _regular_source_file(repository, relative):
    path = Path(relative)
    require(
        not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == relative
        and "\\" not in relative,
        "unsafe source inventory path",
    )
    origin = repository / path
    require(
        origin.is_file() and origin.resolve() == origin,
        "source inventory path changed or contains a symlink: " + relative,
    )
    return origin


def _verify_tree(repository, source_sha):
    if (repository / ".git").exists():
        # Check staged and untracked paths, then compare raw blob bytes. Git
        # status alone can hide changes through filters or index flags.
        if _git(repository, "rev-parse", "HEAD").decode().strip() != source_sha or _git(
            repository, "status", "--porcelain", "--untracked-files=normal"
        ):
            return None
        listing = _git(repository, "ls-tree", "--full-tree", "-r", "-z", source_sha)
        for entry in listing.split(b"\0")[:-1]:
            fields, path = entry.split(b"\t", 1)
            mode, kind, oid = fields.split()
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                return None
            origin = _regular_source_file(repository, os.fsdecode(path))
            data = origin.read_bytes()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode(), usedforsecurity=False)
            blob.update(data)
            if oid.decode() != blob.hexdigest() or (
                os.name != "nt"
                and bool(origin.stat().st_mode & 0o111) != (mode == b"100755")
            ):
                return None
        return {"kind": "git", "source_sha": source_sha}

    metadata = os.environ.get("PNMS_SOURCE_METADATA")
    if not metadata:
        return None
    records, provenance = export_inventory(metadata, source_sha)
    if not {"pnms", "scripts/plugin_dev.py"} <= records.keys():
        return None
    for relative, record in records.items():
        if not isinstance(record, dict):
            return None
        origin = _regular_source_file(repository, relative)
        if (
            record.get("symlink") is not None
            or file_identity(origin)
            != {key: record[key] for key in ("sha256", "size_bytes")}
            or (os.name != "nt" and origin.stat().st_mode & 0o777 != record["mode"])
        ):
            return None
    for directory, dirs, files in os.walk(repository):
        # The launcher can generate Python bytecode before validation begins.
        dirs[:] = [name for name in dirs if name != "__pycache__"]
        for name in (*dirs, *files):
            path = Path(directory) / name
            if path.is_symlink() or (
                not path.is_dir()
                and path.relative_to(repository).as_posix() not in records
            ):
                return None
    return provenance


def verify_producer(repository, source_sha):
    """Identify a clean producer tree while allowing unverified local builds."""
    repository = Path(repository).resolve()
    frontend = Path(__file__).resolve().parent
    package_path = "application-cli/src/pnms_app"
    selected_frontend = repository / package_path
    try:
        provenance = _verify_tree(repository, source_sha)
        if not provenance or frontend == selected_frontend:
            return provenance
        if frontend.match(package_path):
            return (
                provenance
                if _verify_tree(frontend.parents[2], source_sha) == provenance
                else None
            )
        # A wheel install carries the frontend files without a source checkout.
        return (
            provenance
            if inventory(frontend, source=True)
            == inventory(selected_frontend, source=True)
            else None
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        ValueError,
        KeyError,
        AttributeError,
    ):
        return None


def require_verified_producer(build):
    proof = build.get("source_verification")
    require(
        isinstance(proof, dict)
        and proof.get("kind") in ("git", "source-inventory")
        and isinstance(proof.get("source_sha"), str)
        and proof["source_sha"] == build.get("source_sha")
        and (
            proof["kind"] == "git"
            or (
                isinstance(proof.get("source_inventory_sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", proof["source_inventory_sha256"])
            )
        ),
        "build receipt lacks verified producer source. Rebuild from the exact clean Git checkout. "
        + GIT_LINE_ENDING_GUIDANCE
        + " For Git-less source, use a fresh export and run python /path/to/export/pnms "
        "with dependencies installed outside the export. Set PNMS_SOURCE_SHA to the full revision "
        "and PNMS_SOURCE_METADATA to the verified source.json before rebuilding.",
    )
