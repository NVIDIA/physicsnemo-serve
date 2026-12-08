"""Start the native service stack from the compiled release already in an image."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import signal
import sys
import uuid

from . import bundle, service
from .common import read_json, require
from .legacy import OUTPUTS_MOUNT, container_runtime_paths


def launch(*, bundle_root=Path("/opt/physicsnemo-release"), output=None):
    bundle_root = Path(bundle_root).resolve()
    seal = bundle.verify(bundle_root, expected=os.environ.get("PNMS_BUNDLE_DIGEST"))
    descriptor = read_json(bundle_root / "bundle.json")
    source = descriptor["source_sha"]
    for key in ("SOURCE_SHA", "PNMS_SOURCE_SHA"):
        require(
            not os.environ.get(key) or os.environ[key] == source,
            f"{key} differs from the sealed release source",
        )
    mount = Path(os.environ.get("PNMS_OUTPUT_ROOT", str(OUTPUTS_MOUNT))).resolve()
    paths = container_runtime_paths(descriptor.get("container_runtime_paths", {}))
    container_artifacts = PurePosixPath(
        paths.get("artifact_root", "/outputs/native-workflows")
    )
    artifact_root = mount / container_artifacts.relative_to(OUTPUTS_MOUNT)
    workspaces = (mount / ".pnms").resolve()
    output = Path(output or workspaces / ("service-" + uuid.uuid4().hex)).resolve()
    require(
        artifact_root.resolve() == artifact_root
        and not artifact_root.is_relative_to(workspaces)
        and not workspaces.is_relative_to(artifact_root)
        and not output.is_relative_to(artifact_root)
        and not artifact_root.is_relative_to(output),
        "Native image artifact root must be a dedicated directory under the output mount, without symlinks and separate from service workspaces",
    )
    settings = {"artifact_root": str(artifact_root)}
    if "input_cache" in paths:
        cache = PurePosixPath(paths["input_cache"])
        settings["input_cache"] = str(
            mount / cache.relative_to(OUTPUTS_MOUNT)
            if cache.is_relative_to(OUTPUTS_MOUNT)
            else cache
        )
    project = {
        "root": bundle_root,
        "name": descriptor["name"],
        "runtime": "cpp",
        "serve": settings,
    }
    built = {
        "root": str(bundle_root.parent),
        "bundle": bundle_root.name,
        "bundle_digest": seal["bundle_digest"],
        "source_sha": source,
        "environment": {**descriptor["environment"], "python": sys.executable},
    }
    return service.serve(
        project,
        built,
        repository=Path("/opt/pnms/source"),
        output=output,
        port=int(os.environ.get("PORT", os.environ.get("SERVER_PORT", "8080"))),
        dev=True,
        skip_build=True,
        in_image=True,
    )


def _terminate(_signal, _frame):
    raise KeyboardInterrupt()


def main():
    signal.signal(signal.SIGTERM, _terminate)
    try:
        launch()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Native image startup failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
