#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Launch the Aurora snapshot builder with its prepare hook's runtime."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path


WORKFLOW_ID = "e2s-aurora1p5-ensemble"


def _has_source(env: Mapping[str, str]) -> bool:
    return bool(env.get("PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT", "").strip()) and any(
        env.get(name, "").strip()
        for name in (
            "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE",
            "PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES",
        )
    )


def _builder_command(config_path: Path) -> tuple[list[str], dict[str, str]] | None:
    enabled = os.environ.get("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", "").strip()
    if enabled not in ("", WORKFLOW_ID):
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    runtime_envs = config.get("python_runtime_envs", {})
    if not _has_source(os.environ) and not any(
        _has_source({**os.environ, **runtime.get("env", {})})
        for runtime in runtime_envs.values()
    ):
        return None

    from plugin_runtime import resolve_plugin_manifest

    os.environ["PLUGIN_DIR"] = os.environ.get("PLUGIN_DIR") or "/app/plugins"
    try:
        root, manifest = resolve_plugin_manifest(WORKFLOW_ID)
    except ValueError as exc:
        if not enabled and str(exc).startswith(
            f"Plugin workflow '{WORKFLOW_ID}' not found in plugin directories:"
        ):
            return None
        raise
    runtime = manifest["runtime"]
    executor = runtime.get("prepare_executor_class")
    if not isinstance(executor, str):
        executor = runtime.get("executor_class", "")
    prepare_runtime = runtime_envs.get(executor.strip(), {})
    env = {**os.environ, **prepare_runtime.get("env", {})}
    if not _has_source(env):
        return None
    if env["PLUGIN_DIR"] != os.environ["PLUGIN_DIR"]:
        os.environ["PLUGIN_DIR"] = env["PLUGIN_DIR"]
        root, _ = resolve_plugin_manifest(WORKFLOW_ID)
    prepare_role = config["roles"]["prepare"].get("config") or {}
    python = prepare_runtime.get(
        "python_executable", prepare_role.get("python_executable", "python3")
    )
    return [python, str(root / "snapshot_builder.py")], env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_config", type=Path)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    try:
        launch = _builder_command(args.runtime_config)
        if launch is None:
            return 1
        if args.probe:
            return 0
        argv, env = launch
        os.execvpe(argv[0], argv, env)
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError):
        # Source settings can contain URL credentials.
        parser.exit(2, "Could not resolve or launch the Aurora prepare runtime\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
