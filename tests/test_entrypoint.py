# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO_ROOT / "scripts" / "entrypoint.sh"
AURORA_PLUGIN = REPO_ROOT / "plugins" / "e2s-aurora1p5-ensemble"
AURORA_LAUNCHER = REPO_ROOT / "scripts" / "aurora_snapshot_launcher.py"
RUNTIME_CONFIG = REPO_ROOT / "scripts" / "worker_runtime_config.json"
AURORA_PROGRAM = "[program:aurora-snapshot-builder]"
SNAPSHOT_ROOT = "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT"
NETCDF_SOURCE = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE"
GRIB_SOURCE = "PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES"


def _entrypoint_runtime_config_env(overrides: dict[str, str]) -> tuple[str, str]:
    source = ENTRYPOINT.read_text(encoding="utf-8")
    configuration = source.split("# Helper Functions", 1)[0]
    script = configuration + (
        '\nprintf "%s\\n%s\\n" "$WORKER_RUNTIME_CONFIG" '
        '"$PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG"\n'
    )
    result = subprocess.run(
        ["bash"],
        input=script,
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, **overrides},
    )
    worker_config, server_config = result.stdout.splitlines()
    return worker_config, server_config


def test_entrypoint_worker_runtime_override_replaces_baked_in_server_default():
    worker_config, server_config = _entrypoint_runtime_config_env(
        {
            "WORKER_RUNTIME_CONFIG": "/outputs/custom/worker-runtime.json",
            "PHYSICSNEMO_SERVE_RUNTIME_ENVS_CONFIG": (
                "/app/scripts/worker_runtime_config.json"
            ),
        }
    )

    assert worker_config == "/outputs/custom/worker-runtime.json"
    assert server_config == worker_config


def _entrypoint_supervisor_config(tmp_path, overrides):
    source = ENTRYPOINT.read_text(encoding="utf-8").split("# Run main function", 1)[0]
    # Isolate generated files and point the container script at this checkout.
    script = source.replace("/tmp/", f"{tmp_path}/").replace(
        "/app/scripts/aurora_snapshot_launcher.py", str(AURORA_LAUNCHER)
    )
    subprocess.run(
        ["bash"],
        input=script + "\ngenerate_supervisord_config\n",
        text=True,
        capture_output=True,
        check=True,
        env={
            "PATH": os.defpath,
            "WORKERS": "prepare",
            "INFERENCE_SERVER_BIN": sys.executable,
            "WORKER_RUNTIME_BIN": sys.executable,
            "WORKER_RUNTIME_CONFIG": str(RUNTIME_CONFIG),
            "PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE": sys.executable,
            "PLUGIN_DIR": f"{tmp_path}/other-plugins:{AURORA_PLUGIN}",
            "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID": "",
            SNAPSHOT_ROOT: "",
            NETCDF_SOURCE: "",
            GRIB_SOURCE: "",
            **overrides,
        },
    )
    return (tmp_path / "supervisord.conf").read_text(encoding="utf-8")


def _builder_argv(config):
    section = config.split(AURORA_PROGRAM, 1)[1].split("\n[", 1)[0]
    return shlex.split(section.split("command=", 1)[1].splitlines()[0])


@pytest.mark.parametrize(
    ("workers", "plugin_id", "snapshot_root", "source_kind", "starts_builder"),
    [
        ("prepare", "", "/snapshots", "netcdf", True),
        ("prepare", " e2s-aurora1p5-ensemble ", "/snapshots", "grib", True),
        ("prepare", "e2s-aurora1p5-ensemble", "/snapshots", "", False),
        ("prepare", "e2s-aurora1p5-ensemble", "", "netcdf", False),
        ("prepare", "e2s-ensemble", "/snapshots", "netcdf", False),
        ("server", "e2s-aurora1p5-ensemble", "/snapshots", "netcdf", False),
    ],
)
def test_entrypoint_supervises_aurora_snapshot_builder(
    tmp_path, workers, plugin_id, snapshot_root, source_kind, starts_builder
):
    source_url = "https://analyses.example/{cycle:%Y%m%dT%H}"
    config = _entrypoint_supervisor_config(
        tmp_path,
        {
            "WORKERS": workers,
            "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID": plugin_id,
            SNAPSHOT_ROOT: snapshot_root,
            NETCDF_SOURCE: f"{source_url}.nc" if source_kind == "netcdf" else "",
            GRIB_SOURCE: (f'["{source_url}.grib"]' if source_kind == "grib" else ""),
        },
    )
    assert (AURORA_PROGRAM in config) is starts_builder
    assert source_url not in config
    if starts_builder:
        section = config.split(AURORA_PROGRAM, 1)[1].split("\n[", 1)[0]
        assert _builder_argv(config) == [
            sys.executable,
            str(AURORA_LAUNCHER),
            str(RUNTIME_CONFIG),
        ]
        assert "numprocs=2" in section
        assert "process_name=%(program_name)s-%(process_num)d" in section
        assert "autorestart=true" in section
        assert "stopasgroup=true" in section
        assert "killasgroup=true" in section


@pytest.mark.parametrize(
    "mode", ["runtime-only", "override", "cleared", "role-fallback"]
)
def test_entrypoint_uses_snapshot_builder_prepare_runtime(tmp_path, mode):
    def fake_interpreter(name):
        path = tmp_path / name
        path.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"print(json.dumps([{name!r}, sys.argv[1], os.environ[{NETCDF_SOURCE!r}], "
            "os.environ['REQUESTS_CA_BUNDLE']]))\n",
            encoding="utf-8",
        )
        path.chmod(0o700)
        return str(path)

    role_python = fake_interpreter("role-python")
    runtime_python = fake_interpreter("runtime-python")
    runtime_source = "https://analyses.example/runtime/{cycle:%Y%m%dT%H}.nc"
    outer_source = "https://analyses.example/outer/{cycle:%Y%m%dT%H}.nc"
    runtime_config = tmp_path / "runtime.json"
    config = {"roles": {"prepare": {"config": {"python_executable": role_python}}}}
    if mode != "role-fallback":
        config["python_runtime_envs"] = {
            "earth2-cpu": {
                "python_executable": runtime_python,
                "env": {
                    SNAPSHOT_ROOT: "/runtime-snapshots",
                    NETCDF_SOURCE: "" if mode == "cleared" else runtime_source,
                    "REQUESTS_CA_BUNDLE": "/runtime.pem",
                },
            }
        }
    runtime_config.write_text(json.dumps(config), encoding="utf-8")
    env = {
        "WORKER_RUNTIME_CONFIG": str(runtime_config),
        "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID": "e2s-aurora1p5-ensemble",
        SNAPSHOT_ROOT: "" if mode == "runtime-only" else "/outer-snapshots",
        NETCDF_SOURCE: "" if mode == "runtime-only" else outer_source,
        GRIB_SOURCE: "",
        "REQUESTS_CA_BUNDLE": "/outer.pem",
    }
    supervisor_config = _entrypoint_supervisor_config(tmp_path, env)
    assert runtime_source not in supervisor_config
    assert outer_source not in supervisor_config
    assert "/runtime.pem" not in supervisor_config
    if mode == "cleared":
        assert AURORA_PROGRAM not in supervisor_config
        return
    result = subprocess.run(
        _builder_argv(supervisor_config),
        text=True,
        capture_output=True,
        check=True,
        env={"PATH": os.defpath, **env, "PLUGIN_DIR": str(AURORA_PLUGIN)},
    )
    assert json.loads(result.stdout) == [
        "role-python" if mode == "role-fallback" else "runtime-python",
        str(AURORA_PLUGIN / "snapshot_builder.py"),
        outer_source if mode == "role-fallback" else runtime_source,
        "/outer.pem" if mode == "role-fallback" else "/runtime.pem",
    ]


def test_entrypoint_can_omit_aurora_when_no_specific_plugin_is_selected(tmp_path):
    other_plugins = tmp_path / "other-plugins"
    other_plugins.mkdir()
    env = {
        "PLUGIN_DIR": str(other_plugins),
        SNAPSHOT_ROOT: "/snapshots",
        NETCDF_SOURCE: "https://analyses.example/{cycle:%Y%m%dT%H}.nc",
    }
    assert AURORA_PROGRAM not in _entrypoint_supervisor_config(tmp_path, env)
    env["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"] = "e2s-aurora1p5-ensemble"
    with pytest.raises(subprocess.CalledProcessError, match="non-zero exit") as error:
        _entrypoint_supervisor_config(tmp_path, env)
    assert "Could not configure Aurora snapshot builder" in error.value.stderr
