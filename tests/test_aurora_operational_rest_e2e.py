# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in test of operational Aurora's real REST-to-schedule path on CPU."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import pytest
import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_ID = "e2s-aurora1p5-ensemble"
PLUGIN_ROOT = REPO_ROOT / "plugins" / WORKFLOW_ID
ROOT_ENV = "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT"
FILE_ENV = "PHYSICSNEMO_SERVE_AURORA_INPUT_FILE"
ANALYSIS_TEMPLATE_ENV = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE"
GRIB_TEMPLATES_ENV = "PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES"
PROVIDER_ENV = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_PROVIDER"
BUILDER_NAMES = ("aurora-snapshot-builder-0", "aurora-snapshot-builder-1")
PIPELINE = ["prepare", "prefetch", "schedule", "execute", "results"]
EARLIER_HISTORY = "2026-11-19T00:00:00"
HISTORY = "2026-11-19T06:00:00"
CYCLE = "2026-11-19T12:00:00"
UNAVAILABLE_CYCLE = "2026-11-19T18:00:00"


@pytest.mark.parametrize(
    ("source_env", "source"),
    [
        (None, None),
        (ANALYSIS_TEMPLATE_ENV, "/delivery/{cycle:%Y%m%dT%H}.nc"),
        (GRIB_TEMPLATES_ENV, '["/delivery/{cycle:%Y%m%dT%H}.grib"]'),
    ],
)
def test_run_local_manages_aurora_builders_for_configured_deliveries(
    tmp_path, monkeypatch, source_env, source
):
    import plugin_dev

    for name in (FILE_ENV, ANALYSIS_TEMPLATE_ENV, GRIB_TEMPLATES_ENV):
        monkeypatch.delenv(name, raising=False)
    snapshot_root = tmp_path / "snapshots"
    monkeypatch.setenv(ROOT_ENV, str(snapshot_root))
    runtime_python = str(tmp_path / "earth2-python")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE", runtime_python)
    if source_env is not None:
        monkeypatch.setenv(source_env, source)

    plan = plugin_dev.build_run_local_plan(
        PLUGIN_ROOT, workspace=tmp_path / "run", port=0, redis_port=0
    )
    builders = [
        process
        for process in plan["processes"]
        if process["name"].startswith("aurora-snapshot-builder")
    ]
    if source_env is None:
        assert builders == []
    else:
        assert [builder["name"] for builder in builders] == list(BUILDER_NAMES)
        for builder in builders:
            assert builder["argv"] == [
                runtime_python,
                str(PLUGIN_ROOT / "snapshot_builder.py"),
            ]
            assert source_env not in builder["env"]
    assert not snapshot_root.exists()


def _wait_for(condition, detail: str, timeout: float = 30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = condition()
        if result:
            return result
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for {detail}")


def _write_readiness_stubs(root: Path):
    # The scheduled handoff is the endpoint of this test. Only imports used by
    # the startup readiness probe are needed for the model packages.
    for name in (
        "aurora",
        "earth2studio.models.px",
        "earth2studio.perturbation",
        "earth2studio.data",
        "earth2studio.io",
        "earth2studio.run",
    ):
        package = root
        for part in name.split("."):
            package = package / part
            package.mkdir(exist_ok=True)
            (package / "__init__.py").touch()


def _delay_available_analysis(
    builder_processes: list[dict], workspace: Path, slow_analysis: Path
):
    """Hold one provider file until the test releases it."""
    wrapper = workspace / "delayed_snapshot_builder.py"
    started = workspace / "analysis-fetch-started"
    released = workspace / "analysis-fetch-released"
    wrapper.write_text(
        """\
import sys
import time
from pathlib import Path

builder_script, slow_analysis, started, released = map(Path, sys.argv[1:])
sys.path.insert(0, str(builder_script.parent))
import snapshot_builder

fetch_analysis = snapshot_builder._fetch_analysis

def delayed_fetch(location, *args, **kwargs):
    if Path(location) == slow_analysis and slow_analysis.is_file() and not released.exists():
        started.touch()
        while not released.exists():
            time.sleep(0.05)
    return fetch_analysis(location, *args, **kwargs)

snapshot_builder._fetch_analysis = delayed_fetch
raise SystemExit(snapshot_builder.main([]))
""",
        encoding="utf-8",
    )
    for process in builder_processes:
        executable, builder_script = process["argv"]
        process["argv"] = [
            executable,
            str(wrapper),
            builder_script,
            str(slow_analysis),
            str(started),
            str(released),
        ]
    return started, released


def _submit(base: str, cycle: str) -> str:
    response = requests.post(
        f"{base}/run",
        json={"forecast_times": [cycle + "Z"], "nsteps": 1, "nensemble": 1},
        timeout=10,
    )
    assert response.status_code == 202, response.text
    submitted = response.json()
    assert submitted["pipeline"] == PIPELINE
    return submitted["run_id"]


def _read_status(base: str, run_id: str) -> dict:
    response = requests.get(f"{base}/{run_id}/status", timeout=10)
    assert response.status_code == 200, response.text
    return response.json()


def _queue_payloads(redis_client, stream: str) -> list[dict]:
    return [json.loads(fields["payload"]) for _, fields in redis_client.xrange(stream)]


def _scheduled_payload(redis_client, stream: str, run_id: str) -> dict | None:
    return next(
        (
            item
            for item in _queue_payloads(redis_client, stream)
            if item["run_id"] == run_id
        ),
        None,
    )


def _deliver_analysis(
    delivery: Path, valid_time: str, *, temperature: float, omit: str | None = None
) -> Path:
    import dask.array as da
    import numpy as np
    import snapshot_builder as builder
    import xarray as xr

    names = [name for name in builder.INPUT_VARIABLES if name != omit]
    units = [builder.FIELD_UNITS[name] for name in names]
    values = np.asarray(
        [
            temperature
            if name == "t2m"
            else {"K": 273.15, "Pa": 101000, "1": 0.25, "m3 m-3": 0.2}.get(unit, 1.0)
            for name, unit in zip(names, units, strict=True)
        ],
        dtype=np.float32,
    )
    lat, lon = builder.MODEL_LAT, builder.MODEL_LON
    chunks = (1, 1, len(lat), len(lon))
    data = xr.DataArray(
        da.broadcast_to(
            da.from_array(values[None, :, None, None], chunks=(1, 1, 1, 1)),
            (1, len(names), len(lat), len(lon)),
            chunks=chunks,
        ),
        name="analysis",
        dims=builder.DIMENSIONS,
        coords={
            "time": [np.datetime64(valid_time)],
            "variable": names,
            "field_units": ("variable", units),
            "lat": lat,
            "lon": lon,
        },
    )
    # Publish only the completed delivery file. Chunked constant fields keep
    # the full model grid cheap to generate and compress.
    path = delivery / f"{datetime.fromisoformat(valid_time):%Y%m%dT%H}.nc"
    temporary = path.with_suffix(".partial.nc")
    data.to_netcdf(
        temporary,
        engine="netcdf4",
        encoding={"analysis": {"zlib": True, "complevel": 1, "chunksizes": chunks}},
    )
    temporary.replace(path)
    return path


@pytest.mark.skipif(
    os.name != "posix" or os.environ.get("QA_AURORA_OPERATIONAL_REST_ENABLED") != "1",
    reason="set QA_AURORA_OPERATIONAL_REST_ENABLED=1 for the local Redis/API test",
)
def test_aurora_rest_waits_for_snapshot_then_prefetches_for_original_run(
    tmp_path, monkeypatch
):
    import plugin_dev

    redis = pytest.importorskip("redis")
    xr = pytest.importorskip("xarray")
    np = pytest.importorskip("numpy")
    pytest.importorskip("dask")
    pytest.importorskip("netCDF4")

    skip_build = os.environ.get("QA_AURORA_OPERATIONAL_REST_SKIP_BUILD") == "1"
    try:
        plugin_dev.ensure_run_local_prerequisites(skip_build=skip_build)
    except ValueError as error:
        if "redis-server" in str(error):
            pytest.skip(str(error))
        raise
    if not skip_build:
        plugin_dev.build_run_local_binaries()

    monkeypatch.delenv(FILE_ENV, raising=False)
    monkeypatch.delenv(GRIB_TEMPLATES_ENV, raising=False)
    workspace = tmp_path / "aurora-operations"
    snapshot_root = workspace / "snapshots"
    delivery = workspace / "provider-delivery"
    template = str(delivery / "{cycle:%Y%m%dT%H}.nc")
    monkeypatch.setenv(ROOT_ENV, str(snapshot_root))
    monkeypatch.setenv(ANALYSIS_TEMPLATE_ENV, template)
    monkeypatch.setenv("USE_PREFETCH", "1")
    plan = plugin_dev.build_run_local_plan(
        PLUGIN_ROOT, workspace=workspace, port=0, redis_port=0
    )
    assert not snapshot_root.exists(), "local resource planning requested a snapshot"
    from snapshot_store import SNAPSHOT_DEADLINE_ENV, SnapshotStore

    config_path = Path(plan["runtime_config_path"])
    config = json.loads(config_path.read_text())
    config["max_retries"] = 1
    prepare = config["roles"]["prepare"]
    prepare["inputs"][0]["reclaim_idle_ms"] = 500
    hook_timeout_secs = 4
    prepare["config"] = {
        "runner_path": str(REPO_ROOT / "scripts/plugin_hook_runner.py"),
        "hook_timeout_secs": hook_timeout_secs,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    schedule = f"{config['stream_prefix']}schedule"
    dead_letter = f"{config['stream_prefix']}{config['shared_dlq_stream']}"

    cache = workspace / "cache"
    readiness = workspace / "readiness-stubs"
    readiness.mkdir()
    _write_readiness_stubs(readiness)
    store = SnapshotStore(snapshot_root)
    delivery.mkdir()
    process_env = {
        "PYTHONPATH": os.pathsep.join(
            (str(readiness), str(REPO_ROOT / "scripts"), str(REPO_ROOT / "python"))
        ),
        ROOT_ENV: str(store.root),
        ANALYSIS_TEMPLATE_ENV: template,
        PROVIDER_ENV: "local-fixture",
        SNAPSHOT_DEADLINE_ENV: "240",
        "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_POLL_SECONDS": "0.1",
        "E2S_EXT_CACHE": str(cache),
        "USE_PREFETCH": "1",
    }
    base = f"{plan['server_url']}/v1/infer/{WORKFLOW_ID}"
    roles = {
        "redis",
        "inference_server",
        "prepare",
        "prefetch",
        "results",
        *BUILDER_NAMES,
    }
    processes = [process for process in plan["processes"] if process["name"] in roles]
    assert {process["name"] for process in processes} == roles
    builders = [process for process in processes if process["name"] in BUILDER_NAMES]
    slow_analysis = Path(template.format(cycle=datetime.fromisoformat(CYCLE)))
    fetch_started, release_fetch = _delay_available_analysis(
        builders, workspace, slow_analysis
    )

    children = []
    with ExitStack() as logs:
        try:
            for process in processes:
                name = process["name"]
                log = logs.enter_context((workspace / "logs" / f"{name}.log").open("w"))
                child = subprocess.Popen(
                    process["argv"],
                    cwd=REPO_ROOT,
                    env={**os.environ, **process["env"], **process_env},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                children.append((name, child))
                if name == "redis":
                    plugin_dev._wait_for_tcp_port(
                        "127.0.0.1", plan["redis_port"], timeout_secs=10
                    )
                if name == "inference_server":
                    plugin_dev._wait_for_tcp_port(
                        "127.0.0.1", plan["port"], timeout_secs=30
                    )

            client = redis.Redis.from_url(plan["redis_url"], decode_responses=True)
            with client:
                first_run = _submit(base, CYCLE)
                _wait_for(store.pending, "an Aurora snapshot request")
                [pending] = store.pending()
                assert pending.forecast_time == CYCLE
                status = _read_status(base, first_run)
                assert (status["status"], status["stage"]) == ("queued", "prepare")
                assert client.xlen(schedule) == 0
                assert client.xlen(dead_letter) == 0

                history_path = _deliver_analysis(delivery, HISTORY, temperature=274)
                assert client.xlen(schedule) == 0
                assert store.request(CYCLE).state == "queued"
                cycle_path = _deliver_analysis(delivery, CYCLE, temperature=285)

                _wait_for(fetch_started.is_file, "the producer to begin acquisition")
                time.sleep(hook_timeout_secs + 0.1)
                status = _read_status(base, first_run)
                assert (status["status"], status["stage"]) == ("queued", "prepare")
                assert store.request(CYCLE).state == "queued"
                assert client.xlen(schedule) == 0
                assert client.xlen(dead_letter) == 0

                # The 06Z cycle reuses the first request's history and can build
                # without reading the held 12Z analysis.
                _deliver_analysis(delivery, EARLIER_HISTORY, temperature=272)
                concurrent_run = _submit(base, HISTORY)
                concurrent = _wait_for(
                    lambda: _scheduled_payload(client, schedule, concurrent_run),
                    "the independent cycle to reach schedule while the first fetch is held",
                    timeout=180,
                )
                assert concurrent["parameters"]["forecast_times"] == [HISTORY]
                assert (
                    concurrent["parameters"]["_aurora_snapshot"]["forecast_time"]
                    == HISTORY
                )
                status = _read_status(base, first_run)
                assert (status["status"], status["stage"]) == ("queued", "prepare")
                assert store.request(CYCLE).state == "queued"
                assert client.xlen(dead_letter) == 0
                release_fetch.touch()

                scheduled = _wait_for(
                    lambda: _scheduled_payload(client, schedule, first_run),
                    "the producer to publish and prepare to hand off to schedule",
                    timeout=180,
                )
                snapshot = store.request(CYCLE).snapshot
                assert snapshot is not None
                with xr.open_dataarray(snapshot.path) as saved:
                    assert dict(saved.sizes) == {
                        "time": 2,
                        "variable": 83,
                        "lat": 720,
                        "lon": 1440,
                    }
                    np.testing.assert_array_equal(
                        saved.time.values,
                        np.array([HISTORY, CYCLE], dtype="datetime64[ns]"),
                    )
                    np.testing.assert_array_equal(
                        saved.sel(variable="t2m").isel(lat=0, lon=0).values,
                        [274, 285],
                    )
                assert scheduled["run_id"] == first_run
                status = _read_status(base, first_run)
                assert (status["status"], status["stage"]) == ("queued", "schedule")
                assert scheduled["stage_context"]["current_phase"] == "schedule"
                assert scheduled["parameters"]["forecast_times"] == [CYCLE]
                binding = scheduled["parameters"]["_aurora_snapshot"]
                assert binding["forecast_time"] == CYCLE
                assert binding["sha256"] == snapshot.sha256
                assert binding["size_bytes"] == snapshot.size_bytes
                assert binding["provenance"]["provider"] == "local-fixture"
                assert [
                    item["valid_time"] for item in binding["provenance"]["analyses"]
                ] == [HISTORY + "+00:00", CYCLE + "+00:00"]
                [verified] = scheduled["prefetch_artifacts"]
                assert verified["sha256"] == snapshot.sha256
                assert verified["size_bytes"] == snapshot.size_bytes
                cache_path = Path(verified["storage_path"])
                assert cache_path == cache / "prefetch" / "sha256" / snapshot.sha256
                with cache_path.open("rb") as prefetched:
                    assert (
                        hashlib.file_digest(prefetched, "sha256").hexdigest()
                        == snapshot.sha256
                    )

                history_path.unlink()
                cycle_path.unlink()
                replay_run = _submit(base, CYCLE)

                replayed = _wait_for(
                    lambda: _scheduled_payload(client, schedule, replay_run),
                    "same-cycle snapshot reuse",
                    timeout=120,
                )
                assert replayed["parameters"]["_aurora_snapshot"] == binding
                assert replayed["prefetch_cached"] == 1

                _deliver_analysis(
                    delivery, UNAVAILABLE_CYCLE, temperature=286, omit="sic"
                )
                failed_run = _submit(base, UNAVAILABLE_CYCLE)

                def failed_status():
                    latest = _read_status(base, failed_run)
                    return latest if latest["status"] == "failed" else None

                failed = _wait_for(failed_status, "the terminal prepare result")
                assert failed["stage"] == "failed"
                assert "each of the 83 Aurora fields" in failed["error"]
                assert store.request(UNAVAILABLE_CYCLE).state == "unavailable"
                assert [
                    item["run_id"] for item in _queue_payloads(client, schedule)
                ] == [concurrent_run, first_run, replay_run]
                assert client.xlen(dead_letter) == 0
        finally:
            plugin_dev._terminate_processes(children, suppress_interrupts=True)
