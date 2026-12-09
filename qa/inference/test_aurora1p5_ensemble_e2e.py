# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real-service Aurora inference, with optional frozen-input E2S parity."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
from uuid import UUID
import zipfile

import numpy as np
import pytest
import requests


WORKFLOW_ID = "e2s-aurora1p5-ensemble"
REPO_ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS = {"i10fg", "blh", "uvb1h", "ssrd1h", "ttr1h", "tp1h", "sf1h"}
OUTPUT_VARIABLES = (
    {
        f"{variable}{level}"
        for variable in ("z", "q", "t", "u", "v")
        for level in (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
    }
    | {
        "msl",
        "u10m",
        "v10m",
        "t2m",
        "d2m",
        "tcwv",
        "tcc",
        "u100m",
        "v100m",
        "sp",
        "lcc",
        "mcc",
        "hcc",
        "skt",
        "stl1",
        "swvl1",
        "sic",
        "sd",
    }
    | DIAGNOSTICS
)
DEFAULT_REQUEST = {
    "forecast_times": ["2024-01-01T00:00:00"],
    "nsteps": 12,
    "nensemble": 2,
    "batch_size": 1,
    "seed": 1000,
    "output_variables": ["t2m", "msl", "z500", "sic", "tp1h"],
}

pytestmark = [
    pytest.mark.aurora_e2e,
    pytest.mark.rust_only,
    pytest.mark.skipif(
        os.environ.get("QA_AURORA_E2E_ENABLED") != "1",
        reason="set QA_AURORA_E2E_ENABLED=1 for real GPU inference",
    ),
]


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _submit_once(base_url: str, token: str, adapter, parameters: dict):
    # The shared QA client retries POST. This endpoint has no idempotency key.
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"
        response = session.get(base_url + adapter.health_url(), timeout=30)
        response.raise_for_status()
        response = session.post(
            base_url + adapter.submit_url(WORKFLOW_ID),
            json=adapter.format_submit_body(parameters),
            timeout=300,
            allow_redirects=False,
        )
        assert response.status_code == 202, response.text
        return response.json()


def _wait_for_completion(client, adapter, run_id: str, evidence: Path) -> dict:
    timeout = int(os.environ.get("QA_AURORA_E2E_TIMEOUT_SECS", "7200"))
    assert timeout > 0
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(
            client.base_url + adapter.status_url(WORKFLOW_ID, run_id), timeout=60
        )
        response.raise_for_status()
        payload = response.json()
        _write_json(evidence / "latest_status.json", payload)
        state = adapter.parse_status_response(payload)["status"]
        assert state not in {"failed", "cancelled"}, payload
        if state == "completed":
            return payload
        time.sleep(10)
    raise AssertionError(f"Aurora run {run_id} timed out after {timeout}s")


def _fetch_results(client, adapter, run_id: str) -> dict:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        response = client.get(
            client.base_url + adapter.results_url(WORKFLOW_ID, run_id), timeout=60
        )
        if response.status_code == 404:
            time.sleep(5)
            continue
        response.raise_for_status()
        return response.json()
    raise AssertionError(f"Aurora results {run_id} were not published")


def _download_forecast(
    base_url: str, token: str, adapter, run_id: str, archive_path: Path
) -> None:
    # The shared client's log_http response hook reads response.text/json(),
    # buffering the whole archive even for stream=True. Keep downloads hook-free.
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"
        with session.get(
            base_url + adapter.results_url(WORKFLOW_ID, run_id),
            params={"artifact": "primary", "format": "zarr_zip"},
            timeout=1800,
            stream=True,
        ) as response:
            response.raise_for_status()
            with archive_path.open("wb") as output:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    output.write(block)


def _extract_zarr(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            target = (destination / item.filename).resolve()
            assert target.is_relative_to(destination.resolve()), "unsafe archive path"
        archive.extractall(destination)
    roots = []
    for candidate in (destination, *destination.glob("*.zarr")):
        if (candidate / ".zgroup").is_file():
            roots.append(candidate)
        elif (candidate / "zarr.json").is_file():
            if (
                json.loads((candidate / "zarr.json").read_text()).get("node_type")
                == "group"
            ):
                roots.append(candidate)
    assert len(roots) == 1, f"expected one decoded Zarr store, found {roots}"
    return roots[0]


def _assert_dataset(dataset, parameters: dict, *, lat=None, lon=None) -> dict:
    """Validate decoded data, rather than merely checking a successful HTTP job."""
    expected_variables = set(parameters.get("output_variables") or OUTPUT_VARIABLES)
    assert set(dataset.data_vars) == expected_variables
    assert set(dataset.coords) == {"ensemble", "time", "lead_time", "lat", "lon"}
    assert set(dataset.sizes) == set(dataset.coords)
    np.testing.assert_array_equal(dataset.ensemble, np.arange(parameters["nensemble"]))
    np.testing.assert_array_equal(
        dataset.time, np.asarray(parameters["forecast_times"], dtype="datetime64[ns]")
    )
    np.testing.assert_array_equal(
        dataset.lead_time, np.arange(parameters["nsteps"] + 1).astype("timedelta64[h]")
    )
    np.testing.assert_array_equal(
        dataset.lat, np.linspace(90, -90, 720, endpoint=False) if lat is None else lat
    )
    np.testing.assert_array_equal(
        dataset.lon, np.linspace(0, 360, 1440, endpoint=False) if lon is None else lon
    )
    hashes = [hashlib.sha256() for _ in range(parameters["nensemble"])]
    for name in sorted(expected_variables):
        field = dataset[name]
        assert field.dims == ("ensemble", "time", "lead_time", "lat", "lon"), name
        initial = np.asarray(field.isel(lead_time=0).values)
        assert not np.isinf(initial).any(), f"infinite initial condition: {name}"
        if name in DIAGNOSTICS:
            assert np.isnan(initial).all(), (
                f"diagnostic must be NaN at initialization: {name}"
            )
        else:
            assert np.isfinite(initial).any(), f"empty initial condition: {name}"
        for member in range(1, parameters["nensemble"]):
            np.testing.assert_array_equal(initial[0], initial[member])
        # Read one lead at a time to bound memory even when all 90 fields are saved.
        for lead in range(1, parameters["nsteps"] + 1):
            values = np.asarray(field.isel(lead_time=lead).values)
            assert np.isfinite(values).all(), f"nonfinite forecast: {name}, lead {lead}"
            for member, digest in enumerate(hashes):
                member_values = np.array(values[member], copy=True, order="C")
                # Numerically equal signed zeros have different byte representations.
                member_values[member_values == 0] = 0
                digest.update(member_values)
    assert len({digest.hexdigest() for digest in hashes}) == parameters["nensemble"], (
        "ensemble members contain identical forecasts"
    )
    return {"variables": sorted(expected_variables), "sizes": dict(dataset.sizes)}


def _assert_forecast_metadata(metadata: dict, parameters: dict) -> None:
    for name, value in parameters.items():
        assert metadata[name] == value, f"plugin used different {name}"
    assert metadata["model_type"] == "Aurora1p5Ensemble"
    assert metadata["output_cadence_hours"] == 1
    runtime = metadata["runtime"]
    assert runtime.get("cuda") and runtime.get("device_name") not in (
        None,
        "",
        "cpu",
    ), "Aurora endpoint did not report GPU execution"


def _assert_operational_provenance(metadata: dict, parameters: dict) -> None:
    assert metadata["data_source"] == "operational_snapshot"
    assert re.fullmatch(r"[a-f0-9]{64}", metadata["input_sha256"])
    provenance = metadata["input_provenance"]
    assert provenance["provider"] and provenance["recipe"]
    start = datetime.fromisoformat(parameters["forecast_times"][0]).replace(tzinfo=UTC)
    frames = provenance["analyses"]
    assert [frame["valid_time"] for frame in frames] == [
        (start - timedelta(hours=6)).isoformat(),
        start.isoformat(),
    ]
    assert all(re.fullmatch(r"[a-f0-9]{64}", frame["sha256"]) for frame in frames)


def _assert_grib_provenance(metadata: dict, parameters: dict) -> None:
    _assert_operational_provenance(metadata, parameters)
    provenance = metadata["input_provenance"]
    assert provenance["recipe"] == "aurora1p5-ecmwf-set-i-grib-v1"
    for frame in provenance["analyses"]:
        files = frame["grib_files_sha256"]
        assert files and all(re.fullmatch(r"[a-f0-9]{64}", value) for value in files)
        expected = files[0]
        if len(files) > 1:
            expected = hashlib.sha256(
                b"".join(bytes.fromhex(value) for value in files)
            ).hexdigest()
        assert frame["sha256"] == expected


def _assert_reference_contract(
    reference: dict, metadata: dict, parameters: dict
) -> None:
    assert reference["request"] == parameters, "reference used a different request"
    _assert_forecast_metadata(metadata, parameters)
    assert metadata["data_source"] in {
        "data_array_file",
        "operational_snapshot",
    }, "parity requires frozen inputs"
    assert reference.get("input_sha256"), "reference lacks input provenance"
    assert metadata["input_sha256"] == reference["input_sha256"], (
        "input snapshots differ"
    )
    assert parameters["seed"] is not None, "parity requires a fixed seed"
    for name in (
        "model_type",
        "checkpoint",
        "checkpoint_package",
        "output_cadence_hours",
        "perturbation",
    ):
        assert metadata[name] == reference[name], f"reference {name} differs"
    assert reference["checkpoint_package"] != "unknown", (
        "unknown reference checkpoint package"
    )
    assert reference["runtime"] == metadata["runtime"], "reference runtime differs"
    assert all(
        reference["runtime"].get(name) not in (None, "unknown")
        for name in ("earth2studio", "torch", "microsoft-aurora")
    ), "unknown reference package version"


def _compare_reference(actual: Path, expected: Path, evidence: Path) -> None:
    import xarray as xr

    with (
        xr.open_zarr(actual, consolidated=False) as first,
        xr.open_zarr(expected, consolidated=False) as second,
    ):
        assert set(first.coords) == set(second.coords), "reference coordinates differ"
        for name in first.coords:
            np.testing.assert_array_equal(first[name].values, second[name].values)
    source = REPO_ROOT / "scripts" / "compare_zarr_outputs.py"
    spec = importlib.util.spec_from_file_location("aurora_zarr_compare", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    status = module.main(
        [
            str(expected),
            str(actual),
            "--include-coords",
            "--rtol",
            os.environ.get("QA_AURORA_PARITY_RTOL", "1e-5"),
            "--atol",
            os.environ.get("QA_AURORA_PARITY_ATOL", "1e-6"),
            "--json",
            str(evidence / "parity.json"),
        ]
    )
    assert status == 0, f"numerical parity failed; see {evidence / 'parity.json'}"


def test_aurora1p5_ensemble_service(client, adapter, user_token, tmp_path):
    import xarray as xr

    reference_path = os.environ.get("QA_AURORA_REFERENCE_ZARR", "").strip()
    reference = None
    if reference_path:
        reference_path = Path(reference_path).resolve()
        reference = json.loads(
            Path(str(reference_path) + ".reference.json").read_text()
        )
    configured_request = os.environ.get("QA_AURORA_E2E_REQUEST_PATH", "").strip()
    parameters = (
        json.loads(Path(configured_request).read_text())
        if configured_request
        else reference["request"]
        if reference is not None
        else DEFAULT_REQUEST.copy()
    )
    parameters = {
        "nsteps": 12,
        "nensemble": 2,
        "batch_size": 1,
        "seed": 1000,
        "output_variables": None,
    } | parameters
    forecast_times = parameters["forecast_times"]
    assert isinstance(forecast_times, list) and len(forecast_times) == 1, (
        "forecast_times must contain exactly one timestamp"
    )
    timestamp = forecast_times[0]
    assert isinstance(timestamp, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:00:00(?:Z|\+00:00)?", timestamp
    ), "forecast_times must contain a whole-hour ISO UTC timestamp"
    stamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    parameters["forecast_times"] = [stamp.replace(tzinfo=None).isoformat()]
    assert parameters["nensemble"] >= 2, "E2E must exercise independent members"
    assert parameters["nsteps"] >= 7, "E2E must cross an autoregressive cycle"
    assert "t2m" in (parameters.get("output_variables") or OUTPUT_VARIABLES)
    assert (
        parameters.get("output_variables") is None
        or set(parameters["output_variables"]) & DIAGNOSTICS
    ), "include a diagnostic"

    response = client.get(client.base_url + adapter.list_workflows_url(), timeout=60)
    response.raise_for_status()
    assert WORKFLOW_ID in adapter.parse_list_workflows_response(response.json())
    submitted = _submit_once(client.base_url, user_token, adapter, parameters)
    parsed = adapter.parse_submit_response(submitted)
    assert parsed["workflow_name"] == WORKFLOW_ID, submitted
    run_id = parsed["execution_id"]
    assert isinstance(run_id, str), "Aurora endpoint returned an invalid run ID"
    try:
        run_id = str(UUID(run_id))
    except ValueError as exc:
        raise AssertionError("Aurora endpoint returned an invalid run ID") from exc
    evidence = (
        Path(os.environ.get("QA_AURORA_E2E_ARTIFACT_DIR", str(tmp_path))) / run_id
    )
    evidence.mkdir(parents=True, exist_ok=True)
    _write_json(evidence / "request.json", parameters)
    _write_json(evidence / "submit.json", submitted)
    _wait_for_completion(client, adapter, run_id, evidence)
    results = _fetch_results(client, adapter, run_id)
    _write_json(evidence / "results.json", results)
    files = adapter.parse_results_response(results)["output_files"]
    primary = [item for item in files if item.get("primary")]
    assert len(primary) == 1 and primary[0]["media_type"] == "application/x-zarr"
    metadata_artifacts = [
        item
        for item in files
        if Path(item["path"]).name == "forecast_metadata.json"
        or Path(item.get("storage_path", "")).name == "forecast_metadata.json"
    ]
    assert len(metadata_artifacts) == 1
    assert metadata_artifacts[0]["media_type"] == "application/json"
    response = client.get(
        client.base_url + adapter.results_url(WORKFLOW_ID, run_id),
        params={"artifact": metadata_artifacts[0]["path"]},
        timeout=60,
    )
    response.raise_for_status()
    metadata = response.json()
    _write_json(evidence / "forecast_metadata.json", metadata)
    if os.environ.get("QA_AURORA_E2E_EXPECT_GRIB") == "1":
        _assert_grib_provenance(metadata, parameters)
    elif os.environ.get("QA_AURORA_E2E_EXPECT_OPERATIONAL") == "1":
        _assert_operational_provenance(metadata, parameters)
    if reference is None:
        _assert_forecast_metadata(metadata, parameters)
    else:
        _assert_reference_contract(reference, metadata, parameters)
    archive_path = evidence / "forecast.zip"
    _download_forecast(client.base_url, user_token, adapter, run_id, archive_path)
    dataset_path = _extract_zarr(archive_path, evidence / "forecast.zarr")
    with xr.open_zarr(dataset_path, consolidated=False) as dataset:
        assert dataset.attrs.get("forecast_metadata") == metadata, (
            "forecast Zarr provenance differs from the companion artifact"
        )
        summary = _assert_dataset(dataset, parameters)
    summary["parity"] = "not_requested"
    if reference is not None:
        _compare_reference(dataset_path, reference_path, evidence)
        summary["parity"] = "passed"
    _write_json(evidence / "validation.json", summary)
