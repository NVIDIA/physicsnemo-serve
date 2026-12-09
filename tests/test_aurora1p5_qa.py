# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def qa():
    path = ROOT / "qa/inference/test_aurora1p5_ensemble_e2e.py"
    spec = importlib.util.spec_from_file_location("aurora_qa_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def forecast():
    xr = pytest.importorskip("xarray")
    request = {
        "forecast_times": ["2024-01-01T00:00:00", "2024-01-02T06:00:00"],
        "nsteps": 7,
        "nensemble": 2,
        "batch_size": 1,
        "seed": 1000,
        "output_variables": ["t2m", "sic", "tp1h"],
    }
    coords = {
        "ensemble": np.arange(2),
        "time": np.asarray(request["forecast_times"], dtype="datetime64[ns]"),
        "lead_time": np.arange(8).astype("timedelta64[h]"),
        "lat": np.asarray([90.0, 89.75]),
        "lon": np.asarray([0.0, 0.25]),
    }
    values = np.zeros((2, 2, 8, 2, 2), dtype=np.float32)
    for member in range(2):
        values[member, :, 1:] = member + 1
    variables = {
        name: (tuple(coords), values.copy()) for name in request["output_variables"]
    }
    dataset = xr.Dataset(variables, coords=coords)
    dataset["tp1h"].values[:, :, 0] = np.nan
    dataset["sic"].values[:, :, 0, 0, 0] = np.nan  # ERA5 land mask at initialization.
    return dataset, request


def _validate(qa, forecast):
    dataset, request = forecast
    return qa._assert_dataset(dataset, request, lat=[90.0, 89.75], lon=[0.0, 0.25])


def test_decoded_forecast_accepts_expected_initial_land_and_diagnostic_masks(
    qa, forecast
):
    assert _validate(qa, forecast)["sizes"]["lead_time"] == 8


def test_decoded_forecast_rejects_members_with_only_signed_zero_differences(
    qa, forecast
):
    dataset, _ = forecast
    for field in dataset.data_vars.values():
        field.values[1] = field.values[0]
    dataset["tp1h"].values[0, 0, 1, 0, 0] = 0.0
    dataset["tp1h"].values[1, 0, 1, 0, 0] = -0.0

    with pytest.raises(AssertionError, match="identical forecasts"):
        _validate(qa, forecast)
    assert np.signbit(dataset["tp1h"].values[1, 0, 1, 0, 0])


@pytest.mark.parametrize(
    "fault",
    [
        "nonfinite_prediction",
        "finite_initial_diagnostic",
        "identical_members",
        "perturbed_initial_condition",
        "reversed_latitude",
        "missing_variable",
        "wrong_dimension_order",
        "wrong_hourly_cadence",
    ],
)
def test_decoded_forecast_rejects_semantic_failures(qa, forecast, fault):
    dataset, request = forecast
    if fault == "nonfinite_prediction":
        dataset["t2m"].values[0, 0, 7, 0, 0] = np.nan
    elif fault == "finite_initial_diagnostic":
        dataset["tp1h"].values[:, :, 0] = 0
    elif fault == "identical_members":
        for field in dataset.data_vars.values():
            field.values[1] = field.values[0]
    elif fault == "perturbed_initial_condition":
        dataset["t2m"].values[1, 0, 0, 0, 0] += 1
    elif fault == "reversed_latitude":
        dataset = dataset.isel(lat=slice(None, None, -1))
    elif fault == "missing_variable":
        dataset = dataset.drop_vars("sic")
    elif fault == "wrong_dimension_order":
        dataset["t2m"] = dataset.t2m.transpose(
            "time", "ensemble", "lead_time", "lat", "lon"
        )
    elif fault == "wrong_hourly_cadence":
        dataset = dataset.assign_coords(
            lead_time=np.arange(8).astype("timedelta64[h]") * 6
        )
    with pytest.raises(AssertionError):
        _validate(qa, (dataset, request))


def test_submission_transport_failure_is_never_retried(qa, monkeypatch):
    events = []

    class Session:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def get(self, url, **_kwargs):
            events.append(("GET", url))
            return SimpleNamespace(raise_for_status=lambda: None)

        def post(self, url, **kwargs):
            events.append(("POST", url))
            assert kwargs["allow_redirects"] is False
            raise qa.requests.ReadTimeout("response lost after submission")

    monkeypatch.setattr(qa.requests, "Session", Session)
    adapter = SimpleNamespace(
        health_url=lambda: "/health",
        submit_url=lambda _: "/run",
        format_submit_body=lambda value: {"parameters": value},
    )
    with pytest.raises(qa.requests.ReadTimeout):
        qa._submit_once("https://example.test", "token", adapter, {})
    assert events == [
        ("GET", "https://example.test/health"),
        ("POST", "https://example.test/run"),
    ]


def test_forecast_download_uses_hook_free_session_and_writes_each_chunk(
    qa, monkeypatch
):
    events = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def raise_for_status(self):
            pass

        @property
        def content(self):
            raise AssertionError("must not buffer the response body")

        text = content

        def json(self):
            raise AssertionError("binary download must not invoke JSON logging")

        def iter_content(self, *, chunk_size):
            assert chunk_size == 1024 * 1024
            events.append("first chunk")
            yield b"first"
            assert events[-1] == ("write", b"first")
            events.append("second chunk")
            yield b"second"

    class Session:
        def __init__(self):
            self.headers = {}
            self.hooks = {"response": []}
            events.append("new session")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def get(self, url, **kwargs):
            assert self.hooks["response"] == []
            assert self.headers == {"Authorization": "Bearer test-token"}
            assert url == "https://example.test/results/run-1"
            assert kwargs == {
                "params": {"artifact": "primary", "format": "zarr_zip"},
                "timeout": 1800,
                "stream": True,
            }
            return Response()

    class Output:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def write(self, block):
            events.append(("write", block))

    def open_output(mode):
        assert mode == "wb"
        return Output()

    monkeypatch.setattr(qa.requests, "Session", Session)
    adapter = SimpleNamespace(results_url=lambda workflow, run_id: f"/results/{run_id}")
    qa._download_forecast(
        "https://example.test",
        "test-token",
        adapter,
        "run-1",
        SimpleNamespace(open=open_output),
    )
    assert events == [
        "new session",
        "first chunk",
        ("write", b"first"),
        "second chunk",
        ("write", b"second"),
    ]


def test_failed_execution_is_not_mistaken_for_published_results(qa, tmp_path):
    client = SimpleNamespace(
        base_url="https://example.test",
        get=lambda *_args, **_kwargs: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: {"status": "failed"}
        ),
    )
    adapter = SimpleNamespace(
        status_url=lambda *_: "/status", parse_status_response=lambda value: value
    )
    with pytest.raises(AssertionError, match="failed"):
        qa._wait_for_completion(client, adapter, "run-1", tmp_path)
    assert (
        json.loads((tmp_path / "latest_status.json").read_text())["status"] == "failed"
    )


@pytest.mark.parametrize(
    "timestamp",
    [
        "2024-01-01T00:00:00+01:00",
        "2024-01-01T00:00:00-05:00",
        "2024-01-01",
        "2024-01-01T00:30:00",
    ],
)
def test_e2e_rejects_invalid_timestamp_before_network_requests(
    qa, tmp_path, monkeypatch, timestamp
):
    pytest.importorskip("xarray")
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps(
            qa.DEFAULT_REQUEST
            | {
                "forecast_times": [timestamp],
            }
        )
    )
    monkeypatch.setenv("QA_AURORA_E2E_REQUEST_PATH", str(request_path))
    monkeypatch.delenv("QA_AURORA_REFERENCE_ZARR", raising=False)
    # A missing client also guarantees validation occurs before any HTTP call.
    with pytest.raises(AssertionError, match="whole-hour ISO UTC timestamp"):
        qa.test_aurora1p5_ensemble_service(None, None, "test-token", tmp_path)


@pytest.mark.parametrize(
    "forecast_times",
    [[], ["2024-01-01T00:00:00", "2024-01-01T06:00:00"]],
)
def test_e2e_requires_one_forecast_time_before_network_requests(
    qa, tmp_path, monkeypatch, forecast_times
):
    pytest.importorskip("xarray")
    request_path = tmp_path / "request.json"
    request_path.write_text(
        json.dumps(qa.DEFAULT_REQUEST | {"forecast_times": forecast_times})
    )
    monkeypatch.setenv("QA_AURORA_E2E_REQUEST_PATH", str(request_path))
    monkeypatch.delenv("QA_AURORA_REFERENCE_ZARR", raising=False)

    with pytest.raises(AssertionError, match="forecast_times must contain exactly one"):
        qa.test_aurora1p5_ensemble_service(None, None, "test-token", tmp_path)


@pytest.mark.parametrize("run_id", ["../outside", "absolute", None])
def test_e2e_rejects_invalid_run_id_before_writing_evidence_or_polling(
    qa, tmp_path, monkeypatch, run_id
):
    pytest.importorskip("xarray")
    evidence = tmp_path / "evidence"
    if run_id == "absolute":
        run_id = str(tmp_path / "outside")
    monkeypatch.setenv("QA_AURORA_E2E_ARTIFACT_DIR", str(evidence))
    monkeypatch.delenv("QA_AURORA_E2E_REQUEST_PATH", raising=False)
    monkeypatch.delenv("QA_AURORA_REFERENCE_ZARR", raising=False)
    client = SimpleNamespace(
        base_url="https://example.test",
        get=lambda *_args, **_kwargs: SimpleNamespace(
            raise_for_status=lambda: None, json=lambda: [qa.WORKFLOW_ID]
        ),
    )
    adapter = SimpleNamespace(
        list_workflows_url=lambda: "/workflows",
        parse_list_workflows_response=lambda value: value,
        parse_submit_response=lambda value: value,
    )
    submitted = {"workflow_name": qa.WORKFLOW_ID, "execution_id": run_id}
    monkeypatch.setattr(qa, "_submit_once", lambda *_: submitted)
    monkeypatch.setattr(
        qa, "_wait_for_completion", lambda *_: pytest.fail("must reject before polling")
    )

    with pytest.raises(AssertionError, match="invalid run ID"):
        qa.test_aurora1p5_ensemble_service(client, adapter, "test-token", tmp_path)
    assert not evidence.exists()
    assert not (tmp_path / "outside").exists()


def _reference_pair(request):
    contract = {
        "model_type": "Aurora1p5Ensemble",
        "checkpoint": "ensemble.ckpt",
        "checkpoint_package": "hf://model@revision",
        "output_cadence_hours": 1,
        "perturbation": "none",
        "runtime": {
            "torch": "2.9",
            "earth2studio": "0.19",
            "microsoft-aurora": "1.7",
            "cuda": "12.8",
            "device_name": "NVIDIA H100",
        },
    }
    reference = contract | {"request": request.copy(), "input_sha256": "a" * 64}
    metadata = (
        contract
        | request
        | {
            "data_source": "data_array_file",
            "input_sha256": "a" * 64,
            "seed": 1000,
        }
    )
    return reference, metadata


def test_reference_accepts_matching_provenance(qa, forecast):
    _, request = forecast
    reference, metadata = _reference_pair(request)
    qa._assert_reference_contract(reference, metadata, request)


def test_operational_qa_checks_both_analyses_and_snapshot_hash(qa, forecast):
    _, default_request = forecast
    request = default_request | {"forecast_times": ["2024-01-01T00:00:00"]}
    reference, metadata = _reference_pair(request)
    previous = {"valid_time": "2023-12-31T18:00:00+00:00", "sha256": "b" * 64}
    current = {"valid_time": "2024-01-01T00:00:00+00:00", "sha256": "c" * 64}
    metadata["data_source"] = "operational_snapshot"
    metadata["input_provenance"] = {
        "provider": "fixture",
        "recipe": "aurora1p5-analysis-v1",
        "analyses": [previous, current],
    }
    qa._assert_operational_provenance(metadata, request)
    qa._assert_reference_contract(reference, metadata, request)
    metadata["input_provenance"]["analyses"] = [previous, previous]
    with pytest.raises(AssertionError):
        qa._assert_operational_provenance(metadata, request)


def test_grib_qa_checks_each_source_digest(qa, forecast):
    _, default_request = forecast
    request = default_request | {"forecast_times": ["2024-01-01T00:00:00"]}
    _, metadata = _reference_pair(request)
    files = ["b" * 64, "c" * 64]
    previous = {
        "valid_time": "2023-12-31T18:00:00+00:00",
        "sha256": hashlib.sha256(b"".join(bytes.fromhex(x) for x in files)).hexdigest(),
        "grib_files_sha256": files,
    }
    current = {
        "valid_time": "2024-01-01T00:00:00+00:00",
        "sha256": "d" * 64,
        "grib_files_sha256": ["d" * 64],
    }
    metadata["data_source"] = "operational_snapshot"
    metadata["input_provenance"] = {
        "provider": "test",
        "recipe": "aurora1p5-ecmwf-set-i-grib-v1",
        "analyses": [previous, current],
    }
    qa._assert_grib_provenance(metadata, request)
    previous["grib_files_sha256"].reverse()
    with pytest.raises(AssertionError):
        qa._assert_grib_provenance(metadata, request)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"seed": 2}, "different seed"),
        ({"runtime": {"cuda": "13.0", "device_name": "cpu"}}, "GPU execution"),
    ],
)
def test_endpoint_requires_requested_forecast_and_gpu_without_reference(
    qa, forecast, overrides, error
):
    _, request = forecast
    _, metadata = _reference_pair(request)
    qa._assert_forecast_metadata(metadata, request)
    with pytest.raises(AssertionError, match=error):
        qa._assert_forecast_metadata(metadata | overrides, request)


@pytest.mark.parametrize(
    "fault",
    [
        "live_input",
        "different_input",
        "different_seed",
        "different_request",
        "different_runtime",
        "different_checkpoint",
    ],
)
def test_reference_requires_identical_frozen_inputs_and_request(qa, forecast, fault):
    _, request = forecast
    reference, metadata = _reference_pair(request)
    if fault == "live_input":
        metadata["data_source"] = "arco_era5"
    elif fault == "different_input":
        metadata["input_sha256"] = "b" * 64
    elif fault == "different_seed":
        metadata["seed"] = 2
    elif fault == "different_request":
        reference["request"]["batch_size"] = 2
    elif fault == "different_runtime":
        metadata["runtime"] = metadata["runtime"] | {"torch": "2.8"}
    else:
        metadata["checkpoint_package"] = "hf://model@different_revision"
    with pytest.raises(AssertionError):
        qa._assert_reference_contract(reference, metadata, request)


def test_extract_store_accepts_server_zip_layout_and_rejects_traversal(qa, tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr(
            "zarr.json", json.dumps({"node_type": "group", "zarr_format": 3})
        )
    assert qa._extract_zarr(good, tmp_path / "decoded") == tmp_path / "decoded"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("../outside", "invalid")
    with pytest.raises(AssertionError, match="unsafe archive path"):
        qa._extract_zarr(bad, tmp_path / "bad")
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("fault", [None, "forecast", "coordinate"])
def test_reference_comparison_checks_values_and_exact_coordinates(
    qa, forecast, tmp_path, fault
):
    pytest.importorskip("zarr")
    dataset, _ = forecast
    first = tmp_path / "reference.zarr"
    second = tmp_path / "plugin.zarr"
    dataset.to_zarr(first, consolidated=False)
    changed = dataset.copy(deep=True)
    if fault == "forecast":
        changed["t2m"].values[0, 0, 1, 0, 0] += 1
    elif fault == "coordinate":
        # Far below prediction tolerances, but coordinates must match exactly.
        changed = changed.assign_coords(lon=changed.lon.values + 1e-9)
    changed.to_zarr(second, consolidated=False)
    if fault is None:
        qa._compare_reference(second, first, tmp_path)
        assert json.loads((tmp_path / "parity.json").read_text())["status"] == "passed"
    else:
        with pytest.raises(AssertionError):
            qa._compare_reference(second, first, tmp_path)


@pytest.fixture
def reference_runner():
    path = ROOT / "qa/scripts/run_aurora1p5_reference.py"
    spec = importlib.util.spec_from_file_location("aurora_reference_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("forecast_times", "message"),
    [
        (["2024-01-01T00:00:00", "2024-01-01T06:00:00"], "exactly one timestamp"),
        (["2024-01-01"], "whole-hour ISO UTC timestamp"),
        (["2024-01-01T00:30:00"], "whole-hour ISO UTC timestamp"),
    ],
)
def test_reference_rejects_invalid_initializations_before_capture(
    reference_runner, tmp_path, monkeypatch, capsys, forecast_times, message
):
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"forecast_times": forecast_times}))

    def unexpected_capture(*_args):
        pytest.fail("invalid initialization reached input capture")

    monkeypatch.setattr(reference_runner, "_capture_inputs", unexpected_capture)
    with pytest.raises(SystemExit) as error:
        reference_runner.main(
            [
                "--request",
                str(request),
                "--input-file",
                str(tmp_path / "inputs.nc"),
                "--capture-inputs",
                "--capture-only",
            ]
        )
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_reference_snapshot_captures_all_inputs_and_six_hour_history(
    reference_runner, tmp_path, monkeypatch
):
    xr = pytest.importorskip("xarray")
    calls = []

    class Source:
        def __call__(self, times, variables):
            calls.append((times, variables))
            return xr.DataArray(
                np.zeros((len(times), len(variables), 1, 1), dtype=np.float32),
                dims=("time", "variable", "lat", "lon"),
                coords={
                    "time": times,
                    "variable": variables,
                    "lat": [90.0],
                    "lon": [0.0],
                },
            )

    for name in (
        "earth2studio",
        "earth2studio.data",
        "earth2studio.models",
        "earth2studio.models.px",
        "earth2studio.models.px.aurora1p5",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["earth2studio.data"].ARCO_ERA5 = lambda **_kwargs: Source()
    sys.modules["earth2studio.models.px.aurora1p5"].INPUT_VARIABLES = ["t2m", "sic"]
    request = {
        "forecast_times": ["2024-01-01T00:00:00", "2024-01-01T06:00:00"],
        "output_variables": ["t2m"],
    }
    snapshot = tmp_path / "inputs.nc"
    reference_runner._capture_inputs(request, snapshot)
    expected = np.asarray(
        ["2023-12-31T18:00:00", "2024-01-01T00:00:00", "2024-01-01T06:00:00"],
        dtype="datetime64[ns]",
    )
    np.testing.assert_array_equal(calls[0][0], expected)
    np.testing.assert_array_equal(calls[0][1], ["t2m", "sic"])
    with xr.open_dataarray(snapshot) as inputs:
        np.testing.assert_array_equal(inputs.time, expected)
        np.testing.assert_array_equal(inputs["variable"], ["t2m", "sic"])
        assert inputs.dims == ("time", "variable", "lat", "lon")
    digest = reference_runner._sha256(snapshot)
    with pytest.raises(FileExistsError):
        reference_runner._capture_inputs(request, snapshot)
    assert reference_runner._sha256(snapshot) == digest
