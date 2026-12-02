# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for the Aurora 1.5 ensemble workflow plugin."""

from __future__ import annotations

import importlib.util
import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator

from plugin_runtime import get_prepare_workflow
from plugin_sdk import (
    OutputRegistry,
    PrepareContext,
    PrepareDeferred,
    PrepareFailed,
    RawRequest,
)

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "e2s-aurora1p5-ensemble"
TIMES = ["2024-01-01T00:00:00"]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.delenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", raising=False)
    monkeypatch.delenv("PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT", raising=False)
    name = "aurora1p5_ensemble_plugin_under_test"
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / "workflow.py")
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, loaded)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture
def runtime(monkeypatch):
    """Use real CPU RNGs with tiny Earth2Studio stand-ins, without checkpoints."""
    torch = pytest.importorskip("torch")
    calls = SimpleNamespace(
        loads=[],
        data=[],
        runs=[],
        samples=[],
        identities=[],
        snapshots=[],
        closes=[],
        snapshot_dims=("time", "variable", "lat", "lon"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class Model:
        def __init__(self):
            self.device = torch.device("cpu")
            self.seed = None

        def input_coords(self):
            return {
                "time": np.empty(0),
                "lead_time": np.array([-6, 0], dtype="timedelta64[h]"),
                "variable": np.array(["t2m", "sic", "z500"]),
            }

        def output_coords(self, _coords):
            return {"variable": np.array(["t2m", "sic", "z500", "tp1h"])}

        def to(self, device):
            self.device = torch.device(device)
            return self

        def eval(self):
            return self

    class Aurora1p5Ensemble:
        @staticmethod
        def load_default_package():
            return SimpleNamespace()

        @staticmethod
        def load_model(_package):
            model = Model()
            calls.loads.append(model)
            return model

    class ARCO_ERA5:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            calls.data.append(self)

    class DataArrayFile:
        def __init__(self, path, *, chunks):
            import xarray as xr

            assert chunks == {"time": 1}
            self.path = path
            self.da = xr.DataArray(
                np.arange(24).reshape(2, 3, 4, 1), dims=calls.snapshot_dims
            )
            self.da.set_close(lambda: calls.closes.append(path))
            calls.snapshots.append(self)

    class Zero:
        def __call__(self, x, coords):
            calls.identities.append((x, coords))
            return x, coords

    def ensemble(*args, **kwargs):
        signature = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in (
                    "time",
                    "nsteps",
                    "nensemble",
                    "prognostic",
                    "data",
                    "io",
                    "perturbation",
                )
            ]
            + [inspect.Parameter("options", inspect.Parameter.VAR_KEYWORD)]
        )
        bound = signature.bind(*args, **kwargs).arguments
        options = bound.pop("options", {})
        record = dict(bound, **options)
        calls.runs.append(record)
        assert isinstance(record["perturbation"], Zero)
        assert record["prognostic"].seed is None
        # Exercise identity ICs and separate batch draws, catching repeated seeds.
        x, coords = object(), {"ensemble": np.array([0])}
        assert record["perturbation"](x, coords) == (x, coords)
        calls.samples.append(torch.rand(record["nensemble"]).clone())
        return record["io"]

    earth2studio = ModuleType("earth2studio")
    earth2studio.__path__ = []
    models = ModuleType("earth2studio.models")
    models.__path__ = []
    px = ModuleType("earth2studio.models.px")
    px.Aurora1p5Ensemble = Aurora1p5Ensemble
    data = ModuleType("earth2studio.data")
    data.ARCO_ERA5 = ARCO_ERA5
    data.DataArrayFile = DataArrayFile
    perturbation = ModuleType("earth2studio.perturbation")
    perturbation.Zero = Zero
    run = ModuleType("earth2studio.run")
    run.ensemble = ensemble
    earth2studio.run = run
    for name, value in {
        "earth2studio": earth2studio,
        "earth2studio.models": models,
        "earth2studio.models.px": px,
        "earth2studio.data": data,
        "earth2studio.perturbation": perturbation,
        "earth2studio.run": run,
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    return calls, torch


def _invoke(workflow, monkeypatch, tmp_path, *, prefetch_artifacts=None, **kwargs):
    """Exercise normal artifact publication without installing a Zarr backend."""

    class IO:
        def __init__(self, path):
            self.path = Path(path)
            self.path.mkdir(parents=True, exist_ok=True)

        def finalize(self):
            import zarr

            zarr.open_group(self.path, mode="a")
            (self.path / "complete").write_text("flushed", encoding="utf-8")
            return self

    monkeypatch.setattr(workflow, "create_io", IO)
    tmp_path.mkdir(parents=True, exist_ok=True)
    outputs = OutputRegistry(tmp_path)
    result = workflow.execute(
        {
            "run_id": tmp_path.name,
            "outputs": outputs,
            "parameters": {"forecast_times": TIMES, **kwargs},
            "prefetch_artifacts": prefetch_artifacts or [],
        }
    )
    assert result["dataset_path"] == str(tmp_path / "forecast.zarr")
    assert (tmp_path / "forecast.zarr" / "complete").is_file()
    assert outputs.primary_output().path == result["dataset_path"]
    assert [output.name for output in outputs.registered_outputs()] == [
        "forecast_dataset",
        "forecast_metadata.json",
    ]
    return result


def _prepare_operational(module, tmp_path, start=TIMES[0], *, prefetch=True):
    workflow = get_prepare_workflow(module, "e2s-aurora1p5-ensemble")
    return workflow.prepare(
        RawRequest("application/json", "run", {"forecast_times": [start]}),
        PrepareContext(
            "run",
            "e2s-aurora1p5-ensemble",
            tmp_path,
            stage_context={"pipeline": [{"phase": "prefetch"}] if prefetch else []},
        ),
    )


def _publish_snapshot(module, root, start):
    store = module.SnapshotStore(root)
    assert store.request(start).state == "queued"
    with store.claim(start) as claim:
        with claim.staging_path() as staged:
            staged.write_bytes(f"fixture for {start}".encode())
            claim.publish(staged, {"provider": "test", "forecast_time": start})
    return store.request(start).snapshot


def test_operational_prepare_waits_then_pins_verified_artifact(
    module, monkeypatch, tmp_path
):
    root = tmp_path / "snapshots"
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(root))
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareDeferred)
    snapshot = _publish_snapshot(module, root, TIMES[0])
    result = _prepare_operational(module, tmp_path)
    assert result.inputs["_aurora_snapshot"]["sha256"] == snapshot.sha256
    assert result.prefetch_plan == [
        {
            "kind": "file_copy",
            "source_uri": str(snapshot.path),
            "target_artifact_name": module.SNAPSHOT_ARTIFACT,
            "required": True,
            "expected_sha256": snapshot.sha256,
            "expected_size_bytes": snapshot.size_bytes,
        }
    ]


def test_operational_prepare_reports_unavailable_and_requires_prefetch(
    module, monkeypatch, tmp_path
):
    root = tmp_path / "snapshots"
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(root))
    assert isinstance(
        _prepare_operational(module, tmp_path, prefetch=False), PrepareFailed
    )
    assert isinstance(
        _prepare_operational(module, tmp_path, "2024-01-01T03:00:00"), PrepareFailed
    )
    assert isinstance(_prepare_operational(module, tmp_path), PrepareDeferred)
    with module.SnapshotStore(root).claim(TIMES[0]) as claim:
        claim.unavailable("missing accepted sea ice at forecast start")
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareFailed)
    assert "missing accepted sea ice" in result.reason


def test_operational_prepare_expires_if_the_builder_is_offline(
    module, monkeypatch, tmp_path
):
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(tmp_path / "snapshots"))
    monkeypatch.setenv(module.SNAPSHOT_DEADLINE_ENV, "0.000001")
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareFailed)
    assert "by the deadline" in result.reason


def test_operational_prepare_defers_without_fetching_analyses(
    module, monkeypatch, tmp_path
):
    import snapshot_builder

    root = tmp_path / "snapshots"
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(root))
    monkeypatch.setenv(
        module.ANALYSIS_TEMPLATE_ENV, "https://data.example/{cycle:%Y%m%dT%H}.nc"
    )

    def unexpected_fetch(*_args, **_kwargs):
        pytest.fail("prepare contacted the analysis source")

    monkeypatch.setattr(snapshot_builder, "_fetch_analysis", unexpected_fetch)
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareDeferred)
    assert module.SnapshotStore(root).request(TIMES[0]).state == "queued"


def test_operational_prepare_rejects_invalid_source_template(
    module, monkeypatch, tmp_path
):
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(tmp_path / "snapshots"))
    monkeypatch.setenv(module.ANALYSIS_TEMPLATE_ENV, "/shared/{unknown}.nc")
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareFailed)
    assert result.reason == "Analysis location template is invalid"


@pytest.mark.parametrize(
    ("env_attribute", "template"),
    [
        ("ANALYSIS_TEMPLATE_ENV", "/shared/analyses/{cycle:%Y%m%dT%H}.nc"),
        ("GRIB_TEMPLATES_ENV", '["/shared/analyses/{cycle:%Y%m%dT%H}.grib"]'),
    ],
)
def test_operational_template_requires_snapshot_root(
    module, monkeypatch, tmp_path, env_attribute, template
):
    template_env = getattr(module, env_attribute)
    monkeypatch.setenv(template_env, template)
    result = _prepare_operational(module, tmp_path)
    assert isinstance(result, PrepareFailed)
    assert module.SNAPSHOT_ROOT_ENV in result.reason
    assert template_env in result.reason
    with pytest.raises(ValueError, match=module.SNAPSHOT_ROOT_ENV):
        module.WORKFLOW()


def test_operational_execute_reuses_model_and_closes_each_pinned_snapshot(
    module, runtime, monkeypatch, tmp_path
):
    root = tmp_path / "snapshots"
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(root))
    calls, _ = runtime
    workflow = module.WORKFLOW()
    workflow.warmup({"device": "cpu"})
    assert calls.data == calls.snapshots == []
    for idx, start in enumerate([TIMES[0], "2024-01-01T06:00:00"]):
        snapshot = _publish_snapshot(module, root, start)
        prepared = _prepare_operational(module, tmp_path, start)
        artifact = {
            "name": module.SNAPSHOT_ARTIFACT,
            "storage_path": str(snapshot.path),
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        }
        run_dir = tmp_path / f"run-{idx}"
        _invoke(
            workflow,
            monkeypatch,
            run_dir,
            prefetch_artifacts=[artifact],
            **prepared.inputs,
        )
        metadata = json.loads((run_dir / "forecast_metadata.json").read_text())
        assert metadata["data_source"] == "operational_snapshot"
        assert metadata["input_sha256"] == snapshot.sha256
        assert metadata["input_provenance"] == snapshot.provenance
        assert calls.closes[-1] == str(snapshot.path)
        workflow.cleanup_request()
    assert len(calls.loads) == 1
    assert len(calls.closes) == 2
    assert calls.data == []


def test_operational_execution_rejects_missing_or_corrupt_prefetch(
    module, runtime, monkeypatch, tmp_path
):
    root = tmp_path / "snapshots"
    monkeypatch.setenv(module.SNAPSHOT_ROOT_ENV, str(root))
    calls, _ = runtime
    snapshot = _publish_snapshot(module, root, TIMES[0])
    prepared = _prepare_operational(module, tmp_path)
    workflow = module.WORKFLOW()
    with pytest.raises(ValueError, match="not prefetched"):
        _invoke(workflow, monkeypatch, tmp_path / "missing", **prepared.inputs)
    wrong_bytes = tmp_path / "bad-prefetch"
    wrong_bytes.write_bytes(b"wrong")
    artifact = {
        "name": module.SNAPSHOT_ARTIFACT,
        "storage_path": str(wrong_bytes),
        "size_bytes": snapshot.size_bytes,
        "sha256": snapshot.sha256,
    }
    with pytest.raises(ValueError, match="SHA256 verification"):
        _invoke(
            workflow,
            monkeypatch,
            tmp_path / "corrupt",
            prefetch_artifacts=[artifact],
            **prepared.inputs,
        )
    assert calls.runs == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"forecast_times": []},
        {"forecast_times": "2024-01-01T00:00:00"},
        {"forecast_times": ["2024-01-01"]},
        {"forecast_times": ["2024-01-01T00"]},
        {"forecast_times": ["20240101T000000"]},
        {"forecast_times": ["2024-02-30T00:00:00"]},
        {"forecast_times": ["2024-01-01T00:01:00"]},
        {"forecast_times": ["2024-01-01T00:00:01"]},
        {"forecast_times": ["2024-01-01T00:00:00.000001"]},
        {"forecast_times": ["2024-01-01T00:00:00+01:00"]},
        {"forecast_times": [TIMES[0], TIMES[0] + "Z"]},
        {"forecast_times": [TIMES[0], "2024-01-01T06:00:00"]},
        {"nsteps": 0},
        {"nsteps": 337},
        {"nsteps": 1.5},
        {"nsteps": True},
        {"nensemble": 0},
        {"nensemble": False},
        {"batch_size": 0},
        {"batch_size": 3, "nensemble": 2},
        {"batch_size": True},
        {"seed": -1},
        {"seed": 2**63},
        {"seed": True},
        {"output_variables": []},
        {"output_variables": ["t2m", "t2m"]},
        {"output_variables": [""]},
        {"output_variables": [1]},
    ],
)
def test_invalid_request_rejected_before_loading(module, monkeypatch, overrides):
    workflow = module.WORKFLOW()

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("invalid parameters reached model loading")

    monkeypatch.setattr(workflow, "_ensure_runtime_loaded", unexpected_load)
    with pytest.raises(ValueError):
        workflow(object(), **{"forecast_times": TIMES, **overrides})


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"forecast_times": ["2024-02-30T00:00:00"]},
            "Invalid forecast_times datetime",
        ),
        (
            {"forecast_times": ["0001-01-01T00:00:00Z"]},
            "six-hour history",
        ),
        ({"nensemble": 2, "batch_size": 3}, "batch_size must be <= nensemble"),
    ],
)
def test_prepare_returns_terminal_failure_for_invalid_parameters(
    module, tmp_path, overrides, reason
):
    workflow = get_prepare_workflow(module, "e2s-aurora1p5-ensemble")
    result = workflow.prepare(
        RawRequest("application/json", "run", {"forecast_times": TIMES, **overrides}),
        PrepareContext("run", "e2s-aurora1p5-ensemble", tmp_path),
    )
    assert isinstance(result, PrepareFailed)
    assert reason in result.reason


@pytest.mark.parametrize("suffix", ["Z", "+00:00"])
def test_hourly_time_normalized_and_identity_ensemble_used(
    module, runtime, monkeypatch, tmp_path, suffix
):
    calls, _torch = runtime
    workflow = module.WORKFLOW()
    assert calls.loads == [], "plugin construction must not load checkpoints"
    _invoke(
        workflow,
        monkeypatch,
        tmp_path,
        forecast_times=["2024-01-01T01:00:00" + suffix],
        nsteps=12,
        nensemble=3,
        batch_size=1,
        seed=0,
        output_variables=["t2m", "tp1h"],
    )
    run = calls.runs[0]
    assert run["time"] == ["2024-01-01T01:00:00"]
    assert (run["nsteps"], run["nensemble"], run["batch_size"]) == (12, 3, 1)
    assert run["prognostic"] is calls.loads[0]
    assert run["data"] is calls.data[0]
    assert list(run["output_coords"]["variable"]) == ["t2m", "tp1h"]
    assert calls.identities


def test_unknown_output_variable_rejected_before_inference(module, runtime):
    calls, _torch = runtime
    workflow = module.WORKFLOW()
    with pytest.raises(ValueError, match="variable"):
        workflow(object(), forecast_times=TIMES, output_variables=["not_a_field"])
    assert calls.runs == []


def test_seed_zero_repeatability_request_isolation_and_warm_cache(
    module, runtime, monkeypatch, tmp_path
):
    calls, torch = runtime
    workflow = module.WORKFLOW()
    workflow.warmup({"device": "cpu"})
    rng_before = torch.get_rng_state().clone()
    _invoke(workflow, monkeypatch, tmp_path / "first", seed=0)
    assert torch.equal(torch.get_rng_state(), rng_before)
    workflow.cleanup_request()
    _invoke(workflow, monkeypatch, tmp_path / "different", seed=19)
    assert torch.equal(torch.get_rng_state(), rng_before)
    workflow.cleanup_request()
    _invoke(workflow, monkeypatch, tmp_path / "repeat", seed=0)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert torch.equal(calls.samples[0], calls.samples[2])
    assert not torch.equal(calls.samples[0], calls.samples[1])
    assert calls.samples[0][0] != calls.samples[0][1]
    assert len(calls.loads) == len(calls.data) == 1
    expected = torch.rand(2, generator=torch.Generator().manual_seed(0))
    assert torch.equal(calls.samples[0], expected)
    workflow.cleanup()
    workflow.warmup({"device": "cpu"})
    assert len(calls.loads) == len(calls.data) == 2


def test_rng_restored_when_inference_fails(module, runtime, monkeypatch, tmp_path):
    _calls, torch = runtime
    workflow = module.WORKFLOW()
    workflow.warmup({"device": "cpu"})
    before = torch.get_rng_state().clone()

    def fail(*_args, **_kwargs):
        torch.rand(4)
        raise RuntimeError("failed model step")

    monkeypatch.setattr(sys.modules["earth2studio.run"], "ensemble", fail)
    with pytest.raises(RuntimeError, match="failed model step"):
        _invoke(workflow, monkeypatch, tmp_path, seed=0)
    assert torch.equal(torch.get_rng_state(), before)


def test_null_seed_requests_advance_random_stream(
    module, runtime, monkeypatch, tmp_path
):
    calls, torch = runtime
    workflow = module.WORKFLOW()
    workflow.warmup({"device": "cpu"})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        before = torch.get_rng_state().clone()
        _invoke(workflow, monkeypatch, tmp_path / "first", seed=None)
        _invoke(workflow, monkeypatch, tmp_path / "second", seed=None)
        assert not torch.equal(torch.get_rng_state(), before)
        assert not torch.equal(calls.samples[0], calls.samples[1])


def test_deployment_snapshot_uses_frozen_input_and_records_digest(
    module, runtime, monkeypatch, tmp_path
):
    calls, _torch = runtime
    source = tmp_path / "initialization.nc"
    source.write_bytes(b"immutable initialization fixture")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", str(source))
    workflow = module.WORKFLOW()
    # Deployment source selection is captured at workflow construction.
    monkeypatch.delenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE")
    _invoke(workflow, monkeypatch, tmp_path / "forecast")
    assert calls.data == []
    assert len(calls.snapshots) == 1
    assert calls.runs[0]["data"] is calls.snapshots[0]
    assert calls.snapshots[0].path == str(source)
    metadata = json.loads(
        (tmp_path / "forecast" / "forecast_metadata.json").read_text()
    )
    assert metadata["data_source"] == "data_array_file"
    assert metadata["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    workflow.cleanup_request()
    assert calls.closes == []
    workflow.cleanup()
    assert calls.closes == [str(source)]


def test_prepared_snapshot_transposes_dimension_order(
    module, runtime, monkeypatch, tmp_path
):
    calls, _torch = runtime
    calls.snapshot_dims = ("variable", "lat", "lon", "time")
    source = tmp_path / "initialization.nc"
    source.write_bytes(b"immutable initialization fixture")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", str(source))
    workflow = module.WORKFLOW()

    _invoke(workflow, monkeypatch, tmp_path / "forecast")

    actual = calls.runs[0]["data"].da
    assert actual.dims == ("time", "variable", "lat", "lon")
    np.testing.assert_array_equal(
        actual.values, np.arange(24).reshape(2, 3, 4, 1).transpose(3, 0, 1, 2)
    )
    workflow.cleanup()
    assert calls.closes == [str(source)]


def test_retry_keeps_published_dataset_and_its_input_provenance(
    module, runtime, monkeypatch, tmp_path
):
    import zarr

    def write_predictions(
        _times, _steps, _members, _model, data, io, *_args, **_kwargs
    ):
        (io.path / "predictions").write_bytes(Path(data.path).read_bytes())

    monkeypatch.setattr(sys.modules["earth2studio.run"], "ensemble", write_predictions)
    output_dir = tmp_path / "run"
    for label in (b"snapshot A", b"snapshot B"):
        source = tmp_path / f"{label.decode()}.nc"
        source.write_bytes(label)
        monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", str(source))
        workflow = module.WORKFLOW()
        _invoke(workflow, monkeypatch, output_dir)
        workflow.cleanup()

    forecast = output_dir / "forecast.zarr"
    assert (forecast / "predictions").read_bytes() == b"snapshot A"
    metadata = json.loads((output_dir / "forecast_metadata.json").read_text())
    assert metadata["input_sha256"] == hashlib.sha256(b"snapshot A").hexdigest()
    assert zarr.open_group(forecast, mode="r").attrs["forecast_metadata"] == metadata


def test_changed_snapshot_rejected_before_inference(
    module, runtime, monkeypatch, tmp_path
):
    calls, _torch = runtime
    source = tmp_path / "initialization.nc"
    source.write_bytes(b"initial snapshot")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", str(source))
    workflow = module.WORKFLOW()
    workflow.warmup({"device": "cpu"})
    source.write_bytes(b"replaced snapshot")
    output_dir = tmp_path / "forecast"
    with pytest.raises(ValueError, match="(?i)snapshot.*changed"):
        _invoke(workflow, monkeypatch, output_dir)
    assert calls.runs == []
    assert not (output_dir / "forecast.zarr").exists()


def test_snapshot_changed_during_inference_prevents_publication(
    module, runtime, monkeypatch, tmp_path
):
    calls, _torch = runtime
    source = tmp_path / "initialization.nc"
    source.write_bytes(b"initial snapshot")
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_INPUT_FILE", str(source))
    workflow = module.WORKFLOW()
    original = sys.modules["earth2studio.run"].ensemble

    def replace_during_inference(*args, **kwargs):
        result = original(*args, **kwargs)
        source.write_bytes(b"replaced during inference")
        return result

    monkeypatch.setattr(
        sys.modules["earth2studio.run"], "ensemble", replace_during_inference
    )
    output_dir = tmp_path / "forecast"
    with pytest.raises(ValueError, match="(?i)snapshot.*changed"):
        _invoke(workflow, monkeypatch, output_dir)
    assert len(calls.runs) == 1
    assert not (output_dir / "forecast.zarr").exists()


def test_manifest_and_generated_input_fields_agree(module):
    manifest = yaml.safe_load((PLUGIN_DIR / "plugin.yaml").read_text())
    schema = manifest["ingress"]["json_schema_inline"]
    Draft202012Validator.check_schema(schema)
    fields = module.WORKFLOW.input_model.__dataclass_fields__
    assert set(schema["properties"]) == set(fields)
    assert schema["required"] == ["forecast_times"]
    assert manifest["metadata"]["id"] == "e2s-aurora1p5-ensemble"
    assert module.WORKFLOW.name == "aurora1p5_ensemble_workflow"
    example = json.loads((PLUGIN_DIR / "examples" / "default_request.json").read_text())
    validator = Draft202012Validator(schema)
    validator.validate(example)
    for timestamp in (TIMES[0], TIMES[0] + "Z", TIMES[0] + "+00:00"):
        validator.validate({"forecast_times": [timestamp]})
    assert not validator.is_valid({"forecast_times": [TIMES[0], "2024-01-01T06:00:00"]})
    for key in ("model_type", "data_source", "perturbation", "noise_amplitude"):
        assert key not in fields
