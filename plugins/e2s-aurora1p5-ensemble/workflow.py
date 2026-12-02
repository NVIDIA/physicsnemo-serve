# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from e2s_workflow import Earth2Workflow, _selected_zarr_backend
from plugin_sdk import (
    ExecutionContext,
    PrepareContext,
    PrepareDeferred,
    PrepareFailed,
    PrepareResult,
    RawRequest,
)

PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, PLUGIN_ROOT)

from snapshot_store import (  # noqa: E402
    DEFAULT_SNAPSHOT_DEADLINE_SECONDS,
    SNAPSHOT_DEADLINE_ENV,
    SnapshotStore,
)

if TYPE_CHECKING:
    from earth2studio.io import IOBackend

INPUT_FILE_ENV = "PHYSICSNEMO_SERVE_AURORA_INPUT_FILE"
SNAPSHOT_ROOT_ENV = "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT"
ANALYSIS_TEMPLATE_ENV = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE"
GRIB_TEMPLATES_ENV = "PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES"
INPUT_DIMENSIONS = ("time", "variable", "lat", "lon")
SNAPSHOT_ARTIFACT = "aurora_initial_conditions"
_ACTIVE_SNAPSHOT: ContextVar[dict[str, Any] | None] = ContextVar(
    "aurora_operational_snapshot", default=None
)


def _sha256_file(path: str) -> str:
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _installed_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "unknown"


def _configured_snapshot_root() -> Path | None:
    value = os.environ.get(SNAPSHOT_ROOT_ENV, "").strip()
    if not value:
        for variable in (ANALYSIS_TEMPLATE_ENV, GRIB_TEMPLATES_ENV):
            if os.environ.get(variable, "").strip():
                raise ValueError(f"{variable} requires {SNAPSHOT_ROOT_ENV}")
        return None
    root = Path(value)
    if not root.is_absolute():
        raise ValueError(f"{SNAPSHOT_ROOT_ENV} must be an absolute path")
    if os.environ.get(INPUT_FILE_ENV, "").strip():
        raise ValueError(
            f"Configure only one of {SNAPSHOT_ROOT_ENV} and {INPUT_FILE_ENV}"
        )
    return root


def _open_prepared_inputs(path: str):
    from earth2studio.data import DataArrayFile

    data = DataArrayFile(path, chunks={"time": 1})
    source = data.da
    if source.dims != INPUT_DIMENSIONS:
        try:
            data.da = source.transpose(*INPUT_DIMENSIONS)
        except ValueError as exc:
            source.close()
            raise ValueError(
                "Prepared input must have time, variable, lat, and lon dimensions"
            ) from exc
        data.da.set_close(source.close)
    return data


def prepare_model_cache(_ctx: dict[str, Any]) -> dict[str, list[str]]:
    from earth2studio.models.px import Aurora1p5Ensemble

    Aurora1p5Ensemble.load_model(Aurora1p5Ensemble.load_default_package())
    return {"model_names": ["Aurora1p5Ensemble"]}


def _validate_parameters(
    forecast_times: list[str],
    nsteps: int,
    nensemble: int,
    batch_size: int,
    seed: int | None,
    output_variables: list[str] | None,
) -> list[str]:
    for name, value in (
        ("nsteps", nsteps),
        ("nensemble", nensemble),
        ("batch_size", batch_size),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if nsteps > 336:
        raise ValueError("nsteps must be <= 336 (14 days of hourly output)")
    if batch_size > nensemble:
        raise ValueError("batch_size must be <= nensemble")
    if seed is not None and (type(seed) is not int or not 0 <= seed <= 2**63 - 1):
        raise ValueError("seed must be null or an integer between 0 and 2**63 - 1")
    if not isinstance(forecast_times, list) or len(forecast_times) != 1:
        raise ValueError("forecast_times must contain exactly one timestamp")
    value = forecast_times[0]
    if (
        not isinstance(value, str)
        or re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00:00(?:Z|\+00:00)?", value) is None
    ):
        raise ValueError("forecast_times must contain a whole-hour ISO UTC timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00")).replace(
            tzinfo=None
        )
    except ValueError as exc:
        raise ValueError(f"Invalid forecast_times datetime: {value}") from exc
    if timestamp < datetime.min + timedelta(hours=6):
        raise ValueError("forecast_times must allow a six-hour history")
    if output_variables is not None:
        if (
            not isinstance(output_variables, list)
            or not output_variables
            or any(not isinstance(v, str) or not v for v in output_variables)
            or len(set(output_variables)) != len(output_variables)
        ):
            raise ValueError(
                "output_variables must be null or a nonempty list of unique names"
            )
    return [timestamp.isoformat()]


class Aurora1p5EnsembleWorkflow(Earth2Workflow):
    """Hourly Aurora ensemble using existing Earth2Studio data sources and runner.

    ARCO ERA5 is the default. A fixed immutable file supports replay. An
    operational snapshot store can select validated inputs for each run.
    """

    name = "aurora1p5_ensemble_workflow"
    description = "Earth2Studio Aurora 1.5 stochastic ensemble with hourly output"
    cache_scope = "process"
    model_cache_names = ["Aurora1p5Ensemble"]
    cache_preserve_attributes = ("_package", "_model", "_data")

    def __init__(self) -> None:
        super().__init__()
        self._package: Any = None
        self._model: Any = None
        self._data: Any = None
        self._input_file = os.environ.get(INPUT_FILE_ENV, "").strip()
        self._input_sha256: str | None = None
        self._snapshot_root = _configured_snapshot_root()

    def _ensure_runtime_loaded(self) -> tuple[Any, Any, Any]:
        from earth2studio.models.px import Aurora1p5Ensemble

        if self._model is None:
            self._package = Aurora1p5Ensemble.load_default_package()
            self._model = Aurora1p5Ensemble.load_model(self._package).eval()
        if self._data is None and self._snapshot_root is None:
            if self._input_file:
                self._input_sha256 = _sha256_file(self._input_file)
                self._data = _open_prepared_inputs(self._input_file)
            else:
                from earth2studio.data import ARCO_ERA5

                self._data = ARCO_ERA5()
        return self._package, self._model, self._data

    def _check_input_file(self) -> None:
        if self._input_file and _sha256_file(self._input_file) != self._input_sha256:
            raise ValueError(
                "Input snapshot changed; restart the worker with an immutable file"
            )

    def prepare(
        self, request: RawRequest, ctx: PrepareContext
    ) -> PrepareResult | PrepareDeferred | PrepareFailed:
        prepared = super().prepare(request, ctx)
        parameters = dict(prepared.inputs)
        try:
            parameters["forecast_times"] = _validate_parameters(**parameters)
            root = _configured_snapshot_root()
        except ValueError as exc:
            return PrepareFailed(str(exc))
        if root is None or ctx.stage_context.get("resource_profile_probe") is True:
            return replace(prepared, inputs=parameters)
        if not any(
            stage.get("phase") == "prefetch"
            for stage in ctx.stage_context.get("pipeline", [])
        ):
            return PrepareFailed(
                "Aurora operational snapshots require the prefetch stage"
            )
        forecast_time = parameters["forecast_times"][0]
        if datetime.fromisoformat(forecast_time).hour % 6:
            return PrepareFailed(
                "Aurora operational forecast starts must be 00, 06, 12, or 18 UTC"
            )
        store = SnapshotStore(root)
        request_status = store.request(forecast_time)
        if request_status.state == "queued":
            try:
                deadline = timedelta(
                    seconds=float(
                        os.environ.get(
                            SNAPSHOT_DEADLINE_ENV, DEFAULT_SNAPSHOT_DEADLINE_SECONDS
                        )
                    )
                )
            except (ValueError, OverflowError):
                return PrepareFailed(
                    f"{SNAPSHOT_DEADLINE_ENV} must be finite and positive"
                )
            if deadline <= timedelta(0):
                return PrepareFailed(
                    f"{SNAPSHOT_DEADLINE_ENV} must be finite and positive"
                )
            if datetime.now(UTC) - request_status.requested_at >= deadline:
                return PrepareFailed(
                    f"Aurora inputs unavailable for {forecast_time}Z by the deadline"
                )
            if any(
                os.environ.get(variable, "").strip()
                for variable in (ANALYSIS_TEMPLATE_ENV, GRIB_TEMPLATES_ENV)
            ):
                from snapshot_builder import InvalidAnalysis, validate_configured_source

                try:
                    validate_configured_source(forecast_time)
                except InvalidAnalysis as exc:
                    return PrepareFailed(str(exc))
            return PrepareDeferred(
                f"Waiting for Aurora initialization at {forecast_time}Z"
            )
        if request_status.state == "unavailable":
            return PrepareFailed(
                f"Aurora inputs unavailable for {forecast_time}Z: {request_status.reason}"
            )
        snapshot = request_status.snapshot
        if snapshot is None:
            raise RuntimeError("Ready Aurora snapshot has no manifest")
        parameters["_aurora_snapshot"] = {
            "forecast_time": snapshot.forecast_time,
            "sha256": snapshot.sha256,
            "size_bytes": snapshot.size_bytes,
            "provenance": snapshot.provenance,
        }
        return replace(
            prepared,
            inputs=parameters,
            prefetch_plan=[
                {
                    "kind": "file_copy",
                    "source_uri": str(snapshot.path),
                    "target_artifact_name": SNAPSHOT_ARTIFACT,
                    "required": True,
                    "expected_sha256": snapshot.sha256,
                    "expected_size_bytes": snapshot.size_bytes,
                }
            ],
        )

    def execute(self, ctx: dict[str, Any]) -> dict[str, Any]:
        if self._snapshot_root is None:
            return super().execute(ctx)
        parameters = dict(ctx["parameters"])
        snapshot = parameters.pop("_aurora_snapshot", None)
        if not isinstance(snapshot, dict) or parameters.get("forecast_times") != [
            snapshot.get("forecast_time")
        ]:
            raise ValueError(
                "Aurora operational request is missing its pinned snapshot"
            )
        artifacts = [
            artifact
            for artifact in ctx.get("prefetch_artifacts", [])
            if artifact.get("name") == SNAPSHOT_ARTIFACT
        ]
        if len(artifacts) != 1:
            raise ValueError("Aurora operational snapshot was not prefetched")
        artifact = artifacts[0]
        if (
            artifact.get("sha256") != snapshot["sha256"]
            or artifact.get("size_bytes") != snapshot["size_bytes"]
        ):
            raise ValueError(
                "Prefetched Aurora snapshot does not match the pinned input"
            )
        active = {**snapshot, "path": artifact["storage_path"]}
        token = _ACTIVE_SNAPSHOT.set(active)
        try:
            return super().execute({**ctx, "parameters": parameters})
        finally:
            _ACTIVE_SNAPSHOT.reset(token)

    @contextmanager
    def _forecast_inputs(self, cached_data: Any):
        if self._snapshot_root is None:
            self._check_input_file()
            yield (
                cached_data,
                {
                    "data_source": "data_array_file"
                    if self._input_file
                    else "arco_era5",
                    "input_sha256": self._input_sha256,
                },
            )
            self._check_input_file()
            return

        snapshot = _ACTIVE_SNAPSHOT.get()
        if snapshot is None:
            raise ValueError("Aurora operational inference requires a pinned snapshot")
        path, digest = snapshot["path"], snapshot["sha256"]
        if _sha256_file(path) != digest:
            raise ValueError("Prefetched Aurora snapshot failed SHA256 verification")
        data = _open_prepared_inputs(path)
        try:
            yield (
                data,
                {
                    "data_source": "operational_snapshot",
                    "input_sha256": digest,
                    "input_provenance": snapshot["provenance"],
                },
            )
            if _sha256_file(path) != digest:
                raise ValueError("Prefetched Aurora snapshot changed during inference")
        finally:
            data.da.close()

    def warmup(self, _ctx: dict[str, Any]) -> dict[str, list[str]]:
        self._ensure_runtime_loaded()
        return {"model_names": self.model_cache_names}

    def create_io(self, dataset_path: str):
        kwargs: dict[str, Any] = {
            "chunks": {"ensemble": 1, "time": 1, "lead_time": 1},
            "backend_kwargs": {"overwrite": True},
        }
        if _selected_zarr_backend() != "python":
            kwargs["default_parallel_coord_names"] = ["ensemble", "time", "lead_time"]
        return self.create_zarr_io(dataset_path, **kwargs)

    def __call__(
        self,
        io: IOBackend,
        forecast_times: list[str],
        nsteps: int = 12,
        nensemble: int = 2,
        batch_size: int = 1,
        seed: int | None = 1000,
        output_variables: list[str] | None = None,
    ) -> None:
        forecast_times = _validate_parameters(
            forecast_times, nsteps, nensemble, batch_size, seed, output_variables
        )
        import numpy as np
        import torch
        import zarr
        from earth2studio import run
        from earth2studio.perturbation import Zero

        _package, model, cached_data = self._ensure_runtime_loaded()
        output_coords: OrderedDict = OrderedDict()
        if output_variables is not None:
            available = model.output_coords(model.input_coords())["variable"]
            unknown = sorted(set(output_variables) - set(available))
            if unknown:
                raise ValueError(f"Unknown output_variables: {unknown}")
            output_coords["variable"] = np.asarray(output_variables)

        # The iterator resets its noise cache for each batch. Keep its seed unset
        # so the request's RNG stream advances instead of repeating batch members.
        model.seed = None
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rng_context = (
            torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])
            if seed is not None
            else nullcontext()
        )
        with self._forecast_inputs(cached_data) as (data, input_metadata), rng_context:
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            run.ensemble(
                forecast_times,
                nsteps,
                nensemble,
                model,
                data,
                io,
                Zero(),
                batch_size=batch_size,
                output_coords=output_coords,
                device=device,
            )

        metadata = {
            "forecast_times": forecast_times,
            "nsteps": nsteps,
            "nensemble": nensemble,
            "batch_size": batch_size,
            "seed": seed,
            "output_variables": output_variables,
            "model_type": "Aurora1p5Ensemble",
            "checkpoint": "aurora-0.25-v1.5-ensemble.ckpt",
            "checkpoint_package": str(getattr(_package, "root", "unknown")),
            "output_cadence_hours": 1,
            "perturbation": "none",
            **input_metadata,
            "runtime": {
                "earth2studio": _installed_version("earth2studio"),
                "torch": str(torch.__version__),
                "microsoft-aurora": _installed_version("microsoft-aurora"),
                "cuda": torch.version.cuda,
                "device_name": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
            },
        }
        # Flush before updating the staged root. Promotion keeps the forecast
        # and its provenance together when two attempts produce the same run.
        self.finalize_zarr_output(io)
        root = zarr.open_group(self.output_dataset_path, mode="r+")
        root.attrs["forecast_metadata"] = metadata

    def run(self, inputs: Any, ctx: ExecutionContext) -> dict[str, Any]:
        import zarr

        result = super().run(inputs, ctx)
        root = zarr.open_group(result["dataset_path"], mode="r")
        metadata = root.attrs["forecast_metadata"]
        metadata_path = ctx.run_dir / "forecast_metadata.json"
        temporary = metadata_path.with_name(f".{metadata_path.name}.{uuid4().hex}")
        try:
            temporary.write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            temporary.replace(metadata_path)
        finally:
            temporary.unlink(missing_ok=True)
        return result

    def cleanup(self) -> None:
        # Package HTTP clients may be shared by Earth2Studio's cache.
        self._clear_attributes("_package")
        try:
            if self._data is not None and self._input_file:
                self._data.da.close()
            super().cleanup()
        finally:
            self._release_models(self._model)
            self._clear_attributes("_model", "_data")
            self._cleanup_torch_runtime()


WORKFLOW = Aurora1p5EnsembleWorkflow
