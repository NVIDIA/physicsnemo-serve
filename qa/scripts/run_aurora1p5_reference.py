#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run upstream Earth2Studio independently of the plugin, using frozen inputs."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re


DEFAULTS = {
    "nsteps": 12,
    "nensemble": 2,
    "batch_size": 1,
    "seed": 1000,
    "output_variables": None,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _capture_inputs(parameters: dict, destination: Path) -> None:
    import numpy as np
    from earth2studio.data import ARCO_ERA5
    from earth2studio.models.px.aurora1p5 import INPUT_VARIABLES

    if destination.exists():
        raise FileExistsError(f"refusing to overwrite input snapshot: {destination}")
    times = np.asarray(parameters["forecast_times"], dtype="datetime64[ns]")
    history = np.unique(np.concatenate([times - np.timedelta64(6, "h"), times]))
    inputs = ARCO_ERA5(cache=False, verbose=False)(history, np.asarray(INPUT_VARIABLES))
    inputs = inputs.transpose("time", "variable", "lat", "lon").load()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial.nc")
    try:
        inputs.to_netcdf(temporary)
        temporary.replace(destination)
    finally:
        inputs.close()
        temporary.unlink(missing_ok=True)


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--input-file", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capture-inputs", action="store_true")
    parser.add_argument("--capture-only", action="store_true")
    arguments = parser.parse_args(argv)
    parameters = DEFAULTS | json.loads(arguments.request.read_text())
    forecast_times = parameters.get("forecast_times")
    if not isinstance(forecast_times, list) or len(forecast_times) != 1:
        parser.error("forecast_times must contain exactly one timestamp")
    timestamp = forecast_times[0]
    if (
        not isinstance(timestamp, str)
        or re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00:00(?:Z|\+00:00)?", timestamp)
        is None
    ):
        parser.error("forecast_times must contain a whole-hour ISO UTC timestamp")
    try:
        stamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        parser.error(str(exc))
    parameters["forecast_times"] = [stamp.replace(tzinfo=None).isoformat()]
    if parameters["seed"] is None:
        parser.error("reference parity requires a fixed seed")
    if arguments.capture_only and not arguments.capture_inputs:
        parser.error("--capture-only requires --capture-inputs")
    if not arguments.capture_only and arguments.output is None:
        parser.error("--output is required unless --capture-only is used")
    if arguments.output is not None and arguments.output.exists():
        raise FileExistsError(f"refusing to overwrite reference: {arguments.output}")
    snapshot = arguments.input_file.resolve()
    if arguments.capture_inputs:
        _capture_inputs(parameters, snapshot)
    input_sha256 = _sha256(snapshot)
    if arguments.capture_only:
        print(json.dumps({"input_file": str(snapshot), "input_sha256": input_sha256}))
        return 0

    import numpy as np
    import torch
    import zarr
    from earth2studio import run
    from earth2studio.data import DataArrayFile
    from earth2studio.io import ZarrBackend
    from earth2studio.models.px import Aurora1p5Ensemble
    from earth2studio.perturbation import Zero

    device = torch.device(arguments.device)
    package = Aurora1p5Ensemble.load_default_package()
    model = Aurora1p5Ensemble.load_model(package).eval().to(device)
    model.seed = None  # Iterator resets must not repeat the RNG stream per batch.
    source = DataArrayFile(str(snapshot), chunks={"time": 1})
    output_path = arguments.output.resolve()
    output_coords = OrderedDict()
    if parameters["output_variables"] is not None:
        output_coords["variable"] = np.asarray(parameters["output_variables"])
    devices = [device] if device.type == "cuda" else []
    with source.da as input_array:
        source.da = input_array.transpose("time", "variable", "lat", "lon")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        io = ZarrBackend(
            str(output_path),
            chunks={"ensemble": 1, "time": 1, "lead_time": 1},
            backend_kwargs={"overwrite": False, "zarr_format": 3},
        )
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(parameters["seed"])
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(parameters["seed"])
            run.ensemble(
                parameters["forecast_times"],
                parameters["nsteps"],
                parameters["nensemble"],
                model,
                source,
                io,
                Zero(),
                batch_size=parameters["batch_size"],
                output_coords=output_coords,
                device=device,
            )
        zarr.consolidate_metadata(str(output_path))
    assert _sha256(snapshot) == input_sha256, (
        "input snapshot changed during reference run"
    )
    manifest = {
        "request": parameters,
        "input_sha256": input_sha256,
        "input_file": str(snapshot),
        "model_type": "Aurora1p5Ensemble",
        "checkpoint": "aurora-0.25-v1.5-ensemble.ckpt",
        "checkpoint_package": str(getattr(package, "root", "unknown")),
        "output_cadence_hours": 1,
        "perturbation": "none",
        "runtime": {
            "earth2studio": _package_version("earth2studio"),
            "torch": torch.__version__,
            "microsoft-aurora": _package_version("microsoft-aurora"),
            "cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(device) if devices else "cpu",
        },
    }
    Path(str(output_path) + ".reference.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"output": str(output_path), "input_sha256": input_sha256}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
