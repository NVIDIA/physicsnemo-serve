# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Build requested Aurora snapshots from a configured analysis delivery."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
from urllib.parse import urlsplit

import dask
import numpy as np
import requests
import xarray as xr

from snapshot_store import (
    DEFAULT_SNAPSHOT_DEADLINE_SECONDS,
    SNAPSHOT_DEADLINE_ENV,
    SnapshotStore,
)

LOG = logging.getLogger(__name__)
DIMENSIONS = ("time", "variable", "lat", "lon")
MODEL_LAT = np.linspace(90, -90, 720, endpoint=False)
MODEL_LON = np.linspace(0, 360, 1440, endpoint=False)
PRESSURE_LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
FIELD_UNITS = {
    **{
        f"{name}{level}": units
        for name, units in (
            ("z", "m2 s-2"),
            ("q", "kg kg-1"),
            ("t", "K"),
            ("u", "m s-1"),
            ("v", "m s-1"),
        )
        for level in PRESSURE_LEVELS
    },
    "msl": "Pa",
    "u10m": "m s-1",
    "v10m": "m s-1",
    "t2m": "K",
    "d2m": "K",
    "tcwv": "kg m-2",
    "tcc": "1",
    "u100m": "m s-1",
    "v100m": "m s-1",
    "sp": "Pa",
    "lcc": "1",
    "mcc": "1",
    "hcc": "1",
    "skt": "K",
    "stl1": "K",
    "swvl1": "m3 m-3",
    "sic": "1",
    "sd": "m",
}
INPUT_VARIABLES = tuple(FIELD_UNITS)
RECIPE = "aurora1p5-analysis-v1"
GRIB_RECIPE = "aurora1p5-ecmwf-set-i-grib-v1"
MAX_ANALYSIS_BYTES = 2 * 1024**3
ANALYSIS_TEMPLATE_ENV = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE"
GRIB_TEMPLATES_ENV = "PHYSICSNEMO_SERVE_AURORA_GRIB_TEMPLATES"
ANALYSIS_PROVIDER_ENV = "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_PROVIDER"
DEFAULT_ANALYSIS_PROVIDER = "operator_analysis"
ANALYSIS_SCRATCH_PREFIX = ".aurora-fetch-"
DEADLINE_EXPIRED = "Operational analyses were unavailable by the deadline"


class AnalysisPending(RuntimeError):
    """The configured provider has not made an analysis available."""


class InvalidAnalysis(ValueError):
    """A delivered analysis does not meet the Aurora input contract."""


def _source_templates(netcdf: str | None, grib: str | None) -> str | tuple[str, ...]:
    netcdf = (netcdf or "").strip()
    grib = (grib or "").strip()
    if not grib:
        return netcdf
    if netcdf:
        raise InvalidAnalysis(
            "Configure either the NetCDF template or the GRIB templates"
        )
    try:
        templates = json.loads(grib)
    except ValueError:
        raise InvalidAnalysis(f"{GRIB_TEMPLATES_ENV} must be a JSON array") from None
    if (
        not isinstance(templates, list)
        or not templates
        or any(not isinstance(item, str) or not item.strip() for item in templates)
    ):
        raise InvalidAnalysis(
            f"{GRIB_TEMPLATES_ENV} must be a nonempty array of paths or URLs"
        )
    return tuple(item.strip() for item in templates)


def _analysis_location(template: str, valid_time: datetime) -> str:
    return template.format(
        cycle=valid_time,
        year=valid_time.strftime("%Y"),
        month=valid_time.strftime("%m"),
        day=valid_time.strftime("%d"),
        hour=valid_time.strftime("%H"),
    )


def _analysis_locations(
    templates: tuple[str, ...], times: tuple[datetime, datetime]
) -> list[list[str]]:
    try:
        locations = [
            [_analysis_location(template, valid_time) for template in templates]
            for valid_time in times
        ]
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise InvalidAnalysis("Analysis location template is invalid") from None
    if len(set(locations[0] + locations[1])) != 2 * len(templates):
        raise InvalidAnalysis(
            "Analysis location templates must identify distinct files for both valid times"
        )
    return locations


def _cycle_deliveries(
    template: str | tuple[str, ...], start: datetime
) -> tuple[tuple[datetime, datetime], list[list[str]]]:
    # On a new cycle, the latest analysis usually arrives last.
    try:
        times = (start, start - timedelta(hours=6))
    except OverflowError:
        raise InvalidAnalysis("Forecast time must allow a six-hour history") from None
    templates = template if isinstance(template, tuple) else (template,)
    return times, _analysis_locations(templates, times)


def _check_deadline(expires_at: datetime | None) -> None:
    if expires_at is not None and datetime.now(UTC) >= expires_at:
        raise InvalidAnalysis(DEADLINE_EXPIRED)


@contextmanager
def _network_deadline(expires_at: datetime | None) -> Iterator[None]:
    if expires_at is None:
        yield
        return
    remaining = (expires_at - datetime.now(UTC)).total_seconds()
    if remaining <= 0:
        raise InvalidAnalysis(DEADLINE_EXPIRED)

    def interrupt(_signum, _frame):
        raise InvalidAnalysis(DEADLINE_EXPIRED)

    # The supervised POSIX producer downloads on its main thread. A
    # Requests read timeout only bounds socket inactivity.
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _copy_analysis(
    blocks: Iterable[bytes], destination: Path, expires_at: datetime | None
) -> str:
    digest = hashlib.sha256()
    size = 0
    with destination.open("wb") as output:
        for block in blocks:
            _check_deadline(expires_at)
            size += len(block)
            if size > MAX_ANALYSIS_BYTES:
                raise InvalidAnalysis("Analysis exceeds the maximum delivery size")
            digest.update(block)
            output.write(block)
    if size == 0:
        raise InvalidAnalysis("Analysis delivery is empty")
    return digest.hexdigest()


def _fetch_analysis(
    location: str,
    destination: Path,
    session: requests.Session,
    *,
    expires_at: datetime | None = None,
) -> str:
    _check_deadline(expires_at)
    parsed = urlsplit(location)
    if not parsed.scheme:
        try:
            with Path(location).expanduser().open("rb") as source:
                initial = os.fstat(source.fileno())
                checksum = _copy_analysis(
                    iter(lambda: source.read(1024 * 1024), b""), destination, expires_at
                )
                final = os.fstat(source.fileno())
                if (initial.st_size, initial.st_mtime_ns) != (
                    final.st_size,
                    final.st_mtime_ns,
                ):
                    raise AnalysisPending("Analysis file changed during acquisition")
                return checksum
        except FileNotFoundError:
            raise AnalysisPending("Analysis file is not available yet") from None
    if parsed.scheme != "https" or not parsed.hostname:
        raise InvalidAnalysis(
            "Analysis locations must be filesystem paths or HTTPS URLs"
        )
    try:
        with (
            _network_deadline(expires_at),
            session.get(
                location, stream=True, timeout=(10, 30), allow_redirects=False
            ) as response,
        ):
            status = response.status_code
            if status in {404, 408, 425, 429} or 500 <= status < 600:
                raise AnalysisPending(f"Analysis provider returned HTTP {status}")
            if status != 200:
                raise InvalidAnalysis(f"Analysis provider returned HTTP {status}")
            return _copy_analysis(
                response.iter_content(1024 * 1024), destination, expires_at
            )
    except requests.RequestException:
        _check_deadline(expires_at)
        raise AnalysisPending(
            "Analysis provider could not be reached or read"
        ) from None


def _normalize_frame(frame: xr.DataArray, valid_time: datetime) -> xr.DataArray:
    if set(frame.dims) != set(DIMENSIONS) or any(
        dim not in frame.coords or frame.coords[dim].dims != (dim,)
        for dim in DIMENSIONS
    ):
        raise InvalidAnalysis(
            "Analysis must have time, variable, lat and lon coordinates"
        )
    frame = frame.transpose(*DIMENSIONS)
    times = frame.coords["time"].values
    if (
        times.shape != (1,)
        or not np.issubdtype(times.dtype, np.datetime64)
        or times[0] != np.datetime64(valid_time.replace(tzinfo=None))
    ):
        raise InvalidAnalysis("Analysis time does not match the requested UTC validity")

    names = frame.coords["variable"].values.tolist()
    if len(names) != len(INPUT_VARIABLES) or set(names) != set(INPUT_VARIABLES):
        raise InvalidAnalysis("Analysis must provide each of the 83 Aurora fields once")
    frame = frame.sel(variable=list(INPUT_VARIABLES))
    field_units = frame.coords.get("field_units")
    if (
        field_units is None
        or field_units.dims != ("variable",)
        or field_units.values.tolist() != list(FIELD_UNITS.values())
    ):
        raise InvalidAnalysis("Analysis field_units must match the Aurora input units")

    lat = frame.coords["lat"].values
    lon = frame.coords["lon"].values
    if not all(
        np.issubdtype(values.dtype, np.number) and np.isfinite(values).all()
        for values in (lat, lon)
    ):
        raise InvalidAnalysis("Analysis latitude and longitude must be finite numbers")
    frame = (
        frame.assign_coords(lon=lon % 360).sortby("lon").sortby("lat", ascending=False)
    )
    lat = frame.coords["lat"].values
    extended_lat = np.append(MODEL_LAT, -90.0)
    if not (
        np.array_equal(frame.coords["lon"].values, MODEL_LON)
        and (np.array_equal(lat, MODEL_LAT) or np.array_equal(lat, extended_lat))
    ):
        raise InvalidAnalysis("Analysis must cover the global 0.25-degree model grid")
    return frame.isel(lat=slice(0, len(MODEL_LAT)))


def _validate_fields(frame: xr.DataArray, *, native_grib: bool = False) -> None:
    if frame.dtype.kind not in "iuf":
        raise InvalidAnalysis("Analysis fields must contain numeric values")
    land = frame.coords.get("land_fraction")
    land_fraction = None
    if land is not None:
        if set(land.dims) != {"lat", "lon"}:
            raise InvalidAnalysis(
                "land_fraction must be a latitude/longitude coordinate"
            )
        land_fraction = land.transpose("lat", "lon").values
        if (
            land_fraction.dtype.kind not in "biuf"
            or not np.isfinite(land_fraction).all()
            or np.any((land_fraction < 0) | (land_fraction > 1))
        ):
            raise InvalidAnalysis("land_fraction must be finite and lie in [0, 1]")

    for name in INPUT_VARIABLES:
        values = frame.sel(variable=name).isel(time=0).values
        if np.isinf(values).any() or np.any(abs(values) > np.finfo(np.float32).max):
            raise InvalidAnalysis(
                f"{name} contains values outside the finite float32 range"
            )
        missing = np.isnan(values)
        if missing.any():
            allowed = None
            if land_fraction is not None:
                if name == "sic":
                    # Native IFS includes coastal cells in its sea-ice bitmap.
                    allowed = land_fraction > 0 if native_grib else land_fraction == 1
                elif name in {"stl1", "swvl1"}:
                    allowed = land_fraction == 0
            if allowed is None or np.any(missing & ~allowed) or missing.all():
                raise InvalidAnalysis(
                    f"{name} has missing data outside its allowed mask"
                )
        if name in {"sic", "tcc", "lcc", "mcc", "hcc", "swvl1"} and np.any(
            (values < 0) | (values > 1)
        ):
            raise InvalidAnalysis(f"{name} must be a fraction in [0, 1]")
        if name in {"sd", "tcwv"} and np.any(values < 0):
            raise InvalidAnalysis(f"{name} contains negative values")
        is_temperature = name in {"t2m", "d2m", "skt", "stl1"} or (
            name.startswith("t") and name[1:].isdigit()
        )
        if (is_temperature or name in {"msl", "sp"}) and np.any(values <= 0):
            raise InvalidAnalysis(f"{name} must use positive absolute units")


def build_snapshot(
    forecast_time: str,
    template: str | tuple[str, ...],
    provider: str,
    destination: Path,
    session: requests.Session,
    *,
    expires_at: datetime | None = None,
) -> dict:
    start = datetime.fromisoformat(forecast_time).replace(tzinfo=UTC)
    times, locations = _cycle_deliveries(template, start)
    use_grib = isinstance(template, tuple)

    provenance = []
    with ExitStack() as cleanup:
        scratch = Path(
            cleanup.enter_context(
                tempfile.TemporaryDirectory(
                    prefix=ANALYSIS_SCRATCH_PREFIX, dir=destination.parent
                )
            )
        )
        frames = []
        for index, (valid_time, delivery) in enumerate(
            zip(times, locations, strict=True)
        ):
            suffix = "grib" if use_grib else "nc"
            paths = [
                scratch / f"{index}-{part}.{suffix}" for part in range(len(delivery))
            ]
            hashes = [
                _fetch_analysis(location, path, session, expires_at=expires_at)
                for location, path in zip(delivery, paths, strict=True)
            ]
            _check_deadline(expires_at)
            try:
                if use_grib:
                    from analysis_grib import read_set_i_analysis

                    analysis = read_set_i_analysis(paths, valid_time)
                else:
                    analysis = cleanup.enter_context(
                        xr.open_dataarray(paths[0], chunks={"variable": 1})
                    )
                frame = _normalize_frame(analysis, valid_time)
                _validate_fields(frame, native_grib=use_grib)
            except (OSError, TypeError, ValueError) as exc:
                raise InvalidAnalysis(
                    f"{valid_time.isoformat()} analysis: {exc}"
                ) from exc
            frame = frame.reset_coords(drop=True).astype("float32")
            frame.attrs = {}
            frames.append(frame)
            digest = hashes[0]
            if len(hashes) > 1:
                digest = hashlib.sha256(
                    b"".join(bytes.fromhex(value) for value in hashes)
                ).hexdigest()
            receipt = {"valid_time": valid_time.isoformat(), "sha256": digest}
            if use_grib:
                receipt["grib_files_sha256"] = hashes
            provenance.append(receipt)
        _check_deadline(expires_at)
        combined = xr.concat(frames[::-1], dim="time", join="exact")
        combined.name = "aurora_inputs"
        with dask.config.set(scheduler="synchronous"):
            combined.to_netcdf(
                destination,
                engine="netcdf4",
                encoding={
                    "time": {"units": "hours since 1970-01-01", "dtype": "int64"}
                },
            )
    return {
        "provider": provider,
        "recipe": GRIB_RECIPE if use_grib else RECIPE,
        "analyses": provenance[::-1],
    }


def try_build_cycle(
    store: SnapshotStore,
    forecast_time: str,
    template: str | tuple[str, ...],
    provider: str,
    deadline: timedelta,
    session: requests.Session,
) -> None:
    """Attempt the requested cycle once under a nonblocking builder lease."""
    with store.claim(forecast_time) as claim:
        if claim is None:
            return
        cycle = claim.request.forecast_time
        expires = claim.request.requested_at + deadline
        try:
            with claim.staging_path() as destination:
                # A stopped producer releases its lease before another starts.
                for abandoned in destination.parent.glob(f"{ANALYSIS_SCRATCH_PREFIX}*"):
                    shutil.rmtree(abandoned)
                _check_deadline(expires)
                provenance = build_snapshot(
                    cycle, template, provider, destination, session, expires_at=expires
                )
                _check_deadline(expires)
                snapshot = claim.publish(destination, provenance)
            LOG.info("Published Aurora snapshot for %s (%s)", cycle, snapshot.sha256)
        except AnalysisPending as exc:
            LOG.info("Aurora snapshot for %s pending: %s", cycle, exc)
        except InvalidAnalysis as exc:
            claim.unavailable(str(exc))
            LOG.warning("Rejected Aurora analysis for %s: %s", cycle, exc)
        except OSError as exc:
            LOG.warning("Aurora snapshot build for %s interrupted: %s", cycle, exc)


def validate_configured_source(forecast_time: str) -> None:
    """Validate deployment templates without accessing their deliveries."""
    template = _source_templates(
        os.environ.get(ANALYSIS_TEMPLATE_ENV), os.environ.get(GRIB_TEMPLATES_ENV)
    )
    if template:
        _cycle_deliveries(
            template, datetime.fromisoformat(forecast_time).replace(tzinfo=UTC)
        )


def process_pending(
    store: SnapshotStore,
    template: str | tuple[str, ...],
    provider: str,
    deadline: timedelta,
    session: requests.Session,
) -> None:
    """Scan pending cycles, skipping those leased by another producer."""
    for request in store.pending():
        try_build_cycle(
            store, request.forecast_time, template, provider, deadline, session
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-root",
        type=Path,
    )
    parser.add_argument(
        "--analysis-template",
        default=os.environ.get(ANALYSIS_TEMPLATE_ENV),
    )
    parser.add_argument(
        "--grib-templates",
        default=os.environ.get(GRIB_TEMPLATES_ENV),
        help="JSON array of ECMWF Set I analysis file templates",
    )
    parser.add_argument(
        "--provider",
        default=os.environ.get(ANALYSIS_PROVIDER_ENV, DEFAULT_ANALYSIS_PROVIDER),
    )
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=os.environ.get(
            SNAPSHOT_DEADLINE_ENV, DEFAULT_SNAPSHOT_DEADLINE_SECONDS
        ),
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=os.environ.get("PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_POLL_SECONDS", "15"),
    )
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if args.snapshot_root is None:
        snapshot_root_env = "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT"
        root = os.environ.get(snapshot_root_env, "").strip()
        if root:
            args.snapshot_root = Path(root)
            if not args.snapshot_root.is_absolute():
                parser.error(f"{snapshot_root_env} must be an absolute path")
    try:
        template = _source_templates(args.analysis_template, args.grib_templates)
    except InvalidAnalysis as exc:
        parser.error(str(exc))
    if args.snapshot_root is None or not template:
        parser.error("Snapshot root and analysis source are required")
    provider = args.provider.strip() or DEFAULT_ANALYSIS_PROVIDER
    if not all(
        math.isfinite(seconds) and seconds > 0
        for seconds in (args.poll_seconds, args.deadline_seconds)
    ):
        parser.error("Poll interval and deadline must be finite and positive")
    try:
        deadline = timedelta(seconds=args.deadline_seconds)
        _cycle_deliveries(template, datetime(2000, 1, 2, 6, tzinfo=UTC))
    except (IndexError, KeyError, ValueError, OverflowError) as exc:
        parser.error(f"Invalid snapshot builder configuration: {exc}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    store = SnapshotStore(args.snapshot_root)
    with requests.Session() as session:
        while True:
            process_pending(store, template, provider, deadline, session)
            if args.once:
                return 0
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
