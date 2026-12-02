# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Decode ECMWF Set I operational analyses on Aurora's regular grid."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
import os
from pathlib import Path

import eccodes
import numpy as np
import xarray as xr

import snapshot_builder as contract
from snapshot_builder import InvalidAnalysis


# Set I analysis catalogue and ECMWF's documented GRIB2 migration encodings.
# https://www.ecmwf.int/en/forecasts/datasets/set-i
# https://confluence.ecmwf.int/spaces/MTG2US/pages/554148197/
_PRESSURE_FIELDS = {129: "z", 130: "t", 131: "u", 132: "v", 133: "q"}
_SURFACE_FIELDS = {
    31: "sic",
    39: "swvl1",
    134: "sp",
    137: "tcwv",
    139: "stl1",
    141: "sd",
    151: "msl",
    164: "tcc",
    165: "u10m",
    166: "v10m",
    167: "t2m",
    168: "d2m",
    172: "land_fraction",
    186: "lcc",
    187: "mcc",
    188: "hcc",
    235: "skt",
    228246: "u100m",
    228247: "v100m",
}
_WMO_FIELDS = {
    228141: ("sd", "kg m**-2", 0.001),
    228164: ("tcc", "%", 0.01),
    3073: ("lcc", "%", 0.01),
    3074: ("mcc", "%", 0.01),
    3075: ("hcc", "%", 0.01),
}
_SOIL_FIELDS = {260360: "stl1", 260199: "swvl1"}
_SURFACE_LEVELS = {
    "msl": ("meanSea", 0),
    "t2m": ("heightAboveGround", 2),
    "d2m": ("heightAboveGround", 2),
    "u10m": ("heightAboveGround", 10),
    "v10m": ("heightAboveGround", 10),
    "u100m": ("heightAboveGround", 100),
    "v100m": ("heightAboveGround", 100),
    "tcwv": ("entireAtmosphere", 0),
    "tcc": ("entireAtmosphere", 0),
    "lcc": ("lowCloudLayer", 0),
    "mcc": ("mediumCloudLayer", 800),
    "hcc": ("highCloudLayer", 450),
}
_ECCODES_UNITS = {
    "1": "(0 - 1)",
    "kg kg-1": "kg kg**-1",
    "kg m-2": "kg m**-2",
    "m": "m of water equivalent",
    "m s-1": "m s**-1",
    "m2 s-2": "m**2 s**-2",
    "m3 m-3": "m**3 m**-3",
}


def _field(message: int, edition: int) -> tuple[str, str, float] | None:
    parameter = eccodes.codes_get(message, "paramId")
    level_type = eccodes.codes_get(message, "typeOfLevel")
    level = eccodes.codes_get(message, "level", float)
    location = (level_type, level)

    if parameter in _PRESSURE_FIELDS and level_type in {
        "isobaricInhPa",
        "isobaricInPa",
    }:
        pressure = level / 100 if level_type == "isobaricInPa" else level
        if pressure in contract.PRESSURE_LEVELS:
            name = f"{_PRESSURE_FIELDS[parameter]}{int(pressure)}"
            units = contract.FIELD_UNITS[name]
            return name, _ECCODES_UNITS.get(units, units), 1.0
        return None

    if (
        edition == 2
        and location == ("heightAboveGround", 100)
        and parameter in {131, 132}
    ):
        return f"{_PRESSURE_FIELDS[parameter]}100m", "m s**-1", 1.0

    if edition == 2 and parameter in _SOIL_FIELDS:
        if location == ("soilLayer", 1) and eccodes.codes_get(message, "topLevel") == 0:
            name = _SOIL_FIELDS[parameter]
            units = contract.FIELD_UNITS[name]
            return name, _ECCODES_UNITS.get(units, units), 1.0
        return None

    if edition == 2 and parameter in _WMO_FIELDS:
        name, units, scale = _WMO_FIELDS[parameter]
    else:
        name = _SURFACE_FIELDS.get(parameter)
        if name is None:
            return None
        units = contract.FIELD_UNITS.get(name, "1")
        units, scale = _ECCODES_UNITS.get(units, units), 1.0

    if (
        edition == 1
        and level_type == "depthBelowLandLayer"
        and name in _SOIL_FIELDS.values()
    ):
        if (
            eccodes.codes_get(message, "topLevel"),
            eccodes.codes_get(message, "bottomLevel"),
        ) == (0, 7):
            return name, units, scale
        return None
    expected = _SURFACE_LEVELS.get(name, ("surface", 0))
    if location != expected and (edition != 1 or location != ("surface", 0)):
        return None
    return name, units, scale


def _validate_analysis(message: int, date: int, hour: int) -> int:
    get = eccodes.codes_get
    edition = get(message, "edition")
    if edition not in {1, 2} or get(message, "centre", int) != 98:
        raise InvalidAnalysis("Expected an ECMWF GRIB1 or GRIB2 analysis")
    if (
        get(message, "marsClass") != "od"
        or get(message, "marsStream") != "oper"
        or get(message, "marsType") != "an"
        or get(message, "stepType") != "instant"
        or get(message, "startStep") != 0
        or get(message, "endStep") != 0
    ):
        raise InvalidAnalysis(
            "Expected an instantaneous ECMWF operational analysis at step 0"
        )
    if (
        (get(message, "dataDate"), get(message, "dataTime")) != (date, hour)
        or (get(message, "validityDate"), get(message, "validityTime")) != (date, hour)
        # The dataTime and validityTime keys expose only hours and minutes.
        or (edition == 2 and get(message, "second") != 0)
    ):
        raise InvalidAnalysis(
            "GRIB analysis time does not match the requested UTC validity"
        )
    return edition


def _grid_order(message: int) -> tuple[int, np.ndarray]:
    get = eccodes.codes_get
    lat_count, lon_count = len(contract.MODEL_LAT), len(contract.MODEL_LON)
    if (
        get(message, "gridType") != "regular_ll"
        or get(message, "Ni") != lon_count
        or get(message, "Nj") not in {lat_count, lat_count + 1}
        or get(message, "iDirectionIncrementInDegrees") != 0.25
        or get(message, "jDirectionIncrementInDegrees") != 0.25
        # The regular lat/lon iterator treats alternative rows as ordinary rows.
        or get(message, "scanningMode") & 0x1F
    ):
        raise InvalidAnalysis(
            "GRIB analysis must cover the global regular 0.25-degree model grid with a supported scanning mode"
        )
    rows_in_message = get(message, "Nj")
    size = rows_in_message * lon_count
    if get(message, "numberOfDataPoints") != size:
        raise InvalidAnalysis("GRIB field point count does not match its grid")
    lat = eccodes.codes_get_array(message, "latitudes")
    lon = eccodes.codes_get_array(message, "longitudes") % 360
    rows = (contract.MODEL_LAT[0] - lat) * 4
    columns = lon * 4
    if (
        rows.shape != (size,)
        or columns.shape != (size,)
        or not np.array_equal(rows, np.rint(rows))
        or not np.array_equal(columns, np.rint(columns))
        or np.any((rows < 0) | (rows >= rows_in_message))
        or np.any((columns < 0) | (columns >= lon_count))
    ):
        raise InvalidAnalysis(
            "GRIB analysis has coordinates outside the global 0.25-degree model grid"
        )
    target = rows.astype(np.intp) * lon_count + columns.astype(np.intp)
    if not np.all(np.bincount(target, minlength=size) == 1):
        raise InvalidAnalysis(
            "GRIB analysis has duplicate or missing model grid coordinates"
        )

    order = np.empty(size, dtype=np.intp)
    order[target] = np.arange(size)
    # The provider can include the South Pole row, which Aurora omits.
    return size, order[: lat_count * lon_count]


def _read_values(message: int, size: int, order: np.ndarray) -> np.ndarray:
    values = eccodes.codes_get_values(message)
    if values.shape != (size,):
        raise InvalidAnalysis("GRIB field value count does not match its grid")
    missing_count = eccodes.codes_get(message, "numberOfMissing")
    if eccodes.codes_get(message, "bitmapPresent"):
        missing = eccodes.codes_get_array(message, "bitmap") == 0
        if missing.shape != (size,) or np.count_nonzero(missing) != missing_count:
            raise InvalidAnalysis("GRIB field has an invalid missing-value bitmap")
        if not np.isfinite(values[~missing]).all():
            raise InvalidAnalysis(
                "GRIB field contains non-finite data in a bitmap-valid cell"
            )
        values[missing] = np.nan
    elif missing_count:
        raise InvalidAnalysis("GRIB field contains missing values without a bitmap")
    elif not np.isfinite(values).all():
        raise InvalidAnalysis("GRIB field contains non-finite data without a bitmap")
    return values[order]


def read_set_i_analysis(paths: Sequence[Path], valid_time: datetime) -> xr.DataArray:
    """Read one UTC analysis from one or more files of concatenated GRIB messages."""
    if valid_time.tzinfo is None:
        valid_time = valid_time.replace(tzinfo=UTC)
    else:
        valid_time = valid_time.astimezone(UTC)
    if any(
        (
            valid_time.hour % 6,
            valid_time.minute,
            valid_time.second,
            valid_time.microsecond,
        )
    ):
        raise InvalidAnalysis("Set I analysis validity must be a six-hour UTC cycle")
    date = int(valid_time.strftime("%Y%m%d"))
    hour = int(valid_time.strftime("%H%M"))
    variables = {name: index for index, name in enumerate(contract.INPUT_VARIABLES)}
    shape = (len(contract.MODEL_LAT), len(contract.MODEL_LON))
    data = np.empty((1, len(variables), *shape), dtype=np.float32)
    coords = {
        "time": [np.datetime64(valid_time.replace(tzinfo=None))],
        "variable": list(variables),
        "lat": contract.MODEL_LAT,
        "lon": contract.MODEL_LON,
        "field_units": ("variable", list(contract.FIELD_UNITS.values())),
    }
    seen = set()
    grids = {}
    for path in paths:
        try:
            with path.open("rb") as source:
                length = os.fstat(source.fileno()).st_size
                if length == 0:
                    raise InvalidAnalysis("GRIB delivery is empty")
                offset = 0
                while offset < length:
                    message = eccodes.codes_grib_new_from_file(source)
                    if message is None:
                        raise InvalidAnalysis(
                            "GRIB delivery has trailing or incomplete data"
                        )
                    try:
                        if eccodes.codes_get_message_offset(message) != offset:
                            raise InvalidAnalysis(
                                "GRIB delivery has bytes between messages"
                            )
                        offset += eccodes.codes_get_message_size(message)
                        if offset > length or source.tell() != offset:
                            raise InvalidAnalysis(
                                "GRIB delivery has an incomplete message"
                            )

                        edition = _validate_analysis(message, date, hour)
                        field = _field(message, edition)
                        if field is None:
                            continue
                        name, units, scale = field
                        if name in seen:
                            raise InvalidAnalysis(f"Duplicate GRIB field {name}")
                        if eccodes.codes_get(message, "units") != units:
                            raise InvalidAnalysis(f"Unexpected GRIB units for {name}")
                        if name.startswith(("u", "v")) and eccodes.codes_get(
                            message, "uvRelativeToGrid"
                        ):
                            raise InvalidAnalysis(
                                f"GRIB wind {name} must be earth-relative"
                            )

                        grid = eccodes.codes_get(message, "md5GridSection")
                        if grid not in grids:
                            grids[grid] = _grid_order(message)
                        values = (
                            _read_values(message, *grids[grid]).reshape(shape) * scale
                        )
                        if np.any(np.abs(values) > np.finfo(np.float32).max):
                            raise InvalidAnalysis(
                                f"{name} contains values outside the finite float32 range"
                            )
                        if name == "land_fraction":
                            coords[name] = (("lat", "lon"), values)
                        else:
                            data[0, variables[name]] = values
                        seen.add(name)
                    finally:
                        eccodes.codes_release(message)
        except eccodes.CodesInternalError as exc:
            raise InvalidAnalysis(f"Cannot decode GRIB delivery: {exc}") from exc

    missing = variables.keys() - seen
    if missing:
        raise InvalidAnalysis(
            f"Missing required GRIB fields: {', '.join(sorted(missing))}"
        )
    return xr.DataArray(data, dims=contract.DIMENSIONS, coords=coords)
