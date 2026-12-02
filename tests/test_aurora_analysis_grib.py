# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime, timedelta
import importlib
from pathlib import Path
import struct

import numpy as np
import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "e2s-aurora1p5-ensemble"
CYCLE = datetime(2026, 11, 19, 0, tzinfo=UTC)
LAT = np.array([90.0, 89.75])
LON = np.array([0.0, 0.25, 0.5])

SURFACE = {
    "msl": (151, 101000.0),
    "u10m": (165, -2.0),
    "v10m": (166, 3.0),
    "t2m": (167, 274.0),
    "d2m": (168, 272.0),
    "tcwv": (137, 20.0),
    "tcc": (164, 0.75),
    "u100m": (228246, -4.0),
    "v100m": (228247, 5.0),
    "sp": (134, 100000.0),
    "lcc": (186, 0.5),
    "mcc": (187, 0.25),
    "hcc": (188, 0.125),
    "skt": (235, 275.0),
    "stl1": (139, 276.0),
    "swvl1": (39, 0.2),
    "sic": (31, 0.375),
    "sd": (141, 0.125),
    "land_fraction": (172, 0.0),
}
GRIB2 = {
    "tcc": (228164, "entireAtmosphere", 0, 100),
    "lcc": (3073, "lowCloudLayer", 0, 100),
    "mcc": (3074, "mediumCloudLayer", 800, 100),
    "hcc": (3075, "highCloudLayer", 450, 100),
    "u100m": (131, "heightAboveGround", 100, 1),
    "v100m": (132, "heightAboveGround", 100, 1),
    "stl1": (260360, "soilLayer", 1, 1),
    "swvl1": (260199, "soilLayer", 1, 1),
    "sd": (228141, "surface", 0, 1000),
}
PRESSURE = {"z": 129, "t": 130, "u": 131, "v": 132, "q": 133}
LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)


def write_grib_fixture(
    path,
    valid_time,
    lat,
    lon,
    *,
    edition=2,
    names=None,
    markers=False,
    column_major=False,
    metadata=None,
):
    """Encode synthetic Set I fields with ecCodes for decoder and release QA."""
    import eccodes as ec

    if names is None:
        names = [f"{key}{level}" for key in PRESSURE for level in LEVELS] + list(
            SURFACE
        )
    lat, lon = np.asarray(lat), np.asarray(lon)
    lat_increases = lat[0] < lat[-1]
    lon_decreases = lon[0] > lon[-1]
    spatial = (90 - lat[:, None]) / 256 + (lon[None, :] % 360) / 512
    pressure_geo = {level: -8434.5 * 9.80665 * np.log(level / 1010) for level in LEVELS}

    with Path(path).open("wb") as output:
        for name in names:
            level_type, level, scale = None, 0, 1
            if name in SURFACE:
                parameter, base = SURFACE[name]
                if edition == 2 and name in GRIB2:
                    parameter, level_type, level, scale = GRIB2[name]
            else:
                kind, level = name[0], int(name[1:])
                parameter, level_type = PRESSURE[kind], "isobaricInhPa"
                base = {
                    "z": pressure_geo.get(level, 1000),
                    "t": 272.0 if level >= 700 else 242.0 if level >= 400 else 220.0,
                    "q": 0.006 * (level / 1000) ** 3,
                    "u": 3.0 + (1000 - level) / 150,
                    "v": -2.0 - (1000 - level) / 500,
                }[kind]

            message = ec.codes_grib_new_from_samples(f"regular_ll_sfc_grib{edition}")
            try:
                if edition == 2:
                    ec.codes_set_key_vals(
                        message, {"tablesVersion": 35, "setLocalDefinition": 1}
                    )
                ec.codes_set_key_vals(
                    message,
                    {
                        "marsClass": "od",
                        "marsStream": "oper",
                        "marsType": "an",
                        "dataDate": int(valid_time.strftime("%Y%m%d")),
                        "dataTime": int(valid_time.strftime("%H%M")),
                        "paramId": parameter,
                        "Ni": lon.size,
                        "Nj": lat.size,
                        "iDirectionIncrementInDegrees": 0.25,
                        "jDirectionIncrementInDegrees": 0.25,
                        "latitudeOfFirstGridPointInDegrees": float(lat[0]),
                        "latitudeOfLastGridPointInDegrees": float(lat[-1]),
                        "longitudeOfFirstGridPointInDegrees": float(lon[0]),
                        "longitudeOfLastGridPointInDegrees": float(lon[-1]),
                        "iScansNegatively": int(lon_decreases),
                        "jScansPositively": int(lat_increases),
                        "jPointsAreConsecutive": int(column_major),
                        "bitsPerValue": 24,
                    },
                )
                if level_type is not None:
                    ec.codes_set(message, "typeOfLevel", level_type)
                    if level_type in {
                        "heightAboveGround",
                        "isobaricInhPa",
                        "soilLayer",
                    }:
                        ec.codes_set(message, "level", level)
                if edition == 1 and name in {"stl1", "swvl1"}:
                    ec.codes_set_key_vals(
                        message,
                        {
                            "typeOfLevel": "depthBelowLandLayer",
                            "topLevel": 0,
                            "bottomLevel": 7,
                        },
                    )
                if metadata:
                    ec.codes_set_key_vals(message, metadata)

                values = np.full(spatial.shape, base * scale)
                if markers:
                    if name == "land_fraction":
                        values[(lat[:, None] == 90.0) & (lon[None, :] == 0.25)] = 1
                        values[(lat[:, None] == 89.75) & (lon[None, :] == 0.5)] = 0.25
                    elif name == "sic":
                        values[(lat[:, None] == 90.0) & (lon[None, :] == 0.25)] = 9999
                        values[(lat[:, None] == 89.75) & (lon[None, :] == 0.5)] = 9999
                        ec.codes_set(message, "bitmapPresent", 1)
                    elif name == "stl1":
                        values[(lat[:, None] == 89.75) & (lon[None, :] == 0.25)] = 9999
                        ec.codes_set(message, "bitmapPresent", 1)
                    elif name in {"u10m", "u100m", "v100", "v100m", "z1000"}:
                        values += spatial * scale
                        if name == "z1000":
                            values[(lat[:, None] == 89.75) & (lon[None, :] == 0.0)] = (
                                9999
                            )
                ec.codes_set_values(
                    message, values.ravel(order="F" if column_major else "C")
                )
                ec.codes_write(message, output)
            finally:
                ec.codes_release(message)


@pytest.fixture
def decoder(monkeypatch):
    pytest.importorskip("eccodes")
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    module = importlib.import_module("analysis_grib")
    monkeypatch.setattr(module.contract, "MODEL_LAT", LAT)
    monkeypatch.setattr(module.contract, "MODEL_LON", LON)
    return module


@pytest.mark.parametrize("edition", [1, 2])
def test_reads_83_fields_across_deliveries_and_preserves_bitmap(
    decoder, tmp_path, edition
):
    pressure = tmp_path / "pressure.grib"
    surface = tmp_path / "surface.grib"
    write_grib_fixture(
        pressure,
        CYCLE,
        np.append(LAT, 89.5)[::-1],
        LON[::-1],
        edition=edition,
        names=[f"{key}{level}" for key in PRESSURE for level in LEVELS],
        markers=True,
        column_major=True,
    )
    write_grib_fixture(
        surface, CYCLE, LAT, LON, edition=edition, names=SURFACE, markers=True
    )
    frame = decoder.read_set_i_analysis([surface, pressure], CYCLE)
    assert frame.dims == decoder.contract.DIMENSIONS
    assert frame.dtype == np.float32
    np.testing.assert_array_equal(
        frame.coords["variable"], decoder.contract.INPUT_VARIABLES
    )
    np.testing.assert_array_equal(
        frame.field_units, list(decoder.contract.FIELD_UNITS.values())
    )
    np.testing.assert_array_equal(frame.time, [np.datetime64("2026-11-19T00:00")])
    np.testing.assert_array_equal(frame.lat, LAT)
    np.testing.assert_array_equal(frame.lon, LON)
    for name, (_, expected) in SURFACE.items():
        if name in {"tcc", "lcc", "mcc", "hcc", "sd", "stl1", "swvl1"}:
            assert frame.sel(variable=name).values[0, 0, 0] == pytest.approx(expected)
    assert np.isnan(frame.sel(variable="sic").values[0, 0, 1])
    assert frame.land_fraction[0, 1] == 1
    assert np.isnan(frame.sel(variable="sic").values[0, 1, 2])
    assert frame.sel(variable="sic").values[0, 1, 0] == 0.375
    assert frame.land_fraction[1, 2] == 0.25
    assert np.isnan(frame.sel(variable="stl1").values[0, 1, 1])
    assert frame.sel(variable="z1000").values[0, 1, 0] == 9999
    expected = -2.0 - 900 / 500 + (90 - LAT[:, None]) / 256 + LON / 512
    np.testing.assert_allclose(frame.sel(variable="v100").values[0], expected)
    expected = 5.0 + (90 - LAT[:, None]) / 256 + LON / 512
    np.testing.assert_array_equal(frame.sel(variable="v100m").values[0], expected)


@pytest.mark.parametrize(
    ("field", "metadata", "reason"),
    [
        ("sic", {"marsType": "fc"}, "operational analysis"),
        ("sic", {"marsClass": "ea"}, "operational analysis"),
        ("sic", {"dataTime": 600}, "requested UTC validity"),
        ("sic", {"second": 30}, "requested UTC validity"),
        ("sic", {"iDirectionIncrementInDegrees": 0.5}, "global regular 0.25-degree"),
        ("u10m", {"uvRelativeToGrid": 1}, "earth-relative"),
        ("stl1", {"level": 2}, "Missing required GRIB fields"),
    ],
)
def test_rejects_incompatible_encoded_messages(
    decoder, tmp_path, field, metadata, reason
):
    path = tmp_path / "incompatible.grib"
    write_grib_fixture(path, CYCLE, LAT, LON, names=[field], metadata=metadata)
    with pytest.raises(decoder.InvalidAnalysis, match=reason):
        decoder.read_set_i_analysis([path], CYCLE)


def test_rejects_duplicate_fields_even_across_editions(decoder, tmp_path):
    first = tmp_path / "first.grib"
    second = tmp_path / "second.grib"
    write_grib_fixture(first, CYCLE, LAT, LON, names=["tcc"], edition=1)
    write_grib_fixture(second, CYCLE, LAT, LON, names=["tcc"])
    with pytest.raises(decoder.InvalidAnalysis, match="Duplicate GRIB field tcc"):
        decoder.read_set_i_analysis([first, second], CYCLE)


@pytest.mark.parametrize("bitmap", [False, True])
def test_rejects_nonfinite_ieee_value_without_bitmap_mask(decoder, tmp_path, bitmap):
    import eccodes as ec

    path = tmp_path / "ieee.grib2"
    write_grib_fixture(
        path,
        CYCLE,
        LAT,
        LON,
        names=["sic"],
        markers=bitmap,
        metadata={"packingType": "grid_ieee", "precision": 1},
    )
    encoded = bytearray(path.read_bytes())
    message = ec.codes_new_from_message(bytes(encoded))
    try:
        first_value = ec.codes_get(message, "offsetSection7") + 5
    finally:
        ec.codes_release(message)
    struct.pack_into(">f", encoded, first_value, float("nan"))
    path.write_bytes(encoded)
    with pytest.raises(decoder.InvalidAnalysis, match="non-finite data"):
        decoder.read_set_i_analysis([path], CYCLE)


def test_requires_native_sea_ice_and_accepts_optional_land_mask(decoder, tmp_path):
    path = tmp_path / "analysis.grib"
    names = decoder.contract.INPUT_VARIABLES
    write_grib_fixture(
        path, CYCLE, LAT, LON, names=[name for name in names if name != "sic"]
    )
    with pytest.raises(
        decoder.InvalidAnalysis, match="Missing required GRIB fields: sic"
    ):
        decoder.read_set_i_analysis([path], CYCLE)

    write_grib_fixture(path, CYCLE, LAT, LON, names=names)
    frame = decoder.read_set_i_analysis([path], CYCLE)
    assert "land_fraction" not in frame.coords
    assert np.all(frame.sel(variable="sic").values == 0.375)


def test_rejects_extra_bytes_and_truncated_messages(decoder, tmp_path):
    path = tmp_path / "analysis.grib"
    write_grib_fixture(path, CYCLE, LAT, LON, names=["sic"])
    encoded = path.read_bytes()
    for payload in (encoded[:-1], encoded + b"junk", b"junk" + encoded):
        path.write_bytes(payload)
        with pytest.raises(
            decoder.InvalidAnalysis, match="(Cannot decode GRIB|GRIB delivery)"
        ):
            decoder.read_set_i_analysis([path], CYCLE)


def test_rejects_prior_cycle_analysis(decoder, tmp_path):
    path = tmp_path / "analysis.grib"
    write_grib_fixture(path, CYCLE - timedelta(hours=6), LAT, LON, names=["sic"])
    with pytest.raises(decoder.InvalidAnalysis, match="requested UTC validity"):
        decoder.read_set_i_analysis([path], CYCLE)
