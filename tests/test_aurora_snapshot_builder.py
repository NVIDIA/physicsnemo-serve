# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import requests
import xarray as xr

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "plugins" / "e2s-aurora1p5-ensemble"
START = datetime(2026, 11, 19, 0, tzinfo=UTC)


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    module = importlib.import_module("snapshot_builder")
    monkeypatch.setattr(module, "MODEL_LAT", np.array([90.0, 89.75]))
    monkeypatch.setattr(module, "MODEL_LON", np.array([0.0, 0.25]))
    return module


def _frame(builder, valid_time):
    values = np.empty((1, len(builder.INPUT_VARIABLES), 2, 2), dtype=np.float64)
    for index, unit in enumerate(builder.FIELD_UNITS.values()):
        values[:, index] = {
            "K": 273.15,
            "Pa": 100000,
            "m3 m-3": 0.2,
            "1": 0.25,
        }.get(unit, 1)
    data = xr.DataArray(
        values,
        dims=builder.DIMENSIONS,
        coords={
            "time": [np.datetime64(valid_time.replace(tzinfo=None))],
            "variable": list(builder.INPUT_VARIABLES),
            "field_units": ("variable", list(builder.FIELD_UNITS.values())),
            "lat": builder.MODEL_LAT,
            "lon": builder.MODEL_LON,
            "land_fraction": (("lat", "lon"), [[1, 0], [0.25, 0]]),
        },
    )
    # Sea ice is only masked on land, and soil data only on pure ocean.
    data.loc[{"variable": "sic", "lat": 90.0, "lon": 0.0}] = np.nan
    data.loc[{"variable": "stl1", "lat": 90.0, "lon": 0.25}] = np.nan
    return data


def _deliver(builder, directory, valid_time, frame=None):
    directory.mkdir(exist_ok=True)
    path = directory / f"{valid_time:%Y%m%dT%H}.nc"
    if frame is None:
        frame = _frame(builder, valid_time)
    frame.to_netcdf(path, engine="netcdf4")
    return path


def test_existing_request_waits_for_both_frames_then_publishes_once(
    builder, tmp_path, monkeypatch
):
    store = builder.SnapshotStore(tmp_path / "snapshots")
    delivery = tmp_path / "delivery"
    template = str(delivery / "{cycle:%Y%m%dT%H}.nc")
    cycle = START.isoformat()
    request = store.request(cycle)
    assert request.state == "queued"
    earlier = START - timedelta(hours=6)
    earlier_path = _deliver(builder, delivery, earlier)
    deadline = timedelta(hours=8)
    fetch = Mock(wraps=builder._fetch_analysis)
    monkeypatch.setattr(builder, "_fetch_analysis", fetch)

    with requests.Session() as session:
        builder.process_pending(store, template, "test-feed", deadline, session)
        assert store.request(cycle).state == "queued"
        assert [call.args[0] for call in fetch.call_args_list] == [
            str(delivery / f"{START:%Y%m%dT%H}.nc")
        ]
        data = _frame(builder, START)
        data.loc[{"variable": "t2m"}] = 280
        later_path = _deliver(
            builder,
            delivery,
            START,
            data.sortby("lat").transpose("variable", "lat", "lon", "time"),
        )
        builder.process_pending(store, template, "test-feed", deadline, session)
        ready = store.request(cycle)
        assert ready.state == "ready"
        snapshot = ready.snapshot
        assert snapshot is not None
        earlier_path.unlink()
        later_path.unlink()
        builder.process_pending(store, template, "test-feed", deadline, session)
        assert store.request(cycle) == ready

    assert snapshot.sha256 == hashlib.sha256(snapshot.path.read_bytes()).hexdigest()
    assert snapshot.provenance["provider"] == "test-feed"
    assert snapshot.provenance["recipe"] == builder.RECIPE
    assert [x["valid_time"] for x in snapshot.provenance["analyses"]] == [
        earlier.isoformat(),
        START.isoformat(),
    ]
    with xr.open_dataarray(snapshot.path) as saved:
        assert saved.dims == builder.DIMENSIONS
        assert saved.dtype == np.float32
        assert saved.sizes["variable"] == 83
        np.testing.assert_array_equal(
            saved.coords["time"].values,
            np.asarray(
                [earlier.replace(tzinfo=None), START.replace(tzinfo=None)],
                dtype="datetime64[ns]",
            ),
        )
        np.testing.assert_array_equal(saved.coords["lat"].values, builder.MODEL_LAT)
        np.testing.assert_allclose(saved.sel(variable="t2m")[:, 0, 0], [273.15, 280])
        assert np.isnan(saved.sel(variable="sic")[:, 0, 0]).all()
        np.testing.assert_allclose(saved.sel(variable="sic")[:, 0, 1], 0.25)


@pytest.mark.parametrize(
    ("field", "lat", "lon", "value", "reason"),
    [
        ("sic", 90.0, 0.25, np.nan, "sic has missing data"),
        ("sic", 89.75, 0, np.nan, "sic has missing data"),
        ("sic", 89.75, 0, 70, "sic must be a fraction"),
        ("msl", 90.0, 0, np.nan, "msl has missing data"),
        ("stl1", 90.0, 0, np.nan, "stl1 has missing data"),
        ("t100", 90.0, 0, 0, "positive absolute units"),
    ],
)
def test_invalid_delivery_is_terminal(
    builder, tmp_path, field, lat, lon, value, reason
):
    store = builder.SnapshotStore(tmp_path / "snapshots")
    store.request(START.isoformat())
    delivery = tmp_path / "delivery"
    earlier = START - timedelta(hours=6)
    data = _frame(builder, earlier)
    data.loc[{"variable": field, "lat": lat, "lon": lon}] = value
    _deliver(builder, delivery, START)
    _deliver(builder, delivery, earlier, data)
    with requests.Session() as session:
        builder.process_pending(
            store,
            str(delivery / "{cycle:%Y%m%dT%H}.nc"),
            "test-feed",
            timedelta(hours=8),
            session,
        )
    result = store.request(START.isoformat())
    assert result.state == "unavailable"
    assert reason in result.reason
    assert list(store.root.rglob("*.nc")) == []


def test_contract_checks_exact_time_fields_units_and_grid(builder):
    data = _frame(builder, START)
    for frame, message in (
        (data, "time does not match"),
        (data.isel(variable=slice(0, -1)), "83 Aurora fields"),
        (data.reset_coords("field_units", drop=True), "field_units"),
        (data.isel(lat=slice(0, 1)), "global 0.25-degree"),
    ):
        time = START + timedelta(hours=6) if frame is data else START
        with pytest.raises(builder.InvalidAnalysis, match=message):
            builder._normalize_frame(frame, time)


def test_queue_deadline_makes_missing_analysis_unavailable(builder, tmp_path):
    store = builder.SnapshotStore(tmp_path / "snapshots")
    store.request(START.isoformat())
    request_file = next(store.root.glob("*/request.json"))
    payload = json.loads(request_file.read_text())
    payload["requested_at"] = (datetime.now(UTC) - timedelta(hours=9)).isoformat()
    request_file.write_text(json.dumps(payload))
    with requests.Session() as session:
        builder.process_pending(
            store,
            str(tmp_path / "{cycle:%Y%m%dT%H}.nc"),
            "test-feed",
            timedelta(hours=8),
            session,
        )
    result = store.request(START.isoformat())
    assert result.state == "unavailable"
    assert "deadline" in result.reason


@pytest.mark.parametrize(
    ("provider_setting", "expected_provider"),
    [(" Set I fixture ", "Set I fixture"), (" ", "operator_analysis")],
)
def test_cli_once_uses_operator_delivery_configuration(
    builder, tmp_path, monkeypatch, provider_setting, expected_provider
):
    monkeypatch.chdir(tmp_path)
    store = builder.SnapshotStore(tmp_path / "snapshots")
    store.request(START.isoformat())
    delivery = tmp_path / "delivery"
    for valid_time in (START - timedelta(hours=6), START):
        _deliver(builder, delivery, valid_time)
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT", f" {store.root} ")
    monkeypatch.setenv(
        "PHYSICSNEMO_SERVE_AURORA_ANALYSIS_TEMPLATE",
        str(delivery / "{year}{month}{day}T{hour}.nc"),
    )
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_ANALYSIS_PROVIDER", provider_setting)
    assert builder.main(["--once"]) == 0
    assert (
        store.request(START.isoformat()).snapshot.provenance["provider"]
        == expected_provider
    )


def test_grib_parts_build_only_when_both_analyses_are_complete(
    builder, tmp_path, monkeypatch
):
    store = builder.SnapshotStore(tmp_path / "snapshots")
    cycle = START.isoformat()
    store.request(cycle)
    earlier = START - timedelta(hours=6)
    templates = [
        str(tmp_path / "{cycle:%Y%m%dT%H}-surface.grib"),
        str(tmp_path / "{cycle:%Y%m%dT%H}-pressure.grib"),
    ]
    monkeypatch.setenv("PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_ROOT", str(store.root))
    monkeypatch.setenv(builder.GRIB_TEMPLATES_ENV, json.dumps(templates))
    monkeypatch.delenv(builder.ANALYSIS_TEMPLATE_ENV, raising=False)

    def deliver(valid_time, part):
        payload = f"{valid_time:%Y%m%dT%H}-{part}".encode()
        (tmp_path / f"{payload.decode()}.grib").write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    def decode(paths, valid_time):
        assert [path.read_text() for path in paths] == [
            f"{valid_time:%Y%m%dT%H}-surface",
            f"{valid_time:%Y%m%dT%H}-pressure",
        ]
        return _frame(builder, valid_time)

    monkeypatch.setitem(
        sys.modules, "analysis_grib", SimpleNamespace(read_set_i_analysis=decode)
    )
    earlier_hashes = [deliver(earlier, part) for part in ("surface", "pressure")]
    latest_hashes = [deliver(START, "surface")]
    assert builder.main(["--once"]) == 0
    assert store.request(cycle).state == "queued"

    latest_hashes.append(deliver(START, "pressure"))
    assert builder.main(["--once"]) == 0
    snapshot = store.request(cycle).snapshot
    assert snapshot.path.is_file()
    assert snapshot.provenance["recipe"] == builder.GRIB_RECIPE
    for receipt, hashes in zip(
        snapshot.provenance["analyses"], (earlier_hashes, latest_hashes), strict=True
    ):
        assert receipt["grib_files_sha256"] == hashes
        assert (
            receipt["sha256"]
            == hashlib.sha256(
                b"".join(bytes.fromhex(value) for value in hashes)
            ).hexdigest()
        )


def test_native_ice_bitmap_allows_coast_but_rejects_open_ocean(builder):
    frame = _frame(builder, START)
    frame.loc[{"variable": "sic", "lat": 89.75, "lon": 0.0}] = np.nan
    with pytest.raises(builder.InvalidAnalysis, match="sic has missing data"):
        builder._validate_fields(frame)
    builder._validate_fields(frame, native_grib=True)
    frame.loc[{"variable": "sic", "lat": 89.75, "lon": 0.25}] = np.nan
    with pytest.raises(builder.InvalidAnalysis, match="sic has missing data"):
        builder._validate_fields(frame, native_grib=True)


@pytest.mark.parametrize("value", ["{bad", "[]", '"path"', "[1]", '[""]'])
def test_grib_template_configuration_requires_a_nonempty_array(builder, value):
    with pytest.raises(builder.InvalidAnalysis, match=builder.GRIB_TEMPLATES_ENV):
        builder._source_templates(None, value)
    assert builder._source_templates(None, '["/delivery/{cycle:%Y%m%dT%H}.grib"]') == (
        "/delivery/{cycle:%Y%m%dT%H}.grib",
    )
    with pytest.raises(builder.InvalidAnalysis, match="either"):
        builder._source_templates("/delivery/frame.nc", '["/delivery/frame.grib"]')


def test_producer_releases_or_recovers_its_cycle_lease(builder, tmp_path, monkeypatch):
    store = builder.SnapshotStore(tmp_path / "snapshots")
    cycle = START.isoformat()
    other_cycle = (START + timedelta(hours=6)).isoformat()
    store.request(cycle)
    store.request(other_cycle)
    deadline = timedelta(hours=8)
    delivery = tmp_path / "delivery"
    for valid_time in (START - timedelta(hours=6), START, START + timedelta(hours=6)):
        _deliver(builder, delivery, valid_time)

    template = str(delivery / "{cycle:%Y%m%dT%H}.nc")
    fetch = Mock(wraps=builder._fetch_analysis)
    monkeypatch.setattr(builder, "_fetch_analysis", fetch)
    with requests.Session() as session:
        with store.claim(cycle) as claim:
            assert claim is not None
            builder.try_build_cycle(
                store, cycle, template, "test-feed", deadline, session
            )
            assert fetch.call_count == 0
            with claim.staging_path() as path:
                scratch = path.parent / f"{builder.ANALYSIS_SCRATCH_PREFIX}interrupted"
                scratch.mkdir()
                (scratch / "partial.nc").write_bytes(b"interrupted")
                abandoned = path.parent / ".build-interrupted.nc"
                abandoned.write_bytes(b"interrupted")

        builder.try_build_cycle(store, cycle, template, "test-feed", deadline, session)
        assert store.request(cycle).state == "ready"
        assert store.request(other_cycle).state == "queued"
        assert not scratch.exists()
        assert not abandoned.exists()
        assert fetch.call_count == 2
        builder.try_build_cycle(store, cycle, template, "test-feed", deadline, session)
        assert fetch.call_count == 2


@pytest.mark.parametrize("status", [404, 429, 503])
def test_https_missing_or_transient_analysis_remains_pending(builder, tmp_path, status):
    class Response:
        status_code = status

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    session = Mock()
    session.get.return_value = Response()
    destination = tmp_path / "analysis.nc"
    with pytest.raises(builder.AnalysisPending, match=f"HTTP {status}"):
        builder._fetch_analysis(
            "https://data.example/analysis.nc", destination, session
        )
    assert not destination.exists()
    session.get.assert_called_once_with(
        "https://data.example/analysis.nc",
        stream=True,
        timeout=(10, 30),
        allow_redirects=False,
    )


def test_https_analysis_is_streamed_and_hashed(builder, tmp_path):
    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_content(self, _chunk_size):
            return iter([b"part one", b" and two"])

    session = Mock()
    session.get.return_value = Response()
    destination = tmp_path / "analysis.nc"
    checksum = builder._fetch_analysis(
        "https://data.example/analysis.nc", destination, session
    )
    assert destination.read_bytes() == b"part one and two"
    assert checksum == hashlib.sha256(b"part one and two").hexdigest()


def test_analysis_copy_stops_at_cycle_deadline(builder, tmp_path, monkeypatch):
    expires = START + timedelta(seconds=1)
    now = Mock(side_effect=[START, expires])
    monkeypatch.setattr(builder, "datetime", SimpleNamespace(now=now))
    destination = tmp_path / "partial.nc"

    with pytest.raises(builder.InvalidAnalysis, match="deadline"):
        builder._copy_analysis(iter([b"first", b"second"]), destination, expires)

    assert destination.read_bytes() == b"first"


def test_https_deadline_interrupts_a_stalled_body_read(builder, tmp_path):
    read_completed = False

    def stalled_read(*_args, **_kwargs):
        nonlocal read_completed
        time.sleep(1)
        read_completed = True
        return b"late body"

    response = Mock()
    response.status_code = 200
    response.iter_content.side_effect = lambda *_args: iter([stalled_read()])
    session = Mock()
    session.get.return_value.__enter__ = Mock(return_value=response)
    session.get.return_value.__exit__ = Mock(return_value=False)

    with pytest.raises(builder.InvalidAnalysis, match="deadline"):
        builder._fetch_analysis(
            "https://data.example/analysis.nc",
            tmp_path / "analysis.nc",
            session,
            expires_at=datetime.now(UTC) + timedelta(milliseconds=200),
        )

    assert not read_completed
