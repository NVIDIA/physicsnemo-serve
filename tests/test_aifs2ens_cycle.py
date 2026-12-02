# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qa" / "scripts"))

import aifs2ens_cycle  # noqa: E402
import run_qa  # noqa: E402


def test_cycle_falls_back_when_predecessor_is_missing_wave_input(monkeypatch):
    now = datetime(2026, 12, 2, 16, tzinfo=timezone.utc)
    missing_wave = ("mwd", "sfc", "")
    calls = []

    def indexed_fields(cycle, stream):
        calls.append((cycle, stream))
        if stream == "enfo":
            return set(aifs2ens_cycle._ATMOSPHERIC_FIELDS)
        fields = set(aifs2ens_cycle._WAVE_FIELDS)
        if cycle == datetime(2026, 12, 2, 6, tzinfo=timezone.utc):
            fields.remove(missing_wave)
        return fields

    monkeypatch.setattr(aifs2ens_cycle, "_member_index", indexed_fields)
    assert aifs2ens_cycle.latest_ecmwf_cycle(now) == datetime(
        2026, 12, 2, tzinfo=timezone.utc
    )
    assert len(calls) == len(set(calls))


def test_member_index_only_accepts_records_matching_member_cycle_and_stream(
    monkeypatch,
):
    cycle = datetime(2026, 12, 2, 6, tzinfo=timezone.utc)
    base = {
        "date": "20261202",
        "time": "0600",
        "type": "pf",
        "number": "1",
        "step": "0",
        "stream": "waef",
        "param": "mwd",
        "levtype": "sfc",
        "_length": 2,
    }
    rows = [
        base,
        dict(base, param="mwp", number="2"),
        dict(base, param="swh", time="1200"),
        dict(base, param="h1012", stream="enfo"),
        dict(base, param="h1214", step="6"),
    ]

    def index(url, *, timeout, stream):
        assert url.endswith("/06z/ifs/0p25/waef/20261202060000-0h-waef-ef.index")
        assert stream
        response = requests.Response()
        response.status_code = 200
        response.raw = io.BytesIO("\n".join(json.dumps(row) for row in rows).encode())
        return response

    monkeypatch.setattr(aifs2ens_cycle.requests, "get", index)
    assert aifs2ens_cycle._member_index(cycle, "waef") == {("mwd", "sfc", "")}


def test_cycle_probe_stops_when_ecmwf_is_unavailable(monkeypatch):
    calls = []

    def missing_fields(cycle, stream):
        calls.append((cycle, stream))
        return set()

    monkeypatch.setattr(aifs2ens_cycle, "_member_index", missing_fields)
    with pytest.raises(ValueError, match="six most recent cycles"):
        aifs2ens_cycle.latest_ecmwf_cycle(datetime(2026, 12, 2, tzinfo=timezone.utc))
    assert len(calls) == 6


def test_qa_cycle_defaults_to_ecmwf_and_requires_override_for_other_mirrors(
    monkeypatch,
):
    monkeypatch.delenv("QA_AIFS2ENS_START_TIME", raising=False)
    monkeypatch.delenv("QA_AIFS2ENS_SOURCE", raising=False)
    monkeypatch.setattr(
        aifs2ens_cycle,
        "latest_ecmwf_cycle",
        lambda: datetime(2026, 12, 2, 12, tzinfo=timezone.utc),
    )
    assert run_qa._aifs2ens_start_time() == "2026-12-02T12:00:00Z"

    monkeypatch.setenv("QA_AIFS2ENS_SOURCE", "aws")
    with pytest.raises(SystemExit, match="required for non-ECMWF"):
        run_qa._aifs2ens_start_time()
    monkeypatch.setenv("QA_AIFS2ENS_START_TIME", "2026-12-02T07:00:00-05:00")
    assert run_qa._aifs2ens_start_time() == "2026-12-02T12:00:00Z"
