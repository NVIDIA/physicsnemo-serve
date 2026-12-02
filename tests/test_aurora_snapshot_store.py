# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Exercise Aurora snapshot coordination without provider data or a GPU."""

import hashlib
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX locking")
MODULE = (
    Path(__file__).resolve().parents[1]
    / "plugins/e2s-aurora1p5-ensemble/snapshot_store.py"
)
CYCLE = "2026-11-19T12:00:00"


@pytest.fixture
def module(monkeypatch):
    spec = importlib.util.spec_from_file_location("aurora_snapshot_store", MODULE)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, loaded)
    spec.loader.exec_module(loaded)
    return loaded


def test_concurrent_requests_share_one_durable_cycle(module, tmp_path):
    with ThreadPoolExecutor(max_workers=8) as pool:
        requests = list(
            pool.map(
                lambda _: module.SnapshotStore(tmp_path).request(CYCLE + "Z"),
                range(20),
            )
        )

    assert all(request == requests[0] for request in requests)
    assert requests[0].state == "queued"
    assert requests[0].forecast_time == CYCLE
    assert requests[0].requested_at.utcoffset().total_seconds() == 0
    assert module.SnapshotStore(tmp_path).pending() == [requests[0]]


def test_prepare_can_lookup_while_producer_is_building(module, tmp_path):
    store = module.SnapshotStore(tmp_path)
    initial = store.request(CYCLE)
    with store.claim(CYCLE) as first:
        assert first is not None
        assert first.request == initial
        assert store.request(CYCLE) == initial
        with module.SnapshotStore(tmp_path).claim(CYCLE) as competing:
            assert competing is None
        with first.staging_path() as incomplete:
            incomplete.write_bytes(b"partial")
            assert store.request(CYCLE).snapshot is None

    assert not incomplete.exists()
    assert store.pending() == [initial]


def test_ready_snapshot_is_checksum_addressed_and_reusable(module, tmp_path):
    store = module.SnapshotStore(tmp_path)
    first = store.request(CYCLE)
    contents = b"validated input fixture"
    provenance = {"provider": "ifs-set-i", "valid_times": ["06:00", "12:00"]}
    with store.claim(CYCLE) as claim:
        assert claim is not None
        with claim.staging_path() as stage:
            stage.write_bytes(contents)
            record = claim.publish(stage, provenance)

    digest = hashlib.sha256(contents).hexdigest()
    assert not stage.exists()
    assert record.path.read_bytes() == contents
    assert digest in record.path.name
    assert record.sha256 == digest
    assert record.size_bytes == len(contents)
    assert record.forecast_time == CYCLE
    assert record.provenance == provenance
    ready = module.SnapshotStore(tmp_path).request(CYCLE + "+00:00")
    assert ready.state == "ready"
    assert ready.requested_at == first.requested_at
    assert ready.snapshot == record
    assert store.pending() == []
    with store.claim(CYCLE) as after_publication:
        assert after_publication is None


def test_process_exit_releases_lease_and_preserves_request(module, tmp_path):
    store = module.SnapshotStore(tmp_path)
    original = store.request(CYCLE)
    script = """
import sys

sys.path.insert(0, sys.argv[1])
from snapshot_store import SnapshotStore

with SnapshotStore(sys.argv[2]).claim(sys.argv[3]) as claim:
    if claim is None:
        sys.exit(2)
    with claim.staging_path() as path:
        path.write_bytes(b"abandoned")
        print(path, flush=True)
        sys.stdin.read()
"""
    with subprocess.Popen(
        [sys.executable, "-c", script, str(MODULE.parent), str(tmp_path), CYCLE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            assert child.stdout is not None
            line = child.stdout.readline().strip()
            assert line
            abandoned = Path(line)
            assert abandoned.read_bytes() == b"abandoned"
            with store.claim(CYCLE) as competing:
                assert competing is None
        finally:
            child.kill()
            child.wait(timeout=5)

    assert store.request(CYCLE) == original
    with store.claim(CYCLE) as replacement:
        assert replacement is not None
        assert not abandoned.exists()
        replacement.unavailable("provider did not deliver sea ice before the deadline")

    unavailable = module.SnapshotStore(tmp_path).request(CYCLE)
    assert unavailable.state == "unavailable"
    assert unavailable.reason == "provider did not deliver sea ice before the deadline"
    assert unavailable.snapshot is None
    assert store.pending() == []
    with store.claim(CYCLE) as terminal:
        assert terminal is None


def test_retry_recovers_bytes_committed_before_ready_record(
    module, tmp_path, monkeypatch
):
    store = module.SnapshotStore(tmp_path)
    queued = store.request(CYCLE)
    data = b"validated input fixture"
    original_create_record = module._create_record

    def fail_result_write(path, payload):
        if path.name == "result.json":
            raise OSError("injected interruption before result commit")
        return original_create_record(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_create_record", fail_result_write)
        with store.claim(CYCLE) as first:
            assert first is not None
            with first.staging_path() as staged:
                staged.write_bytes(data)
                with pytest.raises(OSError, match="injected interruption"):
                    first.publish(staged, {"provider": "test"})

    assert store.request(CYCLE) == queued
    with store.claim(CYCLE) as retry:
        assert retry is not None
        with retry.staging_path() as staged:
            staged.write_bytes(data)
            record = retry.publish(staged, {"provider": "test"})
    assert store.request(CYCLE).snapshot == record
    assert record.path.read_bytes() == data


@pytest.mark.parametrize(
    "forecast_time",
    [
        "../state",
        "2026-11-19",
        "2026-11-19T13:00:00",
        "2026-11-19T12:01:00",
        "2026-11-19T12:00:00+01:00",
    ],
)
def test_invalid_cycle_cannot_create_request(module, tmp_path, forecast_time):
    store = module.SnapshotStore(tmp_path)
    with pytest.raises(ValueError, match="00:00, 06:00, 12:00, or 18:00 UTC"):
        store.request(forecast_time)
    assert store.pending() == []
