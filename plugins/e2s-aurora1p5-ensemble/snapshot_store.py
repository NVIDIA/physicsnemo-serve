# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Durable coordination for Aurora cycles on a shared POSIX filesystem."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal
from uuid import uuid4


SNAPSHOT_DEADLINE_ENV = "PHYSICSNEMO_SERVE_AURORA_SNAPSHOT_DEADLINE_SECONDS"
DEFAULT_SNAPSHOT_DEADLINE_SECONDS = 28800


@dataclass(frozen=True)
class SnapshotRecord:
    path: Path
    sha256: str
    size_bytes: int
    forecast_time: str
    provenance: dict[str, Any]


@dataclass(frozen=True)
class SnapshotRequest:
    forecast_time: str
    requested_at: datetime
    state: Literal["queued", "ready", "unavailable"]
    snapshot: SnapshotRecord | None = None
    reason: str | None = None


def _normalize_cycle(start: str) -> str:
    if isinstance(start, str) and re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T(?:00|06|12|18):00:00(?:Z|\+00:00)?", start
    ):
        try:
            return (
                datetime.fromisoformat(start.replace("Z", "+00:00"))
                .replace(tzinfo=None)
                .isoformat()
            )
        except ValueError:
            pass
    raise ValueError(
        "Operational Aurora cycles start at 00:00, 06:00, 12:00, or 18:00 UTC"
    )


def _sync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_record(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as file:
            record = json.load(file)
    except FileNotFoundError:
        return None
    if not isinstance(record, dict):
        raise ValueError(f"Invalid Aurora snapshot record: {path}")
    return record


def _create_record(path: Path, record: dict[str, Any]) -> bool:
    """Publish a complete record once, so concurrent readers see valid JSON."""
    temporary = path.with_name(f".{path.name}-{uuid4().hex}")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(record, file, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        _sync_directory(path.parent)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _load_request(directory: Path) -> SnapshotRequest | None:
    payload = _read_record(directory / "request.json")
    if payload is None:
        return None
    forecast_time = _normalize_cycle(payload["forecast_time"])
    requested_at = datetime.fromisoformat(payload["requested_at"])
    if requested_at.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Snapshot request creation time must be UTC")

    result = _read_record(directory / "result.json")
    if result is None:
        return SnapshotRequest(forecast_time, requested_at, "queued")
    if result["state"] == "unavailable":
        return SnapshotRequest(
            forecast_time, requested_at, "unavailable", reason=result["reason"]
        )
    if result["state"] != "ready":
        raise ValueError(f"Invalid state for Aurora snapshot {forecast_time}")

    digest = result["sha256"]
    size_bytes = result["size_bytes"]
    provenance = result["provenance"]
    if not isinstance(digest, str) or re.fullmatch(r"[a-f0-9]{64}", digest) is None:
        raise ValueError(f"Invalid SHA256 for Aurora snapshot {forecast_time}")
    if not isinstance(provenance, dict):
        raise ValueError(f"Invalid provenance for Aurora snapshot {forecast_time}")
    path = directory / f"{digest}.nc"
    if (
        type(size_bytes) is not int
        or size_bytes <= 0
        or path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != size_bytes
    ):
        raise ValueError(f"Published Aurora snapshot is missing or incomplete: {path}")
    snapshot = SnapshotRecord(path, digest, size_bytes, forecast_time, provenance)
    return SnapshotRequest(forecast_time, requested_at, "ready", snapshot=snapshot)


class SnapshotBuild:
    """An exclusive producer lease. Use its methods inside SnapshotStore.claim."""

    def __init__(self, directory: Path, request: SnapshotRequest) -> None:
        self.request = request
        self._directory = directory
        self._staged: set[Path] = set()
        self._active = True

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("Aurora snapshot producer lease is no longer active")

    @contextmanager
    def staging_path(self) -> Iterator[Path]:
        self._require_active()
        path = self._directory / f".build-{uuid4().hex}.nc"
        path.touch(exist_ok=False)
        self._staged.add(path)
        try:
            yield path
        finally:
            self._staged.remove(path)
            path.unlink(missing_ok=True)

    def publish(self, path: Path, provenance: dict[str, Any]) -> SnapshotRecord:
        self._require_active()
        if path not in self._staged or path.is_symlink() or not path.is_file():
            raise ValueError(
                "Aurora snapshot must be written to its active staging path"
            )
        if not isinstance(provenance, dict):
            raise ValueError("Aurora snapshot requires a provenance object")
        with path.open("rb") as file:
            size_bytes = os.fstat(file.fileno()).st_size
            if size_bytes == 0:
                raise ValueError("Aurora snapshot staging file is empty")
            digest = hashlib.file_digest(file, "sha256").hexdigest()
            os.fchmod(file.fileno(), os.fstat(file.fileno()).st_mode & 0o444)
            os.fsync(file.fileno())

        published = self._directory / f"{digest}.nc"
        try:
            os.link(path, published)
            _sync_directory(self._directory)
        except FileExistsError:
            # A producer can exit after installing the data and before committing its record.
            if published.is_symlink() or not published.is_file():
                raise ValueError(f"Invalid Aurora snapshot path: {published}")
            with published.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(
                        f"Content mismatch for Aurora snapshot: {published}"
                    )
        self._finish(
            {
                "state": "ready",
                "sha256": digest,
                "size_bytes": size_bytes,
                "provenance": provenance,
            }
        )
        return SnapshotRecord(
            published, digest, size_bytes, self.request.forecast_time, provenance
        )

    def unavailable(self, reason: str) -> None:
        self._require_active()
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("An unavailable Aurora snapshot requires a reason")
        self._finish({"state": "unavailable", "reason": reason})

    def _finish(self, value: dict[str, Any]) -> None:
        if not _create_record(self._directory / "result.json", value):
            raise RuntimeError("Aurora snapshot already has a terminal result")
        self._active = False


class SnapshotStore:
    """Use a deployment-controlled root shared by prepare, producer and execution."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, forecast_time: str) -> Path:
        return self.root / (forecast_time.replace("-", "").replace(":", "") + "Z")

    def request(self, start: str) -> SnapshotRequest:
        """Return a cycle's state, durably requesting acquisition on a miss."""
        forecast_time = _normalize_cycle(start)
        directory = self._directory(forecast_time)
        try:
            directory.mkdir()
        except FileExistsError:
            pass
        else:
            _sync_directory(self.root)
        request = _load_request(directory)
        if request is None:
            _create_record(
                directory / "request.json",
                {
                    "forecast_time": forecast_time,
                    "requested_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            request = _load_request(directory)
        if request is None or request.forecast_time != forecast_time:
            raise ValueError(
                f"Snapshot request record does not match its cycle: {forecast_time}"
            )
        return request

    def pending(self) -> list[SnapshotRequest]:
        """List requests eligible for acquisition, oldest first."""
        requests = []
        for path in self.root.glob("*/request.json"):
            if (path.parent / "result.json").exists():
                continue
            request = _load_request(path.parent)
            if request is not None and request.state == "queued":
                if path.parent != self._directory(request.forecast_time):
                    raise ValueError(
                        f"Snapshot request record does not match its cycle: {path}"
                    )
                requests.append(request)
        return sorted(requests, key=lambda request: request.requested_at)

    @contextmanager
    def claim(self, start: str) -> Iterator[SnapshotBuild | None]:
        """Try to acquire a cycle without waiting on another producer."""
        import fcntl

        forecast_time = _normalize_cycle(start)
        directory = self._directory(forecast_time)
        if not (directory / "request.json").is_file():
            yield None
            return
        with (directory / ".producer.lock").open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield None
                return
            request = _load_request(directory)
            if request is None or request.state != "queued":
                yield None
                return
            if request.forecast_time != forecast_time:
                raise ValueError(
                    f"Snapshot request record does not match its cycle: {forecast_time}"
                )
            for abandoned in directory.glob(".build-*.nc"):
                abandoned.unlink(missing_ok=True)
            build = SnapshotBuild(directory, request)
            try:
                yield build
            finally:
                build._active = False
