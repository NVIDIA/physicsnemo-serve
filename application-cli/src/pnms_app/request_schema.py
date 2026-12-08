# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline access to the HTTP server's request schema validator."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess

from .common import AppError, canonical, repository_root

_PROTOCOL_VERSION = 1
_INSTALL_HINT = (
    "Build it from the matching PhysicsNeMo Serve checkout with "
    "`cargo build --locked -p inference_server` or set PNMS_SERVICE_BIN_DIR to its directory."
)


class RequestValidationError(AppError):
    def __init__(self, status: str, pointer: str, message: str):
        super().__init__(message)
        self.status = status
        self.path = (
            [
                part.replace("~1", "/").replace("~0", "~")
                for part in pointer[1:].split("/")
            ]
            if pointer
            else []
        )

    @property
    def location(self) -> str:
        return f" at '{'.'.join(self.path)}'" if self.path else ""


def _validator_binary(repository: str | Path | None) -> str:
    suffix = ".exe" if os.name == "nt" else ""
    names = [f"inference_server{suffix}", f"inference-server{suffix}"]
    configured = os.environ.get("PNMS_SERVICE_BIN_DIR")
    if configured:
        directories = [Path(configured)]
    else:
        for name in names:
            binary = shutil.which(name)
            if binary:
                return str(Path(binary).absolute())
        if repository is None:
            try:
                repository = repository_root()
            except AppError:
                pass
        directories = []
        if repository is not None:
            target = Path(repository) / (os.environ.get("CARGO_TARGET_DIR") or "target")
            directories = [target / "debug", target / "release"]

    for directory in directories:
        for name in names:
            path = directory / name
            if path.is_file() and os.access(path, os.X_OK):
                return str(path.absolute())
    location = f" in {configured}" if configured else ""
    raise RuntimeError(
        f"Request validator inference_server was not found{location}. {_INSTALL_HINT}"
    )


def _valid_diagnostic(error) -> bool:
    return (
        isinstance(error, dict)
        and isinstance(error.get("path"), str)
        and (not error["path"] or error["path"].startswith("/"))
        and isinstance(error.get("message"), str)
    )


def _validator_reply(
    command: str, payload: bytes, repository: str | Path | None
) -> tuple[dict, str]:
    binary = _validator_binary(repository)
    incompatible = (
        f"Request validator at {binary} did not return a valid protocol version "
        f"{_PROTOCOL_VERSION} response. {_INSTALL_HINT}"
    )
    try:
        result = subprocess.run(
            [binary, command],
            input=payload,
            capture_output=True,
            timeout=30,
            # An older binary may ignore the flag and try to start the server.
            env={**os.environ, "PORT": "pnms-offline-validator"},
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Request validation timed out. {incompatible}") from error
    except OSError as error:
        raise RuntimeError(
            f"Cannot run request validator at {binary}: {error}. {_INSTALL_HINT}"
        ) from error

    try:
        reply = json.loads(result.stdout) if result.returncode == 0 else None
    except ValueError as error:
        raise RuntimeError(incompatible) from error
    if (
        not isinstance(reply, dict)
        or type(reply.get("protocol_version")) is not int
        or reply["protocol_version"] != _PROTOCOL_VERSION
    ):
        raise RuntimeError(incompatible)
    return reply, incompatible


def resolve_request_ingress(
    manifest_path: Path, contents: bytes, *, repository: str | Path | None = None
) -> dict:
    """Read request ingress with the HTTP server's manifest interpretation."""
    reply, incompatible = _validator_reply(
        "--read-request-ingress", contents, repository
    )
    status = reply.get("status")
    if status == "invalid_manifest" and isinstance(reply.get("error"), str):
        raise ValueError(f"Invalid plugin manifest {manifest_path}: {reply['error']}")
    ingress = reply.get("ingress")
    if status != "resolved" or not isinstance(ingress, dict):
        raise RuntimeError(incompatible)
    return ingress


def validate_request_schema(
    value,
    schema,
    *,
    is_json_body: bool = False,
    validate_formats: bool = True,
    repository: str | Path | None = None,
) -> None:
    """Validate parameters, extracting them in Rust when given a JSON request body."""
    instance_key = "json_body" if is_json_body else "parameters"
    reply, incompatible = _validator_reply(
        "--validate-request",
        canonical(
            {
                "schema": schema,
                instance_key: value,
                "validate_formats": validate_formats,
            }
        ),
        repository,
    )

    status, errors = reply.get("status"), reply.get("errors")
    if status == "valid" and errors == []:
        return
    if (
        status in ("invalid_request", "invalid_schema", "invalid_json")
        and isinstance(errors, list)
        and errors
        and all(_valid_diagnostic(error) for error in errors)
    ):
        raise RequestValidationError(status, errors[0]["path"], errors[0]["message"])
    raise RuntimeError(incompatible)


def check_request_schema(schema, *, repository: str | Path | None = None) -> None:
    """Check schema compilation without requiring a matching request."""
    from jsonschema import SchemaError

    try:
        validate_request_schema(
            None, schema, repository=repository, validate_formats=False
        )
    except RequestValidationError as error:
        if error.status == "invalid_schema":
            raise SchemaError(str(error), path=error.path) from error
