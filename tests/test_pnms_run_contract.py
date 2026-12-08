"""Direct native execution uses the same public schemas as HTTP serving."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

from jsonschema import SchemaError
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import native  # noqa: E402
from pnms_app.common import parse_json, write_json  # noqa: E402
from pnms_app.request_schema import (  # noqa: E402
    RequestValidationError,
    check_request_schema,
    validate_request_schema,
)


@pytest.mark.parametrize("token", ["1" + "0" * 400, "-1" + "0" * 400])
def test_json_rejects_integer_tokens_that_overflow_wire_numbers(token):
    with pytest.raises(ValueError, match="nonfinite JSON value"):
        parse_json(f'{{"nested": [{token}]}}')


@pytest.mark.parametrize(
    "token, expected",
    [
        ("true", True),
        ("false", False),
        ("0", 0),
        ("-0", -0.0),
        ("-0.0", -0.0),
        ("-9223372036854775808", -(2**63)),
        ("9223372036854775807", 2**63 - 1),
        ("9223372036854775808", 2**63),
        ("18446744073709551615", 2**64 - 1),
        ("-9223372036854775809", -9.223372036854776e18),
        ("18446744073709551616", 1.8446744073709552e19),
        ("18446744073709551617", 1.8446744073709552e19),
        ("1e308", 1e308),
    ],
)
def test_json_numbers_preserve_http_wire_representation(token, expected):
    actual = parse_json(token)
    assert actual == expected
    assert type(actual) is type(expected)
    if isinstance(expected, float):
        assert math.copysign(1, actual) == math.copysign(1, expected)


@pytest.mark.parametrize("content_type", ["application/json", "multipart/form-data"])
def test_python_dev_rejects_overflowing_integer_before_hooks(tmp_path, content_type):
    source = tmp_path / "numeric-python"

    def cli(*arguments):
        return subprocess.run(
            [sys.executable, str(ROOT / "pnms"), *map(str, arguments)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
        )

    initialized = cli("init", source)
    assert initialized.returncode == 0, initialized.stderr or initialized.stdout
    manifest_path = source / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
    }
    manifest["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "default_content_type": "application/json",
        "json_schema_inline": schema,
        "form_schema_inline": schema,
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    marker = tmp_path / "hook-called"
    workflow = source / "workflow.py"
    workflow.write_text(
        workflow.read_text().replace(
            "        return ScaffoldOutput(",
            "        from pathlib import Path\n"
            f"        Path({str(marker)!r}).write_text('run invoked')\n"
            "        return ScaffoldOutput(",
        )
    )
    request = tmp_path / "request.json"

    def run(token):
        body = f'{{"value": {token}}}'
        if content_type == "multipart/form-data":
            body = f'{{"form_fields": {body}, "files": {{}}}}'
        request.write_text(body)
        return cli(
            "run", source, "--dev", "--input", request, "--content-type", content_type
        )

    rejected_boolean = run("true")
    assert rejected_boolean.returncode == 2, rejected_boolean.stderr
    assert 'is not of type "integer"' in rejected_boolean.stderr
    assert not marker.exists()

    accepted = run("7")
    assert accepted.returncode == 0, accepted.stderr or accepted.stdout
    assert json.loads(accepted.stdout)["result"]["doubled"] == 14
    assert marker.read_text() == "run invoked"
    marker.unlink()

    rejected_integer = run("1" + "0" * 400)
    assert rejected_integer.returncode == 2, (
        rejected_integer.stderr or rejected_integer.stdout
    )
    assert "nonfinite JSON value" in rejected_integer.stderr
    assert not marker.exists()


@pytest.mark.parametrize("stage", ["request", "result", "nonfinite"])
def test_direct_run_rejects_public_contract_violation(tmp_path, monkeypatch, stage):
    root = tmp_path / "bundle"
    write_json(
        root / "bundle.json",
        {"workflow": {"runner": "runner", "config": "configuration/workflow.json"}},
    )
    write_json(root / "configuration/workflow.json", {"models": {}})
    (root / "runner").write_text("runner")
    schema = {
        "type": "object",
        "required": ["score"],
        "properties": {"score": {"type": "number", "minimum": 0}},
        "additionalProperties": False,
    }
    write_json(root / "configuration/request.schema.json", schema)
    write_json(root / "configuration/result.schema.json", schema)
    request = tmp_path / "request.json"
    request.write_text(
        '{"score": NaN}'
        if stage == "nonfinite"
        else '{"score": -1}'
        if stage == "request"
        else '{"score": 1}'
    )
    executed = []

    def execute(command, **kwargs):
        executed.append(command)
        write_json(
            Path(command[command.index("--output") + 1]), {"payload": {"score": -1}}
        )

    monkeypatch.setattr(native, "_execute", execute)
    with pytest.raises(ValueError, match="schema|finite|JSON"):
        native.run_bundle(root, request, tmp_path / "attempt")
    assert bool(executed) == (stage == "result")


def test_native_run_validates_request_date_time(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    write_json(
        root / "bundle.json",
        {"workflow": {"runner": "runner", "config": "configuration/workflow.json"}},
    )
    write_json(root / "configuration/workflow.json", {"models": {}})
    (root / "runner").write_text("runner")
    schema = {
        "type": "object",
        "required": ["when"],
        "properties": {"when": {"type": "string", "format": "date-time"}},
    }
    write_json(root / "configuration/request.schema.json", schema)
    write_json(root / "configuration/result.schema.json", schema)
    request = tmp_path / "request.json"
    executed = []

    def execute(command, **kwargs):
        executed.append(command)
        write_json(
            Path(command[command.index("--output") + 1]),
            {"payload": {"when": "tomorrow afternoon"}},
        )

    monkeypatch.setattr(native, "_execute", execute)
    write_json(request, {"when": "2026-12-06T09:05:00-05:00"})
    accepted = native.run_bundle(root, request, tmp_path / "accepted")
    assert accepted["result"]["payload"] == {"when": "tomorrow afternoon"}

    write_json(request, {"when": "tomorrow afternoon"})
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match='native request schema.*is not a "date-time"'):
        native.run_bundle(root, request, rejected)
    assert len(executed) == 1
    assert not rejected.exists()


@pytest.mark.parametrize("source", ["configured", "path", "checkout"])
def test_request_validator_binary_precedence(tmp_path, monkeypatch, source):
    binary_name = "inference_server.exe" if os.name == "nt" else "inference_server"
    repository = tmp_path / "repo"
    checkout = repository / "target" / "debug" / binary_name
    installed = tmp_path / "bin" / binary_name
    configured = tmp_path / "override" / binary_name
    for binary in (checkout, installed, configured):
        binary.parent.mkdir(parents=True)
        binary.touch()
        binary.chmod(0o755)

    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.delenv("PNMS_SERVICE_BIN_DIR", raising=False)
    monkeypatch.setenv("PATH", str(installed.parent))
    if source == "configured":
        monkeypatch.setenv("PNMS_SERVICE_BIN_DIR", str(configured.parent))
    elif source == "checkout":
        installed.unlink()

    def run(command, **kwargs):
        expected = checkout if source == "checkout" else installed
        reply = {
            "protocol_version": 1 if Path(command[0]) == expected else 0,
            "status": "valid",
            "errors": [],
        }
        return subprocess.CompletedProcess(
            command, 0, stdout=json.dumps(reply).encode()
        )

    monkeypatch.setattr(subprocess, "run", run)
    if source == "configured":
        with pytest.raises(RuntimeError, match="valid protocol version 1") as error:
            validate_request_schema({}, {}, repository=repository)
        assert str(configured) in str(error.value)
    else:
        validate_request_schema({}, {}, repository=repository)


def test_request_can_disable_format_assertions_without_disabling_types():
    schema = {"type": "string", "format": "date-time"}
    validate_request_schema("tomorrow afternoon", schema, validate_formats=False)
    with pytest.raises(RequestValidationError, match='is not of type "string"'):
        validate_request_schema(7, schema, validate_formats=False)
    with pytest.raises(RequestValidationError, match='is not a "date-time"'):
        validate_request_schema("tomorrow afternoon", schema)


def test_check_request_schema_uses_rust_regex_syntax_without_requiring_an_instance():
    check_request_schema({"type": "string", "pattern": r"^\p{L}+$"})
    with pytest.raises(SchemaError, match="regex"):
        check_request_schema({"type": "string", "pattern": "["})


@pytest.mark.parametrize(
    "format_name, value, accepted",
    [
        ("uuid", "8C9D0859-C73C-4471-BC13-91C68F451292", True),
        ("uuid", "8c9d0859-c73c-4471-bc13-91c68f451292-", False),
        ("uuid", "１c9d0859-c73c-4471-bc13-91c68f451292", False),
        ("uuid", "8c9d0859-c73c-4471-bc13-91c68f4512_2", False),
        ("uri", "https://user@[::ffff:192.0.2.1]:443/a", True),
        ("uri", "https://[v1.foo:001.2.3.4]/", True),
        ("uri", "https://example.com/a\n", False),
        ("uri", "https://user@[::ffff:192.00.2.1]:443/a", False),
        ("uri-reference", "//[::ffff:192.0.2.1]/a", True),
        ("uri-reference", "relative/path\n", False),
        ("uri-reference", "//[::ffff:192.00.2.1]/a", False),
        ("uri-template", "/foo%2f{?query:4,tags*,%2f}", True),
        ("uri-template", "/foo%{var}", False),
        ("uri-template", "/foo{var.empty}", False),
        ("uri-template", "/foo{var:0}", False),
        ("uri-template", "/foo{Var}", False),
        ("uri-template", "/foo%2F{var}", False),
        ("idn-hostname", "XN--BCHER-KVA.example", True),
        ("idn-hostname", "xn---9uc", False),
    ],
)
def test_request_formats_match_http_wire_syntax(format_name, value, accepted):
    schema = {"format": format_name}
    if accepted:
        validate_request_schema(value, schema)
    else:
        with pytest.raises(RequestValidationError, match=f'is not a "{format_name}"'):
            validate_request_schema(value, schema)
