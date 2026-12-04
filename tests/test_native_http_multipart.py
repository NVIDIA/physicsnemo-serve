"""Real multipart bytes pass through the same HTTP qualification submission path."""

from email.parser import BytesParser
from email.policy import default
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native-inference/deploy"))
from native_release_http_job import ServiceJob
from qa.scripts.run_native_cfd_http_job import HTTP


@pytest.mark.parametrize(
    ("content_types", "default_content_type", "upload", "operation"),
    [
        (["multipart/form-data"], "multipart/form-data", True, "refine"),
        (["multipart/form-data"], "multipart/form-data", False, "true"),
        (
            ["application/json", "multipart/form-data"],
            "multipart/form-data",
            False,
            None,
        ),
        (
            ["application/json", "multipart/form-data"],
            "application/json",
            False,
            "refine",
        ),
        (["application/json", "multipart/form-data"], "application/json", False, None),
    ],
)
def test_qualification_uses_sealed_ingress_and_checks_fixture_identity(
    tmp_path, content_types, default_content_type, upload, operation
):
    data = b"\x00\xff\x01\x80binary\r\ninput"
    fixture = tmp_path / "release" / "qualification" / "fixtures" / "features.bin"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(data)
    manifest = tmp_path / "release/plugin/workflow/plugin.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "ingress": {
                    "content_types": content_types,
                    "default_content_type": default_content_type,
                }
            }
        )
    )
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            content_type = self.headers["Content-Type"]
            captured.append((content_type, body))
            if content_type.split(";", 1)[0] not in content_types:
                self.send_response(415)
                self.end_headers()
                return
            self.send_response(202)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "workflow": "workflow",
                        "pipeline": ["schedule", "execute", "results"],
                        "run_id": "run-1",
                    }
                ).encode()
            )

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path.endswith("/status"):
                value = {"status": "succeeded"}
            else:
                value = {
                    "payload": {"answer": 3},
                    "execution": {
                        "run_id": "run-1",
                        "status": "succeeded",
                        "outputs": [],
                        "native": {
                            "source_sha": "a" * 40,
                            "release_image": "registry.example/native@sha256:"
                            + "b" * 64,
                            "runtime": "cpp",
                            "metadata": {"session_load_count": 1},
                        },
                    },
                }
            self.wfile.write(json.dumps(value).encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        args = SimpleNamespace(
            image="registry.example/native@sha256:" + "b" * 64,
            request_timeout=1,
            release_root=tmp_path / "release",
            output=tmp_path / "evidence",
            run_id="wire-transport",
        )
        args.output.mkdir()
        release = {
            "workflow": "workflow",
            "source_sha": "a" * 40,
            "bundle_digest": "c" * 64,
            "target": {},
            "qualification": {"required_cases": ["default"]},
            "models": {"primary": {}},
        }
        deployment = {
            "input_files": {
                "features": {
                    "required": upload,
                    "media_types": ["application/octet-stream"],
                    "max_size_bytes": 1024,
                }
            }
        }
        job = ServiceJob(args, release, deployment)
        case = {"request": {"scale": 2}, "expected": {"answer": 3}}
        if operation is not None:
            case["operation"] = operation
        if upload:
            case["files"] = {
                "features": {
                    "source": "fixtures/features.bin",
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                    "media_type": "application/octet-stream",
                }
            }
        http = HTTP(f"http://127.0.0.1:{server.server_port}")
        assert job.request(http, "fixture", case)[0] == "run-1"
        content_type, body = captured[0]
        if default_content_type == "application/json":
            assert content_type == default_content_type
            expected = {"parameters": {"scale": 2}}
            if operation is not None:
                expected["operation"] = operation
            assert json.loads(body) == expected
            return

        message = BytesParser(policy=default).parsebytes(
            b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body
        )
        assert message.is_multipart(), "qualification posted JSON instead of multipart"
        parts = {
            part.get_param("name", header="content-disposition"): part
            for part in message.iter_parts()
        }
        assert json.loads(parts["parameters"].get_payload(decode=True)) == {"scale": 2}
        if operation is not None:
            assert (
                json.loads(parts.pop("operation").get_payload(decode=True)) == operation
            )
        if not upload:
            assert set(parts) == {"parameters"}
            return

        assert parts["features"].get_payload(decode=True) == data
        assert parts["features"].get_content_type() == "application/octet-stream"
        with pytest.raises(ValueError, match="missing a required ingress file"):
            job.request(http, "missing", {**case, "files": {}})
        fixture.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="fixture"):
            job.request(http, "tampered", case)
        assert len(captured) == 1, "changed fixture was submitted"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
