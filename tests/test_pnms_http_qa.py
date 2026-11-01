"""Unit evidence contracts for the finite Lepton HTTP runner (no live inference service)."""

from __future__ import annotations

import copy
import hashlib
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import struct
import sys
import threading
import time
from types import SimpleNamespace
from urllib import request as urllib_request
from urllib.response import addinfourl

import pytest

from qa.native_inference import pnms_http_job as job
from qa.native_inference import pnms_local_job as local_job


TARGET = {
    "name": "native.aoti.tensor",
    "runtime": "cpp",
    "workflow": "aoti-tensor",
    "source_sha": "a" * 40,
    "bundle_digest": "b" * 64,
    "model_count": 1,
    "runtime_identity": {"kind": "bundle", "value": "b" * 64},
}


@pytest.fixture
def isolated_fault_probe(tmp_path, monkeypatch):
    import http.server
    import ssl

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "application-cli/src")
    )
    # Initialize the client HTTPS opener before installing the server TLS stub.
    import_module("pnms_app.service")
    configuration = tmp_path / "original-deployment.json"
    job.write_json(
        configuration,
        {
            "workflow_id": TARGET["workflow"],
            "executor_class": "native.compiled",
            "input_artifacts": {},
            "ingress_root": str(tmp_path / "ingress"),
        },
    )
    state = SimpleNamespace(
        retired_change=lambda worker: None,
        registry_change=lambda registry: registry,
        owner_lease=None,
        returncode=1,
        environment={},
        lease_queries=[],
        cleanup=[],
        term_timeout=False,
    )

    class Child:
        returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, sig):
            state.cleanup.append(sig)
            if not state.term_timeout:
                self.returncode = 1

        def wait(self, *, timeout):
            state.cleanup.append(("wait", timeout))
            if self.returncode is None:
                raise subprocess.TimeoutExpired("mock-native-worker", timeout)
            return self.returncode

        def kill(self):
            state.cleanup.append(signal.SIGKILL)
            self.returncode = -signal.SIGKILL

    child = Child()

    class Server:
        server_port = 8443
        socket = object()

        def __init__(self, *_args):
            pass

        def serve_forever(self):
            pass

        def shutdown(self):
            state.cleanup.append("server shutdown")

        def server_close(self):
            state.cleanup.append("server close")

    class TLS:
        def __init__(self, *_args):
            pass

        def load_cert_chain(self, *_args):
            pass

        def wrap_socket(self, connection, **_kwargs):
            return connection

    class Event:
        def set(self):
            pass

        def wait(self, *_args):
            return not state.term_timeout

    class Thread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

        def join(self, *, timeout):
            state.cleanup.append(("thread join", timeout))

    def launch(_argv, **kwargs):
        state.environment = kwargs["env"]
        state.log = kwargs["stdout"]
        state.log.write("message lease ownership lost\n")
        return child

    def enqueue(_stream, _fields):
        child.returncode = state.returncode
        return "1-0"

    def registry(_client):
        worker = {
            "deployment_id": state.environment["NATIVE_DEPLOYMENT_ID"],
            "worker_instance_id": "original-worker",
            "worker_slot": "0",
            "pid": 101,
            "workflow_id": TARGET["workflow"],
            "executor_class": "native.compiled",
            "device_uuid": "GPU-owned",
            "device_index": 0,
            "runtime_identity": TARGET["runtime_identity"],
            "bundle_digest": TARGET["bundle_digest"],
            "deployment_sha256": "d" * 64,
            "stream": "owned-execute-stream",
            "status": "available",
        }
        if child.poll() is not None:
            worker.update(
                status="warming",
                model_cache={
                    "schema_version": 1,
                    "scope": "process",
                    "entries": [],
                    "total_entries": 0,
                    "warmup": {
                        "workflow_id": TARGET["workflow"],
                        "status": "warming",
                        "reason": "restart_pending",
                    },
                },
            )
            state.retired_change(worker)
            return state.registry_change({"original-slot": worker})
        return {"original-slot": worker}

    def owner(key):
        state.lease_queries.append(key)
        return state.owner_lease

    def events(_client, stream, _run):
        if state.kind == "lease_cancellation":
            return []
        if stream.endswith("release"):
            return [{"status": "failed"}]
        return [
            {
                "status": "failed",
                "execution": {
                    "status": "failed",
                    "error": "native request deadline exceeded",
                },
            }
        ]

    def scan(*, match):
        state.cleanup.append(("scan", match, state.log.closed))
        return [match.removesuffix("*") + "results"]

    client = SimpleNamespace(
        scan_iter=scan,
        delete=lambda *keys: state.cleanup.append(("delete", keys)),
        xadd=enqueue,
        xinfo_groups=lambda _stream: [{"name": "group"}],
        xpending_range=lambda *_args: [{"consumer": "original"}],
        xpending=lambda *_args: {"pending": int(state.kind != "deadline")},
        xclaim=lambda *_args, **_kwargs: None,
        get=owner,
    )
    monkeypatch.setattr(job, "_redis", lambda _plan: client)
    monkeypatch.setattr(job, "_registry", registry)
    monkeypatch.setattr(job, "_event_payloads", events)
    monkeypatch.setattr(job, "fixture_files", lambda *_args: {})
    monkeypatch.setattr(http.server, "ThreadingHTTPServer", Server)
    monkeypatch.setattr(ssl, "SSLContext", TLS)
    monkeypatch.setattr(job, "threading", SimpleNamespace(Event=Event, Thread=Thread))
    monkeypatch.setattr(job.subprocess, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(job.subprocess, "Popen", launch)
    monkeypatch.setattr(job.time, "sleep", lambda _seconds: None)
    plan = {
        "processes": [
            {
                "name": "native-worker",
                "argv": ["mock-native-worker", str(configuration)],
                "env": {"PNMS_BUNDLE_DIGEST": TARGET["bundle_digest"]},
            }
        ]
    }

    def run(kind):
        state.kind = kind
        return job.isolated_worker_fault(
            plan,
            TARGET,
            {"request": {}, "files": {}},
            kind=kind,
            output=tmp_path / "fault",
            timeout=1,
        )

    return run, state, tmp_path / "fault"


def test_isolated_fault_term_timeout_still_cleans_up_owned_resources(
    isolated_fault_probe,
):
    run, state, output = isolated_fault_probe
    state.returncode = None
    state.term_timeout = True

    with pytest.raises(ValueError, match="Isolated worker cleanup exceeded deadline"):
        run("deadline")

    prefix = state.environment["REDIS_STREAM_PREFIX"]
    assert state.cleanup == [
        signal.SIGTERM,
        ("wait", 15),
        signal.SIGKILL,
        ("wait", 5),
        "server shutdown",
        "server close",
        ("thread join", 5),
        ("scan", prefix + "*", True),
        ("delete", (prefix + "results",)),
    ]
    assert state.log.closed
    assert "ownership lost" in (output / "worker.log").read_text()


@pytest.mark.parametrize("kind", ["deadline", "lease_cancellation"])
def test_isolated_fault_requires_retained_warming_slot_and_released_owner(
    isolated_fault_probe, kind
):
    run, state, output = isolated_fault_probe
    evidence = run(kind)
    assert evidence["returncode"] == 1
    assert evidence["no_late_success"] is True
    snapshot = json.loads((output / "fault-registry.json").read_text())
    assert snapshot["registry_field"] == "original-slot"
    assert snapshot["selected_registry"]["original-slot"]["status"] == "warming"
    assert snapshot["owner_lease"] is None
    assert state.lease_queries == [
        "native:worker-lease:" + job.hashlib.sha256(b"original-slot").hexdigest()
    ]


@pytest.mark.parametrize("kind", ["deadline", "lease_cancellation"])
@pytest.mark.parametrize("inventory", ["absent", "different-slot", "duplicate"])
def test_isolated_fault_rejects_lost_or_changed_durable_slot(
    isolated_fault_probe, kind, inventory
):
    run, state, output = isolated_fault_probe

    def change(registry):
        worker = registry["original-slot"]
        if inventory == "absent":
            return {}
        if inventory == "different-slot":
            return {"replacement-slot": worker}
        return {**registry, "duplicate-slot": worker}

    state.registry_change = change
    with pytest.raises(ValueError):
        run(kind)
    assert (output / "fault-registry.json").is_file()


@pytest.mark.parametrize("kind", ["deadline", "lease_cancellation"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "available"),
        ("status", "busy"),
        ("worker_instance_id", "replacement-worker"),
        ("pid", 102),
        ("worker_slot", "1"),
        ("deployment_id", "foreign"),
        ("stream", "foreign"),
        ("workflow_id", "foreign"),
        ("executor_class", "foreign"),
        ("device_uuid", "foreign"),
        ("device_index", 1),
        ("runtime_identity", {"kind": "bundle", "value": "e" * 64}),
        ("bundle_digest", "e" * 64),
        ("deployment_sha256", "e" * 64),
        ("model_cache.entries", [{"status": "loaded"}]),
        ("model_cache.total_entries", 1),
        ("model_cache.warmup.status", "succeeded"),
        ("model_cache.warmup.reason", "startup"),
        ("model_cache.warmup.workflow_id", "foreign"),
    ],
)
def test_isolated_fault_rejects_admission_or_changed_identity(
    isolated_fault_probe, kind, field, value
):
    run, state, output = isolated_fault_probe

    def change(worker):
        keys = field.split(".")
        for key in keys[:-1]:
            worker = worker[key]
        worker[keys[-1]] = value

    state.retired_change = change
    with pytest.raises(ValueError):
        run(kind)
    snapshot = json.loads((output / "fault-registry.json").read_text())
    assert "original-slot" in snapshot["selected_registry"]


@pytest.mark.parametrize("kind", ["deadline", "lease_cancellation"])
@pytest.mark.parametrize("failure", ["live-lease", "successful-exit", "completion"])
def test_isolated_fault_saves_registry_before_other_fault_assertions(
    isolated_fault_probe, monkeypatch, kind, failure
):
    run, state, output = isolated_fault_probe
    if failure == "live-lease":
        state.owner_lease = "original-worker"
    elif failure == "successful-exit":
        state.returncode = 0
    else:
        monkeypatch.setattr(
            job, "_event_payloads", lambda *_args: [{"status": "succeeded"}]
        )
    with pytest.raises(ValueError):
        run(kind)
    snapshot = json.loads((output / "fault-registry.json").read_text())
    assert snapshot["owner_lease"] == state.owner_lease


@pytest.mark.parametrize("lost_slot", [True, False])
def test_worker_recovery_requires_durable_slot_throughout_restart(
    tmp_path, monkeypatch, lost_slot
):
    before = {
        "deployment_id": "owned-deployment",
        "worker_instance_id": "original-worker",
        "pid": 101,
        "stream": "owned-execute-stream",
        "status": "available",
    }
    after = {**before, "worker_instance_id": "replacement-worker", "pid": 102}
    restarting = {**before, "status": "warming"}
    snapshots = iter(
        [
            {"original-slot": before},
            {} if lost_slot else {"original-slot": restarting},
            {"original-slot": after},
        ]
    )
    monkeypatch.setattr(job, "_redis", lambda _plan: object())
    monkeypatch.setattr(job, "_registry", lambda _client: next(snapshots))
    monkeypatch.setattr(
        job,
        "_owned_processes",
        lambda _pid: {
            "native-worker": [{"pid": 101, "start": 1}],
            "redis-server": [{"pid": 99, "start": 1}],
        },
    )
    monkeypatch.setattr(job.os, "readlink", lambda _path: "/mock/native-worker")
    # Model the Linux runner's signal capability on every CPU test host.
    monkeypatch.setattr(job.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(job.os, "kill", lambda *_args: None)
    monkeypatch.setattr(job.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        job, "exercise_request", lambda *_args, **_kwargs: {"run_id": "replay"}
    )
    report = ready()
    report["native"]["worker_instance_id"] = "replacement-worker"
    http = SimpleNamespace(request=lambda _path: (200, report))

    def recover():
        return job.recover_worker(
            SimpleNamespace(pid=100, poll=lambda: None),
            http,
            TARGET,
            ready(),
            {"deployment_id": "owned-deployment"},
            {},
            output=tmp_path,
            startup_timeout=1,
            request_timeout=1,
        )

    if lost_slot:
        with pytest.raises(ValueError, match="durable.*slot"):
            recover()
    else:
        assert recover()["worker_after"]["worker_instance_id"] == "replacement-worker"


def ready():
    return {
        "ready": True,
        "native": {
            "ready": True,
            "workflow_id": TARGET["workflow"],
            "bundle_digest": TARGET["bundle_digest"],
            "deployment_id": "owned-deployment",
            "runtime_identity": TARGET["runtime_identity"],
            "worker_instance_id": "worker-1",
        },
    }


@pytest.mark.parametrize(
    "ready_after,accepted", [(0.5, True), (1.0, False), (2.0, False)]
)
def test_readiness_polls_with_one_startup_deadline(monkeypatch, ready_after, accepted):
    started = now = 100.0
    requests = []
    report = ready()

    def sleep(seconds):
        nonlocal now
        now += seconds

    def request(path, *, deadline=None):
        nonlocal now
        requests.append((path, deadline))
        if len(requests) == 1:
            return 503, {}
        now = started + ready_after
        return 200, report

    monkeypatch.setattr(
        job, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    )

    def wait_ready():
        return job._wait_ready(
            SimpleNamespace(request=request),
            TARGET,
            process=None,
            deployment_id="owned-deployment",
            timeout=1,
        )

    if accepted:
        assert wait_ready() is report
    else:
        with pytest.raises(
            TimeoutError, match="Public HTTP service did not become ready"
        ):
            wait_ready()
    assert requests == [("/readyz", started + 1)] * 2


@pytest.mark.parametrize("selected_build", ["accepted", "alias", "newer"])
def test_host_readiness_checks_which_build_the_service_launched(
    tmp_path, selected_build
):
    builds = tmp_path / ".pnms/builds"
    bundle = builds / "accepted/bundle"
    bundle.mkdir(parents=True)
    (builds / "alias").symlink_to(bundle.parent, target_is_directory=True)
    target = {**TARGET, "bundle": str(bundle)}
    launch = tmp_path / "launch.json"
    job.write_json(
        launch,
        {
            "deployment_id": "owned-deployment",
            "bundle_digest": target["bundle_digest"],
            "environment": {
                "WORKER_RUNTIME_CONFIG": str(
                    builds
                    / selected_build
                    / "bundle/configuration/worker_runtime_config.json"
                )
            },
        },
    )
    requested = []

    def request(path, *, deadline):
        requested.append(path)
        return 200, ready()

    def wait_ready():
        return job._wait_ready(
            SimpleNamespace(request=request),
            target,
            process=None,
            deployment_id=None,
            timeout=1,
            launch=launch,
        )

    if selected_build != "newer":
        assert wait_ready() == ready()
        assert requested == ["/readyz"]
    else:
        with pytest.raises(ValueError, match="Public serve launched another build"):
            wait_ready()
        assert not requested


@pytest.mark.parametrize(
    "field,value",
    [
        ("bundle_digest", "foreign"),
        ("deployment_id", "foreign"),
        ("workflow_id", "foreign"),
        ("runtime_identity", {"kind": "registry-image", "value": "foreign"}),
    ],
)
def test_readiness_rejects_other_bundle_deployment_workflow_or_identity(field, value):
    report = copy.deepcopy(ready())
    report["native"][field] = value
    with pytest.raises(ValueError):
        job.assert_readiness(report, TARGET, deployment_id="owned-deployment")


def result():
    return {
        "payload": {"values": [3, -3, 1.5, 9]},
        "execution": {
            "run_id": "run-1",
            "status": "succeeded",
            "native": {
                "runtime": "cpp",
                "source_sha": TARGET["source_sha"],
                "runtime_identity": TARGET["runtime_identity"],
                "metadata": {"session_load_count": 1},
            },
        },
    }


@pytest.mark.parametrize(
    ("overlap", "first_completion", "colliding_paths"),
    [
        pytest.param(
            "sequential", "2026-12-07T00:00:00.010500123+00:00", False, id="sequential"
        ),
        pytest.param(
            "sequential", "2026-12-07T00:00:00.011000000+00:00", False, id="touching"
        ),
        pytest.param(
            "ambiguous",
            "2026-12-07T00:00:00.011000001+00:00",
            False,
            id="ambiguous-by-one-nanosecond",
        ),
        pytest.param(
            "overlapping",
            "2026-12-07T00:00:00.012000000+00:00",
            False,
            id="overlapping",
        ),
        pytest.param(
            "sequential", "2026-12-07T00:00:00.010500123+00:00", True, id="collision"
        ),
    ],
)
def test_release_overlap_reports_lifetimes_and_requires_output_isolation(
    tmp_path, overlap, first_completion, colliding_paths
):
    target = {
        **TARGET,
        "release_acceptance": True,
        "application_fixtures": {"sha256": "f" * 64},
    }
    artifact = b"output-bytes"
    identity = {
        "sha256": hashlib.sha256(artifact).hexdigest(),
        "size_bytes": len(artifact),
    }
    fixtures = [
        {
            "name": name,
            "request": {"input": name},
            "expected": {"values": [3, -3, 1.5, 9]},
            "expected_artifacts": {"answer.bin": identity},
        }
        for name in ("first", "second")
    ]
    first_completed = threading.Event()

    class HTTP:
        def request(self, path, *, body=None, deadline=None):
            if body is not None:
                run_id = body["parameters"]["input"]
                if overlap == "sequential":
                    if run_id == "first":
                        first_completed.set()
                    else:
                        assert first_completed.wait(timeout=1)
                return 202, {
                    "run_id": run_id,
                    "workflow": target["workflow"],
                    "operation": "run",
                    "pipeline": ["schedule", "execute", "results"],
                }
            run_id = path.split("/")[-2]
            if path.endswith("/status"):
                return 200, {
                    "status": "succeeded",
                    "api_received_at": "1796601600005"
                    if run_id == "first"
                    else "1796601600011",
                }
            report = result()
            report["execution"].update(
                run_id=run_id,
                outputs=[
                    {
                        "name": "answer.bin",
                        **identity,
                        "storage_path": f"/outputs/{'shared' if colliding_paths else run_id}/answer.bin",
                    }
                ],
                completed_at=first_completion
                if run_id == "first"
                else "2026-12-07T00:00:00.013000000+00:00",
            )
            report["execution"]["native"]["attempt"] = f"attempt-{run_id}"
            return 200, report

        def download(self, path, destination, *, expected, deadline):
            assert expected == identity
            destination.parent.mkdir(parents=True)
            destination.write_bytes(artifact)
            return identity

    if colliding_paths:
        with pytest.raises(ValueError, match="output paths are not isolated"):
            job.exercise_overlap(HTTP(), target, fixtures, output=tmp_path, timeout=2)
    else:
        evidence = job.exercise_overlap(
            HTTP(), target, fixtures, output=tmp_path, timeout=2
        )
        assert evidence["output_isolation"] == "passed"
        assert evidence["lifetime_overlap"] == overlap


@pytest.mark.parametrize(
    "mutation", ["source", "run-id", "value", "nan", "session", "identity"]
)
def test_result_requires_independent_numerical_and_execution_evidence(mutation):
    report = copy.deepcopy(result())
    if mutation == "source":
        report["execution"]["native"]["source_sha"] = "f" * 40
    elif mutation == "run-id":
        report["execution"]["run_id"] = "another-run"
    elif mutation == "value":
        report["payload"]["values"][0] = 99
    elif mutation == "nan":
        report["payload"]["values"][0] = float("nan")
    elif mutation == "session":
        report["execution"]["native"]["metadata"]["session_load_count"] = 2
    else:
        report["execution"]["native"]["runtime_identity"] = {
            "kind": "image-config",
            "value": "sha256:" + "b" * 64,
        }
    with pytest.raises(ValueError):
        job.assert_result(
            report, run_id="run-1", target=TARGET, values=[1, -2, 0.25, 4]
        )


def summary():
    return {
        "schema_version": 1,
        "run_id": "unit-run",
        "source_sha": "a" * 40,
        "image_digest": "registry/qa@sha256:" + "c" * 64,
        "status": "passed",
        "qa_scope": "host-http",
        "targets": [TARGET],
        "expected_cases": ["environment"]
        + [TARGET["name"] + "." + op for op in job.OPERATIONS],
        "cases": [
            {"name": name, "status": "passed"}
            for name in ["environment"]
            + [TARGET["name"] + "." + op for op in job.OPERATIONS]
        ],
    }


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "skipped", "foreign-image", "foreign-bundle"]
)
def test_http_summary_cannot_pass_with_incomplete_or_foreign_evidence(mutation):
    report = copy.deepcopy(summary())
    if mutation == "missing":
        report["cases"].pop()
    elif mutation == "duplicate":
        report["cases"].append(report["cases"][0])
    elif mutation == "skipped":
        report["cases"][0]["status"] = "skipped"
    elif mutation == "foreign-image":
        report["image_digest"] = "registry/other@sha256:" + "d" * 64
    else:
        report["targets"][0]["bundle_digest"] = "f" * 64
    with pytest.raises(ValueError):
        job.validate_summary(
            report,
            run_id="unit-run",
            source_sha="a" * 40,
            image_digest="registry/qa@sha256:" + "c" * 64,
            targets=[TARGET],
        )


def test_owned_service_shutdown_waits_for_controlled_exit():
    events = []

    class Process:
        pid = 123456789

        def poll(self):
            return None

        def send_signal(self, value):
            events.append(("signal", value))

        def wait(self, timeout):
            events.append(("wait", timeout))
            return 0

    report = job.OwnedService(Process(), timeout=7).close()
    assert events == [("signal", signal.SIGINT), ("wait", 7)]
    assert report["stopped"] is True


def test_good_native_evidence_is_accepted():
    job.assert_readiness(ready(), TARGET, deployment_id="owned-deployment")
    job.assert_result(result(), run_id="run-1", target=TARGET, values=[1, -2, 0.25, 4])
    job.validate_summary(
        summary(),
        run_id="unit-run",
        source_sha="a" * 40,
        image_digest="registry/qa@sha256:" + "c" * 64,
        targets=[TARGET],
    )


def controller_args(tmp_path, monkeypatch, *extra):
    from scripts import run_lepton_pnms_http_qa as controller

    monkeypatch.delenv("LEPTON_WORKSPACE_TOKEN", raising=False)
    monkeypatch.setattr(
        controller,
        "committed_source_sha256",
        lambda repository, _revision, relative: job.sha256(repository / relative),
    )
    args = controller.build_parser().parse_args(
        [
            "--image",
            "registry/qa@sha256:" + "c" * 64,
            "--expected-source-sha",
            "a" * 40,
            "--run-id",
            "unit-run",
            "--artifact-dir",
            str(tmp_path),
            "--workspace-id",
            "unit-workspace",
            "--node-group",
            "unit-group",
            "--pull-secret",
            "unit-secret",
            "--resource-shape",
            "gpu.h100-sxm",
            "--nfs-mount-base",
            "/mnt/shared",
            *extra,
        ]
    )
    return controller, args


def test_http_controller_forwards_verified_local_handoff_without_nested_docker(
    tmp_path, monkeypatch
):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--local-summary",
        "/outputs/native-inference/local-run/summary.json",
        "--include-python",
    )
    command = controller.build_job_command(args, "owned-job")
    remote = shlex.split(command[command.index("--command") + 1])
    assert remote[:3] == ["exec", "/opt/nvidia/nvidia_entrypoint.sh", "python3"]
    assert remote[3] == "-B"
    assert remote[4] == "/workspace/qa/native_inference/pnms_http_job.py"
    assert remote[remote.index("--local-summary") + 1] == args.local_summary
    assert remote[remote.index("--mount-root") + 1] == "/outputs"
    assert remote[remote.index("--output") + 1] == "/outputs/native-inference/unit-run"
    assert (
        "--include-python" in remote and "docker" not in remote and "pip" not in remote
    )
    assert command[command.index("--num-workers") + 1] == "1"
    assert command[command.index("--max-failure-retry") + 1] == "0"


@pytest.mark.parametrize(
    ("mode", "runner", "expected_runner"),
    [
        ("host", None, "/workspace/qa/native_inference/pnms_http_job.py"),
        ("image", None, "/outputs/staged/source/qa/native_inference/pnms_http_job.py"),
        ("image", "/outputs/runner.py", "/outputs/runner.py"),
    ],
)
def test_http_controller_keeps_source_and_runner_paths_independent(
    tmp_path, monkeypatch, mode, runner, expected_runner
):
    controller, args = controller_args(tmp_path, monkeypatch)
    args.mode = mode
    args.runner = runner
    args.repository = "/outputs/staged/source"
    command = controller.build_job_command(args, "unit-job")
    remote = shlex.split(command[command.index("--command") + 1])
    assert remote[remote.index("-B") + 1] == expected_runner
    assert remote[remote.index("--repository") + 1] == args.repository
    assert remote[remote.index("--expected-runner-sha256") + 1] == job.sha256(
        job.__file__
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX container shell")
@pytest.mark.parametrize("entrypoint_mode", [None, 0o644, 0o755])
def test_http_image_controller_runs_with_optional_nvidia_entrypoint(
    tmp_path, monkeypatch, entrypoint_mode
):
    controller, args = controller_args(tmp_path, monkeypatch, "--mode", "image")
    entrypoint = tmp_path / "nvidia entrypoint.sh"
    if entrypoint_mode is not None:
        entrypoint.write_text(
            '#!/bin/sh\nexport PNMS_TEST_ENTRYPOINT_INVOKED=1\nexec "$@"\n'
        )
        entrypoint.chmod(entrypoint_mode)
    monkeypatch.delenv("PNMS_TEST_ENTRYPOINT_INVOKED", raising=False)
    runner = tmp_path / "staged runner.py"
    runner.write_text(
        "import json, os, sys\n"
        'print(json.dumps([sys.argv, os.getenv("PNMS_TEST_ENTRYPOINT_INVOKED")]))\n'
        "sys.exit(37)\n"
    )
    args.python = sys.executable
    args.runner = str(runner)
    args.repository = "/outputs/staged folder/$source's snapshot"

    command = controller.build_job_command(args, "unit-job")
    remote = command[command.index("--command") + 1].replace(
        "/opt/nvidia/nvidia_entrypoint.sh", shlex.quote(str(entrypoint))
    )
    process = subprocess.run(
        ["/bin/sh", "-c", remote],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )

    assert process.returncode == 37, process.stderr
    argv, wrapper_invoked = json.loads(process.stdout)
    assert wrapper_invoked == ("1" if entrypoint_mode == 0o755 else None)
    assert argv[0] == str(runner)
    assert argv[argv.index("--mode") + 1] == "image"
    assert argv[argv.index("--repository") + 1] == args.repository


def test_owned_service_timeout_kills_its_process_without_using_an_unowned_group(
    monkeypatch,
):
    events = []

    class Process:
        pid = 123456789

        def poll(self):
            return None

        def send_signal(self, value):
            events.append(("signal", value))

        def wait(self, timeout):
            events.append(("wait", timeout))
            if timeout == 7:
                raise subprocess.TimeoutExpired("owned-service", timeout)
            return -9

        def kill(self):
            events.append(("kill", self.pid))

    monkeypatch.setattr(
        job.os,
        "killpg",
        lambda *a: pytest.fail("Unowned process group was targeted"),
        raising=False,
    )
    with pytest.raises(ValueError, match="shutdown deadline"):
        job.OwnedService(Process(), timeout=7).close()
    assert ("kill", Process.pid) in events


def test_public_request_posts_once_while_waiting_for_the_same_run_result(
    tmp_path, monkeypatch
):
    responses = iter(
        [
            (
                202,
                {
                    "workflow": TARGET["workflow"],
                    "pipeline": ["schedule", "execute", "results"],
                    "run_id": "run-1",
                },
            ),
            (200, {"status": "succeeded"}),
            (404, {}),
            (200, {"status": "succeeded"}),
            (200, result()),
        ]
    )
    calls = []

    class HTTP:
        def request(self, path, *, body=None, deadline=None):
            calls.append((path, body))
            return next(responses)

    monkeypatch.setattr(job.time, "sleep", lambda _: None)
    evidence = job.exercise_request(
        HTTP(), TARGET, values=[1, -2, 0.25, 4], output=tmp_path, timeout=1
    )
    assert evidence["run_id"] == "run-1"
    assert sum(body is not None for path, body in calls) == 1
    assert [path for path, body in calls if body is None] == [
        "/v1/infer/aoti-tensor/run-1/status",
        "/v1/infer/aoti-tensor/run-1/results",
        "/v1/infer/aoti-tensor/run-1/status",
        "/v1/infer/aoti-tensor/run-1/results",
    ]


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_http_qa_bypasses_configured_proxy_for_loopback_requests_and_downloads(
    tmp_path, monkeypatch, host
):
    monkeypatch.setenv("http_proxy", "http://proxy.invalid:8080")
    monkeypatch.setattr(urllib_request, "proxy_bypass", lambda _host: False)
    monkeypatch.setattr(urllib_request, "_opener", None)
    seen = []

    def open_http(_handler, request):
        seen.append((request.host, request.selector))
        body = b'{"ready":true}' if request.selector == "/readyz" else b"artifact"
        response = addinfourl(BytesIO(body), {}, request.full_url, code=200)
        response.msg = "OK"
        return response

    monkeypatch.setattr(urllib_request.HTTPHandler, "http_open", open_http)
    http = job.HTTP(f"http://{host}:1234")
    code, payload = http.request("/readyz")
    assert seen[0] == (f"{host}:1234", "/readyz")
    assert (code, payload) == (200, {"ready": True})
    identity = {"sha256": hashlib.sha256(b"artifact").hexdigest(), "size_bytes": 8}
    assert (
        http.download("/results?artifact=output", tmp_path / "out", expected=identity)
        == identity
    )
    assert seen[1] == (f"{host}:1234", "/results?artifact=output")


def python_provisional():
    return {
        "run_id": "python-run",
        "workflow": "http-python",
        "status": "succeeded",
        "output_path": None,
        "error": None,
        "execution_time_seconds": 0.003,
    }


def python_result():
    return {
        "request": {"parameters": {"value": 17}},
        "execution": {"run_id": "python-run", "status": "succeeded"},
        "payload": {"value": 17, "doubled": 34},
    }


def test_python_http_waits_for_canonical_result_after_legacy_metadata(
    tmp_path, monkeypatch
):
    responses = iter(
        [
            (202, {"workflow": "http-python", "run_id": "python-run"}),
            (200, {"status": "succeeded"}),
            (200, python_provisional()),
            (200, {"status": "succeeded"}),
            (200, python_result()),
        ]
    )
    calls = []

    class HTTP:
        def request(self, path, *, body=None, deadline=None):
            calls.append((path, body))
            return next(responses)

    monkeypatch.setattr(job.time, "sleep", lambda _: None)
    evidence = job.exercise_request(
        HTTP(),
        {"runtime": "python", "workflow": "http-python"},
        values=17,
        output=tmp_path,
        timeout=1,
    )
    assert evidence["run_id"] == "python-run"
    assert sum(body is not None for _, body in calls) == 1
    assert len(calls) == 5
    assert json.loads((tmp_path / "result.json").read_text()) == python_result()
    assert (
        json.loads((tmp_path / "provisional-result.json").read_text())
        == python_provisional()
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "provisional-run",
        "provisional-workflow",
        "provisional-status",
        "canonical-run",
        "canonical-status",
        "canonical-value",
    ],
)
def test_python_result_polling_rejects_foreign_metadata_and_wrong_final_results(
    tmp_path, monkeypatch, mutation
):
    provisional, canonical = python_provisional(), python_result()
    if mutation == "provisional-run":
        provisional["run_id"] = "foreign-run"
    elif mutation == "provisional-workflow":
        provisional["workflow"] = "foreign-workflow"
    elif mutation == "provisional-status":
        provisional["status"] = "failed"
    elif mutation == "canonical-run":
        canonical["execution"]["run_id"] = "foreign-run"
    elif mutation == "canonical-status":
        canonical["execution"]["status"] = "failed"
    else:
        canonical["payload"]["doubled"] = 35
    responses = iter(
        [
            (202, {"workflow": "http-python", "run_id": "python-run"}),
            (200, {"status": "succeeded"}),
            (200, provisional),
            (200, {"status": "succeeded"}),
            (200, canonical),
        ]
    )

    class HTTP:
        def request(self, path, *, body=None, deadline=None):
            return next(responses)

    monkeypatch.setattr(job.time, "sleep", lambda _: None)
    with pytest.raises(ValueError):
        job.exercise_request(
            HTTP(),
            {"runtime": "python", "workflow": "http-python"},
            values=17,
            output=tmp_path,
            timeout=1,
        )


def test_python_provisional_metadata_alone_cannot_pass_acceptance(
    tmp_path, monkeypatch
):
    elapsed = 0.0
    posts = []

    class HTTP:
        def request(self, path, *, body=None, deadline=None):
            if body is not None:
                posts.append(body)
                return 202, {"workflow": "http-python", "run_id": "python-run"}
            return 200, python_provisional() if path.endswith("/results") else {
                "status": "succeeded"
            }

    def sleep(_seconds):
        nonlocal elapsed
        elapsed = 2

    monkeypatch.setattr(
        job, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep)
    )
    with pytest.raises(TimeoutError, match="POST was not replayed"):
        job.exercise_request(
            HTTP(),
            {"runtime": "python", "workflow": "http-python"},
            values=17,
            output=tmp_path,
            timeout=1,
        )
    assert len(posts) == 1
    assert (tmp_path / "provisional-result.json").is_file()


@pytest.mark.parametrize(
    "value",
    ["relative/build.json", "/outputs/../secret/build.json", "/elsewhere/build.json"],
)
def test_http_controller_rejects_handoff_inputs_outside_artifact_mount(
    tmp_path, monkeypatch, value
):
    controller, args = controller_args(tmp_path, monkeypatch, "--build-receipt", value)
    with pytest.raises(ValueError, match="mount-target"):
        controller.validate_args(args)


def test_controller_rejects_non_baked_bundle_for_owned_image_mode(
    tmp_path, monkeypatch
):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--mode",
        "image",
        "--bundle-root",
        "/outputs/foreign-bundle",
    )
    with pytest.raises(ValueError, match="baked bundle"):
        controller.validate_args(args)


def test_mounted_input_cannot_escape_through_a_symlink(tmp_path):
    mount = tmp_path / "outputs"
    mount.mkdir()
    (mount / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="artifact mount"):
        job.mounted_path(mount / "escape/secret.json", mount)


@pytest.mark.parametrize("bundle", ["../../outside", "/elsewhere/bundle"])
def test_host_receipt_cannot_select_a_bundle_outside_its_build(
    tmp_path, monkeypatch, bundle
):
    receipt = tmp_path / "outputs/app/.pnms/builds/build-id/build.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps(
            {
                "status": "complete",
                "runtime": "cpp",
                "checks": {"application": "passed", "model": "passed"},
                "source_sha": "a" * 40,
                "bundle": bundle,
            }
        )
    )
    called = []
    monkeypatch.setattr(job, "_bundle_target", lambda *a, **k: called.append(a) or {})
    with pytest.raises(ValueError, match="relative.*bundle"):
        job.load_host_target(receipt, source_sha="a" * 40)
    assert not called


def test_shutdown_timeout_stops_owned_descendants_without_killing_reused_pids(
    monkeypatch,
):
    events = []

    class Process:
        pid = 123456789

        def poll(self):
            return None

        def wait(self, timeout):
            if timeout == 7:
                raise subprocess.TimeoutExpired("owned-service", timeout)
            return -9

    monkeypatch.setattr(
        job, "_descendants", lambda _: {41: "old-start", 42: "owned-start"}
    )
    monkeypatch.setattr(
        job,
        "_process_record",
        lambda pid: {"start": "reused-start" if pid == 41 else "owned-start"},
    )
    monkeypatch.setattr(
        job.os,
        "killpg",
        lambda pid, sig: events.append(("group", pid, sig)),
        raising=False,
    )
    # Model the Linux runner's signal capability on every CPU test host.
    monkeypatch.setattr(job.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(
        job.os, "kill", lambda pid, sig: events.append(("pid", pid, sig))
    )
    with pytest.raises(ValueError, match="shutdown deadline"):
        job.OwnedService(Process(), timeout=7, process_group=True).close()
    assert ("pid", 42, signal.SIGKILL) in events
    assert not any(event[:2] == ("pid", 41) for event in events)
    assert ("group", Process.pid, signal.SIGINT) in events
    assert ("group", Process.pid, signal.SIGKILL) in events


@pytest.mark.parametrize("returncode", [0, 130])
@pytest.mark.parametrize("survives", [True, False])
def test_shutdown_checks_owned_descendants_after_supervisor_exit(
    monkeypatch, returncode, survives
):
    events = []

    class Process:
        pid = 123456789

        def poll(self):
            return None

        def wait(self, timeout):
            assert timeout == 7
            events.append("waited")
            return returncode

    def record(pid):
        assert "waited" in events
        return {
            41: {"start": "reused-start", "state": "S"},
            42: {"start": "owned-start", "state": "S"} if survives else None,
            43: {"start": "exited-start", "state": "Z"},
        }[pid]

    monkeypatch.setattr(
        job,
        "_descendants",
        lambda _: {41: "old-start", 42: "owned-start", 43: "exited-start"},
    )
    monkeypatch.setattr(job, "_process_record", record)
    monkeypatch.setattr(job.os, "killpg", lambda *a: None, raising=False)
    monkeypatch.setattr(job.signal, "SIGKILL", 9, raising=False)
    monkeypatch.setattr(job.os, "kill", lambda pid, sig: events.append((pid, sig)))
    owned = job.OwnedService(Process(), timeout=7, process_group=True)
    if survives:
        with pytest.raises(ValueError, match="owned descendants.*42"):
            owned.close()
        assert events == ["waited", (42, signal.SIGKILL)]
    else:
        assert owned.close()["returncode"] == returncode
        assert events == ["waited"]


def test_owned_descendant_inventory_does_not_adopt_other_services(tmp_path):
    def process(pid, parent, started):
        root = tmp_path / str(pid)
        root.mkdir()
        (root / "stat").write_text(
            f"{pid} (name has spaces) S {parent} " + "0 " * 17 + str(started)
        )

    process(11, 1, 101)
    process(12, 11, 102)
    process(13, 12, 103)
    process(14, 1, 104)
    assert job._descendants(11, tmp_path) == {12: "102", 13: "103"}


def test_release_image_driver_is_standalone_and_does_not_need_the_qa_package(tmp_path):
    runner = tmp_path / "pnms_http_job.py"
    runner.write_text(Path(job.__file__).read_text())
    completed = subprocess.run(
        [sys.executable, str(runner), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        "--mode {host,image}" in completed.stdout
        and "--build-receipt" in completed.stdout
    )


def receipt_report(receipt="/outputs/app/.pnms/builds/build-id/build.json"):
    report = copy.deepcopy(summary())
    report["targets"][0].update(
        build_receipt=receipt,
        build_id="d" * 32,
        bundle="/outputs/app/.pnms/builds/build-id/bundle",
    )
    report["cases"][0]["details"] = {"runner_sha256": job.sha256(job.__file__)}
    return report


@pytest.mark.parametrize("path_prefix", ["/outputs/app/", "/outputs//app/./"])
def test_http_controller_submits_and_cleans_its_finite_job(
    tmp_path, monkeypatch, path_prefix
):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--build-receipt",
        path_prefix + ".pnms/builds/build-id/build.json",
    )
    calls = []

    def lep(command, **kwargs):
        calls.append(command)
        if command[:2] == ["job", "create"]:
            return 0, "ID: pnms-unit-http-job\n"
        if command[:2] == ["job", "get"]:
            return 0, '{"state":"Completed"}'
        if command[:2] == ["log", "get"]:
            lines = [job.SUMMARY_BEGIN, json.dumps(receipt_report()), job.SUMMARY_END]
            return 0, "\n".join(
                "2026-10-28 16:00:00.000001|" + json.dumps(line) for line in lines
            )
        return 0, ""

    monkeypatch.setattr(controller.lifecycle, "lep", lep)
    assert controller.run(args) == 0
    assert calls[-1] == ["job", "remove", "-i", "pnms-unit-http-job"]
    assert (
        json.loads((tmp_path / args.run_id / "summary.json").read_text())["status"]
        == "passed"
    )


def test_http_controller_rejects_duplicate_build_receipt_aliases(tmp_path, monkeypatch):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--build-receipt",
        "/outputs/app/build.json",
        "--build-receipt",
        "/outputs//app/./build.json",
    )
    with pytest.raises(ValueError, match="Duplicate build receipts"):
        controller.validate_args(args)


@pytest.mark.parametrize(
    "mutation", ["wrong-receipt", "wrong-runner", "missing-case", "unexpected-python"]
)
def test_http_controller_rejects_complete_looking_but_foreign_evidence(
    tmp_path, monkeypatch, mutation
):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--build-receipt",
        "/outputs/app/.pnms/builds/build-id/build.json",
    )
    report = receipt_report()
    if mutation == "wrong-receipt":
        report["targets"][0]["build_receipt"] = "/outputs/other/build.json"
    elif mutation == "wrong-runner":
        report["cases"][0]["details"]["runner_sha256"] = "f" * 64
    elif mutation == "missing-case":
        report["cases"].pop()
    else:
        report["targets"].append(
            {"runtime": "python", "name": "python.generated", "source_sha": "a" * 40}
        )
    with pytest.raises(ValueError):
        controller.validate_report(report, args=args)


def test_http_controller_dry_run_uses_no_cloud_or_gpu(tmp_path, monkeypatch):
    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--build-receipt",
        "/outputs/app/.pnms/builds/build-id/build.json",
    )
    args.dry_run = True
    monkeypatch.setattr(
        controller.lifecycle,
        "lep",
        lambda *a, **k: pytest.fail("Dry run contacted Lepton"),
    )
    assert controller.run(args) == 0
    assert (
        json.loads((tmp_path / args.run_id / "summary.json").read_text())["status"]
        == "dry-run"
    )


def local_report(mount):
    from qa.native_inference import pnms_local_job as local

    report = {
        "schema_version": 1,
        "run_id": "local-run",
        "source_sha": "a" * 40,
        "image_digest": "registry/qa@sha256:" + "c" * 64,
        "profile": "local",
        "status": "passed",
        "qa_scope": "local-workflow",
        "http_qa": "not_run",
        "expected_cases": local.expected_cases(),
        "cases": [],
        "release_candidates": [],
    }
    for name in report["expected_cases"]:
        details = {}
        if name.startswith("native.") and name.endswith(".build"):
            details = {
                "build_id": "d" * 32,
                "bundle_digest": "b" * 64,
                "model_identity": "e" * 64,
                "native_checks": {"verified": True, "case_count": 3},
            }
        elif name.endswith(".held_out"):
            details = {
                "case_count": 3,
                "parity": "passed",
                "input_kind": "raw-fp32-le" if ".files." in name else "json-array-fp32",
            }
        elif (
            name.startswith("native.") and name.endswith(".cache_reuse")
        ) or name == "environment_lock.refresh":
            details = {
                "model_reused": True,
                "workflow_build_steps": local.WORKFLOW_BUILD_STEPS.copy(),
                "environment_lock_digest": "1" * 64,
                "build_id": "d" * 32,
                "bundle_digest": "b" * 64,
            }
            if name == "environment_lock.refresh":
                details.update(
                    drift_rejected=True,
                    prior_success_preserved=True,
                    refresh_passed=True,
                )
        report["cases"].append({"name": name, "status": "passed", "details": details})
    for backend, template, ingress in local.NATIVE_TARGETS:
        selection = {"backend": backend, "template": template, "ingress": ingress}
        project = (
            local.candidate_name(selection).removeprefix("native.").replace(".", "-")
        )
        report["release_candidates"].append(
            {
                **selection,
                "build_id": "d" * 32,
                "bundle_digest": "b" * 64,
                "build_receipt": str(
                    mount
                    / f"native-inference/local-run/relocated/{project}/.pnms/builds/build-id/build.json"
                ),
            }
        )
    return report


def test_http_handoff_resolves_all_five_candidates_from_verified_local_summary(
    tmp_path,
):
    mount = tmp_path / "outputs"
    path = mount / "native-inference/local-run/summary.json"
    job.write_json(path, local_report(mount))
    candidates, evidence = job.local_candidates(
        path,
        mount_root=mount,
        source_sha="a" * 40,
        image_digest="registry/qa@sha256:" + "c" * 64,
    )
    assert len(candidates) == 5 and evidence["sha256"] == job.sha256(path)
    assert {item["backend"] for item in candidates} == {"aoti", "tensorrt"}
    assert {item["template"] for item in candidates} == {"tensor", "custom"}


@pytest.mark.parametrize(
    "mutation",
    ["foreign-source", "foreign-image", "failed", "escaped-receipt", "wrong-run-path"],
)
def test_http_handoff_rejects_unqualified_or_escaped_local_candidates(
    tmp_path, mutation
):
    mount = tmp_path / "outputs"
    path = mount / "native-inference/local-run/summary.json"
    report = local_report(mount)
    if mutation == "foreign-source":
        report["source_sha"] = "f" * 40
    elif mutation == "foreign-image":
        report["image_digest"] = "registry/other@sha256:" + "f" * 64
    elif mutation == "failed":
        report["status"] = "failed"
    elif mutation == "escaped-receipt":
        report["release_candidates"][0]["build_receipt"] = "/etc/secret.json"
    else:
        report["run_id"] = "other-run"
    job.write_json(path, report)
    with pytest.raises(ValueError):
        job.local_candidates(
            path,
            mount_root=mount,
            source_sha="a" * 40,
            image_digest="registry/qa@sha256:" + "c" * 64,
        )


def test_file_target_sends_binary_multipart_and_keeps_independent_parity(tmp_path):
    target = {**TARGET, "name": "native.aoti.files", "ingress": "multipart/form-data"}
    calls = []
    responses = iter(
        [
            (
                202,
                {
                    "workflow": target["workflow"],
                    "pipeline": ["schedule", "execute", "results"],
                    "run_id": "run-1",
                },
            ),
            (200, {"status": "succeeded"}),
            (200, result()),
        ]
    )

    class HTTP:
        def request(self, path, *, body=None, files=None, deadline=None):
            calls.append((path, body, files))
            return next(responses)

    evidence = job.exercise_request(
        HTTP(), target, values=[1, -2, 0.25, 4], output=tmp_path, timeout=1
    )
    files = calls[0][2]
    assert files is not None, "raw target must send a multipart binary file"
    assert Path(files["features"]).read_bytes() == struct.pack("<4f", 1, -2, 0.25, 4)
    assert calls[0][1]["values"]["artifact"] == "features"
    assert evidence["transport"] == "multipart/form-data"
    assert evidence["input_sha256"] == job.sha256(files["features"])
    assert evidence["expected"] == [3, -3, 1.5, 9]


@pytest.mark.parametrize(
    ("release", "artifact", "accepted"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_http_fixture_accepts_artifact_only_for_release(
    tmp_path, release, artifact, accepted
):
    directory = tmp_path / "fixtures"
    directory.mkdir()
    case = {"name": "case", "request": {}, "expected": {}}
    if artifact:
        case["expected_artifacts"] = {
            "sample.bin": {"sha256": "0" * 64, "size_bytes": 4}
        }
    fixtures = directory / "cases.json"
    job.write_json(fixtures, {"schema_version": 1, "cases": [case]})
    target = {
        "bundle": tmp_path,
        "release_acceptance": release,
        "application_fixtures": {
            "path": "fixtures/cases.json",
            "sha256": job.sha256(fixtures),
            "case_count": 1,
        },
    }
    if accepted:
        assert job.application_fixture_cases(target) == [case]
    else:
        with pytest.raises(ValueError, match="independent expected assertions"):
            job.application_fixture_cases(target)


@pytest.mark.parametrize("download", [False, True])
def test_http_response_uses_a_wall_clock_deadline(tmp_path, download):
    body = b'{"payload":' + b" " * 18 + b"1}"
    stop = threading.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        def trickle_response():
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                connection.sendall(
                    f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
                )
                for byte in body:
                    if stop.wait(0.02):
                        break
                    try:
                        connection.sendall(bytes([byte]))
                    except OSError:
                        break

        server = threading.Thread(target=trickle_response, daemon=True)
        server.start()
        client = job.HTTP(f"http://127.0.0.1:{port}")
        deadline = time.monotonic() + 0.2
        destination = tmp_path / "artifact"
        try:
            with pytest.raises(TimeoutError, match="deadline exceeded"):
                if download:
                    client.download(
                        "/artifact",
                        destination,
                        expected={
                            "size_bytes": len(body),
                            "sha256": hashlib.sha256(body).hexdigest(),
                        },
                        deadline=deadline,
                    )
                else:
                    client.request("/result", deadline=deadline)
            assert not destination.exists()
        finally:
            stop.set()
            server.join(timeout=1)


def test_multipart_encoder_preserves_route_fields_and_exact_binary(
    tmp_path, monkeypatch
):
    from email.parser import BytesParser
    from email.policy import default

    raw = tmp_path / "input.f32"
    raw.write_bytes(struct.pack("<4f", 1, -2, 0.25, 4))
    calls = []

    class Response:
        code = 202

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self, maximum):
            return b'{"run_id":"run-1"}'

    def urlopen(request, *, timeout):
        calls.append(request)
        return Response()

    http = job.HTTP("http://127.0.0.1:8000")
    monkeypatch.setattr(http, "_urlopen", urlopen)
    status, _ = http.request(
        "/v1/infer/raw/run",
        body={"values": {"artifact": "features"}},
        files={"features": raw},
    )
    request = calls[0]
    assert (
        status == 202 and request.full_url == "http://127.0.0.1:8000/v1/infer/raw/run"
    )
    envelope = BytesParser(policy=default).parsebytes(
        ("Content-Type: " + request.get_header("Content-type") + "\r\n\r\n").encode()
        + request.data
    )
    parts = {
        part.get_param("name", header="content-disposition"): part
        for part in envelope.iter_parts()
    }
    assert json.loads(parts["values"].get_payload(decode=True)) == {
        "artifact": "features"
    }
    assert parts["features"].get_payload(decode=True) == raw.read_bytes()
    assert parts["features"].get_content_type() == "application/octet-stream"


def test_raw_http_summary_requires_binary_transport_evidence():
    report = summary()
    target = {**TARGET, "name": "native.aoti.files", "ingress": "multipart/form-data"}
    report["targets"] = [target]
    report["expected_cases"] = job.expected_cases([target])
    report["cases"] = [
        {
            "name": name,
            "status": "passed",
            "details": {
                "transport": "multipart/form-data",
                "input_size_bytes": 16,
                "input_sha256": "e" * 64,
            },
        }
        for name in report["expected_cases"]
    ]
    identity = {
        "run_id": "unit-run",
        "source_sha": "a" * 40,
        "image_digest": "registry/qa@sha256:" + "c" * 64,
        "targets": [target],
    }
    job.validate_summary(report, **identity)
    next(case for case in report["cases"] if case["name"].endswith(".first_request"))[
        "details"
    ].pop("input_sha256")
    with pytest.raises(ValueError, match="Raw-file HTTP"):
        job.validate_summary(report, **identity)


def test_controller_requires_the_exact_five_qualified_bundles(tmp_path, monkeypatch):
    from qa.native_inference import pnms_local_job as local

    controller, args = controller_args(
        tmp_path,
        monkeypatch,
        "--local-summary",
        "/outputs/native-inference/local-run/summary.json",
    )
    candidates = local_report(Path("/outputs"))["release_candidates"]
    report = summary()
    report["targets"] = [
        {
            **TARGET,
            "name": local.candidate_name(candidate),
            "ingress": candidate["ingress"],
            "build_id": candidate["build_id"],
            "build_receipt": candidate["build_receipt"],
        }
        for candidate in candidates
    ]
    report["input_local_summary"] = {
        "path": args.local_summary,
        "source_sha": args.expected_source_sha,
        "image_digest": args.image,
        "sha256": "e" * 64,
        "candidates": candidates,
    }
    report["expected_cases"] = job.expected_cases(report["targets"])
    report["cases"] = [
        {
            "name": name,
            "status": "passed",
            "details": {
                "runner_sha256": job.sha256(job.__file__),
                "transport": "multipart/form-data",
                "input_sha256": "e" * 64,
                "input_size_bytes": 16,
            },
        }
        for name in report["expected_cases"]
    ]
    controller.validate_report(report, args=args)

    swapped = copy.deepcopy(report)
    swapped["targets"][-1]["bundle_digest"] = "f" * 64
    with pytest.raises(ValueError, match="candidate"):
        controller.validate_report(swapped, args=args)

    relabeled = copy.deepcopy(report)
    relabeled["targets"][-1]["ingress"] = "application/json"
    with pytest.raises(ValueError, match="candidate"):
        controller.validate_report(relabeled, args=args)

    report["targets"].pop()
    report["input_local_summary"]["candidates"].pop()
    report["expected_cases"] = job.expected_cases(report["targets"])
    report["cases"] = [
        case for case in report["cases"] if case["name"] in report["expected_cases"]
    ]
    with pytest.raises(ValueError, match="all five"):
        controller.validate_report(report, args=args)


@pytest.fixture
def inherited_repository_override(tmp_path, monkeypatch):
    alternate = tmp_path / "alternate-checkout"
    (alternate / "scripts").mkdir(parents=True)
    (alternate / "scripts/plugin_dev.py").write_text("# alternate source helper\n")
    (alternate / "native-inference").mkdir()
    monkeypatch.setenv("PNMS_REPOSITORY", str(alternate))
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "application-cli/src")
    )
    return alternate


@pytest.mark.parametrize("runtime", ["cpp", "python"])
def test_host_serve_binds_the_selected_repository(
    tmp_path, monkeypatch, inherited_repository_override, runtime
):
    from pnms_app import cli, common

    repository = Path(__file__).resolve().parents[1]
    args = job.parser().parse_args(
        [
            "--repository",
            str(repository),
            "--output",
            str(tmp_path / "qa"),
            "--run-id",
            "repository-unit",
            "--expected-source-sha",
            "a" * 40,
            "--image-digest",
            "registry/qa@sha256:" + "b" * 64,
        ]
    )
    context = job.Context(args)
    captured = {}

    def launch(argv, **options):
        captured.update(argv=argv, environment=options["env"])
        return SimpleNamespace(pid=123)

    def case(name, function):
        if name.endswith((".start", ".shutdown")):
            return function()
        if name.endswith(".readiness"):
            return {"native": {"deployment_id": "owned"}}
        return {}

    context.case = case
    monkeypatch.setattr(job, "_port", lambda: 18082)
    monkeypatch.setattr(job, "HTTP", lambda *_args, **_options: SimpleNamespace())
    monkeypatch.setattr(job.subprocess, "Popen", launch)
    monkeypatch.setattr(
        job,
        "OwnedService",
        lambda *_args, **_options: SimpleNamespace(close=lambda: {}),
    )
    job.run_target(
        context,
        {**TARGET, "runtime": runtime, "project": str(tmp_path / "app")},
    )
    child_args = cli.parser().parse_args(captured["argv"][2:])
    monkeypatch.setenv("PNMS_REPOSITORY", captured["environment"]["PNMS_REPOSITORY"])
    assert common.repository_root() == inherited_repository_override
    assert common.repository_root(child_args.repository) == repository


@pytest.mark.parametrize("mode", ["host", "image"])
def test_owned_python_http_waits_for_execute_worker_after_readyz(
    tmp_path, monkeypatch, mode
):
    import redis

    args = job.parser().parse_args(
        [
            "--mode",
            mode,
            "--output",
            str(tmp_path / "qa"),
            "--run-id",
            "python-readiness",
            "--expected-source-sha",
            "a" * 40,
            "--image-digest",
            "registry/qa@sha256:" + "b" * 64,
        ]
    )
    ctx = job.Context(args)
    ctx.environment.update(POD_NAME="inherited", REDIS_URL="redis://inherited")
    target = {
        "name": "python." + mode,
        "runtime": "python",
        "workflow": "qa-python",
        "project": str(tmp_path / "project"),
        "runtime_identity": {"kind": "registry-image", "value": args.image_digest},
    }
    if mode == "image":
        plugin = tmp_path / "image/plugin"
        plugin.mkdir(parents=True)
        manifest = plugin / "plugin.yaml"
        manifest.write_text(
            "metadata:\n  id: qa-python\nruntime:\n  profile: python-test\n"
        )
        (plugin.parent / "python-launch.json").write_text(
            json.dumps(
                {
                    "workflow_id": "qa-python",
                    "environment": {"REDIS_URL": "redis://launch:6379/1"},
                }
            )
        )
        inventory = [
            {
                "path": manifest.name,
                "sha256": job.sha256(manifest),
                "size_bytes": manifest.stat().st_size,
            }
        ]
        repository = Path(__file__).resolve().parents[1]
        monkeypatch.syspath_prepend(str(repository / "scripts"))
        monkeypatch.syspath_prepend(str(repository / "python"))
        monkeypatch.setenv("SOURCE_SHA", args.expected_source_sha)
        target = job._python_image_target(
            plugin.parent,
            source_sha=args.expected_source_sha,
            runtime_identity=target["runtime_identity"],
            workflow=target["workflow"],
            plugin_digest=hashlib.sha256(
                json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            receipt_sha256="c" * 64,
        )
    elapsed = 0.0
    polls = 0
    environment = {}
    log = None

    def launch(argv, **options):
        nonlocal log
        log = options["stdout"]
        environment.update(options["env"])
        return SimpleNamespace(pid=123, poll=lambda: None)

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        if mode == "host" and elapsed >= 0.4:
            log.write("Local stack ready for workflow 'qa-python'.\n")
            log.flush()

    def request(path, *, deadline):
        nonlocal polls
        assert path == "/readyz"
        polls += 1
        return 200, {"status": "ready"}

    def registry():
        registration = {
            "pod": environment["POD_NAME"],
            "executor_class": "python.test",
            "status": "available",
            "stream": "qa-execute-stream",
            "pid": 234,
        }
        entries = [
            {**registration, "pod": "inherited"},
            {**registration, "executor_class": "qa.other"},
            {**registration, "pid": 345},
        ]
        if elapsed >= 0.4:
            entries.append(registration)
        return [json.dumps(entry) for entry in entries]

    class RedisClient:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def hvals(self, key):
            assert key == "gpu:registry"
            return registry()

    def redis_client(url, **kwargs):
        assert url == "redis://launch:6379/1"
        assert environment["POD_NAME"] != "inherited"
        return RedisClient()

    def first_request(*a, **k):
        assert elapsed >= 0.4, "first POST preceded execute worker registration"
        assert polls > 1
        if mode == "host":
            assert environment["PYTHONUNBUFFERED"] == "1"

    def case(name, action):
        if name.rsplit(".", 1)[-1] in {
            "start",
            "readiness",
            "first_request",
            "shutdown",
        }:
            return action()

    ctx.case = case
    monkeypatch.setattr(job, "_port", lambda: 18082)
    monkeypatch.setattr(job, "HTTP", lambda *a, **k: SimpleNamespace(request=request))
    monkeypatch.setattr(job.subprocess, "Popen", launch)
    monkeypatch.setattr(job, "_descendants", lambda parent: {234: "owned-start"})
    monkeypatch.setattr(
        job, "_process_record", lambda pid: {"state": "S", "start": "owned-start"}
    )
    monkeypatch.setattr(
        job, "OwnedService", lambda *a, **k: SimpleNamespace(close=lambda: {})
    )
    monkeypatch.setattr(job, "exercise_request", first_request)
    monkeypatch.setattr(job.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(job.time, "sleep", sleep)
    monkeypatch.setattr(redis.Redis, "from_url", redis_client)
    job.run_target(ctx, target)


@pytest.fixture
def setup_http_job(tmp_path, monkeypatch):
    repository = tmp_path / "repository"
    source = repository / "application-cli/src/identity.py"
    source.parent.mkdir(parents=True)
    source.write_text("pinned source")
    metadata = tmp_path / "source.json"
    inventory = tmp_path / "source-inventory.json"
    monkeypatch.setattr(job, "SOURCE_METADATA", metadata, raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    commands = []
    served = []
    monkeypatch.setenv("PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE", "/other/python")
    monkeypatch.setenv("PYO3_PYTHON", "/other/python")
    monkeypatch.setattr(job, "load_host_target", lambda *a, **k: copy.deepcopy(TARGET))
    monkeypatch.setattr(
        job,
        "_bundle_target",
        lambda *a, **k: {
            **copy.deepcopy(TARGET),
            "runtime_identity": k["runtime_identity"],
        },
    )

    def serve(ctx, target):
        served.append(target["runtime"])
        for operation in job.OPERATIONS:
            ctx.case(target["name"] + "." + operation, lambda: {})

    monkeypatch.setattr(job, "run_target", serve)

    def run(
        *,
        mode="host",
        include_python=False,
        bootstrap_code=0,
        bootstrap_timeout=False,
        baked=False,
        source_error=None,
    ):
        inventory.write_text(
            json.dumps(
                {
                    path.relative_to(repository).as_posix(): {
                        "sha256": job.sha256(path),
                        "size_bytes": path.stat().st_size,
                        "mode": path.stat().st_mode & 0o777,
                        "symlink": None,
                    }
                    for path in repository.rglob("*")
                    if path.is_file()
                }
            )
        )
        if source_error != "metadata":
            metadata.write_text(
                json.dumps(
                    {
                        "source_sha": TARGET["source_sha"],
                        "source_inventory_sha256": job.sha256(inventory),
                    }
                )
            )
        if baked:
            monkeypatch.setattr(job, "BAKED_REPOSITORY", repository, raising=False)
            monkeypatch.setattr(
                local_job, "BAKED_REPOSITORY", repository, raising=False
            )
            (repository / "build-artifact").touch()
        if source_error == "content":
            source.write_text("edited source")
        if source_error == "extra":
            (source.parent / "unrecorded.py").touch()

        def command(argv, **kwargs):
            commands.append((argv, kwargs))
            bootstrap = argv[-1] == "bootstrap-python"
            if bootstrap and bootstrap_timeout:
                raise subprocess.TimeoutExpired(
                    argv,
                    kwargs["timeout"],
                    output=b"building bindings\n",
                    stderr=b"compiler diagnostic\n",
                )
            return subprocess.CompletedProcess(
                argv,
                bootstrap_code if bootstrap else 0,
                stdout='Building editable bindings\n{"status":"bootstrapped"}\n'
                if bootstrap
                else '{"status":"created"}\n',
                stderr="bootstrap diagnostic\n" if bootstrap else "",
            )

        monkeypatch.setattr(job.subprocess, "run", command)
        argv = [
            "--mode",
            mode,
            "--python",
            "/selected/python",
            "--mount-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "qa"),
            "--run-id",
            "unit-run",
            "--expected-source-sha",
            "a" * 40,
            "--image-digest",
            "registry/qa@sha256:" + "c" * 64,
            "--startup-timeout",
            "321",
        ]
        if not baked:
            argv += ["--repository", str(repository)]
        if mode == "host":
            argv += ["--build-receipt", str(tmp_path / "native/build.json")]
        if include_python:
            argv.append("--include-python")
        return job.main(argv), commands, served, tmp_path / "qa", repository

    return run


@pytest.mark.parametrize("baked", [True, False])
def test_host_http_accepts_the_bound_source(setup_http_job, baked):
    code, _, served, _, _ = setup_http_job(baked=baked)
    assert code == 0
    assert served == ["cpp"]


@pytest.mark.parametrize(
    ("baked", "source_error", "diagnostic"),
    [
        (True, "content", "source file identity differs"),
        (False, "content", "source file identity differs"),
        (False, "extra", "unexpected path"),
        (False, "metadata", "source.json"),
    ],
)
def test_host_http_rejects_unbound_source_before_imports_or_launch(
    setup_http_job, baked, source_error, diagnostic
):
    code, commands, served, output, repository = setup_http_job(
        baked=baked, source_error=source_error, include_python=True
    )
    assert code == 1
    assert not commands and not served
    assert str(repository / "application-cli/src") not in sys.path
    assert diagnostic in json.loads((output / "summary.json").read_text())["error"]


def test_host_python_init_binds_the_selected_repository(
    tmp_path, monkeypatch, inherited_repository_override, setup_http_job
):
    from pnms_app import cli, common

    repository = tmp_path / "repository"
    (repository / "scripts").mkdir(parents=True)
    (repository / "scripts/plugin_dev.py").write_text("# selected source helper\n")
    (repository / "native-inference").mkdir()
    (repository / "native-inference/CMakeLists.txt").touch()
    code, commands, _, _, selected = setup_http_job(include_python=True)
    assert code == 0
    argv, options = commands[1]
    child_args = cli.parser().parse_args(argv[2:])
    monkeypatch.setenv("PNMS_REPOSITORY", options["env"]["PNMS_REPOSITORY"])
    assert common.repository_root() == inherited_repository_override
    assert common.repository_root(child_args.repository) == selected


def test_host_python_http_qa_bootstraps_selected_interpreter_and_retains_logs(
    setup_http_job,
):
    code, commands, served, output, repository = setup_http_job(include_python=True)
    assert code == 0
    selected_python = str(Path("/selected/python"))
    assert commands[0][0] == [
        selected_python,
        str(repository / "scripts/plugin_dev.py"),
        "bootstrap-python",
    ]
    environment = commands[0][1]["env"]
    assert environment["PYO3_PYTHON"] == selected_python
    assert environment["PHYSICSNEMO_SERVE_PYTHON_EXECUTABLE"] == selected_python
    assert commands[0][1]["timeout"] == 321
    assert (
        "Building editable bindings"
        in (output / "python-bootstrap.stdout.log").read_text()
    )
    assert (
        output / "python-bootstrap.stderr.log"
    ).read_text() == "bootstrap diagnostic\n"
    assert served == ["cpp", "python"]


def test_failed_python_bootstrap_fails_qa_before_service_start(setup_http_job):
    code, commands, served, output, _ = setup_http_job(
        include_python=True, bootstrap_code=9
    )
    assert code == 1
    assert not served
    assert len(commands) == 1
    assert (
        json.loads((output / "python-bootstrap.command.json").read_text())["returncode"]
        == 9
    )
    assert (
        "bootstrap diagnostic" in (output / "python-bootstrap.stderr.log").read_text()
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "failed"
    assert "python-bootstrap" in report["error"]


def test_python_bootstrap_timeout_preserves_partial_setup_logs(setup_http_job):
    code, _, served, output, _ = setup_http_job(
        include_python=True, bootstrap_timeout=True
    )
    assert code == 1
    assert not served
    assert (output / "python-bootstrap.stdout.log").read_text() == "building bindings\n"
    assert (
        output / "python-bootstrap.stderr.log"
    ).read_text() == "compiler diagnostic\n"
    assert (
        json.loads((output / "python-bootstrap.command.json").read_text())["timed_out"]
        is True
    )
    assert "timed out" in json.loads((output / "summary.json").read_text())["error"]


@pytest.mark.parametrize("mode", ["host", "image"])
def test_native_only_http_qa_needs_no_python_bootstrap(setup_http_job, mode):
    code, commands, served, _, _ = setup_http_job(mode=mode)
    assert code == 0
    assert not commands
    assert served == ["cpp"]
