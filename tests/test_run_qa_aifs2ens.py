# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qa" / "scripts"))

import run_qa  # noqa: E402


def test_aifs2ens_selected_only_by_its_own_suite(monkeypatch):
    monkeypatch.delenv("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", raising=False)
    assert run_qa.determine_workflows(
        service="rust", workflows_arg=None, suite="aifs2ens_e2e"
    ) == ["earth2-aifs2ens"]
    assert (
        run_qa.determine_workflows(service="rust", workflows_arg=None, suite="cicd")
        == run_qa.ALL_WORKFLOW_PLUGIN_IDS
    )
    assert "earth2-aifs2ens" not in run_qa.ALL_WORKFLOW_PLUGIN_IDS


@pytest.mark.parametrize(
    "lustre_dir, expected_path", [(None, ""), ("shared/qa", "/mnt/test/shared/qa")]
)
def test_aifs2ens_cli_only_mounts_explicit_lustre_dir(
    monkeypatch, tmp_path, lustre_dir, expected_path
):
    argv = [
        "run_qa.py",
        "--service",
        "rust",
        "--image-tag",
        "test-image",
        "--suite",
        "aifs2ens_e2e",
        "--artifact-dir",
        str(tmp_path),
    ]
    if lustre_dir is not None:
        argv += ["--lustre-dir", lustre_dir]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("USER", "default-user")
    monkeypatch.setenv("LEPTON_WORKSPACE_TOKEN", "workspace-token")
    monkeypatch.setenv("LEPTON_ENDPOINT_TOKEN", "endpoint-token")
    monkeypatch.delenv("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", raising=False)
    monkeypatch.setattr(run_qa, "_ensure_line_buffered", lambda: None)
    monkeypatch.setattr(run_qa.signal, "signal", lambda *_: None)
    monkeypatch.setattr(run_qa.atexit, "register", lambda *_: None)
    monkeypatch.setattr(
        run_qa,
        "load_deploy_config",
        lambda: {"lepton_workspace_id": "workspace", "nfs_mount_base": "/mnt/test"},
    )
    mounts = []
    monkeypatch.setattr(
        run_qa,
        "run_one_workflow",
        lambda **kwargs: mounts.append(kwargs["nfs_path"]) or 0,
    )

    with pytest.raises(SystemExit) as exit_info:
        run_qa.main()

    assert exit_info.value.code == 0
    assert mounts == [expected_path]


@pytest.mark.parametrize(
    ("outcome", "nfs_path", "fixture"),
    [
        ("passed", "", ""),
        ("passed", "/mnt/shared/qa", ""),
        ("passed", "/mnt/shared/qa", "aifs/qualified"),
        ("skipped", "/mnt/shared/qa", "aifs/qualified"),
        ("missing", "/mnt/shared/qa", "aifs/qualified"),
        ("warmup_failed", "", ""),
    ],
)
def test_aifs2ens_deploys_published_image_and_requires_junit_pass(
    monkeypatch, tmp_path, outcome, nfs_path, fixture
):
    image = "nvcr.io/example/serve@sha256:" + "a" * 64
    endpoint = "https://test.example.lepton.run"
    monkeypatch.setenv("QA_AIFS2ENS_FIXTURE_DIR", fixture)
    monkeypatch.setenv("QA_AIFS2ENS_START_TIME", "2026-11-20T01:00:00-05:00")
    monkeypatch.delenv("QA_AIFS2ENS_SOURCE", raising=False)
    requests = []
    teardowns = []
    checks = []

    def deploy_command(cmd, *, env):
        requests.append(cmd)
        return 0, f"Endpoint: aifs-test\nURL: {endpoint}\n"

    def pytest_command(cmd, *, cwd, env):
        assert checks == ["health", "warmup"]
        assert outcome != "warmup_failed"
        checks.append("pytest")
        assert cmd[cmd.index("--urls") + 1] == endpoint
        assert cmd[-2:] == ["-m", "aifs2ens_e2e"]
        assert env["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"] == "earth2-aifs2ens"
        assert env["QA_AIFS2ENS_E2E_ENABLED"] == "1"
        assert env["QA_AIFS2ENS_START_TIME"] == "2026-11-20T06:00:00Z"
        assert Path(env["QA_AIFS2ENS_ARTIFACT_DIR"]).parent == tmp_path
        path = Path(
            next(arg for arg in cmd if arg.startswith("--junitxml=")).split("=", 1)[1]
        )
        if outcome != "missing":
            element = "<skipped/>" if outcome == "skipped" else ""
            path.write_text(
                '<testsuites><testsuite><testcase classname="test_aifs2ens_e2e" '
                f'name="test_aifs2ens_https_forecast_and_download">{element}'
                "</testcase></testsuite></testsuites>"
            )
        return subprocess.CompletedProcess(cmd, 0)

    def health_check(url, token, timeout):
        assert (url, token, timeout) == (
            endpoint,
            "endpoint-token",
            run_qa.AIFS2ENS_HEALTH_TIMEOUT,
        )
        checks.append("health")
        return True

    def readiness_check(url, token):
        assert (url, token) == (endpoint, "endpoint-token")
        assert checks == ["health"]
        checks.append("warmup")
        return outcome != "warmup_failed"

    monkeypatch.setattr(run_qa, "run_streaming", deploy_command)
    monkeypatch.setattr(run_qa, "health_check", health_check)
    monkeypatch.setattr(run_qa, "aifs2ens_readiness_check", readiness_check)
    monkeypatch.setattr(run_qa, "capture_endpoint_logs_once", lambda *_: None)
    monkeypatch.setattr(
        run_qa, "teardown", lambda **kwargs: teardowns.append(kwargs["endpoint_name"])
    )
    monkeypatch.setattr(run_qa.subprocess, "run", pytest_command)

    result = run_qa.run_one_workflow(
        workflow_id="earth2-aifs2ens",
        source="physicsnemo-serve",
        service="rust",
        image_tag=image,
        workspace_id="test-workspace",
        workspace_token="test-token",
        endpoint_token="endpoint-token",
        nfs_path=nfs_path,
        suite="aifs2ens_e2e",
        test_filter=None,
        num_proc=1,
        skip_teardown=False,
        stream_logs=False,
        log_interval=30,
        artifact_dir=tmp_path,
        post_health_wait_secs=0,
        endpoint_name_override="aifs-test",
    )

    assert result == (0 if outcome == "passed" else 1)
    assert checks == (
        ["health", "warmup"]
        if outcome == "warmup_failed"
        else ["health", "warmup", "pytest"]
    )
    assert teardowns == ["aifs-test"]
    (command,) = requests
    assert command[command.index("--image-tag") + 1] == image
    assert command[command.index("--resource-shape") + 1] == "gpu.h100-sxm"
    if nfs_path:
        assert "--no-mount" not in command
        assert command[command.index("--nfs-path") + 1] == nfs_path
        assert command[command.index("--mount-target") + 1] == "/outputs"
    else:
        assert "--no-mount" in command
        assert "--nfs-path" not in command
        assert "--mount-target" not in command
    assert "--skip-build" in command and "--skip-push" in command
    assert {
        "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID=earth2-aifs2ens",
        "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES=earth2-aifs2ens-gpu",
        "WORKER_RUNTIME_CONFIG=/app/scripts/worker_runtime_config.aifs2ens.json",
        "DEFAULT_OUTPUT_DIR=/outputs",
        "AIFS2ENS_QA_WARMUP_MARKER=/tmp/aifs2ens-qa-warmup-ready",
    } <= set(command)
    if fixture:
        assert {
            "AIFS2ENS_INPUT_CONTRACT=/outputs/aifs/qualified/qualified-input-contract.json",
            "AIFS2ENS_INVARIANTS=/outputs/aifs/qualified/assets/invariants.npy",
            "AIFS2ENS_CHECKPOINT_DIR=/outputs/aifs/qualified/assets/checkpoint-xet",
            "AIFS2ENS_FETCH_CHECKPOINT=0",
            "EARTH2STUDIO_DATA_CACHE=/outputs/.cache/aifs2ens/weather",
        } <= set(command)
    else:
        assert {
            "AIFS2ENS_INPUT_CONTRACT=/opt/aifs2ens-fixture/qualified-input-contract.json",
            "AIFS2ENS_INVARIANTS=/opt/aifs2ens-fixture/invariants.npy",
            "AIFS2ENS_CHECKPOINT_DIR=/var/cache/aifs2ens/checkpoint-xet",
            "AIFS2ENS_FETCH_CHECKPOINT=1",
            "EARTH2STUDIO_DATA_CACHE=/var/cache/aifs2ens/weather",
        } <= set(command)


def test_aifs2ens_rejects_asset_path_outside_mount(monkeypatch):
    monkeypatch.setenv("QA_AIFS2ENS_FIXTURE_DIR", "aifs/../elsewhere")
    with pytest.raises(SystemExit, match="relative path within the Lepton NFS mount"):
        run_qa.aifs2ens_e2e_container_envs(nfs_path="/mnt/shared/qa")


def test_aifs2ens_rejects_fixture_without_mount(monkeypatch):
    monkeypatch.setenv("QA_AIFS2ENS_FIXTURE_DIR", "aifs/qualified")
    with pytest.raises(
        SystemExit, match="QA_AIFS2ENS_FIXTURE_DIR requires --lustre-dir"
    ):
        run_qa.aifs2ens_e2e_container_envs(nfs_path="")


@pytest.mark.parametrize("warmup_ready", [False, True])
def test_aifs2ens_readiness_requires_warmup_marker(monkeypatch, capsys, warmup_ready):
    elapsed = 0
    polls = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds

    def get(url, *, headers, timeout):
        nonlocal polls
        polls += 1
        assert url == "https://endpoint.example.test/v1/infer/earth2-aifs2ens/readiness"
        assert headers == {"Authorization": "Bearer token"}
        assert timeout > 0
        marker = {
            "type": "env",
            "name": "AIFS2ENS_QA_WARMUP_MARKER",
            "ok": warmup_ready and polls > 1,
            "required": False,
            "detail": "marker file missing",
        }
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"readiness": {"ready": True, "checks": [marker]}},
        )

    monkeypatch.setitem(
        sys.modules,
        "requests",
        SimpleNamespace(get=get, ConnectionError=ConnectionError, Timeout=TimeoutError),
    )
    monkeypatch.setattr(run_qa.time, "monotonic", lambda: elapsed)
    monkeypatch.setattr(run_qa.time, "sleep", sleep)

    assert (
        run_qa.aifs2ens_readiness_check("https://endpoint.example.test/", "token")
        is warmup_ready
    )
    assert "marker file missing" in (output := capsys.readouterr().out)
    if warmup_ready:
        assert polls == 2
        assert "model warm-up complete" in output
    else:
        assert elapsed == run_qa.HEALTH_POLL_TIMEOUT
        assert "check timed out" in output
