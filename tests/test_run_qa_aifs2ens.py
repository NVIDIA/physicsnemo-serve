# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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


@pytest.mark.parametrize("outcome", ["passed", "skipped", "missing"])
def test_aifs2ens_deploys_published_image_and_requires_junit_pass(
    monkeypatch, tmp_path, outcome
):
    image = "nvcr.io/example/serve@sha256:" + "a" * 64
    endpoint = "https://test.example.lepton.run"
    monkeypatch.setenv("QA_AIFS2ENS_FIXTURE_DIR", "aifs/qualified")
    monkeypatch.setenv("QA_AIFS2ENS_START_TIME", "2026-11-20T01:00:00-05:00")
    monkeypatch.delenv("QA_AIFS2ENS_SOURCE", raising=False)
    requests = []
    teardowns = []

    def deploy_command(cmd, *, env):
        requests.append(cmd)
        return 0, f"Endpoint: aifs-test\nURL: {endpoint}\n"

    def pytest_command(cmd, *, cwd, env):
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

    monkeypatch.setattr(run_qa, "run_streaming", deploy_command)
    monkeypatch.setattr(run_qa, "health_check", lambda _url, _token: True)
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
        nfs_path="/mnt/shared/qa",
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
    assert teardowns == ["aifs-test"]
    (command,) = requests
    assert command[command.index("--image-tag") + 1] == image
    assert command[command.index("--resource-shape") + 1] == "gpu.h100-sxm"
    assert command[command.index("--mount-target") + 1] == "/outputs"
    assert "--skip-build" in command and "--skip-push" in command
    assert {
        "PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID=earth2-aifs2ens",
        "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES=earth2-aifs2ens-gpu",
        "WORKER_RUNTIME_CONFIG=/app/scripts/worker_runtime_config.aifs2ens.json",
        "AIFS2ENS_INPUT_CONTRACT=/outputs/aifs/qualified/qualified-input-contract.json",
        "AIFS2ENS_INVARIANTS=/outputs/aifs/qualified/assets/invariants.npy",
        "AIFS2ENS_CHECKPOINT_DIR=/outputs/aifs/qualified/assets/checkpoint-xet",
    } <= set(command)


def test_aifs2ens_rejects_asset_path_outside_mount(monkeypatch):
    monkeypatch.setenv("QA_AIFS2ENS_FIXTURE_DIR", "aifs/../elsewhere")
    with pytest.raises(SystemExit, match="relative path within the Lepton NFS mount"):
        run_qa.aifs2ens_e2e_container_envs()
