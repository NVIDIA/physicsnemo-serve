# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "qa" / "scripts"))

import run_qa  # noqa: E402


IMAGE = "registry.example.test/team/physicsnemo-serve:aurora"
ENDPOINT = "aurora-qa-test"
URL = "https://aurora-qa-test.example.test"
WORKFLOW = "e2s-aurora1p5-ensemble"


@pytest.fixture
def aurora_runner(monkeypatch, tmp_path):
    monkeypatch.setattr(run_qa, "_ensure_line_buffered", lambda: None)
    monkeypatch.setattr(run_qa.atexit, "register", lambda _callback: None)
    monkeypatch.setattr(run_qa.signal, "signal", lambda _signal, _handler: None)
    monkeypatch.setattr(run_qa, "load_deploy_config", lambda: {})
    monkeypatch.setenv("LEPTON_WORKSPACE_ID", "workspace-id")
    monkeypatch.setenv("LEPTON_WORKSPACE_TOKEN", "workspace-token")
    monkeypatch.setenv("LEPTON_ENDPOINT_TOKEN", "endpoint-token")
    monkeypatch.setenv("QA_AURORA_E2E_ENABLED", "0")
    monkeypatch.delenv("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", raising=False)

    def run(*extra_args, service="rust", num_proc="1"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_qa.py",
                "--service",
                service,
                "--image-tag",
                IMAGE,
                "--suite",
                "aurora_e2e",
                "--num-proc",
                num_proc,
                "--endpoint-name",
                ENDPOINT,
                "--artifact-dir",
                str(tmp_path),
                "--no-endpoint-logs",
                *extra_args,
            ],
        )
        with pytest.raises(SystemExit) as exited:
            run_qa.main()
        return exited.value.code

    return run


@pytest.mark.parametrize(
    (
        "pytest_status",
        "result_element",
        "healthy",
        "teardown_status",
        "expected_exit_code",
    ),
    [
        (0, "", True, 0, 0),
        (1, "<failure/>", True, 0, 1),
        (0, "<skipped/>", True, 0, 1),
        (0, None, True, 0, 1),
        (0, None, False, 0, 1),
        (0, "", True, 1, 1),
    ],
    ids=[
        "pass",
        "inference-failure",
        "skipped",
        "missing-report",
        "unhealthy",
        "teardown-failure",
    ],
)
def test_aurora_e2e_deploys_one_image_and_tests_its_url(
    aurora_runner,
    monkeypatch,
    tmp_path,
    pytest_status,
    result_element,
    healthy,
    teardown_status,
    expected_exit_code,
):
    events = []

    def deploy(**kwargs):
        events.append("deploy")
        assert kwargs["source"] == "physicsnemo-serve"
        assert kwargs["image_tag"] == IMAGE
        assert kwargs["endpoint_name"] == ENDPOINT
        assert kwargs["endpoint_token"] == "endpoint-token"
        assert (
            f"PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID={WORKFLOW}"
            in kwargs["container_envs"]
        )
        assert (
            "PHYSICSNEMO_SERVE_EXECUTOR_CLASSES=earth2-cpu,earth2-gpu"
            in kwargs["container_envs"]
        )
        return URL, ENDPOINT

    def health_check(url, token):
        events.append("health")
        assert (url, token) == (URL, "endpoint-token")
        return healthy

    def pytest_process(cmd, *, cwd, env):
        events.append("pytest")
        assert cmd[:3] == [sys.executable, "-m", "pytest"]
        assert cmd[cmd.index("--urls") + 1] == URL
        assert cmd[cmd.index("--service") + 1] == "rust"
        assert cmd[cmd.index("-m", 3) + 1] == "aurora_e2e"
        assert "-n" not in cmd
        assert Path(cwd) == REPO_ROOT / "qa" / "inference"
        assert env["LEPTON_ENDPOINT_TOKEN"] == "endpoint-token"
        assert env["QA_AURORA_E2E_ENABLED"] == "1"
        assert env["QA_AURORA_E2E_ARTIFACT_DIR"] == str(tmp_path / "aurora-e2e")
        assert env["PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID"] == WORKFLOW
        if result_element is not None:
            junit_report = next(
                arg.split("=", 1)[1] for arg in cmd if arg.startswith("--junitxml=")
            )
            Path(junit_report).write_text(
                '<testsuites><testsuite tests="1">'
                '<testcase name="test_aurora1p5_ensemble_service">'
                f"{result_element}</testcase></testsuite></testsuites>"
            )
        return subprocess.CompletedProcess(cmd, pytest_status)

    def teardown_process(cmd, *, env):
        events.append("teardown")
        assert cmd == [str(run_qa.TEARDOWN_SCRIPT)]
        assert env["LEPTON_ENDPOINT_NAME"] == ENDPOINT
        assert env["LEPTON_WORKSPACE_ID"] == "workspace-id"
        return teardown_status, ""

    monkeypatch.setattr(run_qa, "deploy", deploy)
    monkeypatch.setattr(run_qa, "health_check", health_check)
    monkeypatch.setattr(run_qa, "subprocess", SimpleNamespace(run=pytest_process))
    monkeypatch.setattr(run_qa, "capture_endpoint_logs_once", lambda *_args: None)
    monkeypatch.setattr(run_qa, "run_streaming", teardown_process)

    assert aurora_runner() == expected_exit_code
    expected_events = ["deploy", "health"]
    if healthy:
        expected_events.append("pytest")
    assert events == expected_events + ["teardown"]


@pytest.mark.parametrize(
    ("args", "env_workflow", "kwargs", "expected_message"),
    [
        (("--workflows", "e2s-ensemble"), None, {}, WORKFLOW),
        ((), "e2s-ensemble", {}, WORKFLOW),
        (("--workflows", "e2s-ensemble"), WORKFLOW, {}, WORKFLOW),
        ((), None, {"service": "python"}, "--service rust"),
        ((), None, {"num_proc": "2"}, "requires --num-proc"),
    ],
    ids=[
        "cli-workflow",
        "env-workflow",
        "conflicting-cli-and-env",
        "python-service",
        "duplicate-pytest",
    ],
)
def test_aurora_e2e_rejects_conflicting_options_before_deploy(
    aurora_runner, monkeypatch, capsys, args, env_workflow, kwargs, expected_message
):
    if env_workflow:
        monkeypatch.setenv("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", env_workflow)

    def unexpected_deploy(**_kwargs):
        pytest.fail("Invalid Aurora QA invocation reached the deploy step")

    monkeypatch.setattr(run_qa, "deploy", unexpected_deploy)

    exit_code = aurora_runner(*args, **kwargs)
    assert exit_code != 0
    assert expected_message in f"{exit_code} {capsys.readouterr().err}"


@pytest.mark.parametrize("suite", ["cicd", "full"])
def test_default_qa_does_not_provision_an_aurora_endpoint(monkeypatch, suite):
    monkeypatch.delenv("PHYSICSNEMO_SERVE_ENABLED_PLUGIN_ID", raising=False)
    assert WORKFLOW not in run_qa.determine_workflows(
        service="rust", workflows_arg=None, suite=suite
    )
