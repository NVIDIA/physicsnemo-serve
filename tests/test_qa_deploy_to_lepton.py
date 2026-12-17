# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


UNPLACED_STATUS = """State:      LeptonDeploymentState.Starting
Replicas List:
┏━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┓
│ endpoint… │ ReplicaReadinessReason… │ no quota limit but 76/76 │
│           │                         │ node(s) unassignable due │
│           │                         │ to insufficient resource │
└────────────┴─────────────────────────┴──────────────────────────┘
0 out of 1 replicas ready.
"""


@pytest.mark.parametrize(
    ("status", "status_code", "flags", "returncode"),
    [
        pytest.param(UNPLACED_STATUS, 0, ["--fail-on-unplaced"], 1, id="unplaced"),
        pytest.param(
            UNPLACED_STATUS.replace(
                "no quota limit but 76/76", "No available nodes for"
            ).replace("node(s) unassignable due", "any of the replicas"),
            0,
            ["--fail-on-unplaced"],
            1,
            id="no-nodes",
        ),
        pytest.param(
            UNPLACED_STATUS.replace(
                "node(s) unassignable due", "waiting for image pull"
            ),
            0,
            ["--fail-on-unplaced"],
            0,
            id="unknown-placement",
        ),
        pytest.param(
            UNPLACED_STATUS.replace("76/76", "3/76"),
            0,
            ["--fail-on-unplaced"],
            0,
            id="partial-scheduler-diagnostic",
        ),
        pytest.param(
            UNPLACED_STATUS.replace("76/76", "3/76")
            + "\nThere are earlier terminations. Detailed Info:\n"
            + "│ earlier attempt │ 76/76 node(s) unassignable │\n",
            0,
            ["--fail-on-unplaced"],
            0,
            id="earlier-termination",
        ),
        pytest.param(
            UNPLACED_STATUS.replace("Starting", "Running"),
            0,
            ["--fail-on-unplaced"],
            0,
            id="running",
        ),
        pytest.param(UNPLACED_STATUS, 1, ["--fail-on-unplaced"], 0, id="status-error"),
        pytest.param(UNPLACED_STATUS, 0, [], 0, id="legacy-caller"),
        pytest.param(
            UNPLACED_STATUS, 0, ["--no-wait", "--fail-on-unplaced"], 0, id="no-wait"
        ),
    ],
)
def test_deploy_handles_confirmed_unplaced_replica(
    tmp_path, status, status_code, flags, returncode
):
    fake_lep = tmp_path / "lep"
    fake_lep.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2" = "endpoint status" ]; then\n'
        '    printf "%s\\n" "$FAKE_STATUS"\n'
        '    exit "$FAKE_STATUS_CODE"\n'
        "fi\n"
    )
    fake_lep.chmod(0o755)
    fake_date = tmp_path / "date"
    fake_date.write_text(
        "#!/bin/sh\n"
        'if [ -e "$FAKE_DATE_MARKER" ]; then echo 601; else\n'
        '    touch "$FAKE_DATE_MARKER"\n'
        "    echo 0\n"
        "fi\n"
    )
    fake_date.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "FAKE_DATE_MARKER": str(tmp_path / "date-called"),
        "FAKE_STATUS": status,
        "FAKE_STATUS_CODE": str(status_code),
        "LEPTON_WORKSPACE_ID": "workspace",
        "LEPTON_WORKSPACE_TOKEN": "workspace-token",
        "LEPTON_ENDPOINT_TOKEN": "endpoint-token",
    }
    result = subprocess.run(
        [
            str(REPO_ROOT / "qa" / "scripts" / "deploy-to-lepton.sh"),
            "--source",
            "custom",
            "--skip-build",
            "--skip-push",
            "--no-mount",
            "--image-name",
            "example.invalid/image",
            "--image-tag",
            "test",
            "--port",
            "8000",
            "--endpoint-name",
            "test-endpoint",
            *flags,
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == returncode, result.stdout + result.stderr
    if returncode:
        assert "could not place endpoint test-endpoint within 600s" in result.stderr
        assert "==> Deployment summary" not in result.stdout
    else:
        assert "==> Deployment summary" in result.stdout


@pytest.mark.parametrize("mount_enabled", [True, False])
def test_deploy_preview_redacts_sensitive_env_names_case_insensitively(
    tmp_path, mount_enabled
):
    fake_lep = tmp_path / "lep"
    fake_lep.write_text("#!/bin/sh\nexit 0\n")
    fake_lep.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "LEPTON_WORKSPACE_ID": "workspace",
        "LEPTON_WORKSPACE_TOKEN": "workspace-token-secret-value",
        "LEPTON_ENDPOINT_TOKEN": "endpoint-token-secret-value",
        "LEPTON_NFS_PATH": "/mnt/shared/test",
    }
    env.pop("USER", None)

    result = subprocess.run(
        [
            str(REPO_ROOT / "qa" / "scripts" / "deploy-to-lepton.sh"),
            "--source",
            "custom",
            "--skip-build",
            "--skip-push",
            "--image-name",
            "example.invalid/image",
            "--port",
            "8000",
            "--endpoint-name",
            "test-endpoint",
            "--env",
            "database_password=lowercase-secret-value",
            "--env",
            "ApiToken=mixed-case-secret-value",
            "--env",
            "LOG_LEVEL=debug",
            *([] if mount_enabled else ["--no-mount"]),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert "lowercase-secret-value" not in output
    assert "mixed-case-secret-value" not in output
    assert "endpoint-token-secret-value" not in output
    assert "workspace-token-secret-value" not in output
    assert "--tokens <redacted>" in output
    assert "database_password=<redacted>" in output
    assert "ApiToken=<redacted>" in output
    assert ("--mount /mnt/shared/test:" in output) is mount_enabled
    assert "LOG_LEVEL=debug" in output


@pytest.mark.parametrize("remove_status", [0, 1])
def test_teardown_reports_the_deployment_removal_status(tmp_path, remove_status):
    fake_lep = tmp_path / "lep"
    fake_lep.write_text(
        "#!/bin/sh\n"
        '[ "$*" = "deployment remove -n test-endpoint" ] || exit 2\n'
        f"exit {remove_status}\n"
    )
    fake_lep.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "LEPTON_WORKSPACE_TOKEN": "",
        "LEPTON_WORKSPACE_URL": "",
    }
    result = subprocess.run(
        [
            str(REPO_ROOT / "qa" / "scripts" / "teardown-lepton.sh"),
            "--workspace-id",
            "workspace",
            "--endpoint-name",
            "test-endpoint",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == remove_status, result.stdout + result.stderr
    assert ("Teardown complete" in result.stdout) == (remove_status == 0)
