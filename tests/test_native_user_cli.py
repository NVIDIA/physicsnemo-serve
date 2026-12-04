from pathlib import Path
import subprocess
import sys
import yaml

import pytest


@pytest.mark.parametrize(
    "arguments,expected",
    [
        (["init", "--help"], "--native-image"),
        (["validate", "--help"], "--release-profile"),
        (["check", "--help"], "--model-only"),
        (["check-env", "--help"], "--release-profile"),
        (["run-local", "--help"], "--image"),
        (["release", "--help"], "--promote"),
    ],
)
def test_native_user_commands_are_discoverable(arguments, expected):
    command = Path(__file__).parents[1] / "scripts/plugin_dev.py"
    result = subprocess.run(
        [sys.executable, str(command), *arguments], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


def test_cli_can_scaffold_native_multipart_tensor(tmp_path):
    root = tmp_path / "native-upload"
    command = Path(__file__).parents[1] / "scripts/plugin_dev.py"
    result = subprocess.run(
        [
            sys.executable,
            str(command),
            "init",
            str(root),
            "--runtime",
            "cpp",
            "--template",
            "tensor",
            "--content-type",
            "multipart/form-data",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    manifest = yaml.safe_load((root / "plugin.yaml").read_text())
    assert manifest["ingress"]["content_type"] == "multipart/form-data"
    assert manifest["ingress"]["files"][0]["name"] == "features"


@pytest.mark.parametrize(
    ("runtime", "options", "error"),
    [
        ("python-test", ["--plan"], "--plan requires a native C++ release profile"),
        (
            "cpp",
            ["--through-phase", "prepare"],
            "cpp runtime only defines native execution",
        ),
    ],
)
def test_check_rejects_incompatible_options_before_execution(
    tmp_path, monkeypatch, capsys, runtime, options, error
):
    import native_workflow
    from scripts import plugin_dev

    project = tmp_path / "argument-check"
    plugin_dev.init_plugin(project, runtime_profile=runtime)
    monkeypatch.setattr(sys, "argv", ["plugin_dev.py", "check", str(project), *options])

    def fail_if_called(*args, **kwargs):
        pytest.fail("invalid check options reached workflow execution")

    monkeypatch.setattr(plugin_dev, "check_plugin", fail_if_called)
    monkeypatch.setattr(native_workflow, "run_command", fail_if_called)
    assert plugin_dev.main() == 1
    assert error in capsys.readouterr().err
