"""CPU contracts for pnms CI wiring; acceptance executes only on Lepton."""

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from xml.etree import ElementTree

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def test_profile_workflow_requires_fresh_venv_and_exact_bundle_http():
    document = workflow("lepton_pnms_qa.yml")
    steps = document["jobs"]["qualify"]["steps"]
    commands = "\n".join(step.get("run", "") for step in steps)
    required = (
        "run_lepton_pnms_stage_qa.py",
        "run_lepton_pnms_venv_qa.py",
        "run_lepton_pnms_qa.py",
    )
    assert all(command in commands for command in required)
    assert commands.count("run_lepton_pnms_http_qa.py") == 2
    assert (
        '--python "/outputs/native-inference/$PNMS_QA_RUN-venv/venv/bin/python"'
        in commands
    )
    assert (
        '--local-summary "/outputs/native-inference/$PNMS_QA_RUN-venv/summary.json"'
        in commands
    )
    assert (
        '--local-summary "/outputs/native-inference/$PNMS_QA_RUN-local/summary.json"'
        in commands
    )
    assert "--include-python" in commands
    assert "uv tool install leptonai==0.48.1" in commands
    assert "run_lepton_model_builder_image_qa.py" in commands
    assert "run_pnms_release" not in commands
    assert not any(step.get("continue-on-error") for step in steps)
    assert steps[-1]["if"] == "always()"
    assert steps[-1]["uses"] == "actions/upload-artifact@v4"


def test_profile_workflow_isolates_two_invocations_in_one_caller_run(tmp_path):
    steps = workflow("lepton_pnms_qa.yml")["jobs"]["qualify"]["steps"]
    identity = steps[0]
    assert identity["shell"] == "python3 {0}"
    commands = "\n".join(step.get("run", "") for step in steps)
    suffixes = re.findall(r'--run-id "\$PNMS_QA_RUN(-[a-z-]+)"', commands)
    assert suffixes == [
        "-stage",
        "-builder-image",
        "-venv",
        "-venv-http",
        "-local",
        "-http",
    ]

    caller_run = {"GITHUB_RUN_ID": "123456789012", "GITHUB_RUN_ATTEMPT": "2"}
    stage_names, artifact_names = [], []
    for invocation in ("first", "second"):
        env_file = tmp_path / invocation
        subprocess.run(
            [sys.executable, "-c", identity["run"]],
            env=os.environ | caller_run | {"GITHUB_ENV": str(env_file)},
            check=True,
        )
        key, _, namespace = env_file.read_text().strip().partition("=")
        assert key == "PNMS_QA_RUN"
        assert all(
            re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", namespace + suffix)
            for suffix in suffixes
        )
        stage_names.append(namespace + "-stage")
        artifact_names.append(
            steps[-1]["with"]["name"].replace("${{ env.PNMS_QA_RUN }}", namespace)
        )

    assert len(set(stage_names)) == len(set(artifact_names)) == 2


def test_cpu_ci_adds_pnms_contracts_and_keeps_existing_sdk_gates(monkeypatch, tmp_path):
    from scripts import run_ci_pytest

    jobs = workflow("ci.yml")["jobs"]
    steps = jobs["inference-cpu"]["steps"]
    selected = next(
        step for step in steps if step.get("name") == "Test unified pnms CPU contracts"
    )
    assert "-m scripts.run_ci_pytest sdk" in selected["run"]
    assert "cargo build --locked -p inference_server" in selected["run"]
    assert "redis==" in selected["run"]
    assert "pytest-xdist==3.8.0" in selected["run"]

    invocations = []

    def record(selection, options, evidence, name):
        invocations.append((set(selection), options))
        return 0

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(run_ci_pytest, "run_pytest", record)
    monkeypatch.setattr(
        sys, "argv", ["run_ci_pytest", "sdk", "--evidence", str(tmp_path)]
    )
    assert run_ci_pytest.main() == 0
    (parallel, parallel_options), (serial, serial_options) = invocations
    assert serial == {"tests/test_pnms_native.py", "tests/test_pnms_cfd.py"}
    assert parallel.isdisjoint(serial)
    assert parallel | serial == {
        str(path) for path in Path("tests").glob("test_pnms*.py")
    }
    for options in (parallel_options, serial_options):
        assert options[:3] == ["-q", "-o", "xfail_strict=true"]

    graph_setup = next(
        step
        for step in steps
        if step.get("name") == "Test native authoring and sealed release CPU contracts"
    )
    assert "'jsonschema[format-nongpl]==4.26.0'" in graph_setup["run"]
    names = {step.get("name") for step in steps}
    assert {
        "Run builder contract tests without ML frameworks",
        "Test native authoring and sealed release CPU contracts",
        "Build and test the core C++ SDK",
        "Test reusable native tensor and custom workflow host on CPU",
        "Test Rust native worker with the installed CPU workflow host",
    } <= names
    assert {"inference-windows", "inference-windows-aoti", "rust-test"} <= jobs.keys()


@pytest.mark.skipif(
    sys.platform == "win32", reason="The CI pytest runner targets Linux"
)
@pytest.mark.parametrize("workers", (1, 4))
def test_ci_pytest_runner_reports_outcomes_and_propagates_failures(tmp_path, workers):
    if workers == 4:
        pytest.importorskip("xdist")

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_pnms_sample.py").write_text(
        "import os\n"
        "import pytest\n"
        "\n"
        "def test_worker_count(pytestconfig):\n"
        "    worker = getattr(pytestconfig, 'workerinput', {})\n"
        "    assert worker.get('workercount', 1) == int(os.environ['TEST_CI_WORKERS'])\n"
        "\n"
        "def test_failing():\n"
        "    assert False\n"
        "\n"
        "def test_skipped():\n"
        "    pytest.skip('intentional skip')\n"
    )
    for fixture in ("native", "cfd"):
        (tests / f"test_pnms_{fixture}.py").write_text(
            f"def test_{fixture}(pytestconfig):\n"
            "    assert not hasattr(pytestconfig, 'workerinput')\n"
        )

    sample_cases = {
        "tests/test_pnms_sample.py::test_worker_count": "passed",
        "tests/test_pnms_sample.py::test_failing": "failed",
        "tests/test_pnms_sample.py::test_skipped": "skipped",
    }
    serial_cases = {
        "tests/test_pnms_native.py::test_native": "passed",
        "tests/test_pnms_cfd.py::test_cfd": "passed",
    }
    expected = {"serial-control": sample_cases | serial_cases}
    if workers == 4:
        expected = {"parallel": sample_cases, "serial-fixtures": serial_cases}

    evidence = tmp_path / "evidence"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_ci_pytest",
            "sdk",
            "--workers",
            str(workers),
            "--evidence",
            str(evidence),
        ],
        cwd=tmp_path,
        env=os.environ
        | {
            "PYTHONPATH": str(ROOT),
            "PYTEST_ADDOPTS": "",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_PLUGINS": "xdist.plugin" if workers == 4 else "",
            "TEST_CI_WORKERS": str(workers),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, (
        result.stdout + result.stderr
    )
    assert {path.name for path in evidence.iterdir()} == {
        f"{name}.{extension}" for name in expected for extension in ("json", "xml")
    }

    junit_tags = {"passed": [], "failed": ["failure"], "skipped": ["skipped"]}
    for name, cases in expected.items():
        records = json.loads((evidence / f"{name}.json").read_text())
        call_outcomes = [
            (record["nodeid"], record["outcome"])
            for record in records
            if record["stage"] == "call"
        ]
        assert sorted(call_outcomes) == sorted(cases.items())

        report = ElementTree.parse(evidence / f"{name}.xml")
        assert {
            case.attrib["name"]: [child.tag for child in case]
            for case in report.iter("testcase")
        } == {
            nodeid.split("::")[-1]: junit_tags[outcome]
            for nodeid, outcome in cases.items()
        }


def test_manual_pytest_timing_uses_distinct_workflow_and_check_names():
    ci = workflow("ci.yml")
    assert set(ci[True]) == {"push", "workflow_call"}
    assert ci[True]["push"]["branches"] == ["main", "pull-request/[0-9]+"]
    worker_default = ci[True]["workflow_call"]["inputs"]["pytest_workers"]["default"]
    assert worker_default == "4"

    timing = workflow("ci_pytest_timing.yml")
    assert timing["name"] != ci["name"]
    assert set(timing[True]) == {"workflow_dispatch"}
    workers = timing[True]["workflow_dispatch"]["inputs"]["pytest_workers"]
    assert workers["options"] == ["1", "4"]
    assert workers["default"] == worker_default

    assert set(timing["jobs"]) == {"verify-ref", "timing"}
    caller = timing["jobs"]["timing"]
    assert caller["needs"] == ["verify-ref"]
    assert caller["name"].startswith("Pytest timing (")
    assert caller["uses"] == "./.github/workflows/ci.yml"
    assert caller["with"]["pytest_workers"] == "${{ inputs.pytest_workers }}"

    verify_ref = timing["jobs"]["verify-ref"]
    assert verify_ref["runs-on"] == "ubuntu-latest"
    assert verify_ref["permissions"] == {}
    for ref, expected_exit in {
        "refs/heads/main": 0,
        "refs/heads/pull-request/46": 0,
        "refs/heads/pull-request/topic": 1,
        "refs/heads/pull-request/46/topic": 1,
        "refs/heads/feature": 1,
        "refs/tags/pull-request/46": 1,
    }.items():
        result = subprocess.run(
            [sys.executable, "-c", verify_ref["steps"][0]["run"]],
            env=os.environ | {"GITHUB_REF": ref},
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == expected_exit, (ref, result.stdout, result.stderr)


@pytest.mark.parametrize(
    ("job", "step"),
    [
        ("python-test", "Run tests"),
        ("inference-cpu", "Test unified pnms CPU contracts"),
    ],
)
def test_linux_tests_share_validator_with_temporary_checkouts(job, step):
    steps = workflow("ci.yml")["jobs"][job]["steps"]
    pytest_step = next(item for item in steps if item.get("name") == step)
    assert pytest_step["env"]["PNMS_SERVICE_BIN_DIR"] == (
        "${{ github.workspace }}/target/debug"
    )


def test_development_recipe_binds_current_source_and_builder():
    text = (ROOT / "qa/native_inference/Dockerfile.pnms").read_text()
    assert "ARG PNMS_QA_BASE_IMAGE\n" in text
    assert "COPY source-inventory.json /tmp/pnms-source-inventory.json" in text
    assert 'metadata["source_dirty"] is False' in text
    assert 'metadata["source_inventory_sha256"]' in text
    assert "set(records) == names" in text
    assert 'record["sha256"]' in text and 'record["mode"]' in text
    assert "/workspace/native-inference/model-builder" in text
    assert "rm -rf /workspace /opt/physicsnemo-qa /opt/native-release" in text


def test_python_base_uses_explicit_current_source_and_fresh_runtime_binaries():
    text = (ROOT / "qa/native_inference/Dockerfile.pnms-python-base").read_text()
    assert "ARG PNMS_PYTHON_QA_SOURCE\n" in text
    assert "ARG SOURCE_SHA\n" in text
    assert 'metadata["source_sha"] == os.environ["SOURCE_SHA"]' in text
    assert "rm -rf /app /tmp/pnms-python-qa-target /opt/physicsnemo-serve-venv" in text
    assert "cargo build --locked -p inference_server -p worker-runtime" in text
    assert "cp -a scripts python /app/" in text


@pytest.mark.parametrize("backend", ["aoti", "tensorrt"])
def test_release_projects_have_independent_raw_upload_goldens(backend):
    root = ROOT / "qa/native_inference/projects" / f"tensor-files-{backend}"
    project = yaml.safe_load((root / "pnms.yaml").read_text())
    assert project["build"]["backend"] == backend
    assert project["ingress"]["content_type"] == "multipart/form-data"
    cases = json.loads((root / "fixtures/cases.json").read_text())["cases"]
    assert len(cases) == 3
    for index, case in enumerate(cases):
        source = root / case["files"]["features"]["source"]
        values = struct.unpack("<4f", source.read_bytes())
        golden = struct.pack("<4f", *(2 * value + 1 for value in values))
        assert golden == (root / f"fixtures/golden-{index}.f32").read_bytes()
        assert case["expected_artifacts"]["output.f32"] == {
            "sha256": hashlib.sha256(golden).hexdigest(),
            "size_bytes": len(golden),
        }
