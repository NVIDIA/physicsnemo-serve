"""CPU contracts for qualifying an exact Python release image on Lepton."""

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest

from qa.native_inference import pnms_http_job as job
from scripts import run_lepton_pnms_http_qa as controller


IMAGE = "registry/python@sha256:" + "c" * 64
SOURCE = "a" * 40


@pytest.fixture
def baked(tmp_path, monkeypatch):
    root = tmp_path / "pnms"
    plugin = root / "plugin"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(
        "metadata:\n  id: python-release\nruntime:\n  profile: python-test\n"
    )
    (plugin / "workflow.py").write_text(
        "raise RuntimeError('QA must not import user code')\n"
    )
    (root / "python-launch.json").write_text(
        json.dumps({"workflow_id": "python-release", "environment": {}})
    )
    files = [
        {
            "path": path.relative_to(plugin).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(plugin.rglob("*"))
        if path.is_file()
    ]
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    monkeypatch.setenv("SOURCE_SHA", SOURCE)
    return root, digest


@pytest.mark.parametrize("mutation", [None, "plugin", "source", "workflow"])
def test_python_image_target_verifies_baked_bytes_and_launch_identity(
    baked, monkeypatch, mutation
):
    root, digest = baked
    if mutation == "plugin":
        (root / "plugin/workflow.py").write_text("changed")
    elif mutation == "source":
        monkeypatch.setenv("SOURCE_SHA", "f" * 40)
    elif mutation == "workflow":
        (root / "python-launch.json").write_text('{"workflow_id":"foreign"}')
    options = dict(
        source_sha=SOURCE,
        runtime_identity=job._expected_identity(IMAGE),
        workflow="python-release",
        plugin_digest=digest,
        receipt_sha256="d" * 64,
    )
    if mutation:
        with pytest.raises(ValueError):
            job._python_image_target(root, **options)
    else:
        target = job._python_image_target(root, **options)
        assert target["runtime"] == "python"
        assert target["workflow"] == "python-release"
        assert target["plugin_digest"] == digest
        assert target["runtime_identity"] == {"kind": "registry-image", "value": IMAGE}


@pytest.mark.parametrize(
    "mutated, message",
    [
        (None, None),
        ("authored-plugin.yaml", "plugin differs from public build receipt"),
        ("plugin/plugin.yaml", "runtime manifest differs"),
    ],
)
def test_python_image_target_verifies_compact_cpu_release(
    tmp_path, monkeypatch, mutated, message
):
    repository = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repository / "application-cli/src"))
    monkeypatch.setenv("SOURCE_SHA", SOURCE)
    from pnms_app.common import digest, inventory, legacy_module
    from pnms_app.python_release import prepare

    plugin = tmp_path / "plugin"
    legacy_module(repository, "plugin_dev").init_plugin(
        plugin, pipeline_profile="postprocess"
    )
    plugin_digest = digest(inventory(plugin, include_directories=True))
    prepare(
        root=tmp_path,
        scripts=repository / "scripts",
        base_config=repository / "scripts/worker_runtime_config.json",
    )
    options = dict(
        source_sha=SOURCE,
        runtime_identity=job._expected_identity(IMAGE),
        workflow="plugin",
        plugin_digest=plugin_digest,
        receipt_sha256="d" * 64,
    )

    if mutated:
        path = tmp_path / mutated
        path.write_text(path.read_text().replace("plugin scaffold", "changed"))
        with pytest.raises(ValueError, match=message):
            job._python_image_target(tmp_path, **options)
    else:
        target = job._python_image_target(tmp_path, **options)
        assert target["plugin_digest"] == plugin_digest


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX file permissions")
@pytest.mark.parametrize(
    ("include_execute_bits", "change_permissions"),
    [
        pytest.param(True, False, id="posix-receipt"),
        pytest.param(True, True, id="posix-receipt-chmod"),
        pytest.param(False, True, id="legacy-receipt-chmod"),
    ],
)
def test_python_image_target_verifies_public_inventory_permissions(
    baked, monkeypatch, include_execute_bits, change_permissions
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "application-cli/src")
    )
    from pnms_app.common import digest, inventory

    root, _ = baked
    plugin = root / "plugin"
    (plugin / "a").mkdir()
    (plugin / "a" / "z").write_text("nested")
    script = plugin / "a-x"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o751)
    plugin_digest = digest(inventory(plugin, include_execute_bits=include_execute_bits))
    if change_permissions:
        script.chmod(0o750)

    options = dict(
        source_sha=SOURCE,
        runtime_identity=job._expected_identity(IMAGE),
        workflow="python-release",
        plugin_digest=plugin_digest,
        receipt_sha256="d" * 64,
    )
    if include_execute_bits and change_permissions:
        with pytest.raises(
            ValueError, match="plugin differs from public build receipt"
        ):
            job._python_image_target(root, **options)
    else:
        target = job._python_image_target(root, **options)
        assert target["plugin_digest"] == plugin_digest


@pytest.mark.parametrize("mutated", [False, True])
def test_python_image_target_verifies_directory_seal_of_flat_plugin(
    baked, monkeypatch, mutated
):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "application-cli/src")
    )
    from pnms_app.common import digest, inventory

    root, _ = baked
    plugin = root / "plugin"
    plugin_digest = digest(inventory(plugin, include_directories=True))
    if mutated:
        (plugin / "feature_enabled").mkdir()

    options = dict(
        source_sha=SOURCE,
        runtime_identity=job._expected_identity(IMAGE),
        workflow="python-release",
        plugin_digest=plugin_digest,
        receipt_sha256="d" * 64,
    )
    if mutated:
        with pytest.raises(
            ValueError, match="plugin differs from public build receipt"
        ):
            job._python_image_target(root, **options)
    else:
        target = job._python_image_target(root, **options)
        assert target["plugin_digest"] == plugin_digest


@pytest.fixture
def inline_python_image(tmp_path, baked):
    from pnms_app import build
    from pnms_app.common import digest, inventory

    root, _ = baked
    plugin = root / "plugin"
    (plugin / "a").mkdir()
    (plugin / "a/z").write_text("nested")
    (plugin / "a-x").write_text("sibling")
    files = inventory(
        plugin, include_directories=True, include_execute_bits=os.name == "posix"
    )
    document = {
        "schema_version": 1,
        "build_id": "e" * 32,
        "runtime": "python",
        "name": "python-release",
        "source_sha": SOURCE,
        "python": {
            "plugin_root": plugin.relative_to(tmp_path).as_posix(),
            "files": list(reversed(files)),
        },
    }
    image = {
        "status": "complete",
        "registry_digest": IMAGE,
        "packaging_source": {"source_sha": SOURCE},
        "checks": {"contents": "passed", "python_base": "passed"},
        "contents": {
            "status": "passed",
            "workflow_id": "python-release",
            "plugin_digest": digest(files),
        },
    }
    document["image"] = image
    build._complete(tmp_path, document)
    return image_args(tmp_path, tmp_path / "build.json")


def image_args(tmp_path, receipt):
    return controller.build_parser().parse_args(
        [
            "--mode",
            "image",
            "--image-runtime",
            "python",
            "--python-build-receipt",
            str(receipt),
            "--image",
            IMAGE,
            "--expected-source-sha",
            SOURCE,
            "--run-id",
            "python-image-unit",
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--workspace-id",
            "unit",
            "--node-group",
            "unit",
            "--pull-secret",
            "unit",
            "--resource-shape",
            "gpu.h100-sxm",
            "--nfs-mount-base",
            "/mnt/shared",
        ]
    )


@pytest.fixture
def detached_python_image(tmp_path, monkeypatch, baked):
    repository = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repository / "application-cli/src"))
    from pnms_app import build, images
    from pnms_app.common import digest, inventory, write_json

    root, _ = baked
    plugin = root / "plugin"
    (plugin / "a").mkdir()
    (plugin / "a/z").write_text("nested")
    (plugin / "a-x").write_text("sibling")
    files = inventory(plugin, include_execute_bits=os.name == "posix")
    receipt = tmp_path / "build.json"
    write_json(
        receipt,
        {
            "schema_version": 1,
            "build_id": "e" * 32,
            "status": "complete",
            "runtime": "python",
            "name": "release-application",
            "source_sha": SOURCE,
            "python": {
                "plugin_root": plugin.relative_to(tmp_path).as_posix(),
                "files": list(
                    reversed(files)
                ),  # A receipt may use legacy platform order.
            },
        },
    )
    original = receipt.read_bytes()
    image = {
        "status": "complete",
        "registry_digest": IMAGE,
        "packaging_source": {"source_sha": SOURCE},
        "checks": {"contents": "passed", "python_base": "passed"},
        "contents": {
            "status": "passed",
            "workflow_id": "python-release",
            "plugin_digest": digest(files),
        },
    }
    monkeypatch.setattr(
        images,
        "staged_image",
        lambda *args, **kwargs: nullcontext(images._StagedImage(image, lambda: None)),
    )
    build.package_build(
        receipt, repository=repository, image="registry/python:release", push=True
    )
    assert receipt.read_bytes() == original
    [report] = (tmp_path / "images").glob("*.json")
    return image_args(tmp_path, receipt), report, original


@pytest.mark.usefixtures("mock_qa_runner_git_blob")
def test_python_image_controller_binds_detached_packaging_report(detached_python_image):
    args, report, original = detached_python_image
    package = json.loads(report.read_text())
    for index, changed in enumerate(("build_id", "registry_digest", "status")):
        unrelated = deepcopy(package)
        if changed == "build_id":
            unrelated[changed] = "f" * 32
        elif changed == "registry_digest":
            unrelated["image"][changed] = "registry/foreign@sha256:" + "f" * 64
        else:
            unrelated["image"][changed] = "failed"
        (report.parent / f"{index:032x}.json").write_text(json.dumps(unrelated))
    (report.parent / f"{3:032x}.json").write_text("{malformed")

    controller.validate_args(args)
    command = controller.build_job_command(args, "unit-job")
    runner = shlex.split(command[command.index("--command") + 1])
    assert command[command.index("--container-image") + 1] == IMAGE
    assert runner[runner.index("--python-workflow") + 1] == "python-release"
    assert (
        runner[runner.index("--python-plugin-digest") + 1]
        == package["image"]["contents"]["plugin_digest"]
    )
    assert (
        runner[runner.index("--python-receipt-sha256") + 1]
        == hashlib.sha256(original).hexdigest()
    )


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("build", "runtime", "cpp"),
        ("build", "source_sha", "f" * 40),
        ("report", "build_id", "f" * 32),
        ("image", "registry_digest", "registry/foreign@sha256:" + "f" * 64),
        ("image", "packaging_source", {"source_sha": "f" * 40}),
        ("image", "checks", {"contents": "passed", "python_base": "failed"}),
        ("contents", "plugin_digest", "f" * 64),
    ],
)
def test_python_image_controller_rejects_detached_packaging_mismatch(
    detached_python_image, section, field, value
):
    args, report, _ = detached_python_image
    package = json.loads(report.read_text())
    if section == "build":
        build = json.loads(args.python_build_receipt.read_text())
        build[field] = value
        args.python_build_receipt.write_text(json.dumps(build))
    else:
        sections = {
            "report": package,
            "image": package["image"],
            "contents": package["image"]["contents"],
        }
        sections[section][field] = value
        report.write_text(json.dumps(package))
    with pytest.raises(ValueError):
        controller.validate_args(args)


def test_python_image_receipt_keeps_plugin_id_with_independent_app_name(
    inline_python_image,
):
    args = inline_python_image
    document = json.loads(args.python_build_receipt.read_text())
    document["name"] = "release-application"
    args.python_build_receipt.write_text(json.dumps(document))
    assert controller._python_release_receipt(args)["workflow"] == "python-release"


@pytest.mark.parametrize("field", ["name", "workflow_id"])
@pytest.mark.parametrize("value", [None, "", 123, True, [], {}])
def test_python_image_receipt_rejects_malformed_identity(
    inline_python_image, field, value
):
    args = inline_python_image
    document = json.loads(args.python_build_receipt.read_text())
    identity = document if field == "name" else document["image"]["contents"]
    identity[field] = value
    args.python_build_receipt.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        controller._python_release_receipt(args)


@pytest.mark.parametrize(
    "mutation", [None, "image", "plugin", "foreign_plugin", "source", "failed"]
)
@pytest.mark.usefixtures("mock_qa_runner_git_blob")
def test_python_image_controller_binds_public_build_receipt(
    inline_python_image, mutation
):
    args = inline_python_image
    document = json.loads(args.python_build_receipt.read_text())
    if mutation:
        if mutation == "image":
            document["image"]["registry_digest"] = "registry/foreign@sha256:" + "f" * 64
        elif mutation == "plugin":
            document["image"]["contents"]["plugin_digest"] = "not-a-digest"
        elif mutation == "foreign_plugin":
            document["image"]["contents"]["plugin_digest"] = "f" * 64
        elif mutation == "source":
            document["source_sha"] = "f" * 40
        else:
            document["image"]["status"] = "failed"
        args.python_build_receipt.write_text(json.dumps(document))
        with pytest.raises(ValueError):
            controller.validate_args(args)
        return
    controller.validate_args(args)
    command = controller.build_job_command(args, "unit-job")
    runner = shlex.split(command[command.index("--command") + 1])
    assert runner[runner.index("--image-runtime") + 1] == "python"
    assert (
        runner[runner.index("--python-plugin-digest") + 1]
        == document["image"]["contents"]["plugin_digest"]
    )
    assert runner[runner.index("--python-workflow") + 1] == "python-release"
    assert runner[runner.index("--python-receipt-sha256") + 1] == job.sha256(
        args.python_build_receipt
    )
    assert "--include-python" not in runner


@pytest.mark.usefixtures("mock_qa_runner_git_blob")
def test_python_image_report_cannot_substitute_another_plugin_or_receipt(
    inline_python_image,
):
    args = inline_python_image
    document = json.loads(args.python_build_receipt.read_text())
    target = {
        "name": "python.release",
        "runtime": "python",
        "workflow": "python-release",
        "source_sha": SOURCE,
        "plugin": "/opt/pnms/plugin",
        "plugin_digest": document["image"]["contents"]["plugin_digest"],
        "build_receipt_sha256": job.sha256(args.python_build_receipt),
        "runtime_identity": job._expected_identity(IMAGE),
    }
    names = job.expected_cases([target])
    report = {
        "schema_version": 1,
        "run_id": args.run_id,
        "source_sha": SOURCE,
        "image_digest": IMAGE,
        "status": "passed",
        "qa_scope": "image-http",
        "targets": [target],
        "expected_cases": names,
        "cases": [
            {
                "name": name,
                "status": "passed",
                "details": {"runner_sha256": job.sha256(job.__file__)},
            }
            for name in names
        ],
    }
    report["cases"][0]["details"]["python_release"] = target
    controller.validate_report(report, args=args)
    for field in ("plugin_digest", "build_receipt_sha256"):
        foreign = deepcopy(report)
        foreign["targets"][0][field] = "f" * 64
        with pytest.raises(ValueError):
            controller.validate_report(foreign, args=args)


def test_python_image_starts_public_release_command_without_source_or_bootstrap(
    baked, tmp_path, monkeypatch
):
    root, _ = baked
    launches = []
    args = SimpleNamespace(
        mode="image",
        deployment_id=None,
        base_url=None,
        request_timeout=1,
        startup_timeout=1,
        shutdown_timeout=1,
        python=Path("python3"),
        repository=Path("/absent-source"),
        service_bin_dir=None,
    )
    ctx = SimpleNamespace(args=args, root=tmp_path, environment={})
    ctx.case = lambda name, function: (
        function() if name.endswith((".start", ".shutdown")) else {}
    )
    child = SimpleNamespace(pid=123)
    monkeypatch.setattr(
        job.subprocess,
        "Popen",
        lambda argv, **kwargs: launches.append((argv, kwargs)) or child,
    )
    monkeypatch.setattr(
        job,
        "OwnedService",
        lambda *a, **k: SimpleNamespace(close=lambda: {"stopped": True}),
    )
    target = {
        "name": "python.release",
        "runtime": "python",
        "workflow": "python-release",
        "plugin": str(root / "plugin"),
        "runtime_identity": job._expected_identity(IMAGE),
    }
    job.run_target(ctx, target)
    assert launches[0][0] == [
        "/usr/bin/dumb-init",
        "--",
        "python3",
        "/opt/pnms/python_release.py",
        "start",
    ]
    assert launches[0][1]["cwd"] == Path("/app")
    assert launches[0][1]["env"]["HEALTH_STUB_ENABLED"] == "false"


def test_python_image_main_uses_baked_target_without_source_or_bootstrap(
    tmp_path, monkeypatch
):
    target = {
        "name": "python.release",
        "runtime": "python",
        "workflow": "python-release",
        "source_sha": SOURCE,
        "runtime_identity": job._expected_identity(IMAGE),
        "plugin": "/opt/pnms/plugin",
        "plugin_digest": "b" * 64,
        "build_receipt_sha256": "d" * 64,
    }
    monkeypatch.setattr(job, "_python_image_target", lambda *a, **k: target)
    monkeypatch.setattr(
        job, "_bundle_target", lambda *a, **k: pytest.fail("Loaded native bundle")
    )
    monkeypatch.setattr(
        job.subprocess, "run", lambda *a, **k: pytest.fail("Bootstrapped Python image")
    )

    def serve(ctx, selected):
        assert selected == target
        for operation in job.OPERATIONS:
            ctx.case(target["name"] + "." + operation, lambda: {})

    monkeypatch.setattr(job, "run_target", serve)
    output = tmp_path / "qa"
    assert (
        job.main(
            [
                "--mode",
                "image",
                "--image-runtime",
                "python",
                "--python-workflow",
                "python-release",
                "--python-plugin-digest",
                "b" * 64,
                "--python-receipt-sha256",
                "d" * 64,
                "--run-id",
                "unit-image",
                "--output",
                str(output),
                "--expected-source-sha",
                SOURCE,
                "--image-digest",
                IMAGE,
                "--repository",
                "/no-source",
            ]
        )
        == 0
    )
    report = json.loads((output / "summary.json").read_text())
    assert report["cases"][0]["details"]["python_release"] == target
    assert len(report["cases"]) == 9
