from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shlex
import shutil
import subprocess
import sys
import tarfile
from threading import Event

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "application-cli/src"))
from pnms_app import compatibility, images, model  # noqa: E402


def _git(repository, *arguments):
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def _remove_git(repository):
    def writable(function, path, error):
        os.chmod(path, 0o777)
        function(path)

    shutil.rmtree(repository / ".git", onerror=writable)


@pytest.fixture
def source_repository(tmp_path):
    repository = tmp_path / "repository"
    for relative in (
        "Cargo.toml",
        "Cargo.lock",
        ".cargo/config.toml",
        "crates/service/main.rs",
        "scripts/pipeline_runtime_config.py",
        "scripts/plugin_dev.py",
        "python/helper.py",
        "application-cli/docker/Dockerfile.native",
        "application-cli/docker/Dockerfile.python",
        "application-cli/src/pnms_app/python_release.py",
    ):
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        original = ROOT / relative
        path.write_bytes(original.read_bytes() if original.is_file() else b"source\n")
    _git(repository, "init", "--quiet")
    _git(repository, "config", "core.autocrlf", "false")
    _git(repository, "add", ".")
    _git(
        repository,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "source",
    )
    return repository


@pytest.mark.parametrize(
    ("fault", "export", "installed"),
    [
        (None, False, False),
        (None, True, False),
        ("modified", False, False),
        ("hidden", False, False),
        ("sha", False, False),
        ("line-endings", False, False),
        ("modified", True, False),
        ("editable-metadata", True, False),
        (None, False, True),
        (None, True, True),
        ("installed-modified", False, True),
    ],
)
def test_python_build_records_producer_source_for_packaging(
    tmp_path, fault, export, installed
):
    from pnms_app.common import write_json

    repository = tmp_path / "repository"
    _git(
        ROOT,
        "clone",
        "--quiet",
        "--shared",
        "--no-checkout",
        str(ROOT),
        str(repository),
    )
    _git(repository, "config", "core.autocrlf", "false")
    _git(repository, "checkout", "--quiet", "--detach", "HEAD")
    # Exercise the working CLI and its stock scaffold in an otherwise clean
    # checkout, even when this test is run before the fix is committed.
    shutil.copytree(
        ROOT / "application-cli/src/pnms_app",
        repository / "application-cli/src/pnms_app",
        ignore=shutil.ignore_patterns("__pycache__"),
        dirs_exist_ok=True,
    )
    helper_path = "scripts/plugin_dev.py"
    helpers = (helper_path, "scripts/pipeline_runtime_config.py")
    for helper in helpers:
        shutil.copy2(ROOT / helper, repository / helper)
    _git(repository, "add", "application-cli/src/pnms_app", *helpers)

    def commit(message):
        _git(
            repository,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            message,
        )

    commit("pnms under test")
    revision = _git(repository, "rev-parse", "HEAD")
    if fault == "line-endings":
        converted = tmp_path / "converted"
        _git(
            repository,
            "clone",
            "--quiet",
            "--shared",
            "-c",
            "core.autocrlf=true",
            str(repository),
            str(converted),
        )
        assert not _git(converted, "status", "--porcelain")
        assert b"\r\n" in (converted / helper_path).read_bytes()
        assert b"\r\n" not in (repository / helper_path).read_bytes()
        repository = converted
    project = tmp_path / "application"
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    environment.pop("PNMS_SOURCE_SHA", None)
    environment.pop("PNMS_SOURCE_METADATA", None)
    launcher = [str(repository / "pnms")]
    if installed:
        site_packages = tmp_path / "env/lib/python3/site-packages"
        package = site_packages / "pnms_app"
        shutil.copytree(repository / "application-cli/src/pnms_app", package)
        if fault == "installed-modified":
            with (package / "cli.py").open("ab") as modified:
                modified.write(b"\n# a different installed frontend\n")
        environment["PYTHONPATH"] = str(site_packages)
        launcher = ["-c", "from pnms_app.cli import main\nraise SystemExit(main())"]

    def pnms(*arguments):
        return subprocess.run(
            [
                sys.executable,
                *launcher,
                *map(str, arguments),
                "--repository",
                str(repository),
            ],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
        )

    initialized = pnms("init", project)
    assert initialized.returncode == 0, initialized.stderr
    configuration = {
        "schema_version": 1,
        "name": project.name,
        "runtime": "python",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    write_json(project / "pnms.yaml", configuration)

    helper = repository / helper_path
    original = helper.read_bytes()
    if export:
        _, metadata = _export_source(repository, tmp_path / "metadata")
        environment.update(PNMS_SOURCE_SHA=revision, PNMS_SOURCE_METADATA=str(metadata))
    if fault == "sha":
        commit("different producer revision")
        environment["PNMS_SOURCE_SHA"] = revision
    elif fault == "editable-metadata":
        egg_info = repository / "application-cli/src/physicsnemo_serve_app.egg-info"
        egg_info.mkdir()
        (egg_info / "PKG-INFO").write_text("Name: physicsnemo-serve-app\n")
    elif fault in ("modified", "hidden"):
        if fault == "hidden":
            _git(
                repository,
                "update-index",
                "--assume-unchanged",
                "scripts/plugin_dev.py",
            )
        helper.write_bytes(
            original
            + b"\n_original_validate = validate_plugin\n"
            + b"def validate_plugin(*args, **kwargs):\n"
            + b"    result = _original_validate(*args, **kwargs)\n"
            + b"    result['dirty_producer_sentinel'] = True\n"
            + b"    return result\n"
        )
    completed = pnms("build", project)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    receipt = Path(result["root"]) / "build.json"

    if fault:
        if fault in ("modified", "hidden"):
            assert result["python"]["validation"]["dirty_producer_sentinel"] is True
            helper.write_bytes(original)
        elif fault == "sha":
            _git(repository, "checkout", "--quiet", "--detach", revision)
        packaged = pnms(
            "build", "--from-build", receipt, "--image", "application:release"
        )
        assert packaged.returncode == 2, packaged.stdout
        assert "rebuild" in packaged.stderr and "producer source" in packaged.stderr
        if fault == "line-endings":
            assert "line endings" in packaged.stderr
            assert "git clone -c core.autocrlf=false" in packaged.stderr
        if fault == "editable-metadata":
            assert "fresh export" in packaged.stderr
            assert "python /path/to/export/pnms" in packaged.stderr
            assert "dependencies installed outside the export" in packaged.stderr
        assert not (project / ".pnms/last-image.json").exists()
        assert result["source_verification"] is None
    else:
        proof = result["source_verification"]
        assert proof["source_sha"] == revision
        assert proof["kind"] == ("source-inventory" if export else "git")
        assert json.loads(receipt.read_text())["source_verification"] == proof


def _image_inputs(root, runtime, docker, source_sha):
    project = {"name": "app", "serve": {"image": "runtime@sha256:" + "d" * 64}}
    built = {"runtime": runtime, "source_sha": source_sha}
    if runtime == "cpp":
        built.update(
            bundle="bundle",
            bundle_digest="a" * 64,
            environment={"stack": docker.stack},
            workflow={"compatibility": docker.stack},
        )
    else:
        from pnms_app.common import inventory

        plugin = root / "plugin"
        plugin.mkdir()
        (plugin / "plugin.yaml").write_text("metadata:\n  id: python-demo\n")
        built["python"] = {"plugin_root": "plugin", "files": inventory(plugin)}
    return project, built


@pytest.mark.parametrize("runtime", ["cpp", "python"])
@pytest.mark.parametrize("fault", [None, "checkout", "artifact", "base", "old receipt"])
def test_from_build_packages_relocated_receipt_from_unrelated_directory(
    tmp_path, monkeypatch, capsys, source_repository, runtime, fault
):
    from pnms_app import cli
    from pnms_app.common import digest, inventory, write_json

    (source_repository / "native-inference").mkdir()
    source_sha = _git(source_repository, "rev-parse", "HEAD")
    docker = Docker()
    original = tmp_path / "original"
    original.mkdir()
    project, built = _image_inputs(original, runtime, docker, source_sha)
    if fault != "old receipt":
        built["source_verification"] = {"kind": "git", "source_sha": source_sha}
    name = "python-demo" if runtime == "python" else "app"
    base = project["serve"]["image"]
    if runtime == "cpp":
        bundle = original / "bundle"
        write_json(bundle / "bundle.json", {"name": name, "source_sha": source_sha})
        files = inventory(bundle)
        built["bundle_digest"] = digest(files)
        write_json(
            bundle / "inventory.json",
            {
                "schema_version": 1,
                "bundle_digest": built["bundle_digest"],
                "files": files,
            },
        )
    document = {"schema_version": 1, "name": name, "runtime": runtime}
    if fault != "base":
        document["serve"] = {"image": base}
    write_json(
        original / "build.json",
        {
            **built,
            "schema_version": 1,
            "name": name,
            "build_id": "qualified",
            "status": "complete",
            "application": document,
        },
    )
    relocated = tmp_path / "portable" / "copied-build"
    shutil.copytree(original, relocated)
    shutil.rmtree(original)
    receipt = relocated / "build.json"
    original_receipt = receipt.read_bytes()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    if runtime == "python":
        write_json(
            unrelated / "pnms.yaml",
            {"schema_version": 1, "name": "other-project", "runtime": "python"},
        )
    monkeypatch.chdir(unrelated)

    checkout_sha = source_sha
    if fault == "checkout":
        _git(
            source_repository,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "different source",
        )
        checkout_sha = _git(source_repository, "rev-parse", "HEAD")
    elif fault == "artifact":
        artifact = (
            relocated / "bundle/bundle.json"
            if runtime == "cpp"
            else relocated / "plugin/plugin.yaml"
        )
        artifact.write_text("changed artifact")

    run_actual = subprocess.run

    def run(command, **kwargs):
        if command[0] != "docker":
            return run_actual(command, **kwargs)
        completed = docker(command, **kwargs)
        if "PNMS_IMAGE_CONTENT_CHECK_V1" in " ".join(command):
            document = json.loads(completed.stdout)
            document["bundle_digest"] = built["bundle_digest"]
            completed.stdout = json.dumps(document)
        return completed

    monkeypatch.setattr(images.subprocess, "run", run)
    arguments = [
        "build",
        "--from-build",
        str(receipt),
        "--image",
        "app:1",
        "--repository",
        str(source_repository),
    ]
    if not fault:
        assert cli.main([*arguments, "--plan"]) == 2
        assert "--plan cannot be combined with --from-build" in capsys.readouterr().err
        assert docker.commands == []
    status = cli.main(arguments)
    output = capsys.readouterr()
    if fault:
        assert status == 2, output
        assert docker.commands == []
        if fault == "checkout":
            assert "source revision differs" in output.err
            assert source_sha in output.err and checkout_sha in output.err
        elif fault == "artifact":
            assert "inventory" in output.err
        elif fault == "old receipt":
            assert "producer source" in output.err and "rebuild" in output.err
        else:
            assert "build receipt" in output.err and "serve.image" in output.err
    else:
        assert status == 0, output.err
        result = json.loads(output.out)
        assert result["root"] == str(relocated)
        assert result["image"]["runtime_image"] == base
        assert result["image"]["packaging_source"]["source_sha"] == source_sha
        assert list((relocated / "images").glob("*.json"))
        assert not (unrelated / ".pnms").exists()
    assert receipt.read_bytes() == original_receipt


@pytest.mark.parametrize("fault", ["revision", "rust", "python", "missing_git"])
def test_image_rejects_unverified_packaged_source(
    tmp_path, monkeypatch, source_repository, fault
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    sha = _git(source_repository, "rev-parse", "HEAD")
    runtime = "python" if fault == "python" else "cpp"
    if fault == "revision":
        _git(
            source_repository,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--allow-empty",
            "--quiet",
            "-m",
            "different source",
        )
    elif fault == "missing_git":
        _remove_git(source_repository)
        monkeypatch.setenv("PNMS_SOURCE_SHA", sha)
    else:
        relative = (
            "application-cli/src/pnms_app/python_release.py"
            if runtime == "python"
            else "crates/service/main.rs"
        )
        (source_repository / relative).write_text("dirty source\n")
    docker = Docker()
    project, built = _image_inputs(tmp_path, runtime, docker, sha)
    with pytest.raises(
        ValueError, match="source.*(--from-build|metadata|revision|changed)"
    ):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="app:0.1",
            runner=docker,
        )
    assert not docker.commands


@pytest.mark.parametrize("runtime", ["cpp", "python"])
def test_image_uses_frozen_source_if_checkout_changes_during_docker_checks(
    tmp_path, monkeypatch, source_repository, runtime
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    sha = _git(source_repository, "rev-parse", "HEAD")
    relative = (
        "crates/service/main.rs"
        if runtime == "cpp"
        else "application-cli/src/pnms_app/python_release.py"
    )
    original = (source_repository / relative).read_bytes()
    untracked = source_repository / "application-cli/private-workspace.txt"
    untracked.write_text("must not enter release")
    docker = Docker()

    def mutate_checkout(command, **kwargs):
        if not docker.commands:
            (source_repository / relative).write_text("changed after validation")
        if command[:3] == ["docker", "buildx", "build"]:
            context = Path(command[-1])
            assert context != source_repository
            assert (context / relative).read_bytes() == original
            assert not (context / untracked.relative_to(source_repository)).exists()
            assert Path(command[command.index("--file") + 1]).is_relative_to(context)
        return docker(command, **kwargs)

    project, built = _image_inputs(tmp_path, runtime, docker, sha)
    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="app:0.1",
        runner=mutate_checkout,
    )
    assert result["packaging_source"]["source_sha"] == sha
    assert result["packaging_source"]["kind"] == "git"
    assert result["status"] == "complete"


def _export_source(repository, output):
    from pnms_app.common import file_identity

    sha = _git(repository, "rev-parse", "HEAD")
    records = {
        relative: {
            **file_identity(repository / relative),
            "mode": (repository / relative).stat().st_mode & 0o777,
            "symlink": None,
        }
        for relative in _git(repository, "ls-files").splitlines()
    }
    output.mkdir()
    inventory = output / "source-inventory.json"
    inventory.write_text(json.dumps(records))
    metadata = output / "source.json"
    metadata.write_text(
        json.dumps(
            {
                "source_sha": sha,
                "source_dirty": False,
                "source_archive_sha256": "f" * 64,
                "source_inventory_sha256": file_identity(inventory)["sha256"],
            }
        )
    )
    _remove_git(repository)
    return sha, metadata


@pytest.mark.parametrize("runtime", ["cpp", "python"])
def test_gitless_qa_source_inventory_is_explicitly_verified_and_frozen(
    tmp_path, monkeypatch, source_repository, runtime
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    sha, metadata = _export_source(source_repository, tmp_path / "qa-receipt")
    monkeypatch.setenv("PNMS_SOURCE_METADATA", str(metadata))
    docker = Docker()
    project, built = _image_inputs(tmp_path, runtime, docker, sha)
    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="app:0.1",
        runner=docker,
    )
    assert result["packaging_source"]["kind"] == "source-inventory"
    assert (
        result["packaging_source"]["source_inventory_sha256"]
        == json.loads(metadata.read_text())["source_inventory_sha256"]
    )
    assert result["status"] == "complete"


@pytest.mark.parametrize("fault", ["bytes", "inventory", "revision", "dirty"])
def test_exported_source_rejects_changed_content_or_unbound_inventory(
    tmp_path, source_repository, fault
):
    sha, metadata = _export_source(source_repository, tmp_path / "qa-receipt")
    if fault == "bytes":
        (source_repository / "crates/service/main.rs").write_text("changed source")
    elif fault == "inventory":
        metadata.with_name("source-inventory.json").write_text("{}")
    else:
        identity = json.loads(metadata.read_text())
        identity["source_sha" if fault == "revision" else "source_dirty"] = (
            "0" * 40 if fault == "revision" else True
        )
        metadata.write_text(json.dumps(identity))
    with pytest.raises(ValueError, match="source.*(changed|differs|dirty)"):
        images.source_context(
            source_repository, sha, tmp_path / "frozen", native=True, metadata=metadata
        )


def test_python_context_contains_only_release_packaging_inputs(
    tmp_path, source_repository
):
    sha = _git(source_repository, "rev-parse", "HEAD")
    (source_repository / "crates/service/main.rs").write_text("unrelated dirty Rust")
    context = tmp_path / "frozen"
    images.source_context(source_repository, sha, context, native=False)
    assert {
        path.relative_to(context).as_posix()
        for path in context.rglob("*")
        if path.is_file()
    } == {
        "application-cli/docker/Dockerfile.python",
        "application-cli/src/pnms_app/python_release.py",
        "scripts/pipeline_runtime_config.py",
    }


@pytest.mark.parametrize("uses_helper", [False, True])
def test_python_context_requires_runtime_config_helper_only_for_new_dockerfiles(
    tmp_path, source_repository, uses_helper
):
    dockerfile = "application-cli/docker/Dockerfile.python"
    helper = "scripts/pipeline_runtime_config.py"
    if not uses_helper:
        path = source_repository / dockerfile
        path.write_bytes(
            b"".join(
                line
                for line in path.read_bytes().splitlines(keepends=True)
                if helper.encode() not in line
            )
        )
    _git(source_repository, "rm", helper)
    _git(source_repository, "add", dockerfile)
    _git(
        source_repository,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "source without helper",
    )
    sha = _git(source_repository, "rev-parse", "HEAD")
    context = tmp_path / "frozen"

    if uses_helper:
        with pytest.raises(ValueError, match="omits required packaging inputs"):
            images.source_context(source_repository, sha, context, native=False)
    else:
        images.source_context(source_repository, sha, context, native=False)
        assert (context / dockerfile).is_file()
        assert not (context / helper).exists()


def test_packaging_reports_git_line_ending_conversion(tmp_path, source_repository):
    relative = "crates/service/main.rs"
    committed = (source_repository / relative).read_bytes()
    sha = _git(source_repository, "rev-parse", "HEAD")
    converted = tmp_path / "converted"
    _git(
        source_repository,
        "clone",
        "--quiet",
        "-c",
        "core.autocrlf=true",
        str(source_repository),
        str(converted),
    )
    assert not _git(converted, "status", "--porcelain")
    assert (converted / relative).read_bytes() == committed.replace(b"\n", b"\r\n")

    with pytest.raises(ValueError, match="git clone -c core.autocrlf=false"):
        images.source_context(converted, sha, tmp_path / "rejected", native=True)

    checkout = tmp_path / "checkout"
    _git(
        converted,
        "clone",
        "--quiet",
        "-c",
        "core.autocrlf=false",
        str(source_repository),
        str(checkout),
    )
    context = tmp_path / "frozen"
    images.source_context(checkout, sha, context, native=True)
    assert (context / relative).read_bytes() == committed


@pytest.mark.parametrize("attribute", ["export-ignore", "export-subst"])
@pytest.mark.parametrize("edited", [False, True])
def test_git_packaging_uses_blob_bytes_despite_export_attributes(
    tmp_path, source_repository, attribute, edited
):
    relative = "crates/service/main.rs"
    source = source_repository / relative
    committed = b"// built from $Format:%H$\n"
    source.write_bytes(committed)
    (source_repository / ".gitattributes").write_text(f"{relative} {attribute}\n")
    _git(source_repository, "add", relative, ".gitattributes")
    _git(
        source_repository,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "export attributes",
    )
    sha = _git(source_repository, "rev-parse", "HEAD")
    context = tmp_path / "frozen"

    if edited:
        _git(source_repository, "update-index", "--assume-unchanged", relative)
        source.write_bytes(committed.replace(b"$Format:%H$", sha.encode()))
        assert not _git(source_repository, "status", "--porcelain")
        with pytest.raises(ValueError, match="source changed"):
            images.source_context(source_repository, sha, context, native=True)
    else:
        images.source_context(source_repository, sha, context, native=True)
        assert (context / relative).read_bytes() == committed


@pytest.mark.parametrize("kind", ["commit", "blob"])
def test_git_packaging_cannot_verify_replacement_object(
    tmp_path, source_repository, kind
):
    relative = "crates/service/main.rs"
    source = source_repository / relative
    modified = b"// locally replaced source\n"
    sha = _git(source_repository, "rev-parse", "HEAD")
    source.write_bytes(modified)
    if kind == "commit":
        _git(
            source_repository,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qam",
            "replacement source",
        )
        replacement = _git(source_repository, "rev-parse", "HEAD")
        _git(source_repository, "checkout", "--detach", "--quiet", sha)
        _git(source_repository, "replace", sha, replacement)
        source.write_bytes(modified)
    else:
        original = _git(source_repository, "rev-parse", f"HEAD:{relative}")
        replacement = _git(source_repository, "hash-object", "-w", relative)
        _git(source_repository, "replace", original, replacement)

    with pytest.raises(ValueError, match="source changed"):
        images.source_context(source_repository, sha, tmp_path / "frozen", native=True)


@pytest.fixture
def qa_source_repository(source_repository):
    for relative in (
        ".licenses/licenses.txt",
        "pnms",
        "qa/native_inference/Dockerfile.pnms",
        "qa/native_inference/venv-requirements.txt",
        "native-inference/model-builder/src/model_builder/build/cli.py",
        "native-inference/model-builder/images/Dockerfile.builder",
        "native-inference/model-builder/images/Dockerfile.builder.dockerignore",
    ):
        path = source_repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / relative).read_bytes())
    (source_repository / "pnms").chmod(0o755)
    (source_repository / ".gitattributes").write_text(
        "application-cli/docker/Dockerfile.python export-ignore\n"
    )
    _git(source_repository, "add", ".")
    _git(source_repository, "update-index", "--chmod=+x", "pnms")
    _git(
        source_repository,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "QA source",
    )
    return source_repository


@pytest.mark.parametrize("checkout", ["exact", "converted", "edited"])
def test_qa_controllers_use_the_runner_identity_in_a_clean_image_capture(
    tmp_path, qa_source_repository, monkeypatch, checkout
):
    from scripts import (
        run_lepton_pnms_http_qa as http,
        run_lepton_pnms_release_build as release,
        run_lepton_pnms_stage_qa as stage,
    )
    from scripts.prepare_pnms_qa_context import prepare

    runners = (
        (stage, "pnms_stage_job.py", []),
        (http, "pnms_http_job.py", []),
        (release, "pnms_release_build_job.py", ["--runtime-image", "unused"]),
    )
    # In the exact case Git stores CRLF so the digest must preserve even
    # committed CRLF bytes. The other cases convert a committed LF file.
    newline = b"\r\n" if checkout == "exact" else b"\n"
    for _, name, _ in runners:
        relative = "qa/native_inference/" + name
        (qa_source_repository / relative).write_bytes(f"# {name}".encode() + newline)
        _git(qa_source_repository, "add", relative)
    _git(
        qa_source_repository,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "--quiet",
        "-m",
        "QA runners",
    )
    sha = _git(qa_source_repository, "rev-parse", "HEAD")
    working = qa_source_repository
    if checkout != "exact":
        working = tmp_path / "converted"
        _git(
            qa_source_repository,
            "clone",
            "--quiet",
            "-c",
            "core.autocrlf=true",
            str(qa_source_repository),
            str(working),
        )
    assert not _git(working, "status", "--porcelain")
    captured = tmp_path / "capture"
    metadata = prepare(working, captured, expected_source_sha=sha)
    assert metadata["source_dirty"] is False
    inventory = json.loads((captured / "dev-context/source-inventory.json").read_text())

    for controller, name, extra in runners:
        relative = "qa/native_inference/" + name
        path = working / relative
        monkeypatch.setattr(controller, "ROOT", working)
        monkeypatch.setattr(controller.job, "__file__", str(path))
        checkout_bytes = path.read_bytes()
        assert b"\r\n" in checkout_bytes
        expected = inventory[relative]["sha256"]
        assert (hashlib.sha256(checkout_bytes).hexdigest() == expected) == (
            checkout == "exact"
        )
        args = controller.build_parser().parse_args(
            [
                "--image",
                "registry/qa@sha256:" + "c" * 64,
                "--expected-source-sha",
                sha,
                "--run-id",
                "crlf-runner",
                *extra,
            ]
        )
        if checkout == "edited":
            path.write_bytes(checkout_bytes + b'raise RuntimeError("local edit")\r\n')
            with pytest.raises(ValueError, match="QA source file .* differs"):
                controller.build_job_command(args, "test-job")
            continue

        command = controller.build_job_command(args, "test-job")
        remote = shlex.split(command[command.index("--command") + 1])
        assert remote[remote.index("--expected-runner-sha256") + 1] == expected


@pytest.mark.parametrize(
    "condition",
    [
        "unchanged",
        "assume-unchanged",
        "skip-worktree",
        pytest.param(
            "group-write",
            marks=pytest.mark.skipif(os.name == "nt", reason="POSIX mode"),
        ),
    ],
)
def test_packaging_accepts_actual_clean_qa_capture_receipt(
    tmp_path, qa_source_repository, condition
):
    from scripts.prepare_pnms_qa_context import prepare

    builder_notice = ".licenses/licenses.txt"
    relative_dockerfile = "application-cli/docker/Dockerfile.python"
    dockerfile = qa_source_repository / relative_dockerfile
    committed_dockerfile = dockerfile.read_bytes()
    sha = _git(qa_source_repository, "rev-parse", "HEAD")
    if condition in {"assume-unchanged", "skip-worktree"}:
        _git(
            qa_source_repository, "update-index", f"--{condition}", relative_dockerfile
        )
        dockerfile.write_bytes(committed_dockerfile + b"\n# hidden worktree edit\n")
    elif condition == "group-write":
        dockerfile.chmod(0o664)
    assert not _git(qa_source_repository, "status", "--porcelain")

    captured = tmp_path / "capture"
    identity = prepare(
        qa_source_repository,
        captured,
        expected_source_sha=sha,
        allow_dirty=condition == "skip-worktree",
    )
    assert identity["source_sha"] == sha
    assert identity["source_dirty"] is False
    assert (captured / "builder-context" / builder_notice).read_bytes() == (
        ROOT / builder_notice
    ).read_bytes()
    extracted = tmp_path / "extracted"
    with tarfile.open(captured / "dev-context/source.tar") as archive:
        assert archive.getmember("pnms").mode == 0o755
        archive.extractall(extracted, filter="data")
    assert (extracted / relative_dockerfile).read_bytes() == committed_dockerfile
    result = images.source_context(
        extracted,
        sha,
        tmp_path / "frozen",
        native=True,
        metadata=captured / "dev-context/source.json",
    )
    assert result["source_inventory_sha256"] == identity["source_inventory_sha256"]


def test_qa_source_capture_allows_explicit_dirty_snapshot(
    tmp_path, qa_source_repository
):
    from scripts.prepare_pnms_qa_context import prepare

    sha = _git(qa_source_repository, "rev-parse", "HEAD")
    relative = "application-cli/docker/Dockerfile.python"
    edited = b"# local worktree edit\n"
    (qa_source_repository / relative).write_bytes(edited)
    captured = tmp_path / "capture"
    with pytest.raises(ValueError, match="requires a clean source checkout"):
        prepare(qa_source_repository, captured, expected_source_sha=sha)

    identity = prepare(
        qa_source_repository, captured, expected_source_sha=sha, allow_dirty=True
    )
    assert identity["source_sha"] == sha
    assert identity["source_dirty"] is True
    with tarfile.open(captured / "dev-context/source.tar") as archive:
        assert archive.extractfile(relative).read() == edited


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("required", [False, True])
def test_qa_source_capture_handles_dirty_deletions(
    tmp_path, qa_source_repository, staged, required
):
    from scripts.prepare_pnms_qa_context import prepare

    repository = qa_source_repository
    sha = _git(repository, "rev-parse", "HEAD")
    relative = "pnms" if required else "application-cli/docker/Dockerfile.python"
    (repository / relative).unlink()
    if staged:
        _git(repository, "add", "-u", "--", relative)
    captured = tmp_path / "capture"

    if required:
        with pytest.raises(
            ValueError, match="Required native QA/build source is absent"
        ):
            prepare(repository, captured, expected_source_sha=sha, allow_dirty=True)
        assert not captured.exists()
        return

    identity = prepare(repository, captured, expected_source_sha=sha, allow_dirty=True)

    assert identity["source_dirty"] is True
    with tarfile.open(captured / "dev-context/source.tar") as archive:
        assert relative not in archive.getnames()
    inventory = json.loads((captured / "dev-context/source-inventory.json").read_text())
    assert relative not in inventory


@pytest.mark.skipif(os.name == "nt", reason="requires symlink creation permissions")
def test_qa_source_capture_rejects_dangling_source_symlink(
    tmp_path, qa_source_repository
):
    from scripts.prepare_pnms_qa_context import prepare

    repository = qa_source_repository
    sha = _git(repository, "rev-parse", "HEAD")
    source = repository / "application-cli/docker/Dockerfile.python"
    source.unlink()
    source.symlink_to(tmp_path / "missing")

    with pytest.raises(ValueError, match="Source path is a symlink"):
        prepare(
            repository, tmp_path / "capture", expected_source_sha=sha, allow_dirty=True
        )


@pytest.mark.parametrize("drift", [None, "sibling", "tracked-output"])
def test_qa_source_capture_writes_inside_checkout(
    monkeypatch, qa_source_repository, drift
):
    from scripts.prepare_pnms_qa_context import prepare

    repository = qa_source_repository
    captured = repository / "new-parent/capture[qa]"
    if drift == "tracked-output":
        tracked = captured / "tracked.txt"
        tracked.parent.mkdir(parents=True)
        tracked.write_text("original\n")
        _git(repository, "add", ".")
        _git(
            repository,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "tracked output path",
        )
        shutil.rmtree(captured)
    elif drift == "sibling":
        sibling = captured.with_name("captureq")
        sibling.mkdir(parents=True)

    if drift:
        open_archive = tarfile.open

        def change_checkout(*args, **kwargs):
            if drift == "tracked-output":
                tracked.write_text("original\n")
            else:
                (sibling / "new.txt").write_text("new\n")
            return open_archive(*args, **kwargs)

        monkeypatch.setattr(tarfile, "open", change_checkout)

    sha = _git(repository, "rev-parse", "HEAD")
    if drift:
        with pytest.raises(ValueError, match="Source checkout changed during capture"):
            prepare(
                repository,
                captured,
                expected_source_sha=sha,
                allow_dirty=drift == "tracked-output",
            )
        return

    identity = prepare(repository, captured, expected_source_sha=sha)

    assert identity["source_dirty"] is False
    with tarfile.open(captured / "dev-context/source.tar") as archive:
        assert "pnms" in archive.getnames()
        assert not any(name.startswith("new-parent/") for name in archive.getnames())


def test_exported_inventory_parses_only_the_bytes_whose_digest_was_verified(
    tmp_path, monkeypatch, source_repository
):
    sha, metadata = _export_source(source_repository, tmp_path / "qa-receipt")
    inventory = metadata.with_name("source-inventory.json")
    original = Path.read_bytes

    def replace_after_read(path):
        data = original(path)
        if path == inventory:
            inventory.write_text("{}")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    result = images.source_context(
        source_repository, sha, tmp_path / "frozen", native=True, metadata=metadata
    )
    assert result["source_sha"] == sha
    assert (tmp_path / "frozen/crates/service/main.rs").is_file()


def _native_image_cargo_recipe():
    recipe = (ROOT / "application-cli/docker/Dockerfile.native").read_text()
    build_stage = recipe.split("\nFROM ")[1].replace("\\\n", " ").splitlines()
    workdir = PurePosixPath(
        next(
            line.removeprefix("WORKDIR ")
            for line in build_stage
            if line.startswith("WORKDIR ")
        )
    )
    cargo_run = next(line for line in build_stage if "&& cargo build " in line)
    prefix, arguments = cargo_run.split("&& cargo build ", 1)
    arguments = shlex.split(arguments)
    target = next(
        (
            line.removeprefix("ENV CARGO_TARGET_DIR=")
            for line in build_stage
            if line.startswith("ENV CARGO_TARGET_DIR=")
        ),
        str(workdir / "target"),
    )
    if "--target-dir" in arguments:
        target = arguments[arguments.index("--target-dir") + 1]
    cleanup = [
        PurePosixPath(parts[2])
        for command in prefix.split("&&")
        if (parts := shlex.split(command))[:2] == ["rm", "-rf"]
    ]
    copied = next(
        shlex.split(line)[2:-1]
        for line in recipe.splitlines()
        if line.startswith("COPY --from=service-build ")
    )
    return workdir, PurePosixPath(target), cleanup, copied


def test_native_image_cargo_target_is_isolated_cleared_and_copied():
    workdir, target, cleanup, copied = _native_image_cargo_recipe()
    assert target.is_absolute() and target != workdir / "target"
    assert target in cleanup, "a pinned runtime may already contain the build target"
    assert copied == [
        str(target / "release" / name)
        for name in ("native-worker", "inference_server", "worker-runtime")
    ]


def test_native_image_exposes_dataset_helper_next_to_installed_server():
    runtime = (ROOT / "application-cli/docker/Dockerfile.native").read_text()
    runtime = runtime.rsplit("\nFROM ", 1)[-1].splitlines()
    copy_binaries = next(
        line for line in runtime if line.startswith("COPY --from=service-build ")
    )
    binary_dir = PurePosixPath(shlex.split(copy_binaries)[-1])
    assert (ROOT / "scripts/dataset_ops_runner.py").is_file()
    assert "COPY scripts/ /opt/pnms/source/scripts/" in runtime
    assert f"RUN ln -sT source/scripts {binary_dir.parent / 'scripts'}" in runtime


class Docker:
    def __init__(
        self,
        stack=None,
        *,
        corrupted_contents=False,
        wrong_image_id=False,
        wrong_published_config=False,
        python_server=True,
        python_worker_protocol=1,
        python_device_kind="cpu",
        containerd=False,
        missing_config_digest=False,
        overwritten_entrypoint=False,
        base_forwards_commands=True,
    ):
        self.commands = []
        self.corrupted_contents = corrupted_contents
        self.wrong_image_id = wrong_image_id
        self.wrong_published_config = wrong_published_config
        self.python_server = python_server
        self.python_worker_protocol = python_worker_protocol
        self.python_device_kind = python_device_kind
        self.containerd = containerd
        self.missing_config_digest = missing_config_digest
        self.overwritten_entrypoint = overwritten_entrypoint
        self.base_forwards_commands = base_forwards_commands
        self.image_id = "sha256:" + ("8" if containerd else "b") * 64
        self.config_digest = "sha256:" + "b" * 64
        self.other_id = "sha256:" + "0" * 64
        self.build_iid = None
        self.build_metadata = {}
        self.history_manifest = None
        self.local_tags = {}
        self.registry_tags = {}
        self.manifests = {}
        self.pushes = []
        self.manifest_digest = self.add_manifest(
            {"schemaVersion": 2, "config": {"digest": self.config_digest}}
        )
        self.other_manifest_digest = self.add_manifest(
            {"schemaVersion": 2, "config": {"digest": self.other_id}}
        )
        self.stack = stack or {
            "system": "Linux",
            "machine": "x86_64",
            "libc": ["glibc", "2.39"],
            "torch": "2.10",
            "cuda": "13.1",
            "cxx11_abi": True,
            "tensorrt": None,
            "torch_libraries": {
                "lib/libtorch.so": {"sha256": "f" * 64, "size_bytes": 1024}
            },
            "system_libraries": {"libc.so.6": {"sha256": "1" * 64, "size_bytes": 2048}},
            "schema_version": 1,
            "driver_libraries": [],
            "workflow_binary": {"sha256": "3" * 64, "size_bytes": 4096},
        }

    def add_manifest(self, manifest):
        raw = json.dumps(manifest, indent=2).replace("\n", "\r\n").encode()
        digest = "sha256:" + hashlib.sha256(raw).hexdigest()
        self.manifests[digest] = raw
        return digest

    def __call__(self, command, **kwargs):
        self.commands.append(command)
        if command[:3] == ["docker", "run", "--rm"]:
            if "PNMS_BASE_COMMAND_FORWARD_V1" in " ".join(command):
                return subprocess.CompletedProcess(
                    command,
                    0,
                    "PNMS_BASE_COMMAND_FORWARD_V1\n"
                    if self.base_forwards_commands
                    else "default server started\n",
                    "",
                )
            if "PNMS_PYTHON_BASE_V1" in " ".join(command):
                return subprocess.CompletedProcess(
                    command,
                    0,
                    json.dumps(
                        {
                            "status": "passed" if self.python_server else "failed",
                            "capability": "python-server-v1",
                            "worker_protocol": self.python_worker_protocol,
                        }
                    ),
                    "",
                )
            if "PNMS_PYTHON_CONTENT_V1" in " ".join(command):
                return subprocess.CompletedProcess(
                    command,
                    0,
                    json.dumps(
                        {
                            "status": "passed",
                            "plugin_digest": command[-1],
                            "workflow_id": "python-demo",
                            "device_kind": self.python_device_kind,
                            "gpu_executor_classes": ["python-demo"]
                            if self.python_device_kind == "gpu"
                            else [],
                            "files": 3,
                        }
                    ),
                    "",
                )
            if "PNMS_IMAGE_CONTENT_CHECK_V1" in " ".join(command):
                return subprocess.CompletedProcess(
                    command,
                    0,
                    json.dumps(
                        {
                            "status": "failed" if self.corrupted_contents else "passed",
                            "bundle_digest": "a" * 64,
                            "source_sha": command[-1],
                            "native_load": "passed",
                            "files": 3,
                        }
                    ),
                    "",
                )
            return subprocess.CompletedProcess(command, 0, json.dumps(self.stack), "")
        if "--iidfile" in command:
            Path(command[command.index("--iidfile") + 1]).write_text(
                self.build_iid or self.image_id
            )
            self.local_tags[command[command.index("--tag") + 1]] = self.image_id
        if "--metadata-file" in command:
            Path(command[command.index("--metadata-file") + 1]).write_text(
                json.dumps(self.build_metadata)
            )
        if command[4:7] == ["history", "inspect", "attachment"]:
            return subprocess.CompletedProcess(command, 0, self.history_manifest, b"")
        if command[:3] == ["docker", "image", "inspect"]:
            reference = command[-1]
            inspected = {
                "Id": self.other_id
                if self.wrong_image_id
                else self.local_tags.get(reference, self.image_id),
                # This bare image ID can already have a digest from a prior push.
                "RepoDigests": [f"registry/app@{self.manifest_digest}"],
                "Config": {
                    "Entrypoint": ["/opt/vendor/initialize.sh"],
                    "Cmd": ["python3", "-m", "pnms_app.image_entrypoint"],
                },
            }
            if "@sha256:" not in command[-1] and self.overwritten_entrypoint:
                inspected["Config"]["Entrypoint"] = [
                    "python3",
                    "-m",
                    "pnms_app.image_entrypoint",
                ]
            if self.containerd:
                inspected["Descriptor"] = {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": inspected["Id"],
                    "annotations": {}
                    if self.missing_config_digest
                    else {
                        "config.digest": "sha256:" + "b" * 64,
                    },
                }
            return subprocess.CompletedProcess(
                command,
                0,
                json.dumps([inspected]),
                "",
            )
        if command[:3] == ["docker", "image", "tag"]:
            self.local_tags[command[-1]] = self.local_tags.get(command[-2], command[-2])
        if command[:3] == ["docker", "image", "rm"]:
            if command[-1] not in self.local_tags:
                return subprocess.CompletedProcess(command, 1, "", "image not found")
            del self.local_tags[command[-1]]
        if command[:2] == ["docker", "push"]:
            tag = command[-1]
            image_id = self.local_tags[tag]
            self.pushes.append((tag, image_id))
            self.registry_tags[tag] = (
                self.other_manifest_digest
                if self.wrong_published_config or image_id != self.image_id
                else self.manifest_digest
            )
        if command[:4] == ["docker", "buildx", "imagetools", "inspect"]:
            reference = command[-1]
            digest = (
                reference.split("@", 1)[1]
                if "@" in reference
                else self.registry_tags[reference]
            )
            raw = self.manifests[digest]
            output = raw.decode().replace("\r\n", "\n") if kwargs["text"] else raw
            return subprocess.CompletedProcess(command, 0, output, "")
        if command[:4] == ["docker", "buildx", "imagetools", "create"]:
            assert "--prefer-index=false" in command
            reference = command[command.index("--tag") + 1]
            self.registry_tags[reference] = command[-1].split("@", 1)[1]
        return subprocess.CompletedProcess(command, 0, "", "")


def test_native_packaging_loads_local_image_and_keeps_truthful_identity(
    tmp_path, monkeypatch, source_repository
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {"bundle_digest": "a" * 64})
    (tmp_path / "bundle").mkdir()
    docker = Docker()
    project = {
        "name": "app",
        "runtime": "cpp",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    built = {
        "runtime": "cpp",
        "build_id": "id",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="app:0.1",
        runner=docker,
    )
    assert result["status"] == "complete"
    assert result["image_id"] == "sha256:" + "b" * 64
    assert "registry_digest" not in result
    command = next(cmd for cmd in docker.commands if "buildx" in cmd)
    assert "--load" in command and "--push" not in command
    assert not any("--gpus" in cmd for cmd in docker.commands)
    assert result["checks"]["gpu_startup"] == "not_run"
    assert not any("pnms-model-builder" in str(cmd) for cmd in docker.commands)


@pytest.mark.skipif(os.name != "posix", reason="requires a shell entrypoint")
def test_native_packaging_fingerprints_the_runtime_entrypoint_provider(
    tmp_path, monkeypatch, source_repository
):
    from pnms_app import bundle
    from pnms_app.common import digest, inventory

    bundle_path = tmp_path / "bundle"
    workflow = bundle_path / "workflow/lib/libphysicsnemo_workflow.so"
    workflow.parent.mkdir(parents=True)
    workflow.write_bytes(b"workflow")
    providers = tmp_path / "providers"
    default, runtime = providers / "default", providers / "runtime"
    for directory in (default, runtime):
        directory.mkdir(parents=True)
        (directory / "libcustom.so").write_bytes(directory.name.encode())
    entrypoint = tmp_path / "entrypoint.sh"
    entrypoint.write_text(
        'printf "%s\\n" \'{"message":"runtime environment initialized"}\'\n'
        'export LD_LIBRARY_PATH="$1" PNMS_TEST_PROVIDER_DIR="$1"\n'
        'shift\n"$@"\nstatus=$?\n'
        'printf "%s\\n" "runtime command finished"\nexit "$status"\n'
    )
    site = tmp_path / "site"
    (site / "lib").mkdir(parents=True)
    (site / "lib/libtorch.so").write_bytes(b"torch")
    (site / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "__version__ = '2.10'\n"
        "version = SimpleNamespace(cuda='13.1')\n"
        "_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)\n"
    )
    # Emulate Linux ldd and let it choose a provider from the probe's loader path.
    setup = r"""
import os, pathlib, platform, subprocess
platform.system = lambda: 'Linux'
def ldd(command, *, env, **kwargs):
    candidates = (pathlib.Path(path) / 'libcustom.so' for path in env['LD_LIBRARY_PATH'].split(os.pathsep))
    provider = next(path for path in candidates if path.is_file())
    return subprocess.CompletedProcess(command, 0, f'libcustom.so => {provider} (0x1234)\n', '')
subprocess.run = ldd
"""
    stack_probe = [setup + compatibility.PROBE, str(workflow)]
    python = [sys.executable, "-S", "-c"]
    environment = {**os.environ, "PYTHONPATH": str(site)}
    expected = json.loads(
        subprocess.check_output(
            [*python, *stack_probe],
            env={**environment, "LD_LIBRARY_PATH": str(runtime)},
        )
    )
    provider = expected["system_libraries"]["libcustom.so"]
    assert provider["sha256"] == hashlib.sha256(b"runtime").hexdigest()
    docker = Docker(stack=expected)
    project, built = _image_inputs(
        tmp_path, "cpp", docker, _git(source_repository, "rev-parse", "HEAD")
    )
    native_runner = bundle_path / "workflow/bin/pnms-native-run"
    native_runner.parent.mkdir()
    native_runner.write_text(
        '#!/bin/sh\ncase ":$LD_LIBRARY_PATH:" in\n'
        '    *":${PNMS_TEST_PROVIDER_DIR:?}:"*) echo "pnms-native-run --help" ;;\n'
        "    *) exit 1 ;;\nesac\n"
    )
    native_runner.chmod(0o755)
    (bundle_path / "bundle.json").write_text(
        json.dumps(
            {
                "runtime": "cpp",
                "source_sha": built["source_sha"],
                "workflow": {
                    "runner": native_runner.relative_to(bundle_path).as_posix()
                },
            }
        )
    )
    files = inventory(bundle_path)
    built["bundle_digest"] = digest(files)
    seal = {
        "schema_version": 1,
        "bundle_digest": built["bundle_digest"],
        "files": files,
    }
    (bundle_path / "inventory.json").write_text(json.dumps(seal))
    monkeypatch.setattr(bundle, "verify", lambda *args: seal)
    stack_references = []

    def run(command, **kwargs):
        if compatibility.PROBE in command:
            stack_references.append(command[command.index(compatibility.PROBE) - 3])
            script = stack_probe
        elif images.CONTENT_PROBE in command:
            script = [images.CONTENT_PROBE, str(bundle_path), *command[-2:]]
        else:
            return docker(command, **kwargs)
        host_command = [*python, *script]
        if "--entrypoint" not in command:
            host_command = ["/bin/sh", str(entrypoint), str(runtime), *host_command]
        return subprocess.run(
            host_command, env={**environment, "LD_LIBRARY_PATH": str(default)}, **kwargs
        )

    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="app:0.1",
        runner=run,
    )

    assert stack_references == [project["serve"]["image"], docker.image_id]
    assert result["runtime_stack"]["system_libraries"]["libcustom.so"] == provider
    assert result["contents"]["native_load"] == "passed"


@pytest.mark.parametrize("backend", ["aoti", "tensorrt"])
@pytest.mark.parametrize("distribution", ["tensorrt_cu12", "tensorrt_cu13"])
def test_native_packaging_accepts_matching_tensorrt_variant(
    tmp_path, monkeypatch, source_repository, backend, distribution
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {"bundle_digest": "a" * 64})
    version = "10.14.1.48.post1"
    site = tmp_path / "site"
    metadata = site / f"{distribution}-{version}.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(f"Name: {distribution}\nVersion: {version}\n")
    (site / "tensorrt.py").write_text(f"__version__ = {version!r}\n")
    (site / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "__version__ = '2.10.0'\n"
        "version = SimpleNamespace(cuda='13.1')\n"
        "_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)\n"
        "cuda = SimpleNamespace(device_count=lambda: 0)\n"
    )
    torch_library = site / "lib/libtorch.so"
    torch_library.parent.mkdir()
    torch_library.write_bytes(b"torch provider")
    workflow = tmp_path / "bundle/workflow/lib/libphysicsnemo_workflow.so"
    workflow.parent.mkdir(parents=True)
    workflow.write_bytes(b"workflow")

    # Emulate Linux ldd on a CPU-only test host while running both real probes.
    loader = f"libtorch.so => {torch_library} (0x1234)\n"
    setup = (
        "import platform, subprocess\n"
        "platform.system = lambda: 'Linux'\n"
        "subprocess.run = lambda *args, **kwargs: "
        f"subprocess.CompletedProcess(args[0], 0, {loader!r}, '')\n"
    )

    def probe(script, argument):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-S", "-c", setup + script, argument],
                env={**os.environ, "PYTHONPATH": str(site)},
            )
        )

    compiled_stack = probe(model._PROBE, backend)
    assert compiled_stack["tensorrt"] == version
    docker = Docker(stack=probe(compatibility.PROBE, str(workflow)))
    project, built = _image_inputs(
        tmp_path, "cpp", docker, _git(source_repository, "rev-parse", "HEAD")
    )
    built["environment"]["stack"] = compiled_stack

    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="app:0.1",
        runner=docker,
    )

    assert result["checks"]["stack"] == "passed"
    assert result["runtime_stack"]["tensorrt"] == version


@pytest.mark.parametrize("build_identity", ["manifest", "config", "unrelated"])
def test_containerd_manifest_id_is_kept_separate_from_runtime_config_identity(
    tmp_path, monkeypatch, source_repository, build_identity
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker(containerd=True)
    if build_identity == "config":
        docker.build_iid = docker.config_digest
    elif build_identity == "unrelated":
        docker.build_iid = docker.other_id
    project = {"name": "app", "serve": {"image": "runtime@sha256:" + "d" * 64}}
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }

    def package():
        return images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            runner=docker,
            push=True,
        )

    if build_identity == "unrelated":
        with pytest.raises(ValueError, match="tag identity differs"):
            package()
        assert not docker.pushes
        assert "registry/app:0.1" not in docker.local_tags
        return

    result = package()
    assert result.get("image_config_digest") == "sha256:" + "b" * 64
    assert result["image_id"] == "sha256:" + "8" * 64
    assert result.get("runtime_identity") == {
        "kind": "image-config",
        "value": result["image_config_digest"],
    }
    assert result.get("docker_identity") == {
        "kind": "oci-manifest",
        "value": result["image_id"],
    }
    assert [
        "docker",
        "image",
        "tag",
        docker.image_id,
        "registry/app:0.1",
    ] in docker.commands
    content = next(cmd for cmd in docker.commands if images.CONTENT_PROBE in cmd)
    assert docker.image_id in content
    assert docker.config_digest not in content


@pytest.mark.parametrize("history", ["matching", "different-manifest", "missing"])
def test_containerd_image_uses_verified_build_history_for_missing_config_digest(
    tmp_path, monkeypatch, source_repository, history
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker(containerd=True, missing_config_digest=True)
    docker.image_id = docker.manifest_digest
    if history != "missing":
        docker.build_metadata = {"buildx.build.ref": "pnms-builder/worker/build-record"}
        manifest = (
            docker.manifest_digest
            if history == "matching"
            else docker.other_manifest_digest
        )
        docker.history_manifest = docker.manifests[manifest]
    project = {"name": "app", "serve": {"image": "runtime@sha256:" + "d" * 64}}
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }

    def package():
        return images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            runner=docker,
            push=True,
        )

    if history == "missing":
        with pytest.raises(ValueError, match="config.*digest"):
            package()
        assert not docker.pushes
        assert not any("attachment" in command for command in docker.commands)
    elif history == "different-manifest":
        with pytest.raises(ValueError, match="manifest digest does not match"):
            package()
        assert not docker.pushes
    else:
        result = package()
        assert result["image_config_digest"] == docker.config_digest
        assert result["image_id"] == docker.manifest_digest
        assert result["registry_digest"].endswith("@" + docker.manifest_digest)
        assert [
            "docker",
            "buildx",
            "--builder",
            "pnms-builder",
            "history",
            "inspect",
            "attachment",
            "build-record",
            docker.manifest_digest,
        ] in docker.commands
        assert docker.pushes


@pytest.mark.parametrize("fault", ["overwritten_entrypoint", "base_forwards_commands"])
def test_native_packaging_rejects_lost_or_incompatible_base_initialization(
    tmp_path, monkeypatch, fault, source_repository
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker(**{fault: fault != "base_forwards_commands"})
    project = {"name": "app", "serve": {"image": "runtime@sha256:" + "d" * 64}}
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }

    with pytest.raises(ValueError, match="entrypoint|initialization|forward"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            runner=docker,
            push=True,
        )

    assert not any(cmd[:2] == ["docker", "push"] for cmd in docker.commands)


@pytest.mark.parametrize("fault", ["corrupted_contents", "wrong_image_id"])
def test_packaging_rejects_bad_image_content_or_config_binding(
    tmp_path, monkeypatch, fault, source_repository
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {"bundle_digest": "a" * 64})
    (tmp_path / "bundle").mkdir()
    docker = Docker(**{fault: True})
    project = {
        "name": "app",
        "runtime": "cpp",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    with pytest.raises(ValueError, match="content|configuration|identity|binding"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="app:0.1",
            runner=docker,
        )
    assert not any(cmd[:2] == ["docker", "push"] for cmd in docker.commands)
    receipts = list((tmp_path / "images").glob("*/image.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["status"] == "failed"


def test_same_versions_with_different_native_provider_bytes_are_rejected(
    tmp_path, monkeypatch, source_repository
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker()
    compatibility = json.loads(json.dumps(docker.stack))
    compatibility["system_libraries"]["libc.so.6"]["sha256"] = "2" * 64
    project = {
        "name": "app",
        "runtime": "cpp",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": compatibility},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    with pytest.raises(ValueError, match="native|provider|libraries|compatible"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="app:0.1",
            runner=docker,
        )
    assert not any("buildx" in command for command in docker.commands)


@pytest.mark.parametrize("kind", ["cpu", "gpu", "unknown"])
def test_python_image_verifies_plugin_and_keeps_native_build_path_out(
    tmp_path, source_repository, kind
):
    from pnms_app.common import digest, inventory

    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("metadata:\n  id: python-demo\n")
    files = inventory(plugin)
    built = {
        "runtime": "python",
        "python": {"plugin_root": "plugin", "files": files},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    project = {
        "name": "python-demo",
        "runtime": "python",
        "serve": {"image": "server@sha256:" + "d" * 64},
    }
    docker = Docker(python_device_kind=kind)

    def build():
        return images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="python-demo:0.1",
            runner=docker,
        )

    if kind == "unknown":
        with pytest.raises(ValueError, match="launch configuration verification"):
            build()
        return

    result = build()
    assert result["checks"]["python_base"] == "passed"
    assert result["checks"]["contents"] == "passed"
    assert result["contents"]["plugin_digest"] == digest(files)
    assert result["contents"]["device_kind"] == kind
    assert result["contents"]["gpu_executor_classes"] == (
        ["python-demo"] if kind == "gpu" else []
    )
    assert result["checks"]["gpu_startup"] == "not_run"
    assert not any(
        "PNMS_IMAGE_CONTENT_CHECK_V1" in " ".join(command)
        for command in docker.commands
    )
    assert not any(
        "pnms-model-builder" in " ".join(command) for command in docker.commands
    )


@pytest.mark.parametrize(
    "inventory_format",
    [
        "legacy_windows",
        pytest.param(
            "execute_bits",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="requires POSIX file permissions"
            ),
        ),
        pytest.param(
            "execute_bits_changed_in_image",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="requires POSIX file permissions"
            ),
        ),
        "directories",
        "directories_changed_in_image",
    ],
)
def test_python_image_verifies_actual_plugin_inventory(
    tmp_path, source_repository, inventory_format
):
    from pnms_app.common import digest, inventory, legacy_module, write_json
    from pnms_app.python_release import prepare

    plugin = tmp_path / "plugin"
    legacy_module(ROOT, "plugin_dev").init_plugin(plugin)
    (plugin / "a").mkdir()
    (plugin / "a" / "z").write_text("nested")
    (plugin / "empty").mkdir()
    script = plugin / "a-x"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    files = inventory(
        plugin,
        include_directories=inventory_format.startswith("directories"),
        include_execute_bits=inventory_format.startswith("execute_bits")
        or (inventory_format.startswith("directories") and os.name == "posix"),
    )
    if inventory_format == "legacy_windows":
        receipt_files = sorted(files, key=lambda item: PureWindowsPath(item["path"]))
        assert files != receipt_files
    else:
        receipt_files = files

    image_root = tmp_path / "image-root"
    shutil.copytree(plugin, image_root / "plugin")
    launch = prepare(
        root=image_root,
        scripts=ROOT / "scripts",
        base_config=ROOT / "scripts/worker_runtime_config.json",
        python=sys.executable,
    )
    launch["environment"]["PLUGIN_DIR"] = str(image_root / "plugins")
    write_json(image_root / "python-launch.json", launch)
    built = {
        "runtime": "python",
        "python": {"plugin_root": "plugin", "files": receipt_files.copy()},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    project = {
        "name": launch["workflow_id"],
        "runtime": "python",
        "serve": {"image": "server@sha256:" + "d" * 64},
    }
    docker = Docker()

    def run(command, **kwargs):
        if images.PYTHON_CONTENT_PROBE in command:
            if inventory_format in {"execute_bits_changed_in_image", "legacy_windows"}:
                (image_root / "plugin" / script.name).chmod(0o644)
            if inventory_format == "directories_changed_in_image":
                (image_root / "plugin" / "empty").rmdir()
            return subprocess.run(
                [
                    sys.executable,
                    "-c",
                    images.PYTHON_CONTENT_PROBE.replace(
                        "/opt/pnms/", image_root.as_posix() + "/"
                    ),
                    *command[command.index(images.PYTHON_CONTENT_PROBE) + 1 :],
                ],
                env={**os.environ, "PYTHONPATH": str(ROOT / "scripts")},
                **kwargs,
            )
        return docker(command, **kwargs)

    def package():
        return images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="plugin:0.1",
            runner=run,
        )

    if inventory_format.endswith("_changed_in_image"):
        with pytest.raises(ValueError, match="Docker operation failed"):
            package()
        [log] = (tmp_path / "images").glob("*/docker.log")
        assert "Python plugin image inventory differs from build" in log.read_text()
        return

    result = package()
    assert result["contents"]["plugin_digest"] == digest(files)
    assert built["python"]["files"] == receipt_files


@pytest.mark.parametrize(
    "relative", [".env", "nested/.env.production", ".env.backup/fake.txt", ".ENV"]
)
@pytest.mark.parametrize("sealed", [False, True])
def test_python_image_rejects_dotenv_snapshot_before_any_docker_command(
    tmp_path, source_repository, relative, sealed
):
    from pnms_app.common import inventory

    docker = Docker()
    project, built = _image_inputs(
        tmp_path, "python", docker, _git(source_repository, "rev-parse", "HEAD")
    )
    plugin = tmp_path / built["python"]["plugin_root"]
    private = plugin / relative
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_text("PNMS_FAKE_CREDENTIAL=old-snapshot-regression-sentinel\n")
    if sealed:
        # An old successful receipt may legitimately seal the unsafe file.
        built["python"]["files"] = inventory(plugin)
    original = inventory(plugin)

    with pytest.raises(ValueError, match=r"\.env|inventory differs"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            push=True,
            runner=docker,
        )

    assert not docker.commands
    assert inventory(plugin) == original, "immutable snapshots must not be filtered"


def test_python_image_rejects_empty_dotenv_directory(tmp_path, source_repository):
    from pnms_app.common import inventory

    docker = Docker()
    project, built = _image_inputs(
        tmp_path, "python", docker, _git(source_repository, "rev-parse", "HEAD")
    )
    plugin = tmp_path / built["python"]["plugin_root"]
    (plugin / ".env.local").mkdir()
    assert inventory(plugin) == built["python"]["files"]

    with pytest.raises(ValueError, match=r"\.env"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            push=True,
            runner=docker,
        )

    assert not docker.commands
    assert (plugin / ".env.local").is_dir()


def test_published_manifest_must_reference_the_exact_local_config(
    tmp_path, monkeypatch, source_repository
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker()
    project = {
        "name": "app",
        "runtime": "cpp",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    built = {
        "runtime": "cpp",
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": docker.stack},
        "workflow": {"compatibility": docker.stack},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image="registry/app:0.1",
        push=True,
        runner=docker,
    )
    assert result["registry_digest"] == f"registry/app@{docker.manifest_digest}"
    assert result["image_id"] != result["registry_digest"]
    docker = Docker(wrong_published_config=True)
    docker.registry_tags["registry/app:0.1"] = docker.manifest_digest
    with pytest.raises(ValueError, match="manifest configuration identity"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="registry/app:0.1",
            push=True,
            runner=docker,
        )
    assert docker.registry_tags["registry/app:0.1"] == docker.manifest_digest


@pytest.mark.parametrize("runtime", ["cpp", "python"])
def test_publication_uses_verified_image_when_requested_local_tag_is_changed(
    tmp_path, monkeypatch, source_repository, runtime
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker()
    project, built = _image_inputs(
        tmp_path, runtime, docker, _git(source_repository, "rev-parse", "HEAD")
    )
    requested = "registry/app:0.1"

    def retag_before_push(command, **kwargs):
        if command[:2] == ["docker", "push"]:
            docker.local_tags[requested] = docker.other_id
        return docker(command, **kwargs)

    result = images.build_image(
        project,
        built,
        root=tmp_path,
        repository=source_repository,
        image=requested,
        push=True,
        runner=retag_before_push,
    )

    assert docker.registry_tags[requested] == docker.manifest_digest
    assert result["registry_digest"] == f"registry/app@{docker.manifest_digest}"
    [(uploaded_tag, uploaded_id)] = docker.pushes
    assert uploaded_tag != requested
    assert uploaded_id == docker.image_id
    assert docker.local_tags == {requested: docker.image_id}


@pytest.mark.parametrize("fault", ["upload", "index", "promotion", "remote_retag"])
def test_publication_failure_never_returns_a_registry_digest(
    tmp_path, source_repository, fault
):
    docker = Docker()
    requested = "registry/app:0.1"
    docker.registry_tags[requested] = docker.other_manifest_digest
    docker.local_tags[requested] = docker.other_id
    if fault == "index":
        docker.manifest_digest = docker.add_manifest(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [{"digest": docker.manifest_digest}],
            }
        )
    project, built = _image_inputs(
        tmp_path, "python", docker, _git(source_repository, "rev-parse", "HEAD")
    )

    def fail_docker(command, **kwargs):
        if fault == "upload" and command[:2] == ["docker", "push"]:
            return subprocess.CompletedProcess(command, 1, "", "upload failed")
        if command[:4] == ["docker", "buildx", "imagetools", "create"]:
            if fault == "promotion":
                return subprocess.CompletedProcess(command, 1, "", "promotion failed")
            output = docker(command, **kwargs)
            if fault == "remote_retag":
                docker.registry_tags[requested] = docker.other_manifest_digest
            return output
        return docker(command, **kwargs)

    with pytest.raises(ValueError, match="Docker operation failed|published|promotion"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image=requested,
            push=True,
            runner=fail_docker,
        )

    [receipt] = (tmp_path / "images").glob("*/image.json")
    result = json.loads(receipt.read_text())
    assert result["status"] == "failed"
    assert "registry_digest" not in result
    assert docker.registry_tags[requested] == docker.other_manifest_digest
    assert docker.local_tags == {requested: docker.other_id}


@pytest.mark.parametrize(
    "failure", ["build_pointer", "image_pointer", "registry_tag", "local_tag"]
)
def test_publication_failure_restores_previous_selection(
    tmp_path, monkeypatch, source_repository, failure
):
    from pnms_app import build, environment_lock, source
    from pnms_app.common import digest, file_identity, read_json, write_json

    docker = Docker()
    app = tmp_path / "app"
    state = app / ".pnms"
    attempt = state / "builds/new"
    attempt.mkdir(parents=True)
    project, built = _image_inputs(
        attempt, "python", docker, _git(source_repository, "rev-parse", "HEAD")
    )
    proof = {"kind": "git", "source_sha": built["source_sha"]}
    built["source_verification"] = proof
    monkeypatch.setattr(source, "verify_producer", lambda *_: proof)
    project.update(root=app, runtime="python")
    previous = {"selected": "prior"}
    snapshot = {"selected": "new"}
    built["environment_lock"] = {"snapshot": snapshot, "digest": digest(snapshot)}
    pointers = [app / "pnms.lock", state / "last-build.json", state / "last-image.json"]
    for pointer in pointers:
        write_json(pointer, previous)
    requested = "registry/app:0.1"
    docker.registry_tags[requested] = docker.other_manifest_digest
    docker.local_tags[requested] = docker.other_id
    run_actual = subprocess.run
    reference = f"registry/app@{docker.manifest_digest}"
    selection_at_promotion = []

    def run(command, **kwargs):
        if command[:4] == ["docker", "buildx", "imagetools", "create"]:
            selection_at_promotion.append([read_json(pointer) for pointer in pointers])
            if failure == "registry_tag":
                return subprocess.CompletedProcess(command, 1, "", "promotion failed")
        if command == ["docker", "image", "tag", docker.image_id, requested]:
            [receipt] = (attempt / "images").glob("*/image.json")
            assert read_json(receipt)["registry_digest"] == reference
            if failure == "local_tag":
                return subprocess.CompletedProcess(command, 1, "", "local tag failed")
        if command[0] == "docker":
            return docker(command, **kwargs)
        return run_actual(command, **kwargs)

    def fail_publication(path, value):
        failed_pointer = {"build_pointer": pointers[1], "image_pointer": pointers[2]}[
            failure
        ]
        if path == failed_pointer:
            raise OSError(f"could not write {path.name}")
        write_json(path, value)

    monkeypatch.setattr(images.subprocess, "run", run)
    if failure in {"build_pointer", "image_pointer"}:
        monkeypatch.setattr(build, "write_json", fail_publication)
        error = pytest.raises(OSError, match="could not write last-.*.json")
    else:
        error = pytest.raises(ValueError, match="Docker operation failed")
    with error:
        build.finish_build(
            project,
            attempt,
            built,
            repository=source_repository,
            image=requested,
            push=True,
            publish_result=True,
            previous_lock=environment_lock.capture(project),
        )

    [receipt] = (attempt / "images").glob("*/image.json")
    result = read_json(receipt)
    assert result["status"] == "failed"
    assert result.get("registry_digest") == (
        reference if failure == "local_tag" else None
    )
    expected_remote = (
        docker.manifest_digest
        if failure == "local_tag"
        else docker.other_manifest_digest
    )
    assert docker.registry_tags[requested] == expected_remote
    assert docker.local_tags == {requested: docker.other_id}
    assert all(read_json(pointer) == previous for pointer in pointers)
    if failure in {"build_pointer", "image_pointer"}:
        assert selection_at_promotion == []
    else:
        [[lock, build_pointer, image_pointer]] = selection_at_promotion
        build_receipt = attempt / "build.json"
        assert lock == snapshot
        assert (
            build_pointer["identity"]
            == image_pointer["identity"]
            == file_identity(build_receipt)
        )
        assert image_pointer["image"] == read_json(build_receipt)["image"]
        assert image_pointer["image"]["registry_digest"] == reference


@pytest.mark.parametrize("failure", ["pointer", "promotion"])
def test_from_build_finalizes_selection_before_promoting(
    tmp_path, monkeypatch, failure
):
    from contextlib import contextmanager
    from pnms_app import build
    from pnms_app.common import read_json, write_json

    state = tmp_path / ".pnms"
    attempt = state / "builds/qualified"
    receipt = attempt / "build.json"
    write_json(
        receipt,
        {
            "schema_version": 1,
            "status": "complete",
            "name": "demo",
            "runtime": "python",
            "build_id": "qualified",
        },
    )
    original = receipt.read_bytes()
    pointer = state / "last-image.json"
    previous = {"selected": "previous"}
    write_json(pointer, previous)
    image = {"status": "complete", "image_id": "new"}
    promotions = []

    def promote():
        promotions.append(read_json(pointer))
        if failure == "promotion":
            raise OSError("image promotion failed")

    @contextmanager
    def stage(*args, **kwargs):
        yield images._StagedImage(image, promote)

    monkeypatch.setattr(images, "staged_image", stage)
    if failure == "pointer":

        def fail_selection(*args, **kwargs):
            raise OSError("image pointer failed")

        monkeypatch.setattr(build, "publish_image", fail_selection)
    with pytest.raises(OSError, match=f"image {failure} failed"):
        build.package_build(
            receipt, project={"root": tmp_path}, repository=ROOT, image="demo:test"
        )

    assert receipt.read_bytes() == original
    assert read_json(pointer) == previous
    assert not list((attempt / "images").glob("*.json"))
    if failure == "pointer":
        assert promotions == []
    else:
        assert len(promotions) == 1
        assert promotions[0]["image"] == image


@pytest.mark.parametrize(
    ("package", "select_image", "has_previous"),
    [
        pytest.param(False, False, True, id="build-selection"),
        pytest.param(False, True, True, id="image-selection"),
        pytest.param(True, True, True, id="from-build-selection"),
        pytest.param(False, True, False, id="first-publication"),
    ],
)
def test_frozen_selection_waits_for_image_publication(
    tmp_path, monkeypatch, package, select_image, has_previous
):
    from pnms_app import build
    from pnms_app.common import write_json
    from pnms_app.config import load_project

    app = tmp_path / "app"
    app.mkdir()
    (app / "pnms.yaml").write_text(
        "schema_version: 1\nname: demo\nruntime: python\n", encoding="utf-8"
    )
    project = {"root": app, "name": "demo", "runtime": "python"}

    def receipt(build_id):
        root = app / ".pnms/builds" / build_id
        (root / "plugin").mkdir(parents=True)
        result = {
            "status": "complete",
            "name": "demo",
            "runtime": "python",
            "build_id": build_id,
            "python": {"plugin_root": "plugin", "files": []},
            "image": {"image_id": build_id},
        }
        write_json(root / "build.json", result)
        return root, result

    def select():
        return load_project(
            app, ROOT, require_sources=False, prefer_frozen=True, image=select_image
        )

    if has_previous:
        build.publish_success(project, *receipt("previous"), previous_lock=None)
    else:
        assert "_selected_build" not in select()
        assert not (app / ".pnms").exists()
    root, result = receipt("new")
    promoting, release, started = Event(), Event(), Event()

    def promote():
        promoting.set()
        assert release.wait(10), "timed out waiting to fail promotion"
        raise OSError("image promotion failed")

    def publish():
        if package:
            build.package_build(
                root / "build.json", project=project, repository=ROOT, image="demo:test"
            )
        else:
            build.publish_success(
                project, root, result, previous_lock=None, promote=promote
            )

    def read():
        started.set()
        return select()

    if package:
        monkeypatch.setattr(
            images,
            "staged_image",
            lambda *a, **kw: nullcontext(images._StagedImage(result["image"], promote)),
        )
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(publish)
        try:
            assert promoting.wait(10), "publisher did not reach image promotion"
            reader = pool.submit(read)
            assert started.wait(10), "reader did not start"
            with pytest.raises(TimeoutError):
                reader.result(timeout=0.5)
        finally:
            release.set()
        with pytest.raises(OSError, match="image promotion failed"):
            writer.result(timeout=10)
        selected = reader.result(timeout=10).get("_selected_build")
    if has_previous:
        assert selected["build_id"] == "previous"
        assert selected["image"]["image_id"] == "previous"
    else:
        assert selected is None


@pytest.mark.parametrize("publish_result", [True, False])
def test_stale_build_cannot_retag_another_builds_published_image(
    tmp_path, monkeypatch, source_repository, publish_result
):
    from pnms_app import build, environment_lock, python, source
    from pnms_app.common import inventory, read_json, write_json

    app = tmp_path / "app"
    app.mkdir()
    project = {
        "root": app,
        "plugin": app,
        "name": "python-demo",
        "runtime": "python",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    requested = "registry/app:0.1"
    stale, winner = Docker(), Docker()
    winner.image_id = winner.config_digest = "sha256:" + "c" * 64
    winner.manifest_digest = winner.add_manifest(
        {"schemaVersion": 2, "config": {"digest": winner.config_digest}}
    )
    stale.manifests.update(winner.manifests)
    winner.manifests = stale.manifests
    winner.registry_tags = stale.registry_tags
    winner.local_tags = stale.local_tags
    monkeypatch.setattr(
        source, "verify_producer", lambda _, sha: {"kind": "git", "source_sha": sha}
    )
    snapshots = iter(["1", "2"])
    monkeypatch.setattr(
        environment_lock,
        "python_identity",
        lambda project: {
            "version": "3.12",
            "distributions": [{"name": "example", "version": next(snapshots)}],
        },
    )

    def build_plugin(project, output, **kwargs):
        plugin = output / "plugin"
        write_json(plugin / "plugin.json", {"workflow": project["name"]})
        return {"plugin_root": str(plugin), "inputs": inventory(plugin)}

    monkeypatch.setattr(python, "build_project", build_plugin)
    original_run = subprocess.run
    completed = []
    active = stale

    def run(command, **kwargs):
        nonlocal active
        if command[0] != "docker":
            return original_run(command, **kwargs)
        if command[:3] == ["docker", "buildx", "build"] and active is stale:
            # The first build has captured its lock and reached assembly.
            # Let the other contender finish before resuming that assembly.
            active = winner
            try:
                completed.append(
                    build.build_application(
                        project,
                        repository=source_repository,
                        image=requested,
                        push=True,
                    )
                )
            finally:
                active = stale
        return active(command, **kwargs)

    monkeypatch.setattr(images.subprocess, "run", run)
    with pytest.raises(ValueError, match="pnms.lock changed during this build"):
        build.build_application(
            project,
            repository=source_repository,
            image=requested,
            push=True,
            publish_result=publish_result,
        )

    [published] = completed
    assert read_json(app / "pnms.lock") == published["environment_lock"]["snapshot"]
    assert build.last_build(project, image=True)["build_id"] == published["build_id"]
    assert stale.registry_tags[requested] == winner.manifest_digest
    assert stale.local_tags == {requested: winner.image_id}
    promotions = [
        command
        for command in stale.commands + winner.commands
        if command[:4] == ["docker", "buildx", "imagetools", "create"]
    ]
    assert len(promotions) == 1
    assert promotions[0][-1] == published["image"]["registry_digest"]
    [failed] = (
        receipt
        for path in (app / ".pnms/builds").glob("*/build.json")
        if (receipt := read_json(path))["status"] == "failed"
    )
    [image_receipt] = (app / ".pnms/builds" / failed["build_id"] / "images").glob(
        "*/image.json"
    )
    assert read_json(image_receipt)["status"] == "failed"


@pytest.mark.parametrize(
    "inventory_format",
    [
        "legacy",
        "legacy_windows",
        pytest.param(
            "execute_bits",
            marks=pytest.mark.skipif(
                os.name != "posix", reason="requires POSIX file permissions"
            ),
        ),
    ],
)
def test_cpu_content_verifier_hashes_actual_bundle_without_model_startup(
    tmp_path, inventory_format
):
    from pnms_app.bundle import verify
    from pnms_app.common import digest, inventory

    bundle = tmp_path / "bundle"
    runner = bundle / "workflow/bin/pnms-native-run"
    runner.parent.mkdir(parents=True)
    if sys.platform == "win32":
        from pip._vendor.distlib.scripts import ScriptMaker

        sources = tmp_path / "launcher-sources"
        sources.mkdir()
        (sources / runner.name).write_text(
            '#!python\nprint("pnms-native-run.exe --help")\n', encoding="utf-8"
        )
        maker = ScriptMaker(str(sources), str(runner.parent))
        maker.executable = sys.executable
        [launcher] = maker.make(runner.name)
        runner = Path(launcher)
    else:
        runner.write_text('#!/bin/sh\nprintf "pnms-native-run --help\\n"\n')
        runner.chmod(0o755)
    (bundle / "bundle.json").write_text(
        json.dumps(
            {
                "runtime": "cpp",
                "source_sha": "e" * 40,
                "workflow": {"runner": runner.relative_to(bundle).as_posix()},
            }
        )
    )
    model = bundle / "model.bin"
    model.write_bytes(b"compiled-native-bytes")
    (bundle / "README.md").write_text("native bundle")
    files = inventory(bundle)
    if inventory_format == "legacy_windows":
        files = sorted(files, key=lambda item: PureWindowsPath(item["path"]))
    elif inventory_format == "execute_bits":
        for item in files:
            item["execute_bits"] = (
                f"{(bundle / item['path']).stat().st_mode & 0o111:03o}"
            )
    seal = {"schema_version": 1, "files": files, "bundle_digest": digest(files)}
    (bundle / "inventory.json").write_text(json.dumps(seal))
    command = [
        sys.executable,
        "-c",
        images.CONTENT_PROBE,
        str(bundle),
        seal["bundle_digest"],
        "e" * 40,
    ]
    passed = subprocess.run(command, capture_output=True, text=True)
    assert passed.returncode == 0, passed.stderr
    assert json.loads(passed.stdout)["status"] == "passed"
    assert verify(bundle, seal["bundle_digest"]) == seal

    if os.name == "posix":
        model.chmod(model.stat().st_mode ^ 0o010)
        result = subprocess.run(command, capture_output=True, text=True)
        if inventory_format == "execute_bits":
            assert result.returncode != 0
            assert "image bundle content differs from inventory" in result.stderr
        else:
            assert result.returncode == 0, result.stderr

    model.write_bytes(b"corrupted-native-bytes")
    rejected = subprocess.run(command, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "content differs from inventory" in rejected.stderr
    optimized = subprocess.run(
        command,
        env={**os.environ, "PYTHONOPTIMIZE": "1"},
        capture_output=True,
        text=True,
    )
    assert optimized.returncode != 0, (
        "image verification must remain active with Python optimization enabled"
    )


@pytest.mark.parametrize("field", ["torch", "tensorrt"])
def test_incompatible_stack_fails_before_image_build(
    tmp_path, monkeypatch, source_repository, field
):
    from pnms_app import bundle

    monkeypatch.setattr(bundle, "verify", lambda *args: {})
    docker = Docker()
    project = {"runtime": "cpp", "serve": {"image": "runtime@sha256:" + "d" * 64}}
    built = {
        "runtime": "cpp",
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
        "bundle": "bundle",
        "bundle_digest": "a" * 64,
        "environment": {"stack": {**docker.stack, field: "different"}},
        "workflow": {"compatibility": docker.stack},
    }
    with pytest.raises(ValueError, match=f"stack at {field}"):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="app:0.1",
            runner=docker,
        )
    assert not any("buildx" in cmd for cmd in docker.commands)


def test_image_requires_explicit_pinned_matched_runtime(tmp_path, source_repository):
    with pytest.raises(ValueError, match="serve.image|immutable|pinned"):
        images.build_image(
            {"runtime": "cpp"},
            {"runtime": "cpp"},
            root=tmp_path,
            repository=source_repository,
            image="app:0.1",
            runner=Docker(),
        )


@pytest.mark.parametrize(
    ("base", "message"),
    [
        pytest.param({"python_server": False}, "full existing server", id="framework"),
        pytest.param(
            {"python_worker_protocol": None}, "worker protocol 1", id="legacy"
        ),
        pytest.param({"python_worker_protocol": 2}, "worker protocol 1", id="protocol"),
    ],
)
def test_python_release_rejects_incompatible_base_before_build(
    tmp_path, source_repository, base, message
):
    from pnms_app.common import inventory

    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("metadata:\n  id: python-demo\n")
    built = {
        "runtime": "python",
        "python": {"plugin_root": "plugin", "files": inventory(plugin)},
        "source_sha": _git(source_repository, "rev-parse", "HEAD"),
    }
    project = {
        "name": "python-demo",
        "runtime": "python",
        "serve": {"image": "runtime@sha256:" + "d" * 64},
    }
    docker = Docker(**base)
    with pytest.raises(ValueError, match=message):
        images.build_image(
            project,
            built,
            root=tmp_path,
            repository=source_repository,
            image="python-demo:0.1",
            runner=docker,
        )
    assert not any("buildx" in command for command in docker.commands)
