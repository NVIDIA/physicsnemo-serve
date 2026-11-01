"""CPU subprocess checks for frozen Python project discovery."""

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from textwrap import dedent
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def invoke(*arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "pnms"), *map(str, arguments)],
        env={**os.environ, "PNMS_REPOSITORY": str(ROOT)},
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("manifest_edit", ["invalid", "missing"])
def test_frozen_legacy_run_uses_the_built_manifest(tmp_path, manifest_edit):
    app = tmp_path / "app"
    initialized = invoke("init", app, "--runtime", "python")
    assert initialized.returncode == 0, initialized.stderr
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = Path(json.loads(built.stdout)["root"]) / "build.json"
    original = receipt.read_bytes()
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    manifest = app / "plugin.yaml"
    if manifest_edit == "invalid":
        manifest.write_text("metadata: [unfinished edit")
    else:
        manifest.unlink()

    result = invoke("run", app, "--input", request)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["result"]["doubled"] == 14
    assert receipt.read_bytes() == original
    assert not (app / "pnms.yaml").exists()
    development = invoke("run", app, "--input", request, "--dev")
    assert development.returncode != 0


def test_frozen_run_uses_the_receipt_despite_an_invalid_project_descriptor(tmp_path):
    app = tmp_path / "app"
    initialized = invoke("init", app, "--runtime", "python")
    assert initialized.returncode == 0, initialized.stderr
    descriptor = app / "pnms.yaml"
    descriptor.write_text("schema_version: 1\nname: authored-app\nruntime: python\n")
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    descriptor.write_text("runtime: [unfinished edit")
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')

    result = invoke("run", app, "--input", request)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["result"]["doubled"] == 14
    development = invoke("run", app, "--input", request, "--dev")
    assert development.returncode != 0
    assert "invalid YAML" in development.stderr


def test_frozen_discovery_verifies_the_receipt_before_dispatch(tmp_path):
    app = tmp_path / "app"
    assert invoke("init", app).returncode == 0
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = Path(json.loads(built.stdout)["root"]) / "build.json"
    receipt.write_bytes(receipt.read_bytes() + b"\n")
    (app / "plugin.yaml").unlink()
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    result = invoke("run", app, "--input", request)
    assert result.returncode != 0
    assert "receipt changed" in result.stderr


@pytest.mark.parametrize("path_kind", ["contained", "absolute", "external"])
@pytest.mark.parametrize(
    "section,field,filename",
    [
        ("runtime", "entrypoint", "workflow.py"),
        ("ingress", "request_schema", "request.json"),
        ("outputs", "result_schema", "result.json"),
    ],
)
def test_python_build_requires_contained_plugin_references(
    tmp_path, path_kind, section, field, filename
):
    app = tmp_path / "app"
    assert invoke("init", app).returncode == 0
    subdir = app / "nested"
    subdir.mkdir()
    target = subdir / filename
    if section == "runtime":
        (app / filename).rename(target)
    else:
        target.write_text('{"type":"object"}')
    manifest_path = app / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    if path_kind == "external":
        target.rename(tmp_path / filename)
        reference = f"../{filename}"
    else:
        reference = str(target) if path_kind == "absolute" else f"./nested/{filename}"
    manifest.setdefault(section, {})[field] = reference
    manifest_path.write_text(yaml.safe_dump(manifest))

    built = invoke("build", app)

    if path_kind == "contained":
        assert built.returncode == 0, built.stderr
        request = tmp_path / "input.json"
        request.write_text('{"value":7}')
        result = invoke("run", app, "--input", request)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["result"]["doubled"] == 14
    else:
        assert built.returncode != 0, built.stdout
        assert f"{section}." in built.stderr
        assert repr(reference) in built.stderr
        assert "plugin-relative path inside the snapshot" in built.stderr


@pytest.mark.parametrize("dev", [False, True], ids=["frozen", "dev"])
def test_python_run_isolates_frozen_plugin_working_files(tmp_path, dev):
    app = tmp_path / "app"
    assert invoke("init", app, "--runtime", "python").returncode == 0
    (app / "factor.txt").write_text("2")
    workflow = app / "workflow.py"
    workflow.write_text(
        workflow.read_text() + "\n\ndef execute(ctx):\n"
        "    from pathlib import Path\n"
        "    module_directory = Path(__file__).parent\n"
        '    factor = int(Path("factor.txt").read_text())\n'
        '    assert int((module_directory / "factor.txt").read_text()) == factor\n'
        '    relative_cache = Path("relative-cache.txt")\n'
        '    module_cache = module_directory / "module-cache.txt"\n'
        "    count = int(relative_cache.read_text()) + 1 if relative_cache.exists() else 1\n"
        "    relative_cache.write_text(str(count))\n"
        "    module_cache.write_text(str(count))\n"
        '    counter = ctx["outputs"].create("counter", filename="counter.txt", media_type="text/plain")\n'
        "    counter.write_text(str(count))\n"
        '    return {"doubled": factor * count}\n'
    )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    plugin = Path(receipt["root"]) / receipt["python"]["plugin_root"]
    (app / "factor.txt").write_text("3")
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    development = ["--dev"] if dev else []

    for count in (1, 2):
        output = tmp_path / f"run-{count}"
        completed = invoke(
            "run", app, "--input", request, "--output", output, *development
        )
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        assert report["result"]["doubled"] == (3 * count if dev else 2)
        assert Path(report["result_path"]) == output / "result.json"
        assert json.loads((output / "result.json").read_text()) == report["result"]
        (artifact,) = report["result"]["artifacts"]
        assert artifact["name"] == "counter"
        storage = Path(artifact["storage_path"])
        assert storage.is_relative_to(output)
        assert storage.read_text() == (str(count) if dev else "1")

    for name in ("relative-cache.txt", "module-cache.txt"):
        assert not (plugin / name).exists()
        if dev:
            assert (app / name).read_text() == "2"
        else:
            assert not (app / name).exists()


@pytest.mark.parametrize("dev", [False, True], ids=["frozen", "dev"])
def test_python_run_keeps_reported_plugin_artifacts_readable(tmp_path, dev):
    app = tmp_path / "app"
    assert invoke("init", app, "--runtime", "python").returncode == 0
    external = tmp_path / "external.txt"
    external.write_text("external")
    workflow = app / "workflow.py"
    with workflow.open("a") as source:
        source.write(
            dedent(f"""

            def execute(ctx):
                from pathlib import Path
                from zipfile import ZipFile

                main = Path(__file__).with_name("produced.txt")
                archive = main.with_suffix(".zip")
                other = Path("nested/produced.txt")
                legacy = main.with_name("legacy.txt")
                scratch = main.with_name("scratch.txt")
                other.parent.mkdir(exist_ok=True)
                main.write_text(str(ctx["parameters"]["value"]))
                with ZipFile(archive, "w") as bundle:
                    bundle.write(main, arcname="produced.txt")
                other.write_text("other")
                legacy.write_text("legacy")
                scratch.write_text("scratch")
                outputs = ctx["outputs"]
                outputs.register("main", main, media_type="text/plain", primary=True)
                outputs.create("workspace", filename="produced.txt", media_type="text/plain").write_text("workspace")
                alias = {{"name": "alias", "path": "./produced.txt"}}
                return {{
                    "output_archive": str(archive),
                    "artifacts": [
                        alias,
                        {{"name": "other", "path": str(other)}},
                        {{"name": "legacy", "media_type": "text/plain", "output_path": str(legacy)}},
                        {{"name": "external", "storage_path": {str(external)!r}}},
                    ],
                    "payload": {{"storage_path": str(main), "scratch_path": str(scratch), "alias": alias}},
                }}
            """)
        )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    sealed = Path(receipt["root"]) / receipt["python"]["plugin_root"]
    request = tmp_path / "request.json"
    output = tmp_path / "output"
    development = ["--dev"] if dev else []
    previous = None

    for value in (1, 2):
        request.write_text(json.dumps({"value": value}))
        completed = invoke(
            "run", app, "--input", request, "--output", output, *development
        )
        assert completed.returncode == 0, completed.stderr
        report = json.loads(completed.stdout)
        persisted = json.loads(Path(report["result_path"]).read_text())
        for result in (report["result"], persisted):
            artifacts = {artifact["name"]: artifact for artifact in result["artifacts"]}
            main = Path(result["output_path"])
            assert main.read_text() == str(value)
            archive = Path(result["output_archive"])
            assert archive == main.with_suffix(".zip")
            with ZipFile(archive) as bundle:
                assert bundle.read("produced.txt") == str(value).encode()
            assert Path(artifacts["main"]["storage_path"]) == main
            legacy = Path(artifacts["legacy"]["output_path"])
            assert legacy.read_text() == "legacy"
            assert legacy == main.with_name("legacy.txt")
            assert Path(artifacts["external"]["storage_path"]) == external
            assert external.read_text() == "external"
            workspace_file = Path(artifacts["workspace"]["storage_path"])
            assert workspace_file.is_relative_to(output)
            assert workspace_file.read_text() == "workspace"
            original = Path(result["payload"]["storage_path"])
            scratch = Path(result["payload"]["scratch_path"])
            assert result["payload"]["alias"]["path"] == "./produced.txt"
            if dev:
                assert main == original == app / "produced.txt"
                assert scratch.read_text() == "scratch"
                assert artifacts["other"]["path"] == str(Path("nested/produced.txt"))
                assert artifacts["alias"]["path"] == "./produced.txt"
            else:
                other = Path(artifacts["other"]["path"])
                assert other.is_relative_to(output)
                assert other.read_text() == "other"
                assert Path(artifacts["alias"]["path"]) == main
                assert main.is_relative_to(output)
                assert original.parent == scratch.parent
                assert not original.parent.exists()
        if not dev and previous is not None:
            assert previous.read_text() == "1"
        previous = main

    assert not list(output.rglob("scratch.txt"))
    assert not (sealed / "produced.txt").exists()
    assert not (sealed / "produced.zip").exists()
    assert not (sealed / "nested").exists()


@pytest.mark.parametrize("dev", [False, True], ids=["frozen", "dev"])
def test_python_postprocess_preserves_execute_archive(tmp_path, dev):
    app = tmp_path / "app"
    initialized = invoke(
        "init", app, "--runtime", "python", "--pipeline", "postprocess"
    )
    assert initialized.returncode == 0, initialized.stderr
    with (app / "workflow.py").open("a", encoding="utf-8") as source:
        source.write(
            dedent("""

            def execute(ctx):
                from pathlib import Path
                from zipfile import ZipFile

                archive = Path(__file__).with_name("produced.zip")
                with ZipFile(archive, "w") as bundle:
                    bundle.writestr("result.txt", "execute output")
                return {"output_archive": str(archive)}
            """)
        )
    if not dev:
        built = invoke("build", app)
        assert built.returncode == 0, built.stderr
    request = tmp_path / "request.json"
    request.write_text('{"value":7}', encoding="utf-8")
    output = tmp_path / "output"
    completed = invoke(
        "run", app, "--input", request, "--output", output, *(["--dev"] if dev else [])
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    result = report["result"]
    assert result["postprocessed"] is True
    assert result["artifacts"] == []
    assert json.loads(Path(report["result_path"]).read_text(encoding="utf-8")) == result
    archive = Path(result["output_archive"])
    if not dev:
        assert archive.is_relative_to(output)
    with ZipFile(archive) as bundle:
        assert bundle.read("result.txt") == b"execute output"


@pytest.mark.parametrize("primary", ["forecast", "metadata"])
@pytest.mark.parametrize("parent_level", [0, 1], ids=["plugin", "source"])
def test_frozen_run_keeps_reported_directory_artifacts(tmp_path, primary, parent_level):
    app = tmp_path / "app"
    assert invoke("init", app, "--runtime", "python").returncode == 0
    with (app / "workflow.py").open("a") as source:
        source.write(
            dedent(f"""

            def execute(ctx):
                import os
                from pathlib import Path

                forecast = Path(__file__).parents[{parent_level}] / "forecast.zarr"
                chunk = forecast / "chunks" / "0"
                chunk.parent.mkdir(parents=True)
                chunk.write_bytes(b"sample")
                metadata = forecast / "zarr.json"
                metadata.write_text('{{"zarr_format": 3}}')
                if os.name == "posix":
                    metadata.chmod(0o444)
                outputs = ctx["outputs"]
                outputs.register("metadata", metadata, media_type="application/json",
                                 primary={"metadata" == primary})
                outputs.register("forecast", forecast, media_type="application/x-zarr",
                                 primary={"forecast" == primary})
                return {{}}
            """)
        )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    sealed = Path(receipt["root"]) / receipt["python"]["plugin_root"]
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    output = tmp_path / "output"

    completed = invoke("run", app, "--input", request, "--output", output)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "succeeded"
    assert json.loads((output / "result.json").read_text()) == report["result"]
    result = report["result"]
    artifacts = {
        entry["name"]: Path(entry["storage_path"]) for entry in result["artifacts"]
    }
    assert Path(result["output_path"]) == artifacts[primary]
    forecast = artifacts["forecast"]
    assert forecast.is_relative_to(output)
    assert artifacts["metadata"] == forecast / "zarr.json"
    assert json.loads(artifacts["metadata"].read_text()) == {"zarr_format": 3}
    if os.name == "posix":
        assert stat.S_IMODE(artifacts["metadata"].stat().st_mode) == 0o444
    assert (forecast / "chunks" / "0").read_bytes() == b"sample"
    assert not (sealed / forecast.name).exists()


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_frozen_run_keeps_external_target_of_registered_plugin_symlink(tmp_path):
    app = tmp_path / "app"
    assert invoke("init", app, "--runtime", "python").returncode == 0
    external = tmp_path / "external" / "published.txt"
    external.parent.mkdir()
    external.write_text("external")
    workflow = app / "workflow.py"
    with workflow.open("a") as source:
        source.write(
            "\n\ndef execute(ctx):\n"
            "    from pathlib import Path\n"
            '    link = Path(__file__).with_name("linked")\n'
            f"    link.symlink_to({str(external.parent)!r}, target_is_directory=True)\n"
            '    ctx["outputs"].register("published", link / "published.txt", media_type="text/plain", primary=True)\n'
            "    return {}\n"
        )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    output = tmp_path / "output"
    completed = invoke("run", app, "--input", request, "--output", output)
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    persisted = json.loads(Path(report["result_path"]).read_text())
    for result in (report["result"], persisted):
        (artifact,) = result["artifacts"]
        assert Path(result["output_path"]) == Path(artifact["storage_path"]) == external
        assert Path(artifact["storage_path"]).read_text() == "external"
    assert not list(output.rglob("published.txt"))


@pytest.mark.parametrize(
    "authored", [False, True], ids=["flat", "with-empty-directory"]
)
def test_frozen_run_seals_plugin_directories(tmp_path, authored):
    app = tmp_path / "app"
    assert invoke("init", app).returncode == 0
    (app / "examples").rmdir()
    if authored:
        (app / "feature_enabled").mkdir()
    workflow = app / "workflow.py"
    workflow.write_text(
        workflow.read_text().replace(
            "        return ScaffoldOutput(value=inputs.value, doubled=inputs.value * 2)",
            "        from pathlib import Path\n"
            '        enabled = Path(__file__).with_name("feature_enabled").is_dir()\n'
            "        return ScaffoldOutput(value=inputs.value, doubled=int(enabled))",
        )
    )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    frozen = Path(receipt["root"]) / receipt["python"]["plugin_root"]
    enabled = frozen / "feature_enabled"
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    passed = invoke("run", app, "--input", request)
    assert passed.returncode == 0, passed.stderr
    assert json.loads(passed.stdout)["result"]["doubled"] == int(authored)
    if authored:
        enabled.rmdir()
    else:
        enabled.mkdir()

    rejected = invoke("run", app, "--input", request)
    assert rejected.returncode != 0
    assert "artifact inventory differs" in rejected.stderr


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX file permissions")
def test_frozen_run_rejects_changed_plugin_execute_bits(tmp_path):
    app = tmp_path / "app"
    assert invoke("init", app, "--runtime", "python").returncode == 0
    script = app / "probe.sh"
    script.write_text("#!/bin/sh\nprintf fixture\n")
    script.chmod(0o755)
    workflow = app / "workflow.py"
    workflow.write_text(
        workflow.read_text().replace(
            "        return ScaffoldOutput(",
            "        from pathlib import Path\n"
            "        import subprocess\n"
            '        subprocess.check_output([str(Path(__file__).with_name("probe.sh"))])\n'
            "        return ScaffoldOutput(",
        )
    )
    built = invoke("build", app)
    assert built.returncode == 0, built.stderr
    receipt = json.loads(built.stdout)
    frozen_script = (
        Path(receipt["root"]) / receipt["python"]["plugin_root"] / script.name
    )
    request = tmp_path / "request.json"
    request.write_text('{"value":7}')
    passed = invoke("run", app, "--input", request)
    assert passed.returncode == 0, passed.stderr

    frozen_script.chmod(0o644)
    rejected = invoke("run", app, "--input", request)
    assert rejected.returncode != 0
    assert "artifact inventory differs" in rejected.stderr


@pytest.mark.parametrize("dev", [False, True], ids=["frozen", "dev"])
def test_python_run_derives_missing_json_schema_for_mixed_ingress(tmp_path, dev):
    app = tmp_path / "app"
    initialized = invoke("init", app, "--runtime", "python")
    assert initialized.returncode == 0, initialized.stderr
    manifest_path = app / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_types": ["application/json", "multipart/form-data"],
        "default_content_type": "multipart/form-data",
        "form_schema_inline": {
            "type": "object",
            "properties": {"value": {"type": "integer", "minimum": 5}},
            "required": ["value"],
        },
    }
    manifest["outputs"] = {"result_schema_inline": {"type": "object"}}
    manifest_path.write_text(yaml.safe_dump(manifest))
    workflow = app / "workflow.py"
    workflow.write_text(
        workflow.read_text() + "\nWORKFLOW.form_model = WORKFLOW.input_model\n"
    )
    example = app / "examples" / "default_request.multipart.json"
    example.write_text('{"form_fields":{"value":7}}')
    checked = invoke("check", app)
    assert checked.returncode == 0, checked.stderr
    if not dev:
        built = invoke("build", app)
        assert built.returncode == 0, built.stderr
    args = ["run", app, *(["--dev"] if dev else [])]
    request = tmp_path / "request.json"
    request.write_text('{"value":3}')

    accepted = invoke(*args, "--input", request, "--content-type", "application/json")
    assert accepted.returncode == 0, accepted.stderr
    assert json.loads(accepted.stdout)["result"]["doubled"] == 6

    request.write_text('{"value":"3"}')
    invalid_json = invoke(
        *args, "--input", request, "--content-type", "application/json"
    )
    assert invalid_json.returncode == 2, invalid_json.stderr
    assert "Request does not conform to schema at 'value'" in invalid_json.stderr

    request.write_text('{"form_fields":{"value":3}}')
    invalid_form = invoke(*args, "--input", request)
    assert invalid_form.returncode == 2, invalid_form.stderr
    assert "less than the minimum of 5" in invalid_form.stderr


@pytest.mark.parametrize("dev", [False, True], ids=["frozen", "dev"])
def test_python_run_admits_an_explicit_multipart_file_media_type(tmp_path, dev):
    app = tmp_path / "app"
    initialized = invoke("init", app)
    assert initialized.returncode == 0, initialized.stderr
    manifest_path = app / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    manifest["ingress"] = {
        "content_type": "multipart/form-data",
        "form_schema_inline": {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
        "files": [
            {
                "name": "values",
                "required": True,
                "media_types": ["application/x-tensor", "text/plain"],
                "max_size_mb": 1,
            }
        ],
    }
    manifest_path.write_text(yaml.safe_dump(manifest))
    workflow = app / "workflow.py"
    workflow.write_text(
        workflow.read_text()
        + "\n\ndef execute(ctx):\n"
        + '    return {"doubled": ctx["parameters"]["value"] * 2, '
        + '"media_type": ctx["request"]["input_artifacts"][0]["media_type"]}\n'
    )
    sample = app / "examples" / "values.txt"
    sample.write_text("0")
    example = app / "examples" / "default_request.multipart.json"
    example.write_text('{"form_fields":{"value":7},"files":{"values":"values.txt"}}')
    upload = tmp_path / "values.f32"
    upload.write_bytes(bytes(4))
    (app / upload.name).write_bytes(bytes(1024 * 1024 + 1))
    request = tmp_path / "request.json"
    request.write_text('{"form_fields":{"value":7},"files":{"values":"values.f32"}}')
    if not dev:
        built = invoke("build", app)
        assert built.returncode == 0, built.stderr
    args = ["run", app, "--input", request, *(["--dev"] if dev else [])]

    missing = invoke(*args)
    assert missing.returncode == 2, missing.stderr
    assert "Unsupported file media type for field 'values'" in missing.stderr

    for override, error in (
        ("values=image/png", "Unsupported file media type for field 'values'"),
        ("missing=application/x-tensor", "must name supplied files"),
    ):
        rejected = invoke(*args, "--input-file-media-type", override)
        assert rejected.returncode == 2, rejected.stderr
        assert error in rejected.stderr

    override = ["--input-file-media-type", "values=application/x-tensor"]
    admitted = invoke(*args, *override)
    assert admitted.returncode == 0, admitted.stderr
    result = json.loads(admitted.stdout)["result"]
    assert result["doubled"] == 14
    assert result["media_type"] == "application/x-tensor"

    request.write_text(
        '{"form_fields":{"value":7,"values":"hello"},"files":{"values":"values.f32"}}'
    )
    collision = invoke(*args, *override)
    assert collision.returncode == 2, collision.stderr
    assert "Multipart form_fields cannot use file field 'values'" in collision.stderr

    request.write_text('{"form_fields":{"value":7},"files":{"values":"values.f32"}}')
    request.with_name("values.f32").write_bytes(bytes(1024 * 1024 + 1))
    oversized = invoke(*args, *override)
    assert oversized.returncode == 2, oversized.stderr
    assert "exceeds max_size_mb for field 'values'" in oversized.stderr
